import Accelerate
import AudioToolbox
import AVFoundation
import CoreAudio
import Foundation
import os

public enum FlowAudio {
    public static let sampleRate = 16_000
    public static let blockMs = 80
    /// Maximum tail capture after Fn release so in-flight words land in the buffer.
    public static let tailCaptureS = 0.25
    public static let minTailCaptureS = 0.04
    /// RMS threshold shared by hands-free segmentation and the batch gate.
    public static let speechRMS: Float = 0.018
    public static let quietSpeechRMS: Float = 0.0075
    public static let speechNoiseFloorMultiplier: Float = 2.6
    public static let trimRMS: Float = 0.005
    public static let vadWindowMs = 30
    public static let minVoicedWindows = 3
    public static let minConsecutiveVoicedWindows = 2
    public static let silenceSec = 1.5
    public static let minUttSec = 0.4

    /// Computes an adaptive speech threshold anchored to the 10th percentile of
    /// non-zero 30ms window RMS values so quiet mics with clean SNR still pass
    /// while noisy environments stay capped at `speechRMS`.
    public static func adaptiveSpeechThreshold(windowRMS: [Float]) -> Float {
        let nonZero = windowRMS.filter { $0 > 1e-5 }
        guard nonZero.count >= 4 else { return speechRMS }
        let sorted = nonZero.sorted()
        let idx = Int(Double(sorted.count - 1) * 0.10)
        return threshold(fromNoiseFloor: sorted[idx])
    }

    public static func threshold(fromNoiseFloor noiseFloor: Float) -> Float {
        guard noiseFloor > 1e-5 else { return speechRMS }
        return min(speechRMS, max(quietSpeechRMS, noiseFloor * speechNoiseFloorMultiplier))
    }
}

/// Energy-only voice-activity result used to keep silent captures out of ASR.
public struct FlowVoiceActivity: Equatable, Sendable {
    public let totalWindows: Int
    public let voicedWindows: Int
    public let longestVoicedRun: Int
    public let peakRMS: Float

    public var hasVoice: Bool {
        voicedWindows >= FlowAudio.minVoicedWindows &&
        longestVoicedRun >= FlowAudio.minConsecutiveVoicedWindows
    }
}

/// Inspect 16 kHz mono samples with an adaptive noise-floor RMS threshold.
public func voiceActivity(in audio: [Float]) -> FlowVoiceActivity {
    guard !audio.isEmpty else {
        return FlowVoiceActivity(totalWindows: 0, voicedWindows: 0,
                                 longestVoicedRun: 0, peakRMS: 0)
    }

    let window = max(1, Int(Double(FlowAudio.sampleRate) * Double(FlowAudio.vadWindowMs) / 1000.0))
    var windowRMS: [Float] = []
    windowRMS.reserveCapacity((audio.count + window - 1) / window)
    var peakRMS: Float = 0
    var start = 0

    while start < audio.count {
        let end = min(start + window, audio.count)
        var sum: Float = 0
        for index in start..<end {
            let sample = audio[index]
            sum += sample * sample
        }
        let rms = sqrt(sum / Float(end - start))
        peakRMS = max(peakRMS, rms)
        windowRMS.append(rms)
        start = end
    }

    let threshold = FlowAudio.adaptiveSpeechThreshold(windowRMS: windowRMS)
    var voicedWindows = 0
    var currentVoicedRun = 0
    var longestVoicedRun = 0
    for rms in windowRMS {
        if rms >= threshold {
            voicedWindows += 1
            currentVoicedRun += 1
            longestVoicedRun = max(longestVoicedRun, currentVoicedRun)
        } else {
            currentVoicedRun = 0
        }
    }

    return FlowVoiceActivity(totalWindows: windowRMS.count,
                             voicedWindows: voicedWindows,
                             longestVoicedRun: longestVoicedRun,
                             peakRMS: peakRMS)
}

/// Microphone recorder: 16 kHz mono float32 with adaptive tail capture,
/// DispatchSourceTimer watchdog, and automatic AVAudioEngineConfigurationChange recovery.
public final class Recorder: @unchecked Sendable {
    private struct SampleState: Sendable {
        var buf: [[Float]] = []
        var bufStartSamples: [Int] = []
        var totalSamples: Int = 0
        var sessionBuf: [[Float]] = []
        var keepSessionBuffer: Bool = false
        var lastCbUptime: Double = 0
        var lastSpeechUptime: Double? = nil
        var levelValue: Float = 0
        var noiseFloorRMS: Float = 0
        var lastUttSpeechT: Double? = nil
        var hadSpeech: Bool = false
    }

    private struct LifecycleFlags: Sendable {
        var recording: Bool = false
        var handsFree: Bool = false
        var onUtterance: (@Sendable ([Float]) -> Void)? = nil
    }

    private let lifecycleQueue = DispatchQueue(label: "flow.recorder.lifecycle")
    private let utteranceQueue = DispatchQueue(label: "flow.recorder.utterance")
    private let sampleLock = OSAllocatedUnfairLock(initialState: SampleState())
    private let flagsLock = OSAllocatedUnfairLock(initialState: LifecycleFlags())
    private let preferredDeviceUIDLock = OSAllocatedUnfairLock(initialState: FlowAudioDevices.systemDefaultUID)

    public var preferredInputDeviceUID: String {
        get { preferredDeviceUIDLock.withLock { $0 } }
        set {
            let trimmed = newValue.trimmingCharacters(in: .whitespacesAndNewlines)
            preferredDeviceUIDLock.withLock { $0 = trimmed.isEmpty ? FlowAudioDevices.systemDefaultUID : trimmed }
        }
    }

    private var engine: AVAudioEngine?
    private var configObserver: NSObjectProtocol?
    private var watchdogTimer: DispatchSourceTimer?
    private var watchdogGeneration: UInt64 = 0

    private let outFormat = AVAudioFormat(commonFormat: .pcmFormatFloat32,
                                          sampleRate: 16_000, channels: 1,
                                          interleaved: false)!
    private let minSamples = Int(Double(FlowAudio.sampleRate) * FlowAudio.minUttSec)
    private let overlapSamples = Int(Double(FlowAudio.sampleRate) * 0.25)

    public init() {}

    deinit {
        _ = stop(skipTail: true)
    }

    public var isRecording: Bool {
        flagsLock.withLock { $0.recording }
    }

    public var isHandsFree: Bool {
        flagsLock.withLock { $0.handsFree }
    }

    /// Smoothed microphone input level in 0...1 for HUD/menu waveform.
    public var inputLevel: Float {
        sampleLock.withLock { $0.levelValue }
    }

    /// Adaptive tail sleep: keep full 250ms when speech just occurred near key release,
    /// and shrink toward 40ms when the speaker already paused before releasing Fn.
    public static func tailSleepDuration(
        now: Double,
        lastSpeechUptime: Double?,
        maxTail: Double = FlowAudio.tailCaptureS,
        minTail: Double = FlowAudio.minTailCaptureS
    ) -> Double {
        guard let lastSpeechUptime else { return minTail }
        let silenceElapsed = max(0, now - lastSpeechUptime)
        return min(maxTail, max(minTail, maxTail - silenceElapsed))
    }

    public func start(
        handsFree: Bool = false,
        keepSessionBuffer: Bool = false,
        onUtterance: (@Sendable ([Float]) -> Void)? = nil
    ) throws {
        let now = ProcessInfo.processInfo.systemUptime
        sampleLock.withLock {
            $0.buf = []
            $0.bufStartSamples = []
            $0.totalSamples = 0
            $0.sessionBuf = []
            $0.keepSessionBuffer = keepSessionBuffer
            $0.lastCbUptime = now
            $0.lastSpeechUptime = nil
            $0.levelValue = 0
            $0.noiseFloorRMS = 0
            $0.lastUttSpeechT = nil
            $0.hadSpeech = false
        }

        // Flag FIRST, engine second so rapid release/stop sees isRecording == true.
        flagsLock.withLock {
            $0.recording = true
            $0.handsFree = handsFree
            $0.onUtterance = onUtterance
        }

        do {
            try lifecycleQueue.sync {
                try openEngineLocked()
                guard isRecording else {
                    teardownEngineLocked()
                    return
                }
                startWatchdogLocked()
            }
        } catch {
            flagsLock.withLock {
                $0.recording = false
                $0.handsFree = false
                $0.onUtterance = nil
            }
            throw error
        }
    }

    public func promoteToHandsFree() {
        flagsLock.withLock {
            guard $0.recording else { return }
            $0.handsFree = true
            $0.onUtterance = nil
        }
    }

    public func setHandsFree(_ enabled: Bool) {
        flagsLock.withLock { $0.handsFree = enabled }
    }

    /// Stop recording and return 16 kHz mono samples.
    public func stop(skipTail: Bool = false) -> [Float] {
        let wasRecording = flagsLock.withLock { flags -> Bool in
            guard flags.recording else { return false }
            flags.recording = false
            return true
        }
        guard wasRecording else { return [] }

        if !skipTail {
            let lastSpeech = sampleLock.withLock { $0.lastSpeechUptime }
            let delay = Self.tailSleepDuration(now: ProcessInfo.processInfo.systemUptime,
                                               lastSpeechUptime: lastSpeech)
            if delay > 0 {
                Thread.sleep(forTimeInterval: delay)
            }
        }

        flagsLock.withLock {
            $0.handsFree = false
            $0.onUtterance = nil
        }

        lifecycleQueue.sync {
            watchdogGeneration &+= 1
            stopWatchdogLocked()
            teardownEngineLocked()
        }

        return sampleLock.withLock { state in
            let audio = flatten(chunks: state.buf, totalCount: state.totalSamples)
            state.buf = []
            state.bufStartSamples = []
            state.totalSamples = 0
            state.sessionBuf = []
            state.keepSessionBuffer = false
            state.levelValue = 0
            state.noiseFloorRMS = 0
            state.lastSpeechUptime = nil
            state.lastUttSpeechT = nil
            state.hadSpeech = false
            return audio
        }
    }

    /// Non-destructive snapshot of recent session audio (used for live preview).
    public func sessionAudio(maxSamples: Int? = nil) -> [Float] {
        sampleLock.withLock { state in
            let source = state.keepSessionBuffer ? state.sessionBuf : state.buf
            if let maxSamples {
                return audioTail(from: source, maxSamples: maxSamples)
            }
            return source.flatMap { $0 }
        }
    }

    /// Non-destructive snapshot of captured audio starting at `offset` samples.
    public func audioSnapshot(fromSample offset: Int = 0) -> [Float] {
        sampleLock.withLock { state in
            let start = max(0, offset)
            guard start < state.totalSamples else { return [] }
            var out: [Float] = []
            out.reserveCapacity(state.totalSamples - start)
            for (idx, chunk) in state.buf.enumerated() {
                let chunkStart = state.bufStartSamples[idx]
                let chunkEnd = chunkStart + chunk.count
                if chunkEnd <= start { continue }
                if chunkStart >= start {
                    out.append(contentsOf: chunk)
                } else {
                    out.append(contentsOf: chunk[(start - chunkStart)...])
                }
            }
            return out
        }
    }

    // MARK: - Lifecycle (must run on lifecycleQueue)

    private func openEngineLocked() throws {
        var lastError: Error? = nil
        for attempt in 0..<2 {
            guard isRecording else { return }
            do {
                let e = AVAudioEngine()
                let input = e.inputNode
                let uid = preferredInputDeviceUID
                if uid != FlowAudioDevices.systemDefaultUID {
                    if let devID = FlowAudioDevices.deviceID(forUID: uid), let unit = input.audioUnit {
                        var mutableID = devID
                        let status = AudioUnitSetProperty(
                            unit,
                            kAudioOutputUnitProperty_CurrentDevice,
                            kAudioUnitScope_Global,
                            0,
                            &mutableID,
                            UInt32(MemoryLayout<AudioDeviceID>.size)
                        )
                        if status == noErr {
                            flowLog("[rec] using selected input device uid=\(uid) id=\(devID)")
                        } else {
                            flowLog("[rec] failed selecting input device uid=\(uid) (osstatus=\(status)); falling back to default")
                        }
                    } else {
                        flowLog("[rec] selected input device unavailable (uid=\(uid)); falling back to default")
                    }
                }
                let inFormat = input.inputFormat(forBus: 0)
                guard inFormat.sampleRate > 0 else {
                    throw NSError(domain: "Flow", code: 10,
                                  userInfo: [NSLocalizedDescriptionKey: "no input device"])
                }
                guard let conv = AVAudioConverter(from: inFormat, to: outFormat) else {
                    throw NSError(domain: "Flow", code: 12,
                                  userInfo: [NSLocalizedDescriptionKey: "audio converter unavailable"])
                }
                let frames = AVAudioFrameCount(inFormat.sampleRate * Double(FlowAudio.blockMs) / 1000.0)
                let ratio = 16_000.0 / inFormat.sampleRate
                let initialCap = max(AVAudioFrameCount(Double(frames) * ratio + 64), 64)
                var reusableOut = AVAudioPCMBuffer(pcmFormat: outFormat, frameCapacity: initialCap)
                let targetFormat = outFormat

                input.installTap(onBus: 0, bufferSize: frames, format: inFormat) { [weak self] pcm, _ in
                    guard let self else { return }
                    let cap = max(AVAudioFrameCount(Double(pcm.frameLength) * ratio + 64), 64)
                    if reusableOut == nil || reusableOut!.frameCapacity < cap {
                        reusableOut = AVAudioPCMBuffer(pcmFormat: targetFormat, frameCapacity: cap)
                    }
                    guard let out = reusableOut else { return }
                    out.frameLength = 0
                    self.audioCallback(pcm, converter: conv, outBuffer: out)
                }

                e.prepare()
                try e.start()
                teardownEngineLocked()
                self.engine = e
                sampleLock.withLock { $0.lastCbUptime = ProcessInfo.processInfo.systemUptime }

                let engineID = ObjectIdentifier(e)
                configObserver = NotificationCenter.default.addObserver(
                    forName: .AVAudioEngineConfigurationChange,
                    object: e,
                    queue: nil
                ) { [weak self] _ in
                    guard let self else { return }
                    self.lifecycleQueue.async {
                        self.handleConfigurationChangeLocked(expectedEngineID: engineID)
                    }
                }
                return
            } catch {
                lastError = error
                flowLog("[rec] engine open attempt \(attempt + 1) failed: \(error)")
                if attempt == 0 && isRecording {
                    Thread.sleep(forTimeInterval: 0.4)
                }
            }
        }
        throw lastError ?? NSError(domain: "Flow", code: 11)
    }

    private func teardownEngineLocked() {
        if let observer = configObserver {
            NotificationCenter.default.removeObserver(observer)
            configObserver = nil
        }
        if let e = engine {
            e.inputNode.removeTap(onBus: 0)
            e.stop()
        }
        engine = nil
    }

    private func handleConfigurationChangeLocked(expectedEngineID: ObjectIdentifier) {
        guard isRecording, let activeEngine = self.engine, ObjectIdentifier(activeEngine) == expectedEngineID else { return }
        flowLog("[rec] audio configuration changed, restarting input stream")
        teardownEngineLocked()
        do {
            try openEngineLocked()
        } catch {
            flowLog("[rec] config-change restart failed: \(error)")
        }
    }

    private func startWatchdogLocked() {
        stopWatchdogLocked()
        watchdogGeneration &+= 1
        let gen = watchdogGeneration
        let timer = DispatchSource.makeTimerSource(queue: lifecycleQueue)
        timer.schedule(deadline: .now() + 0.3, repeating: 0.3)
        timer.setEventHandler { [weak self] in
            self?.watchdogTickLocked(generation: gen)
        }
        watchdogTimer = timer
        timer.resume()
    }

    private func stopWatchdogLocked() {
        watchdogTimer?.cancel()
        watchdogTimer = nil
    }

    private func watchdogTickLocked(generation: UInt64) {
        guard generation == watchdogGeneration, isRecording else { return }
        let now = ProcessInfo.processInfo.systemUptime
        let lastCb = sampleLock.withLock { $0.lastCbUptime }
        if now - lastCb > 1.2 {
            flowLog("[rec] watchdog: input stalled, restarting stream")
            teardownEngineLocked()
            do {
                try openEngineLocked()
            } catch {
                flowLog("[rec] watchdog restart failed: \(error)")
            }
        }
    }

    // MARK: - Audio tap callback

    private func audioCallback(_ pcm: AVAudioPCMBuffer, converter: AVAudioConverter, outBuffer out: AVAudioPCMBuffer) {
        var fed = false
        var err: NSError?
        converter.convert(to: out, error: &err) { _, status in
            if fed { status.pointee = .noDataNow; return nil }
            fed = true
            status.pointee = .haveData
            return pcm
        }
        guard err == nil, let ch = out.floatChannelData, out.frameLength > 0 else { return }
        let count = Int(out.frameLength)
        let chunk = Array(UnsafeBufferPointer(start: ch[0], count: count))

        var sum: Float = 0
        for s in chunk { sum += s * s }
        let rms = sqrt(sum / Float(max(1, count)))
        let now = ProcessInfo.processInfo.systemUptime

        let normalized = min(1, max(0, (rms - 0.003) / 0.11))
        let flags = flagsLock.withLock { $0 }

        let utterancePayload: (([Float]), @Sendable ([Float]) -> Void)? = sampleLock.withLock { state in
            state.bufStartSamples.append(state.totalSamples)
            state.buf.append(chunk)
            state.totalSamples += count
            if state.keepSessionBuffer {
                state.sessionBuf.append(chunk)
            }
            state.lastCbUptime = now
            if rms > 1e-5 {
                if state.noiseFloorRMS == 0 {
                    state.noiseFloorRMS = rms
                } else if rms < state.noiseFloorRMS {
                    state.noiseFloorRMS = state.noiseFloorRMS * 0.75 + rms * 0.25
                } else if rms < state.noiseFloorRMS * 2.0 {
                    state.noiseFloorRMS = state.noiseFloorRMS * 0.99 + rms * 0.01
                }
            }
            let liveThreshold = FlowAudio.threshold(fromNoiseFloor: state.noiseFloorRMS)
            if rms >= liveThreshold {
                state.lastSpeechUptime = now
            }
            state.levelValue = normalized > state.levelValue
                ? state.levelValue + (normalized - state.levelValue) * 0.6
                : state.levelValue + (normalized - state.levelValue) * 0.18

            if flags.handsFree, let cb = flags.onUtterance {
                if rms > liveThreshold {
                    state.lastUttSpeechT = now
                    state.hadSpeech = true
                }
                if state.hadSpeech, let lastSpeech = state.lastUttSpeechT, now - lastSpeech > FlowAudio.silenceSec {
                    let audio = flatten(chunks: state.buf, totalCount: state.totalSamples)
                    if audio.count > overlapSamples {
                        let tail = Array(audio.suffix(overlapSamples))
                        state.buf = [tail]
                        state.bufStartSamples = [0]
                        state.totalSamples = tail.count
                    } else {
                        state.buf = [audio]
                        state.bufStartSamples = [0]
                        state.totalSamples = audio.count
                    }
                    state.hadSpeech = false
                    state.lastUttSpeechT = nil
                    if audio.count >= minSamples {
                        return (audio, cb)
                    }
                }
            }
            return nil
        }

        if let (payload, cb) = utterancePayload {
            utteranceQueue.async { cb(payload) }
        }
    }
}

private func flatten(chunks: [[Float]], totalCount: Int) -> [Float] {
    guard totalCount > 0 else { return [] }
    var out: [Float] = []
    out.reserveCapacity(totalCount)
    for chunk in chunks { out.append(contentsOf: chunk) }
    return out
}

/// Build only the bounded preview tail rather than copying a whole long dictation.
func audioTail(from chunks: [[Float]], maxSamples: Int) -> [Float] {
    guard maxSamples > 0 else { return [] }
    var remaining = maxSamples
    var tail: [[Float]] = []
    for chunk in chunks.reversed() {
        let count = min(remaining, chunk.count)
        if count > 0 { tail.append(Array(chunk.suffix(count))); remaining -= count }
        if remaining == 0 { break }
    }
    return tail.reversed().flatMap { $0 }
}

/// Adaptive gentle gain normalization for unusually quiet speech captures.
/// Leaves normal-level recordings bit-for-bit untouched while lifting faint speech
/// (e.g. distant mic or low gain) without clipping peaks or amplifying silence.
public func normalizeQuietAudio(
    _ audio: [Float],
    triggerMaxRMS: Float = 0.012,
    targetRMS: Float = 0.030,
    maxGain: Float = 8.0
) -> [Float] {
    guard !audio.isEmpty else { return audio }
    let win = max(1, Int(Double(FlowAudio.sampleRate) * Double(FlowAudio.vadWindowMs) / 1000.0))
    var voicedRMSValues: [Float] = []
    voicedRMSValues.reserveCapacity((audio.count + win - 1) / win)

    var peak: Float = 0
    audio.withUnsafeBufferPointer { buf in
        guard let base = buf.baseAddress else { return }
        vDSP_maxmgv(base, 1, &peak, vDSP_Length(buf.count))
        var offset = 0
        while offset < buf.count {
            let count = min(win, buf.count - offset)
            var rms: Float = 0
            vDSP_rmsqv(base + offset, 1, &rms, vDSP_Length(count))
            if rms >= 0.0008 {
                voicedRMSValues.append(rms)
            }
            offset += count
        }
    }

    guard peak > 1e-6, voicedRMSValues.count >= 2 else { return audio }
    voicedRMSValues.sort()
    let p85Idx = min(voicedRMSValues.count - 1, Int(Double(voicedRMSValues.count - 1) * 0.85))
    let voicedRMS = voicedRMSValues[p85Idx]
    guard voicedRMS >= 0.0008, voicedRMS < triggerMaxRMS else { return audio }

    let targetGain = targetRMS / voicedRMS
    let safeGain = min(maxGain, min(targetGain, 0.90 / peak))
    guard safeGain > 1.05 else { return audio }

    var scaled = [Float](repeating: 0, count: audio.count)
    var gain = safeGain
    var lowLimit: Float = -0.98
    var highLimit: Float = 0.98
    audio.withUnsafeBufferPointer { src in
        scaled.withUnsafeMutableBufferPointer { dst in
            guard let sBase = src.baseAddress, let dBase = dst.baseAddress else { return }
            vDSP_vsmul(sBase, 1, &gain, dBase, 1, vDSP_Length(audio.count))
            vDSP_vclip(dBase, 1, &lowLimit, &highLimit, dBase, 1, vDSP_Length(audio.count))
        }
    }
    return scaled
}

/// Adaptive trailing-silence trim that strips low-level room noise tails after sustained speech.
/// An entirely silent capture is represented as an empty buffer.
public func trimTrailingSilence(_ audio: [Float]) -> [Float] {
    if audio.isEmpty { return audio }
    let win = max(1, Int(Double(FlowAudio.sampleRate) * Double(FlowAudio.vadWindowMs) / 1000.0))
    let pad200 = Int(Double(FlowAudio.sampleRate) * 200.0 / 1000.0)
    let pad300 = Int(Double(FlowAudio.sampleRate) * 300.0 / 1000.0)
    let softTailSamples = Int(Double(FlowAudio.sampleRate) * 0.40)

    var windows: [(end: Int, rms: Float)] = []
    windows.reserveCapacity((audio.count + win - 1) / win)
    var rawLastEnd = 0
    var i = 0
    while i < audio.count {
        let end = min(i + win, audio.count)
        var sum: Float = 0
        for k in i..<end { sum += audio[k] * audio[k] }
        let rms = sqrt(sum / Float(end - i))
        windows.append((end: end, rms: rms))
        if rms > FlowAudio.trimRMS { rawLastEnd = end }
        i = end
    }
    if rawLastEnd == 0 { return [] }

    let windowRMS = windows.map(\.rms)
    let adaptiveThreshold = FlowAudio.adaptiveSpeechThreshold(windowRMS: windowRMS)
    var consecutive = 0
    var lastVoicedEnd = 0
    for w in windows {
        if w.rms >= adaptiveThreshold {
            consecutive += 1
            if consecutive >= FlowAudio.minConsecutiveVoicedWindows {
                lastVoicedEnd = w.end
            }
        } else {
            consecutive = 0
        }
    }

    guard lastVoicedEnd > 0 else {
        let cut = min(audio.count, rawLastEnd + pad200)
        return Array(audio[0..<cut])
    }

    let softLimit = min(audio.count, lastVoicedEnd + softTailSamples)
    let softThreshold = max(FlowAudio.trimRMS, adaptiveThreshold * 0.55)
    var tailEnd = lastVoicedEnd
    for w in windows where w.end > lastVoicedEnd && w.end <= softLimit {
        if w.rms > softThreshold {
            tailEnd = w.end
        }
    }
    let cut = min(audio.count, tailEnd + pad300)
    return Array(audio[0..<cut])
}
