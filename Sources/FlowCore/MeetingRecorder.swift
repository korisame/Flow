import AudioToolbox
@preconcurrency import AVFoundation
import CoreAudio
import CoreMedia
import Foundation
import os
import ScreenCaptureKit

/// Offline multi-source meeting recorder capturing microphone plus optional
/// `ScreenCaptureKit` system audio (without third-party virtual audio drivers)
/// into a 16 kHz mono WAV file under `~/.flow/meetings/`.
public final class MeetingRecorder: NSObject, @unchecked Sendable, SCStreamOutput {
    private struct BufferState: Sendable {
        var micSamples: [Float] = []
        var systemSamples: [Float] = []
        var isRecording: Bool = false
        var systemAudioActive: Bool = false
        var startedAt: Date? = nil
        var micLevel: Float = 0
        var activeURL: URL? = nil
    }

    private let lock = OSAllocatedUnfairLock(initialState: BufferState())
    private var engine: AVAudioEngine?
    private var scStream: SCStream?
    private let scQueue = DispatchQueue(label: "flow.meeting.screencapture")
    private let targetFormat = AVAudioFormat(
        commonFormat: .pcmFormatFloat32,
        sampleRate: Double(FlowAudio.sampleRate),
        channels: 1,
        interleaved: false
    )!

    public static var meetingsDirectory: URL {
        FlowConfig.flowDir.appendingPathComponent("meetings", isDirectory: true)
    }

    public var isRecording: Bool { lock.withLock { $0.isRecording } }
    public var systemAudioActive: Bool { lock.withLock { $0.systemAudioActive } }
    public var inputLevel: Float { lock.withLock { $0.micLevel } }
    public var elapsedSeconds: TimeInterval {
        lock.withLock { state in
            guard state.isRecording, let started = state.startedAt else { return 0 }
            return max(0, Date().timeIntervalSince(started))
        }
    }

    public func start(includeSystemAudio: Bool, inputDeviceUID: String) async throws -> Bool {
        if isRecording { return systemAudioActive }

        let dir = Self.meetingsDirectory
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
        let stampFormatter = DateFormatter()
        stampFormatter.locale = Locale(identifier: "en_US_POSIX")
        stampFormatter.dateFormat = "yyyyMMdd-HHmmss"
        let outURL = dir.appendingPathComponent("meeting-\(stampFormatter.string(from: Date())).wav")

        lock.withLock { state in
            state.micSamples.removeAll()
            state.systemSamples.removeAll()
            state.isRecording = true
            state.systemAudioActive = false
            state.startedAt = Date()
            state.micLevel = 0
            state.activeURL = outURL
        }

        do {
            try startMicrophoneEngine(inputDeviceUID: inputDeviceUID)
        } catch {
            lock.withLock { state in
                state.isRecording = false
                state.activeURL = nil
            }
            throw error
        }

        var systemStarted = false
        if includeSystemAudio {
            let active = await startSystemAudioCaptureIfAuthorized()
            systemStarted = active
            lock.withLock { $0.systemAudioActive = active }
        }
        flowLog("[meeting-rec] started (systemAudio=\(systemStarted)) -> \(outURL.lastPathComponent)")
        return systemStarted
    }

    public func stop() async -> URL? {
        let engineRef = engine
        engine = nil
        engineRef?.inputNode.removeTap(onBus: 0)
        engineRef?.stop()

        let streamRef = scStream
        scStream = nil
        if let streamRef {
            try? await streamRef.stopCapture()
        }

        let snapshot = lock.withLock { state -> ([Float], [Float], URL?) in
            let mic = state.micSamples
            let sys = state.systemSamples
            let url = state.activeURL
            state.micSamples.removeAll()
            state.systemSamples.removeAll()
            state.isRecording = false
            state.systemAudioActive = false
            state.startedAt = nil
            state.micLevel = 0
            state.activeURL = nil
            return (mic, sys, url)
        }

        guard let outURL = snapshot.2 else { return nil }
        let mixed = Self.mixMicAndSystem(mic: snapshot.0, system: snapshot.1)
        guard !mixed.isEmpty else { return nil }
        do {
            try ASRWorkerProcess.writeWAV(mixed, to: outURL, pcm16: false)
            try? FileManager.default.setAttributes([.posixPermissions: 0o600], ofItemAtPath: outURL.path)
            flowLog(String(format: "[meeting-rec] saved %.1fs -> %@",
                           Double(mixed.count) / Double(FlowAudio.sampleRate),
                           outURL.lastPathComponent))
            return outURL
        } catch {
            flowLog("[meeting-rec] failed writing wav: \(error.localizedDescription)")
            return nil
        }
    }

    public func cancel() async {
        _ = await stop()
    }

    // MARK: - Mic Capture

    private func startMicrophoneEngine(inputDeviceUID: String) throws {
        let eng = AVAudioEngine()
        let inputNode = eng.inputNode
        if inputDeviceUID != FlowAudioDevices.systemDefaultUID,
           let devID = FlowAudioDevices.deviceID(forUID: inputDeviceUID),
           let audioUnit = inputNode.audioUnit {
            var mutableID = devID
            AudioUnitSetProperty(
                audioUnit,
                kAudioOutputUnitProperty_CurrentDevice,
                kAudioUnitScope_Global,
                0,
                &mutableID,
                UInt32(MemoryLayout<AudioDeviceID>.size)
            )
        }

        let hwFormat = inputNode.outputFormat(forBus: 0)
        guard hwFormat.sampleRate > 0, hwFormat.channelCount > 0 else {
            throw NSError(
                domain: "FlowMeetingRecorder",
                code: 2,
                userInfo: [NSLocalizedDescriptionKey: "No active audio input hardware available."]
            )
        }
        guard let converter = AVAudioConverter(from: hwFormat, to: targetFormat) else {
            throw NSError(
                domain: "FlowMeetingRecorder",
                code: 3,
                userInfo: [NSLocalizedDescriptionKey: "Unable to initialize 16kHz audio converter."]
            )
        }

        let outFmt = targetFormat
        inputNode.installTap(onBus: 0, bufferSize: 2048, format: hwFormat) { [weak self] buffer, _ in
            guard let self else { return }
            let ratio = outFmt.sampleRate / hwFormat.sampleRate
            let outCapacity = AVAudioFrameCount(max(128, ceil(Double(buffer.frameLength) * ratio) + 32))
            guard let outBuf = AVAudioPCMBuffer(pcmFormat: outFmt, frameCapacity: outCapacity) else { return }
            nonisolated(unsafe) var consumed = false
            nonisolated(unsafe) let src = buffer
            var convError: NSError? = nil
            converter.convert(to: outBuf, error: &convError) { _, outStatus in
                if consumed {
                    outStatus.pointee = .noDataNow
                    return nil
                }
                consumed = true
                outStatus.pointee = .haveData
                return src
            }
            guard convError == nil,
                  outBuf.frameLength > 0,
                  let ch0 = outBuf.floatChannelData?[0] else { return }
            let count = Int(outBuf.frameLength)
            let samples = Array(UnsafeBufferPointer(start: ch0, count: count))
            var sumSq: Float = 0
            for s in samples { sumSq += s * s }
            let rms = sqrt(sumSq / Float(max(1, count)))
            let normalizedLevel = min(1, rms * 14)

            self.lock.withLock { state in
                guard state.isRecording else { return }
                state.micSamples.append(contentsOf: samples)
                state.micLevel = normalizedLevel
            }
        }
        eng.prepare()
        try eng.start()
        engine = eng
    }

    // MARK: - System Audio (ScreenCaptureKit)

    private func startSystemAudioCaptureIfAuthorized() async -> Bool {
        do {
            let content = try await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: false)
            guard let display = content.displays.first else { return false }
            let filter = SCContentFilter(display: display, excludingApplications: [], exceptingWindows: [])
            let cfg = SCStreamConfiguration()
            cfg.capturesAudio = true
            cfg.excludesCurrentProcessAudio = true
            cfg.sampleRate = FlowAudio.sampleRate
            cfg.channelCount = 1
            // Minimize video overhead while capturing system audio cleanly.
            cfg.width = 2
            cfg.height = 2
            cfg.minimumFrameInterval = CMTime(value: 1, timescale: 1)

            let stream = SCStream(filter: filter, configuration: cfg, delegate: nil)
            try stream.addStreamOutput(self, type: .audio, sampleHandlerQueue: scQueue)
            try await stream.startCapture()
            scStream = stream
            return true
        } catch {
            flowLog("[meeting-rec] ScreenCaptureKit audio unavailable (\(error.localizedDescription)); using mic only")
            return false
        }
    }

    public func stream(_ stream: SCStream, didOutputSampleBuffer sampleBuffer: CMSampleBuffer, of type: SCStreamOutputType) {
        guard type == .audio, CMSampleBufferDataIsReady(sampleBuffer) else { return }
        guard let samples = Self.extractFloat32MonoSamples(from: sampleBuffer), !samples.isEmpty else { return }
        lock.withLock { state in
            guard state.isRecording else { return }
            state.systemSamples.append(contentsOf: samples)
        }
    }

    private static func extractFloat32MonoSamples(from sampleBuffer: CMSampleBuffer) -> [Float]? {
        guard let formatDesc = CMSampleBufferGetFormatDescription(sampleBuffer),
              let asbdPtr = CMAudioFormatDescriptionGetStreamBasicDescription(formatDesc) else {
            return nil
        }
        let asbd = asbdPtr.pointee
        guard asbd.mFormatID == kAudioFormatLinearPCM,
              (asbd.mFormatFlags & kAudioFormatFlagIsFloat) != 0,
              asbd.mBitsPerChannel == 32 else {
            return nil
        }

        var blockBuffer: CMBlockBuffer?
        let headerSize = MemoryLayout<AudioBufferList>.size + MemoryLayout<AudioBuffer>.size * max(0, Int(asbd.mChannelsPerFrame) - 1)
        let rawList = UnsafeMutableRawPointer.allocate(byteCount: headerSize, alignment: MemoryLayout<AudioBufferList>.alignment)
        defer { rawList.deallocate() }
        let ablPtr = rawList.bindMemory(to: AudioBufferList.self, capacity: 1)

        let status = CMSampleBufferGetAudioBufferListWithRetainedBlockBuffer(
            sampleBuffer,
            bufferListSizeNeededOut: nil,
            bufferListOut: ablPtr,
            bufferListSize: headerSize,
            blockBufferAllocator: kCFAllocatorDefault,
            blockBufferMemoryAllocator: kCFAllocatorDefault,
            flags: kCMSampleBufferFlag_AudioBufferList_Assure16ByteAlignment,
            blockBufferOut: &blockBuffer
        )
        guard status == noErr else { return nil }

        let buffers = UnsafeMutableAudioBufferListPointer(ablPtr)
        guard let first = buffers.first, let dataPtr = first.mData else { return nil }
        let totalFloats = Int(first.mDataByteSize) / MemoryLayout<Float>.size
        let ptr = dataPtr.assumingMemoryBound(to: Float.self)
        let isInterleaved = (asbd.mFormatFlags & kAudioFormatFlagIsNonInterleaved) == 0
        let channels = max(1, Int(asbd.mChannelsPerFrame))

        var mono: [Float]
        if isInterleaved && channels > 1 {
            let frames = totalFloats / channels
            mono = [Float](repeating: 0, count: frames)
            for i in 0..<frames {
                var sum: Float = 0
                for c in 0..<channels {
                    sum += ptr[i * channels + c]
                }
                mono[i] = sum / Float(channels)
            }
        } else {
            mono = Array(UnsafeBufferPointer(start: ptr, count: totalFloats))
        }

        if abs(asbd.mSampleRate - Double(FlowAudio.sampleRate)) > 1.0 && asbd.mSampleRate > 0 {
            let ratio = Double(FlowAudio.sampleRate) / asbd.mSampleRate
            let targetCount = max(1, Int((Double(mono.count) * ratio).rounded()))
            var resampled = [Float](repeating: 0, count: targetCount)
            for i in 0..<targetCount {
                let srcPos = Double(i) / ratio
                let lo = min(mono.count - 1, max(0, Int(srcPos)))
                let hi = min(mono.count - 1, lo + 1)
                let frac = Float(srcPos - Double(lo))
                resampled[i] = mono[lo] * (1 - frac) + mono[hi] * frac
            }
            return resampled
        }
        return mono
    }

    public static func mixMicAndSystem(mic: [Float], system: [Float]) -> [Float] {
        if system.isEmpty { return mic }
        if mic.isEmpty { return system }
        let len = max(mic.count, system.count)
        var out = [Float](repeating: 0, count: len)
        for i in 0..<len {
            let m = i < mic.count ? mic[i] : 0
            let s = i < system.count ? system[i] * 0.85 : 0
            out[i] = min(1.0, max(-1.0, m + s))
        }
        return out
    }
}
