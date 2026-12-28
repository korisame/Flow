import Foundation
import Darwin

struct ASRWorkerTranscript: Sendable, Equatable {
    let text: String
    let language: String?
}

/// One on-demand child, with bounded JSON-lines I/O. ModelSession serializes
/// ownership; blocking pipe operations run off the main/Swift executor threads.
final class ASRWorkerProcess: @unchecked Sendable {
    let configuration: ASRWorkerConfiguration
    private let process = Process()
    private let input = Pipe()
    private let output = Pipe()
    private let queue = DispatchQueue(label: "flow.speech-worker.io")
    private let terminationLock = NSLock()
    private let exitSemaphore = DispatchSemaphore(value: 0)
    private var launched = false
    private var buffer = Data()
    private let directory = FileManager.default.temporaryDirectory
        .appendingPathComponent("FlowSpeech-\(UUID().uuidString)", isDirectory: true)
    private var stopped = false
    private var log: FileHandle?
    private(set) var startupTiming: [String: Double] = [:]
    private(set) var recognitionTiming: [String: Double] = [:]
    private var lastActivityAt: Date = .distantPast
    var isRunning: Bool { process.isRunning }
    var pid: Int? { process.isRunning ? Int(process.processIdentifier) : nil }

    static func isSwappedOut(residentBytes: UInt64, footprintBytes: UInt64) -> Bool {
        footprintBytes >= 800_000_000 && residentBytes < max(48_000_000, footprintBytes / 25)
    }

    func memoryStats() -> (residentBytes: UInt64, footprintBytes: UInt64)? {
        guard process.isRunning else { return nil }
        let targetPid = process.processIdentifier
        var ti = proc_taskinfo()
        let tiSize = Int32(MemoryLayout<proc_taskinfo>.stride)
        let r1 = proc_pidinfo(targetPid, PROC_PIDTASKINFO, 0, &ti, tiSize)
        guard r1 > 0 else { return nil }
        var ru = rusage_info_v4()
        let r2 = withUnsafeMutableBytes(of: &ru) { buf in
            guard let base = buf.baseAddress else { return Int32(-1) }
            return proc_pid_rusage(targetPid, RUSAGE_INFO_V4, base.assumingMemoryBound(to: rusage_info_t?.self))
        }
        guard r2 == 0 else { return nil }
        return (ti.pti_resident_size, ru.ri_phys_footprint)
    }

    var isHeavilySwappedOut: Bool {
        guard let stats = memoryStats() else { return false }
        return Self.isSwappedOut(residentBytes: stats.residentBytes, footprintBytes: stats.footprintBytes)
    }

    init(configuration: ASRWorkerConfiguration) { self.configuration = configuration }
    deinit { stopNow(); cleanupFiles() }

    private func perform<T: Sendable>(_ operation: @escaping @Sendable () throws -> T) async throws -> T {
        try await withCheckedThrowingContinuation { continuation in
            queue.async {
                do { continuation.resume(returning: try operation()) }
                catch { continuation.resume(throwing: error) }
            }
        }
    }

    func start() async throws {
        try await perform { [self] in
            var started = false
            defer { if !started { stopNow(); cleanupFiles() } }
            try configuration.validateInstallation()
            let folder = directory
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: false,
                                                    attributes: [.posixPermissions: 0o700])
            let configURL = folder.appendingPathComponent("engine.json")
            var parameters = configuration.parameters
            if var options = parameters["generate_options"] as? [String: Any] {
                options.removeValue(forKey: "hotwords")
                parameters["generate_options"] = options
            }
            try JSONSerialization.data(withJSONObject: parameters).write(to: configURL, options: .atomic)
            process.executableURL = configuration.executable
            if configuration.isNativeWorker {
                process.arguments = [configURL.path]
            } else {
                guard let script = Bundle.module.url(forResource: configuration.workerScriptName, withExtension: "py") else {
                    throw ASRWorkerError.missingRuntime
                }
                process.arguments = [script.path, configURL.path]
            }
            var environment = ProcessInfo.processInfo.environment
            environment.removeValue(forKey: "PYTHONHOME"); environment.removeValue(forKey: "PYTHONPATH")
            configuration.environment.forEach { environment[$0.key] = $0.value }
            environment["HF_HUB_OFFLINE"] = "1"; environment["TRANSFORMERS_OFFLINE"] = "1"
            environment["TOKENIZERS_PARALLELISM"] = "false"
            environment["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
            // Bundled Python resources are part of the signed app. Never add
            // __pycache__ files to the installed bundle during inference.
            environment["PYTHONDONTWRITEBYTECODE"] = "1"
            environment["FLOW_SPEECH_PARENT_PID"] = String(ProcessInfo.processInfo.processIdentifier)
            process.environment = environment
            try FileManager.default.createDirectory(at: FlowConfig.flowDir, withIntermediateDirectories: true)
            let logURL = FlowConfig.flowDir.appendingPathComponent("FlowSpeechRecognizer.log")
            if let size = try? logURL.resourceValues(forKeys: [.fileSizeKey]).fileSize, size > 262144 {
                try? FileManager.default.removeItem(at: logURL)
            }
            if !FileManager.default.fileExists(atPath: logURL.path) {
                FileManager.default.createFile(atPath: logURL.path, contents: nil,
                                              attributes: [.posixPermissions: 0o600])
            }
            log = try FileHandle(forWritingTo: logURL); try log?.seekToEnd()
            process.standardInput = input; process.standardOutput = output; process.standardError = log
            let fd = input.fileHandleForWriting.fileDescriptor
            guard fcntl(fd, F_SETNOSIGPIPE, 1) != -1,
                  fcntl(fd, F_SETFL, fcntl(fd, F_GETFL) | O_NONBLOCK) != -1 else {
                throw ASRWorkerError.invalidResponse
            }
            try launchUnlessStopped()
            let ready = try receive(deadline: Date().addingTimeInterval(configuration.startupTimeout))
            guard ready["ready"] as? Bool == true else { throw responseError(ready) }
            startupTiming = Self.timing(ready["timing"])
            lastActivityAt = Date()
            started = true
        }
    }

    func transcribe(_ samples: [Float], dictionary: [String], language: String?) async throws -> ASRWorkerTranscript {
        try await perform { [self] in
            guard isRunning else { throw ASRWorkerError.exited }
            let deadline = Date().addingTimeInterval(Self.requestBudget(
                base: configuration.requestTimeout, audioSeconds: Double(samples.count) / 16000))
            let tempAudioURL: URL?
            let pcmPayload: Data?
            var request: [String: Any] = [:]
            if configuration.isNativeWorker {
                let pcmData = Self.encodeLittleEndianFloat32(samples)
                guard pcmData.count <= 64 * 1024 * 1024 else { throw ASRWorkerError.excessiveResponse }
                tempAudioURL = nil
                pcmPayload = pcmData
                request["pcm_f32_bytes"] = pcmData.count
                request["sample_rate"] = 16000
            } else {
                let audio = directory.appendingPathComponent("\(UUID().uuidString).wav")
                try Self.writeWAV(samples, to: audio, pcm16: false)
                tempAudioURL = audio
                pcmPayload = nil
                request["audio_path"] = audio.path
            }
            defer {
                if let tempAudioURL { try? FileManager.default.removeItem(at: tempAudioURL) }
            }
            if configuration.useDictionary { request["hotwords"] = dictionary }
            if let language { request["language"] = language }
            let preferred = Self.preferredLanguageCodes()
            if !preferred.isEmpty { request["preferred_languages"] = preferred }
            do {
                try send(request, deadline: deadline)
                if let pcmPayload, !pcmPayload.isEmpty {
                    try writeAll(pcmPayload, deadline: deadline)
                }
                let response = try receive(deadline: deadline)
                if response["error"] != nil {
                    // Application-level error over a healthy JSONL pipe: keep the warm worker alive.
                    throw responseError(response)
                }
                guard let text = response["text"] as? String else { throw ASRWorkerError.invalidResponse }
                recognitionTiming = Self.timing(response["timing"])
                lastActivityAt = Date()
                let detectedLang = (response["language"] as? String)?
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                    .lowercased()
                return ASRWorkerTranscript(
                    text: text,
                    language: (detectedLang?.isEmpty == false) ? detectedLang : nil
                )
            } catch let error as ASRWorkerError {
                if case .reported = error { throw error }
                stopNow(); throw error
            } catch {
                stopNow(); throw error
            }
        }
    }

    /// Extract up to 3 deduplicated lowercased 2-letter ISO-639-1 language codes.
    static func preferredLanguageCodes(from preferredLanguages: [String] = Locale.preferredLanguages) -> [String] {
        var result: [String] = []
        var seen: Set<String> = []
        for raw in preferredLanguages {
            let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            guard !trimmed.isEmpty else { continue }
            let primary = String(trimmed.split(whereSeparator: { $0 == "-" || $0 == "_" }).first ?? "")
            guard primary.count == 2, primary.allSatisfy({ $0.isASCII && $0.isLetter }) else { continue }
            if seen.insert(primary).inserted {
                result.append(primary)
                if result.count >= 3 { break }
            }
        }
        return result
    }

    /// Keep short-request timeouts intact; long recordings and a recovery pass
    /// need a duration-proportional allowance, not a fixed three-minute cap.
    static func requestBudget(base: Double, audioSeconds: Double) -> Double {
        base + max(0, audioSeconds - 30) * 1.5
    }

    func warmUp(ifIdleFor minIdleSeconds: Double = 15.0) async {
        guard configuration.kind == "mlx-cohere-v2" || configuration.isNativeWorker, !Task.isCancelled else { return }
        _ = try? await perform { [self] in
            guard isRunning else { return }
            guard Date().timeIntervalSince(lastActivityAt) >= minIdleSeconds else { return }
            let deadline = Date().addingTimeInterval(min(3.0, configuration.requestTimeout))
            do {
                try send(["operation": "warmup"], deadline: deadline)
                let response = try receive(deadline: deadline)
                if response["warmed"] as? Bool == true {
                    lastActivityAt = Date()
                }
            } catch {
                stopNow()
            }
        }
    }

    func cancelActiveRequest() {
        guard configuration.isNativeWorker else {
            stopNow()
            return
        }
        terminationLock.lock()
        let pidToSignal = (launched && process.isRunning) ? process.processIdentifier : nil
        terminationLock.unlock()
        if let pidToSignal {
            _ = Darwin.kill(pidToSignal, SIGUSR1)
        }
    }

    func shutdown() async {
        _ = try? await perform { [self] in
            if isRunning {
                let deadline = Date().addingTimeInterval(5)
                try? send(["operation": "unload"], deadline: deadline)
                _ = try? receive(deadline: deadline)
            }
            stopNow(); cleanupFiles()
        }
    }

    /// Safe on app termination too: only this owned child is signalled.
    func stopNow() {
        let shouldWait: Bool
        let pidToKill: Int32?
        terminationLock.lock()
        stopped = true
        shouldWait = launched && process.isRunning
        if shouldWait {
            process.terminate()
            pidToKill = process.processIdentifier
        } else {
            pidToKill = nil
        }
        terminationLock.unlock()

        if shouldWait {
            if exitSemaphore.wait(timeout: .now() + 2.0) == .timedOut,
               process.isRunning,
               let pidToKill {
                Darwin.kill(pidToKill, SIGKILL)
                _ = exitSemaphore.wait(timeout: .now() + 2.0)
            }
        }
        try? FileManager.default.removeItem(at: directory)
    }

    private func launchUnlessStopped() throws {
        terminationLock.lock(); defer { terminationLock.unlock() }
        guard !stopped else { throw ASRWorkerError.exited }
        process.terminationHandler = { [exitSemaphore] _ in
            exitSemaphore.signal()
        }
        try process.run()
        launched = true
    }

    private func cleanupFiles() {
        try? input.fileHandleForWriting.close(); try? output.fileHandleForReading.close(); try? log?.close()
        try? FileManager.default.removeItem(at: directory)
    }

    private func responseError(_ data: [String: Any]) -> Error {
        ASRWorkerError.reported(data["error"] as? String ?? ASRWorkerError.invalidResponse.localizedDescription)
    }

    private static func timing(_ value: Any?) -> [String: Double] {
        guard let values = value as? [String: Any] else { return [:] }
        return values.reduce(into: [:]) { result, entry in
            if let number = entry.value as? Double, number.isFinite, number >= 0 {
                result[entry.key] = number
            }
        }
    }

    private func wait(_ fd: Int32, events: Int16, deadline: Date) throws {
        while Date() < deadline {
            var item = pollfd(fd: fd, events: events, revents: 0)
            let ms = Int32(min(1000, max(1, deadline.timeIntervalSinceNow * 1000)))
            let result = Darwin.poll(&item, 1, ms)
            if result > 0 { return }
            if result < 0 && errno != EINTR { throw ASRWorkerError.exited }
            if !process.isRunning { throw ASRWorkerError.exited }
        }
        throw ASRWorkerError.timeout
    }

    private func writeAll(_ data: Data, deadline: Date) throws {
        let fd = input.fileHandleForWriting.fileDescriptor
        try data.withUnsafeBytes { bytes in
            guard let base = bytes.baseAddress else { return }
            var offset = 0
            while offset < bytes.count {
                try wait(fd, events: Int16(POLLOUT), deadline: deadline)
                let count = Darwin.write(fd, base.advanced(by: offset), bytes.count - offset)
                if count > 0 { offset += count }
                else if count < 0 && [EINTR, EAGAIN].contains(errno) { continue }
                else { throw ASRWorkerError.exited }
            }
        }
    }

    private func send(_ value: [String: Any], deadline: Date) throws {
        var data = try JSONSerialization.data(withJSONObject: value); data.append(10)
        guard data.count <= 65536 else { throw ASRWorkerError.excessiveResponse }
        try writeAll(data, deadline: deadline)
    }

    static func encodeLittleEndianFloat32(_ samples: [Float]) -> Data {
        var data = Data(capacity: samples.count * 4)
        #if _endian(little)
        if samples.contains(where: { !$0.isFinite }) {
            let sanitized = samples.map { $0.isFinite ? $0 : Float(0) }
            sanitized.withUnsafeBytes { raw in
                if let base = raw.baseAddress, !raw.isEmpty {
                    data.append(base.assumingMemoryBound(to: UInt8.self), count: raw.count)
                }
            }
        } else {
            samples.withUnsafeBytes { raw in
                if let base = raw.baseAddress, !raw.isEmpty {
                    data.append(base.assumingMemoryBound(to: UInt8.self), count: raw.count)
                }
            }
        }
        #else
        for sample in samples {
            var bits = (sample.isFinite ? sample : Float(0)).bitPattern.littleEndian
            withUnsafeBytes(of: &bits) { data.append(contentsOf: $0) }
        }
        #endif
        return data
    }

    private func receive(deadline: Date) throws -> [String: Any] {
        let fd = output.fileHandleForReading.fileDescriptor
        while true {
            if let end = buffer.firstIndex(of: 10) {
                let line = Data(buffer[..<end]); buffer.removeSubrange(...end)
                guard line.count <= 1048576 else { throw ASRWorkerError.excessiveResponse }
                guard let object = try JSONSerialization.jsonObject(with: line) as? [String: Any] else {
                    throw ASRWorkerError.invalidResponse
                }
                return object
            }
            guard buffer.count < 1048576 else { throw ASRWorkerError.excessiveResponse }
            try wait(fd, events: Int16(POLLIN), deadline: deadline)
            var bytes = [UInt8](repeating: 0, count: 65536)
            let count = Darwin.read(fd, &bytes, bytes.count)
            if count > 0 { buffer.append(contentsOf: bytes.prefix(count)) }
            else if count < 0 && errno == EINTR { continue }
            else { throw ASRWorkerError.exited }
        }
    }

    static func writeWAV(_ samples: [Float], to url: URL, pcm16: Bool) throws {
        let width = pcm16 ? 2 : 4
        let size = samples.count * width
        guard size < Int(UInt32.max) - 36 else { throw ASRWorkerError.excessiveResponse }
        var data = Data()
        data.reserveCapacity(44 + size)
        func u16(_ v: UInt16) { var value = v.littleEndian; withUnsafeBytes(of: &value) { data.append(contentsOf: $0) } }
        func u32(_ v: UInt32) { var value = v.littleEndian; withUnsafeBytes(of: &value) { data.append(contentsOf: $0) } }
        data.append(contentsOf: "RIFF".utf8); u32(UInt32(36 + size)); data.append(contentsOf: "WAVEfmt ".utf8)
        u32(16); u16(pcm16 ? 1 : 3); u16(1); u32(16000); u32(UInt32(16000 * width)); u16(UInt16(width)); u16(UInt16(width * 8))
        data.append(contentsOf: "data".utf8); u32(UInt32(size))
        if pcm16 {
            var pcm = [Int16]()
            pcm.reserveCapacity(samples.count)
            for sample in samples {
                let value = sample.isFinite ? sample : 0
                pcm.append(Int16(clamping: Int((max(-1, min(0.9999695, value)) * 32768).rounded())).littleEndian)
            }
            pcm.withUnsafeBytes { raw in
                if let base = raw.baseAddress, !raw.isEmpty {
                    data.append(base.assumingMemoryBound(to: UInt8.self), count: raw.count)
                }
            }
        } else {
            #if _endian(little)
            if samples.contains(where: { !$0.isFinite }) {
                let sanitized = samples.map { $0.isFinite ? $0 : Float(0) }
                sanitized.withUnsafeBytes { raw in
                    if let base = raw.baseAddress, !raw.isEmpty {
                        data.append(base.assumingMemoryBound(to: UInt8.self), count: raw.count)
                    }
                }
            } else {
                samples.withUnsafeBytes { raw in
                    if let base = raw.baseAddress, !raw.isEmpty {
                        data.append(base.assumingMemoryBound(to: UInt8.self), count: raw.count)
                    }
                }
            }
            #else
            for sample in samples {
                let value = sample.isFinite ? sample : 0
                u32(value.bitPattern)
            }
            #endif
        }
        try data.write(to: url, options: .atomic)
    }
}
