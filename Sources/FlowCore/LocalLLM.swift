import Foundation
import Darwin

/// Offline punctuation classifier. No generated words and no automatic downloads.
public final class LocalCleanupModel: CleanupLLM, @unchecked Sendable {
    public let modelLabel = "FullStop · punteggiatura"
    private let lock = NSLock()
    private let pythonOverride: String?
    private let modelOverride: String?
    private var process: Process?
    private var exitSemaphore: DispatchSemaphore?
    private var input: FileHandle?
    private var output: FileHandle?
    private var logHandle: FileHandle?
    private var buffered = Data()
    public var timeoutSeconds: Double = 12

    public init(pythonPath: String? = nil, modelPath: String? = nil) {
        self.pythonOverride = pythonPath?.trimmingCharacters(in: .whitespacesAndNewlines)
        self.modelOverride = modelPath?.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    public func warmUp() {
        lock.lock(); defer { lock.unlock() }
        do { try start(until: Date().addingTimeInterval(timeoutSeconds)) }
        catch { stop() }
    }

    private enum Failure: Error { case unavailable, protocolError, timeout }

    private func wait(_ fd: Int32, events: Int16, process: Process, until deadline: Date) throws {
        while Date() < deadline {
            var descriptor = pollfd(fd: fd, events: events, revents: 0)
            let ms = Int32(min(200, max(1, deadline.timeIntervalSinceNow * 1000)))
            let status = Darwin.poll(&descriptor, 1, ms)
            if status > 0 { return }
            if status < 0 && errno != EINTR { throw Failure.unavailable }
            if !process.isRunning { throw Failure.unavailable }
        }
        throw Failure.timeout
    }

    private func send(_ data: Data, to handle: FileHandle, process: Process, until deadline: Date) throws {
        let fd = handle.fileDescriptor
        try data.withUnsafeBytes { bytes in
            guard let base = bytes.baseAddress else { return }
            var offset = 0
            while offset < bytes.count {
                try wait(fd, events: Int16(POLLOUT), process: process, until: deadline)
                let written = Darwin.write(fd, base.advanced(by: offset), bytes.count - offset)
                if written > 0 {
                    offset += written
                } else if written < 0 && (errno == EINTR || errno == EAGAIN) {
                    continue
                } else {
                    throw Failure.unavailable
                }
            }
        }
    }

    private func response(until deadline: Date) throws -> [String: Any] {
        guard let output, let process else { throw Failure.unavailable }
        let fd = output.fileDescriptor
        while true {
            if let end = buffered.firstIndex(of: 10) {
                let line = Data(buffered[..<end])
                buffered.removeSubrange(...end)
                guard let object = try JSONSerialization.jsonObject(with: line) as? [String: Any] else {
                    throw Failure.protocolError
                }
                return object
            }
            guard buffered.count < 128_000 else { throw Failure.protocolError }
            try wait(fd, events: Int16(POLLIN), process: process, until: deadline)
            var chunk = [UInt8](repeating: 0, count: 16_384)
            let count = Darwin.read(fd, &chunk, chunk.count)
            if count > 0 {
                buffered.append(contentsOf: chunk.prefix(count))
            } else if count < 0 && (errno == EINTR || errno == EAGAIN) {
                continue
            } else {
                throw Failure.unavailable
            }
        }
    }

    private func stop() {
        if let process, process.isRunning {
            let sem = exitSemaphore
            let pid = process.processIdentifier
            process.terminate()
            if let sem {
                if sem.wait(timeout: .now() + 0.25) == .timedOut, process.isRunning {
                    Darwin.kill(pid, SIGKILL)
                    _ = sem.wait(timeout: .now() + 0.25)
                }
            } else {
                Darwin.kill(pid, SIGKILL)
            }
        }
        try? input?.close()
        try? output?.close()
        try? logHandle?.close()
        process = nil; exitSemaphore = nil; input = nil; output = nil; logHandle = nil; buffered.removeAll()
    }

    private func openStderrLog() -> FileHandle? {
        let env = ProcessInfo.processInfo.environment
        let runningInTests = NSClassFromString("XCTestCase") != nil
            || env["XCTestConfigurationFilePath"] != nil
        let allowFileLog = env["FLOW_DISABLE_FILE_LOG"] != "1"
            && (!runningInTests || env["FLOW_DATA_DIR"] != nil || env["FLOW_FORCE_FILE_LOG"] == "1")
        guard allowFileLog else {
            return nil
        }
        let dir = FlowConfig.flowDir
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let logURL = dir.appendingPathComponent("FlowPunctuation.log")
        if let size = (try? logURL.resourceValues(forKeys: [.fileSizeKey]))?.fileSize, size > 131_072 {
            try? FileManager.default.removeItem(at: logURL)
        }
        if !FileManager.default.fileExists(atPath: logURL.path) {
            FileManager.default.createFile(atPath: logURL.path, contents: nil, attributes: [.posixPermissions: 0o600])
        }
        guard let fh = try? FileHandle(forWritingTo: logURL) else { return nil }
        _ = try? fh.seekToEnd()
        return fh
    }

    private func start(until deadline: Date) throws {
        if process?.isRunning == true { return }
        stop()
        let env = ProcessInfo.processInfo.environment
        let python = (pythonOverride?.isEmpty == false ? pythonOverride : nil)
            ?? env["FLOW_PUNCTUATION_PYTHON"]
            ?? FlowConfig.flowDir.appendingPathComponent("runtimes/punctuation/bin/python").path
        let script = env["FLOW_PUNCTUATION_WORKER"]
            ?? Bundle.module.url(forResource: "punctuation_worker", withExtension: "py")?.path
            ?? Bundle.main.url(forResource: "punctuation_worker", withExtension: "py")?.path
        let model = (modelOverride?.isEmpty == false ? modelOverride : nil)
            ?? env["FLOW_PUNCTUATION_MODEL"]
            ?? FlowConfig.flowDir.appendingPathComponent("models/flow-fullstop-base").path
        guard let script,
              FileManager.default.isExecutableFile(atPath: python),
              FileManager.default.fileExists(atPath: script) else {
            throw Failure.unavailable
        }

        let child = Process(), incoming = Pipe(), outgoing = Pipe()
        child.executableURL = URL(fileURLWithPath: python)
        child.arguments = ["-B", "-u", script, model]

        var childEnv = env
        childEnv.removeValue(forKey: "PYTHONHOME")
        childEnv.removeValue(forKey: "PYTHONPATH")
        childEnv["PYTHONDONTWRITEBYTECODE"] = "1"
        childEnv["HF_HUB_OFFLINE"] = "1"
        childEnv["TRANSFORMERS_OFFLINE"] = "1"
        childEnv["TOKENIZERS_PARALLELISM"] = "false"
        childEnv["FLOW_PUNCTUATION_PARENT_PID"] = String(ProcessInfo.processInfo.processIdentifier)
        child.environment = childEnv

        child.standardInput = incoming
        child.standardOutput = outgoing
        let stderrLog = openStderrLog()
        logHandle = stderrLog
        child.standardError = stderrLog ?? FileHandle.nullDevice

        let writeFD = incoming.fileHandleForWriting.fileDescriptor
        let readFD = outgoing.fileHandleForReading.fileDescriptor
        guard fcntl(writeFD, F_SETNOSIGPIPE, 1) != -1,
              fcntl(writeFD, F_SETFL, fcntl(writeFD, F_GETFL) | O_NONBLOCK) != -1,
              fcntl(readFD, F_SETFL, fcntl(readFD, F_GETFL) | O_NONBLOCK) != -1 else {
            throw Failure.unavailable
        }

        let sem = DispatchSemaphore(value: 0)
        child.terminationHandler = { _ in sem.signal() }
        try child.run()
        process = child
        exitSemaphore = sem
        input = incoming.fileHandleForWriting
        output = outgoing.fileHandleForReading
        guard try response(until: deadline)["ready"] as? Bool == true else { throw Failure.protocolError }
    }

    public func generate(messages: [(role: String, content: String)], maxTokens: Int) -> String? {
        guard let text = messages.last(where: { $0.role == "user" })?.content, text.utf8.count <= 16_000 else {
            return nil
        }
        lock.lock(); defer { lock.unlock() }
        do {
            let deadline = Date().addingTimeInterval(timeoutSeconds)
            try start(until: deadline)
            guard let input, let process else { throw Failure.unavailable }
            var data = try JSONSerialization.data(withJSONObject: ["text": text])
            data.append(10)
            try send(data, to: input, process: process, until: deadline)
            guard let result = try response(until: deadline)["text"] as? String else { throw Failure.protocolError }
            return result
        } catch {
            stop()
            flowLog("[punctuation] unavailable or timeout; preserving transcript")
            return nil
        }
    }

    public func unload() { lock.lock(); defer { lock.unlock() }; stop() }
    deinit { stop() }
}
