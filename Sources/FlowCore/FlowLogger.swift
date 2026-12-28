import Foundation
import OSLog
import Darwin

/// Thread-safe, zero-ObjC-exception logger writing to unified logging (`os.Logger`)
/// and a private rotating `app.log` inside `FlowConfig.flowDir`.
private final class FlowLogSink: @unchecked Sendable {
    static let shared = FlowLogSink()

    private let logger = Logger(subsystem: "com.shaun.flowswift", category: "flow")
    private let queue = DispatchQueue(label: "com.shaun.flowswift.logger")
    private let maxBytes = 512 * 1024
    private let formatter: DateFormatter = {
        let f = DateFormatter()
        f.locale = Locale(identifier: "en_US_POSIX")
        f.dateFormat = "yyyy-MM-dd HH:mm:ss.SSS"
        return f
    }()

    func write(_ message: String) {
        logger.info("\(message, privacy: .private)")

        let env = ProcessInfo.processInfo.environment
        let shouldWriteStderr = isatty(STDERR_FILENO) != 0
            || env["FLOW_LOG_STDERR"] == "1"
            || Bundle.main.bundleURL.pathExtension != "app"
        if shouldWriteStderr {
            let line = message + "\n"
            line.withCString { ptr in
                let len = strlen(ptr)
                if len > 0 { _ = Darwin.write(STDERR_FILENO, ptr, len) }
            }
        }

        let runningInTests = NSClassFromString("XCTestCase") != nil
            || env["XCTestConfigurationFilePath"] != nil
        let allowFileLog = env["FLOW_DISABLE_FILE_LOG"] != "1"
            && (!runningInTests || env["FLOW_DATA_DIR"] != nil || env["FLOW_FORCE_FILE_LOG"] == "1")
        guard allowFileLog else { return }
        let stamp = Date()
        queue.async { [self] in
            appendToFile(message, at: stamp)
        }
    }

    private func appendToFile(_ message: String, at date: Date) {
        let dir = FlowConfig.flowDir
        let logURL = dir.appendingPathComponent("app.log")
        let backupURL = dir.appendingPathComponent("app.log.1")
        let fm = FileManager.default

        try? fm.createDirectory(at: dir, withIntermediateDirectories: true)
        if let size = (try? logURL.resourceValues(forKeys: [.fileSizeKey]))?.fileSize,
           size >= maxBytes {
            try? fm.removeItem(at: backupURL)
            try? fm.moveItem(at: logURL, to: backupURL)
            if fm.fileExists(atPath: backupURL.path) {
                try? fm.setAttributes([.posixPermissions: 0o600], ofItemAtPath: backupURL.path)
            }
        }

        if !fm.fileExists(atPath: logURL.path) {
            fm.createFile(atPath: logURL.path, contents: nil, attributes: [.posixPermissions: 0o600])
        }

        guard let data = ("[\(formatter.string(from: date))] \(message)\n").data(using: .utf8),
              let handle = try? FileHandle(forWritingTo: logURL) else { return }
        defer { try? handle.close() }
        do {
            try handle.seekToEnd()
            try handle.write(contentsOf: data)
        } catch {
            // Best-effort file log: never crash caller.
        }
    }
}

public func flowLog(_ msg: String) {
    FlowLogSink.shared.write(msg)
}
