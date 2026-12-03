import AVFoundation
import Foundation

/// Snapshot metadata for one locally retained recovery recording.
public struct AudioRecoveryEntry: Sendable, Equatable, Identifiable {
    public var id: String { url.lastPathComponent }
    public let url: URL
    public let createdAt: Date
    public let durationSeconds: Double
    public let transcript: String?

    public init(url: URL, createdAt: Date, durationSeconds: Double, transcript: String?) {
        self.url = url
        self.createdAt = createdAt
        self.durationSeconds = durationSeconds
        self.transcript = transcript
    }
}

/// Five recent original recordings, private and durable before recognition.
/// Audio never enters the history database, logs, or source repository.
public final class AudioRecoveryStore: @unchecked Sendable {
    public let directory: URL
    private let limit: Int
    private let queue = DispatchQueue(label: "flow.audio-recovery")

    public init(directory: URL = FlowConfig.flowDir.appendingPathComponent("audio-recovery", isDirectory: true),
                limit: Int = 5) {
        // Resolve the existing parent even before the archive itself exists
        // (macOS exposes temporary directories through both /var and /private).
        self.directory = directory.deletingLastPathComponent().standardizedFileURL.resolvingSymlinksInPath()
            .appendingPathComponent(directory.lastPathComponent, isDirectory: true)
        self.limit = max(1, limit)
    }

    private func files() throws -> [URL] {
        guard FileManager.default.fileExists(atPath: directory.path) else { return [] }
        return try FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: [.isRegularFileKey, .isSymbolicLinkKey])
            .filter { $0.lastPathComponent.range(of: #"^recording-[0-9]+\.[0-9]{6}-[0-9A-F-]{36}\.wav$"#, options: .regularExpression) != nil
                && (try? $0.resourceValues(forKeys: [.isSymbolicLinkKey]).isSymbolicLink) == false
                && (try? $0.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile) == true }
            // Directory enumeration may return /private/var for a /var URL.
            // Preserve the archive's base URL for stable save/latest identity.
            .map { directory.appendingPathComponent($0.lastPathComponent) }
            .sorted { $0.lastPathComponent > $1.lastPathComponent }
    }

    public var latest: URL? { queue.sync { try? files().first } }

    public func listRecordings() -> [AudioRecoveryEntry] {
        queue.sync {
            let urls = (try? files()) ?? []
            return urls.map { url in
                let createdAt = Self.parseCreationDate(from: url)
                let durationSeconds = Self.readDurationSeconds(from: url)
                let txtURL = url.deletingPathExtension().appendingPathExtension("txt")
                let transcript = (try? String(contentsOf: txtURL, encoding: .utf8))?
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                let nonEmptyTranscript = (transcript?.isEmpty == false) ? transcript : nil
                return AudioRecoveryEntry(
                    url: url,
                    createdAt: createdAt,
                    durationSeconds: durationSeconds,
                    transcript: nonEmptyTranscript
                )
            }
        }
    }

    private static func parseCreationDate(from url: URL) -> Date {
        let stem = url.lastPathComponent
        if stem.hasPrefix("recording-") {
            let afterPrefix = stem.dropFirst("recording-".count)
            if let dash = afterPrefix.firstIndex(of: "-"),
               let epoch = Double(afterPrefix[..<dash]),
               epoch > 0 {
                return Date(timeIntervalSince1970: epoch)
            }
        }
        if let vals = try? url.resourceValues(forKeys: [.contentModificationDateKey]),
           let date = vals.contentModificationDate {
            return date
        }
        return Date()
    }

    private static func readDurationSeconds(from url: URL) -> Double {
        if let file = try? AVAudioFile(forReading: url),
           file.processingFormat.sampleRate > 0 {
            return Double(file.length) / file.processingFormat.sampleRate
        }
        if let attrs = try? FileManager.default.attributesOfItem(atPath: url.path),
           let size = attrs[.size] as? Int64 {
            return Double(max(0, size - 44)) / (16_000.0 * 4.0)
        }
        return 0
    }

    @discardableResult
    public func save(_ samples: [Float]) throws -> URL {
        try queue.sync {
            guard !samples.isEmpty else { throw CocoaError(.fileWriteInvalidFileName) }
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true,
                                                    attributes: [.posixPermissions: 0o700])
            try FileManager.default.setAttributes([.posixPermissions: 0o700], ofItemAtPath: directory.path)
            let stamp = String(format: "%020.6f", Date().timeIntervalSince1970)
            let url = directory.appendingPathComponent("recording-\(stamp)-\(UUID().uuidString).wav")
            try ASRWorkerProcess.writeWAV(samples, to: url, pcm16: false)
            try FileManager.default.setAttributes([.posixPermissions: 0o600], ofItemAtPath: url.path)
            for old in try files().dropFirst(limit) {
                try FileManager.default.removeItem(at: old)
                let text = old.deletingPathExtension().appendingPathExtension("txt")
                if FileManager.default.fileExists(atPath: text.path) { try FileManager.default.removeItem(at: text) }
            }
            return url
        }
    }

    public func saveTranscript(_ text: String, for audio: URL) throws {
        try queue.sync {
            guard audio.deletingLastPathComponent().standardizedFileURL.resolvingSymlinksInPath() == directory,
                  audio.lastPathComponent.hasPrefix("recording-"), audio.pathExtension == "wav",
                  FileManager.default.fileExists(atPath: audio.path) else { throw CocoaError(.fileNoSuchFile) }
            let url = audio.deletingPathExtension().appendingPathExtension("txt")
            try Data(text.utf8).write(to: url, options: .atomic)
            try FileManager.default.setAttributes([.posixPermissions: 0o600], ofItemAtPath: url.path)
        }
    }
}
