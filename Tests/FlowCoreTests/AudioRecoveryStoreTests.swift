import XCTest
@testable import FlowCore

final class AudioRecoveryStoreTests: XCTestCase {
    func testOriginalSamplesSurviveRestartAndHavePrivatePermissions() throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("FlowAudioTest-\(UUID())")
        defer { try? FileManager.default.removeItem(at: directory) }
        let samples: [Float] = [0, 0.125, -0.25, 0.5]
        let first = AudioRecoveryStore(directory: directory)
        let url = try first.save(samples)
        try first.saveTranscript("Complete test dictation.", for: url)
        let restarted = AudioRecoveryStore(directory: directory)
        XCTAssertEqual(restarted.latest, url)
        XCTAssertEqual(try WavIO.loadAsFlowSamples(url), samples)
        let permissions = try FileManager.default.attributesOfItem(atPath: url.path)[.posixPermissions] as? Int
        XCTAssertEqual(permissions, 0o600)
        XCTAssertEqual(try FileManager.default.attributesOfItem(atPath: directory.path)[.posixPermissions] as? Int, 0o700)
        XCTAssertEqual(try String(contentsOf: url.deletingPathExtension().appendingPathExtension("txt"), encoding: .utf8),
                       "Complete test dictation.")
    }

    func testRetentionRemovesOnlyOwnedAudioAndMatchingTranscript() throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("FlowAudioTest-\(UUID())")
        defer { try? FileManager.default.removeItem(at: directory) }
        let store = AudioRecoveryStore(directory: directory, limit: 2)
        let first = try store.save([0.1])
        try store.saveTranscript("First.", for: first)
        let unrelated = directory.appendingPathComponent("user-audio.wav")
        try Data("Preserve user data".utf8).write(to: unrelated)
        _ = try store.save([0.2])
        let latest = try store.save([0.3])
        XCTAssertFalse(FileManager.default.fileExists(atPath: first.path))
        XCTAssertFalse(FileManager.default.fileExists(atPath: first.deletingPathExtension().appendingPathExtension("txt").path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: unrelated.path))
        XCTAssertEqual(store.latest, latest)
    }

    func testWriteFailureLeavesExistingOriginalAvailable() throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("FlowAudioTest-\(UUID())")
        defer { try? FileManager.default.removeItem(at: directory) }
        let store = AudioRecoveryStore(directory: directory)
        let saved = try store.save([0.2])
        XCTAssertThrowsError(try store.save([]))
        XCTAssertEqual(store.latest, saved)
        XCTAssertThrowsError(try store.saveTranscript("Reject unrelated path", for: directory.appendingPathComponent("unrelated.wav")))
    }
}
