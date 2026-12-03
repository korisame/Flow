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

    func testListRecordingsOrdersNewestFirstWithDurationsAndTranscripts() throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("FlowAudioTest-\(UUID())")
        defer { try? FileManager.default.removeItem(at: directory) }
        let store = AudioRecoveryStore(directory: directory, limit: 5)
        let samplesHalfSecond = [Float](repeating: 0.1, count: 8_000)
        let first = try store.save(samplesHalfSecond)
        try store.saveTranscript("First utterance", for: first)
        Thread.sleep(forTimeInterval: 0.01)
        let samplesOneSecond = [Float](repeating: -0.1, count: 16_000)
        let second = try store.save(samplesOneSecond)

        let list = store.listRecordings()
        XCTAssertEqual(list.count, 2)
        XCTAssertEqual(list[0].url, second)
        XCTAssertEqual(list[0].durationSeconds, 1.0, accuracy: 0.05)
        XCTAssertNil(list[0].transcript)
        XCTAssertEqual(list[1].url, first)
        XCTAssertEqual(list[1].durationSeconds, 0.5, accuracy: 0.05)
        XCTAssertEqual(list[1].transcript, "First utterance")
    }
}
