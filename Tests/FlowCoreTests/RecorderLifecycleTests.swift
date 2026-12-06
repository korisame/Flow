import XCTest
@testable import FlowCore

/// Guards the hotkey race that made dictations disappear: a release edge that
/// observed `isRecording == false` mid-`start()` skipped the stop, and the next
/// press then wiped the buffer. See Recorder.start()/stop().
final class RecorderLifecycleTests: XCTestCase {
    func testPreviewTailKeepsChronologicalOrderAndRequestedBound() {
        let chunks: [[Float]] = [[1, 2, 3], [], [4, 5], [6, 7, 8, 9]]
        XCTAssertEqual(audioTail(from: chunks, maxSamples: 5), [5, 6, 7, 8, 9])
        XCTAssertEqual(audioTail(from: chunks, maxSamples: 2), [8, 9])
        XCTAssertEqual(audioTail(from: chunks, maxSamples: 50), Array(1...9).map(Float.init))
        XCTAssertTrue(audioTail(from: chunks, maxSamples: 0).isEmpty)
        XCTAssertTrue(audioTail(from: [], maxSamples: 5).isEmpty)
    }
    func testStopIsIdempotentAndCheapWhenNotRecording() {
        let recorder = Recorder()

        XCTAssertFalse(recorder.isRecording)
        // Must not sleep for the tail-capture window and must not report a
        // (bogus) empty capture that a caller would treat as silent audio.
        let started = Date()
        XCTAssertTrue(recorder.stop().isEmpty)
        XCTAssertLessThan(-started.timeIntervalSinceNow, FlowAudio.tailCaptureS,
                          "A duplicate stop must return immediately, not pay the tail capture again.")
        XCTAssertFalse(recorder.isRecording)
    }

    func testTailSleepDurationAdaptsToRecentSpeech() {
        XCTAssertEqual(
            Recorder.tailSleepDuration(now: 100.0, lastSpeechUptime: nil),
            FlowAudio.minTailCaptureS,
            accuracy: 0.0001
        )
        XCTAssertEqual(
            Recorder.tailSleepDuration(now: 100.0, lastSpeechUptime: 100.0),
            FlowAudio.tailCaptureS,
            accuracy: 0.0001
        )
        XCTAssertEqual(
            Recorder.tailSleepDuration(now: 100.15, lastSpeechUptime: 100.0),
            0.10,
            accuracy: 0.0001
        )
        XCTAssertEqual(
            Recorder.tailSleepDuration(now: 101.0, lastSpeechUptime: 100.0),
            FlowAudio.minTailCaptureS,
            accuracy: 0.0001
        )
        XCTAssertEqual(
            Recorder.tailSleepDuration(now: 99.0, lastSpeechUptime: 100.0),
            FlowAudio.tailCaptureS,
            accuracy: 0.0001
        )
    }

    func testAudioSnapshotAndSetHandsFreeSafeWhenIdle() {
        let recorder = Recorder()
        XCTAssertTrue(recorder.audioSnapshot(fromSample: 0).isEmpty)
        XCTAssertTrue(recorder.audioSnapshot(fromSample: -50).isEmpty)
        XCTAssertTrue(recorder.audioSnapshot(fromSample: 1600).isEmpty)

        XCTAssertFalse(recorder.isHandsFree)
        recorder.setHandsFree(true)
        XCTAssertTrue(recorder.isHandsFree)
        recorder.setHandsFree(false)
        XCTAssertFalse(recorder.isHandsFree)
    }

    // NOTE: start() is deliberately not exercised here because it opens a real
    // AVAudioEngine and would block the test runner on the microphone
    // permission prompt. The unwind-on-failure path is covered by inspection:
    // Recorder.start() sets `recording = false` in its catch before rethrowing.
}

