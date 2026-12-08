import XCTest
@testable import FlowCore

final class RecorderVoiceActivityTests: XCTestCase {
    func testTrimReturnsEmptyForEntirelySilentCapture() {
        let audio = samples(amplitude: 0.004, milliseconds: 1_200)

        XCTAssertTrue(trimTrailingSilence(audio).isEmpty)
        XCTAssertTrue(trimTrailingSilence(Array(repeating: 0, count: 17)).isEmpty)
    }

    func testVoiceActivityRejectsLowLevelRoomNoise() {
        let ambientNoise = samples(amplitude: 0.010, milliseconds: 1_200)
        let trimmed = trimTrailingSilence(ambientNoise)
        let activity = voiceActivity(in: trimmed)

        XCTAssertFalse(trimmed.isEmpty, "The VAD, not only trailing trim, rejects ambient noise.")
        XCTAssertFalse(activity.hasVoice)
        XCTAssertEqual(activity.voicedWindows, 0)
    }

    func testVoiceActivityRejectsSingleLoudClick() {
        var audio = samples(amplitude: 0, milliseconds: 1_200)
        for index in 800..<960 { audio[index] = 0.08 }

        let activity = voiceActivity(in: audio)

        XCTAssertFalse(activity.hasVoice)
        XCTAssertEqual(activity.voicedWindows, 1)
        XCTAssertEqual(activity.longestVoicedRun, 1)
    }

    func testVoiceActivityAcceptsSustainedSpeechEnergy() {
        let audio = samples(amplitude: 0, milliseconds: 300)
            + samples(amplitude: 0.030, milliseconds: 180)
            + samples(amplitude: 0, milliseconds: 300)
        let activity = voiceActivity(in: trimTrailingSilence(audio))

        XCTAssertTrue(activity.hasVoice)
        XCTAssertGreaterThanOrEqual(activity.voicedWindows, FlowAudio.minVoicedWindows)
        XCTAssertGreaterThanOrEqual(activity.longestVoicedRun, FlowAudio.minConsecutiveVoicedWindows)
    }

    func testVoiceActivityAcceptsQuietSpeechAboveLowNoiseFloor() {
        let audio = samples(amplitude: 0.002, milliseconds: 600)
            + samples(amplitude: 0.011, milliseconds: 360)
            + samples(amplitude: 0.002, milliseconds: 300)
            + samples(amplitude: 0.011, milliseconds: 300)
        let activity = voiceActivity(in: trimTrailingSilence(audio))

        XCTAssertTrue(activity.hasVoice)
        XCTAssertGreaterThanOrEqual(activity.voicedWindows, FlowAudio.minVoicedWindows)
    }

    func testVoiceActivityRejectsLowLevelNoiseFloorWithoutSpeech() {
        let hiss = samples(amplitude: 0.002, milliseconds: 600)
            + samples(amplitude: 0.004, milliseconds: 600)
        let activity = voiceActivity(in: trimTrailingSilence(hiss))

        XCTAssertFalse(activity.hasVoice)
        XCTAssertEqual(activity.voicedWindows, 0)
    }

    func testTrimTrailingSilenceRemovesSustainedAmbientTailAfterSpeech() {
        let audio = samples(amplitude: 0.045, milliseconds: 600)
            + samples(amplitude: 0.009, milliseconds: 2_880)
            + samples(amplitude: 0.050, milliseconds: 30)
            + samples(amplitude: 0.009, milliseconds: 1_090)
        let trimmed = trimTrailingSilence(audio)

        XCTAssertLessThan(trimmed.count, FlowAudio.sampleRate * 16 / 10)
        XCTAssertGreaterThanOrEqual(trimmed.count, FlowAudio.sampleRate * 6 / 10)
        XCTAssertTrue(voiceActivity(in: trimmed).hasVoice)
    }

    func testGentleQuietAudioNormalizationLiftsFaintSpeechWithoutTouchingNormalOrSilentAudio() {
        let normal = samples(amplitude: 0.05, milliseconds: 500)
        XCTAssertEqual(normalizeQuietAudio(normal), normal)

        let silence = samples(amplitude: 0.0002, milliseconds: 500)
        XCTAssertEqual(normalizeQuietAudio(silence), silence)

        var faint = samples(amplitude: 0.002, milliseconds: 500)
        faint[120] = 0.08 // spike ensures peak limiter prevents clipping
        let boosted = normalizeQuietAudio(faint)
        XCTAssertNotEqual(boosted, faint)
        XCTAssertLessThanOrEqual(boosted.map(abs).max() ?? 0, 0.98)
        XCTAssertGreaterThan(boosted[1000], faint[1000] * 5.0)
    }

    private func samples(amplitude: Float, milliseconds: Int) -> [Float] {
        Array(repeating: amplitude,
              count: FlowAudio.sampleRate * milliseconds / 1_000)
    }
}

