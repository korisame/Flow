import XCTest
@testable import FlowCore

final class ChunkSplitterTests: XCTestCase {
    private let sr = ChunkSplitter.sampleRate

    private func tone(seconds: Double, amplitude: Float) -> [Float] {
        let count = Int(seconds * Double(sr))
        return (0..<count).map { idx in
            let phase = Float(idx) * 0.1
            return amplitude * sin(phase)
        }
    }

    func testShortAudioReturnsNil() {
        XCTAssertNil(ChunkSplitter.findSplitSample(in: tone(seconds: 10, amplitude: 0.2), from: 0))
        XCTAssertNil(ChunkSplitter.findSplitSample(in: tone(seconds: 22, amplitude: 0.2), from: 0))
        XCTAssertNil(ChunkSplitter.findSplitSample(in: tone(seconds: 24.9, amplitude: 0.2), from: 0))
    }

    func testSplitsAtSilencePauseInsideWindow() throws {
        var samples = tone(seconds: 24.0, amplitude: 0.25)
        samples += tone(seconds: 0.6, amplitude: 0.001)
        samples += tone(seconds: 2.0, amplitude: 0.25)

        let split = try XCTUnwrap(ChunkSplitter.findSplitSample(in: samples, from: 0))
        XCTAssertGreaterThanOrEqual(split, Int(24.0 * Double(sr)))
        XCTAssertLessThanOrEqual(split, Int(24.6 * Double(sr)))
    }

    func testContinuousSpeechWaitsForMaxBudgetAndForcesLowestEnergySplit() throws {
        let speechBefore26 = tone(seconds: 26.0, amplitude: 0.25)
        XCTAssertNil(ChunkSplitter.findSplitSample(in: speechBefore26, from: 0))

        var samples = tone(seconds: 25.0, amplitude: 0.25)
        // Brief dip above/near speech floor (too short for 0.35s pause, or quieter energy)
        samples += tone(seconds: 0.15, amplitude: 0.025)
        samples += tone(seconds: 3.1, amplitude: 0.25)

        let split = try XCTUnwrap(ChunkSplitter.findSplitSample(in: samples, from: 0))
        XCTAssertGreaterThanOrEqual(split, Int(24.9 * Double(sr)))
        XCTAssertLessThanOrEqual(split, Int(25.3 * Double(sr)))
    }

    func testNonZeroOffsetSplitsRelativeToCommittedSample() throws {
        let offset = 24 * sr
        var samples = tone(seconds: 24.0, amplitude: 0.25) // 0..24s committed
        samples += tone(seconds: 23.0, amplitude: 0.25)    // 24..47s speech
        samples += tone(seconds: 0.6, amplitude: 0.001)    // 47..47.6s pause (23s after offset)
        samples += tone(seconds: 2.0, amplitude: 0.25)

        let split = try XCTUnwrap(ChunkSplitter.findSplitSample(in: samples, from: offset))
        XCTAssertGreaterThanOrEqual(split, offset + Int(23.0 * Double(sr)))
        XCTAssertLessThanOrEqual(split, offset + Int(23.6 * Double(sr)))
    }

    func testQuietSpeechSplitsAtRealPauseNotMidSpeech() throws {
        // Low 0.002 noise floor (>10% of the chunk) with quiet 0.012 RMS speech (~0.017 amplitude).
        var samples = tone(seconds: 10.0, amplitude: 0.017)
        samples += tone(seconds: 3.5, amplitude: 0.0028)
        samples += tone(seconds: 10.5, amplitude: 0.017)
        samples += tone(seconds: 0.6, amplitude: 0.0028) // real pause at 24.0..24.6s
        samples += tone(seconds: 2.0, amplitude: 0.017)

        let split = try XCTUnwrap(ChunkSplitter.findSplitSample(in: samples, from: 0))
        XCTAssertGreaterThanOrEqual(split, Int(24.0 * Double(sr)))
        XCTAssertLessThanOrEqual(split, Int(24.6 * Double(sr)))
    }

    func testStitchTranscriptsCleansSpacesAndDropsEmptyChunks() {
        XCTAssertEqual(ChunkSplitter.stitchTranscripts([]), "")
        XCTAssertEqual(ChunkSplitter.stitchTranscripts(["  ", "\n\t"]), "")
        XCTAssertEqual(
            ChunkSplitter.stitchTranscripts(["  Primo   pezzo. ", "", "  \n ", "Secondo\t\tpezzo!  "]),
            "Primo pezzo. Secondo pezzo!"
        )
    }

    func testCustomMediumWindowSplitsAtPauseAfterNineSeconds() throws {
        var samples = tone(seconds: 10.2, amplitude: 0.25)
        samples += tone(seconds: 0.6, amplitude: 0.001)
        samples += tone(seconds: 1.5, amplitude: 0.25)

        // Default 22/25/28s window ignores 12.3s audio, while medium 9/11/16s catches the pause.
        XCTAssertNil(ChunkSplitter.findSplitSample(in: samples, from: 0))
        let split = try XCTUnwrap(
            ChunkSplitter.findSplitSample(
                in: samples,
                from: 0,
                minChunkSeconds: 9.0,
                targetChunkSeconds: 11.0,
                maxChunkSeconds: 16.0,
                minPauseSeconds: 0.35
            )
        )
        XCTAssertGreaterThanOrEqual(split, Int(10.2 * Double(sr)))
        XCTAssertLessThanOrEqual(split, Int(10.8 * Double(sr)))
    }
}
