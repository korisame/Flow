import XCTest
@testable import FlowCore

final class TranscriberLifecycleIntegrationTests: XCTestCase {
    /// Opt-in: uses an existing local fixture, never a microphone or download
    /// selected by the test. The configured app model must already be installed.
    func testWarmupEvictionAndReloadPreserveTranscript() async throws {
        guard let path = ProcessInfo.processInfo.environment["FLOW_ASR_QA_AUDIO"] else {
            throw XCTSkip("Set FLOW_ASR_QA_AUDIO to an existing audio fixture")
        }
        let samples = try WavIO.loadAsFlowSamples(URL(fileURLWithPath: path))
        let configuration: TranscriberConfiguration
        if let profile = ProcessInfo.processInfo.environment["FLOW_ASR_QA_PROFILE"] {
            configuration = .worker(try ASRWorkerConfiguration(url: URL(fileURLWithPath: profile)))
        } else { configuration = .ultra }
        let transcriber = Transcriber(configuration: configuration)
        let cold = try await transcriber.transcribe(samples)
        XCTAssertFalse(cold.text.isEmpty)
        XCTAssertTrue(transcriber.isLoaded)
        let idleGeneration = transcriber.activityGeneration
        transcriber.prepareForUse()
        let evicted = await transcriber.unload(ifUnusedSince: idleGeneration)
        XCTAssertFalse(evicted)
        async let firstWarmup: Void = transcriber.ensureLoaded()
        async let secondWarmup: Void = transcriber.ensureLoaded()
        _ = try await (firstWarmup, secondWarmup)
        let warm = try await transcriber.transcribe(samples)
        XCTAssertEqual(warm.text, cold.text)
        await transcriber.unload()
        XCTAssertFalse(transcriber.isLoaded)
        let reloaded = try await transcriber.transcribe(samples)
        XCTAssertEqual(reloaded.text, cold.text)
        print(String(format: "[ASR lifecycle QA] cold wait=%.3fs warm wait=%.3fs reload wait=%.3fs",
                     cold.loadS, warm.loadS, reloaded.loadS))
        await transcriber.unload()
        XCTAssertFalse(transcriber.isLoaded)
    }
}
