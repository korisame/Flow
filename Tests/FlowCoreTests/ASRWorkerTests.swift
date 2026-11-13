import XCTest
import Darwin
@testable import FlowCore

final class ASRWorkerTests: XCTestCase {
    private var directory: URL!
    override func setUpWithError() throws {
        directory = FileManager.default.temporaryDirectory.appendingPathComponent("FlowWorkerTest-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
    }
    override func tearDownWithError() throws { try FileManager.default.removeItem(at: directory) }

    private func profile(script: String, extra: [String: Any] = [:]) throws -> ASRWorkerConfiguration {
        let binary = directory.appendingPathComponent("FlowMockSpeech")
        try ("#!/bin/sh\n" + script).write(to: binary, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes([.posixPermissions: 0o700], ofItemAtPath: binary.path)
        var values: [String: Any] = [
            "version": 1, "display_name": "Mock speech", "model_label": "fixture", "selection_id": "mock",
            "executable": binary.path, "worker_kind": "mlx-whisper", "use_dictionary": true,
            "startup_timeout_seconds": 1, "request_timeout_seconds": 1,
            "engine_config": ["model_path": directory.path],
            "environment": ["FLOW_MOCK_REQUESTS": directory.appendingPathComponent("requests.jsonl").path],
        ]
        extra.forEach { values[$0.key] = $0.value }
        let path = directory.appendingPathComponent("profile.json")
        try JSONSerialization.data(withJSONObject: values).write(to: path)
        return try ASRWorkerConfiguration(url: path)
    }

    private let responding = """
    printf '%s\n' '{"ready":true}'
    while IFS= read -r request; do
      printf '%s\n' "$request" >> "$FLOW_MOCK_REQUESTS"
      case "$request" in
        *unload*) printf '%s\n' '{"unloaded":true}'; exit 0 ;;
        *) printf '%s\n' '{"text":"Test locale"}' ;;
      esac
    done
    """

    func testOnDemandDictionaryUnloadAndReload() async throws {
        let profile = try profile(script: responding)
        let transcriber = Transcriber(configuration: .worker(profile), dictionary: { ["Fixture Brand"] })
        XCTAssertFalse(transcriber.isLoaded)
        XCTAssertNil(transcriber.workerPID)
        XCTAssertFalse(transcriber.supportsLivePreview)
        let first = try await transcriber.transcribe([Float](repeating: 0, count: 1600), language: "it")
        XCTAssertEqual(first.text, "Test locale")
        let firstPID = try XCTUnwrap(transcriber.workerPID)
        let warm = try await transcriber.transcribe([0, 0.25, -0.25])
        XCTAssertEqual(warm.text, first.text)
        XCTAssertEqual(transcriber.workerPID, firstPID)
        let requests = try String(contentsOf: directory.appendingPathComponent("requests.jsonl"), encoding: .utf8)
        XCTAssertTrue(requests.contains("Fixture Brand"))
        XCTAssertTrue(requests.contains("\"language\":\"it\""))
        await transcriber.unload()
        XCTAssertFalse(transcriber.isLoaded)
        XCTAssertNil(transcriber.workerPID)
        XCTAssertEqual(kill(Int32(firstPID), 0), -1)
        _ = try await transcriber.transcribe([0])
        XCTAssertNotEqual(transcriber.workerPID, firstPID)
        await transcriber.unload()
    }

    func testExitedWorkerReloadsOnNextRequest() async throws {
        let transcriber = Transcriber(configuration: .worker(try profile(script: responding)))
        _ = try await transcriber.transcribe([0])
        let oldPID = try XCTUnwrap(transcriber.workerPID)
        transcriber.stopExternalWorker()
        XCTAssertFalse(transcriber.isLoaded)
        _ = try await transcriber.transcribe([0])
        XCTAssertNotEqual(transcriber.workerPID, oldPID)
        await transcriber.unload()
    }

    func testOptionalWorkerTimingsAreAdditiveAndValidated() async throws {
        let script = responding
            .replacingOccurrences(of: "{\"ready\":true}",
                                  with: "{\"ready\":true,\"timing\":{\"imports_s\":0.25,\"invalid\":-1}}")
            .replacingOccurrences(of: "{\"text\":\"Test locale\"}",
                                  with: "{\"text\":\"Test locale\",\"timing\":{\"generate_s\":1.5,\"first_request\":1}}")
        let transcriber = Transcriber(configuration: .worker(try profile(script: script)))
        let result = try await transcriber.transcribe([0, 0.2])
        XCTAssertEqual(result.text, "Test locale")
        XCTAssertEqual(result.workerStartup?["imports_s"], 0.25)
        XCTAssertNil(result.workerStartup?["invalid"])
        XCTAssertEqual(result.workerRecognition?["generate_s"], 1.5)
        XCTAssertEqual(result.workerRecognition?["first_request"], 1)
        await transcriber.unload()
    }

    func testStartupFailureAndTimeoutReleaseChild() async throws {
        for script in ["printf '%s\\n' '{\"ready\":false,\"error\":\"fixture failure\"}'\n", "read request\n"] {
            let transcriber = Transcriber(configuration: .worker(try profile(script: script)))
            do { try await transcriber.load(); XCTFail("Startup should fail") } catch { }
            XCTAssertFalse(transcriber.isLoaded)
            XCTAssertNil(transcriber.workerPID)
            await transcriber.unload()
        }
    }

    func testRequestEOFDoesNotWaitForFullTimeout() async throws {
        let script = "printf '%s\\n' '{\"ready\":true}'\nread request\nexit 0\n"
        let transcriber = Transcriber(configuration: .worker(try profile(script: script, extra: ["request_timeout_seconds": 30])))
        let start = Date()
        do { _ = try await transcriber.transcribe([0]); XCTFail("EOF should fail") } catch { }
        XCTAssertLessThan(-start.timeIntervalSinceNow, 5)
        XCTAssertFalse(transcriber.isLoaded)
        XCTAssertNil(transcriber.workerPID)
    }

    func testFloatWAVPreservesSamplesAndSanitizesNonfinite() throws {
        let url = directory.appendingPathComponent("fixture.wav")
        try ASRWorkerProcess.writeWAV([0, 0.25, -0.5, .nan, .infinity], to: url, pcm16: false)
        XCTAssertEqual(try WavIO.loadAsFlowSamples(url), [0, 0.25, -0.5, 0, 0])
    }

    func testInvalidProfileDoesNotSilentlySelectUltra() throws {
        XCTAssertThrowsError(try profile(script: responding, extra: ["worker_kind": "unknown"]))
        let missing = try profile(script: responding, extra: ["engine_config": ["model_path": "/missing-flow-fixture"]])
        XCTAssertThrowsError(try missing.validateInstallation())
    }

    func testLongAudioBudgetScalesWithoutChangingShortRequestTimeout() {
        XCTAssertEqual(ASRWorkerProcess.requestBudget(base: 180, audioSeconds: 5), 180)
        XCTAssertEqual(ASRWorkerProcess.requestBudget(base: 1, audioSeconds: 0.1), 1)
        XCTAssertGreaterThan(ASRWorkerProcess.requestBudget(base: 180, audioSeconds: 1800), 1800)
    }
}
