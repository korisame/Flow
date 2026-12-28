import XCTest
import Darwin
@testable import FlowCore

final class ASRWorkerTests: XCTestCase {
    private var directory: URL!
    private var previousFlowDataDir: String?
    override func setUpWithError() throws {
        directory = FileManager.default.temporaryDirectory.appendingPathComponent("FlowWorkerTest-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
        previousFlowDataDir = getenv("FLOW_DATA_DIR").map { String(cString: $0) }
        setenv("FLOW_DATA_DIR", directory.path, 1)
    }
    override func tearDownWithError() throws {
        if let prev = previousFlowDataDir {
            setenv("FLOW_DATA_DIR", prev, 1)
        } else {
            unsetenv("FLOW_DATA_DIR")
        }
        try FileManager.default.removeItem(at: directory)
    }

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
        XCTAssertTrue(requests.contains("\"preferred_languages\""))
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

    func testNativeWorkerKindLaunchesExecutableDirectly() async throws {
        let argsFile = directory.appendingPathComponent("native_args.txt")
        let pcmFile = directory.appendingPathComponent("native_pcm.bin")
        let sigFile = directory.appendingPathComponent("native_sig.txt")
        let script = """
        import json, os, signal, sys
        with open("\(argsFile.path)", "w") as f:
            f.write("\\n".join(sys.argv[1:]) + "\\n")
        def on_usr1(_s, _f):
            with open("\(sigFile.path)", "w") as f:
                f.write("SIGUSR1\\n")
        signal.signal(signal.SIGUSR1, on_usr1)
        sys.stdout.write('{"ready":true,"backend":"mtl0"}\\n')
        sys.stdout.flush()
        while True:
            line = sys.stdin.buffer.readline()
            if not line:
                break
            req = json.loads(line.decode("utf-8"))
            with open("\(pcmFile.path).json", "a") as f:
                f.write(json.dumps(req) + "\\n")
            if req.get("operation") == "unload":
                sys.stdout.write('{"unloaded":true}\\n')
                sys.stdout.flush()
                break
            if req.get("operation") == "warmup":
                sys.stdout.write('{"warmed":true,"wall_s":0.0}\\n')
                sys.stdout.flush()
                continue
            n = int(req.get("pcm_f32_bytes", 0))
            raw = sys.stdin.buffer.read(n) if n > 0 else b""
            with open("\(pcmFile.path)", "wb") as f:
                f.write(raw)
            sys.stdout.write('{"text":"Ciao da Rust","language":"it"}\\n')
            sys.stdout.flush()
        """
        let binary = directory.appendingPathComponent("FlowMockNative")
        try ("#!/usr/bin/env python3\n" + script).write(to: binary, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes([.posixPermissions: 0o700], ofItemAtPath: binary.path)
        let profileURL = directory.appendingPathComponent("native_profile.json")
        let profileObj: [String: Any] = [
            "version": 1, "display_name": "Mock native", "model_label": "native-fixture", "selection_id": "mock-native",
            "executable": binary.path, "worker_kind": "native-cohere-v2", "use_dictionary": false,
            "startup_timeout_seconds": 2, "request_timeout_seconds": 2,
            "engine_config": ["model_path": directory.path],
        ]
        try JSONSerialization.data(withJSONObject: profileObj).write(to: profileURL)
        let nativeProfile = try ASRWorkerConfiguration(url: profileURL)
        XCTAssertTrue(nativeProfile.isNativeWorker)
        let transcriber = Transcriber(configuration: .worker(nativeProfile))
        let samples: [Float] = [0.0, 0.25, .nan]
        let res = try await transcriber.transcribe(samples, language: "it")
        XCTAssertEqual(res.text, "Ciao da Rust")
        XCTAssertEqual(res.detectedLanguage, "it")
        let argsText = try String(contentsOf: argsFile, encoding: .utf8)
            .split(separator: "\n").map(String.init)
        XCTAssertEqual(argsText.count, 1, "Native worker must receive only [configURL.path], not a .py script")
        XCTAssertTrue(argsText[0].hasSuffix("engine.json"))
        let reqLog = try String(contentsOfFile: pcmFile.path + ".json", encoding: .utf8)
        let reqObj = try XCTUnwrap(
            JSONSerialization.jsonObject(with: Data(reqLog.trimmingCharacters(in: .whitespacesAndNewlines).utf8)) as? [String: Any]
        )
        XCTAssertEqual(reqObj["pcm_f32_bytes"] as? Int, 12)
        XCTAssertEqual(reqObj["sample_rate"] as? Int, 16000)
        XCTAssertNil(reqObj["audio_path"])
        let rawPCM = try Data(contentsOf: pcmFile)
        XCTAssertEqual(rawPCM.count, 12)
        let expectedBytes = ASRWorkerProcess.encodeLittleEndianFloat32([0.0, 0.25, 0.0])
        XCTAssertEqual(rawPCM, expectedBytes)
        let keptPID = try XCTUnwrap(transcriber.workerPID)
        transcriber.cancelActiveWork()
        try await Task.sleep(nanoseconds: 100_000_000)
        XCTAssertTrue(transcriber.isLoaded, "SIGUSR1 cancel must keep warm native worker alive")
        XCTAssertEqual(transcriber.workerPID, keptPID)
        let sig = try String(contentsOf: sigFile, encoding: .utf8).trimmingCharacters(in: .whitespacesAndNewlines)
        XCTAssertEqual(sig, "SIGUSR1")
        await transcriber.unload()
        XCTAssertFalse(transcriber.isLoaded)
    }

    func testLongAudioBudgetScalesWithoutChangingShortRequestTimeout() {
        XCTAssertEqual(ASRWorkerProcess.requestBudget(base: 180, audioSeconds: 5), 180)
        XCTAssertEqual(ASRWorkerProcess.requestBudget(base: 1, audioSeconds: 0.1), 1)
        XCTAssertGreaterThan(ASRWorkerProcess.requestBudget(base: 180, audioSeconds: 1800), 1800)
    }

    func testWorkerReportedErrorKeepsWarmChildAliveAndPropagatesLanguage() async throws {
        let countFile = directory.appendingPathComponent("call_count.txt")
        let script = """
        printf '%s\\n' '{"ready":true}'
        COUNT_FILE="\(countFile.path)"
        N=0
        while IFS= read -r request; do
          N=$((N + 1))
          printf '%s\\n' "$N" > "$COUNT_FILE"
          case "$request" in
            *unload*) printf '%s\\n' '{"unloaded":true}'; exit 0 ;;
            *)
              if [ "$N" -eq 1 ]; then
                printf '%s\\n' '{"error":"decode_failed"}'
              else
                printf '%s\\n' '{"text":"Secondo tentativo ok","language":"IT"}'
              fi
              ;;
          esac
        done
        """
        let transcriber = Transcriber(configuration: .worker(try profile(script: script)))
        do {
            _ = try await transcriber.transcribe([0, 0.25])
            XCTFail("Expected first request to throw reported worker error")
        } catch let error as ASRWorkerError {
            guard case .reported(let message) = error else {
                return XCTFail("Expected .reported error, got \(error)")
            }
            XCTAssertEqual(message, "decode_failed")
        }
        XCTAssertTrue(transcriber.isLoaded, "Application-level reported error must keep warm child alive")
        let keptPID = try XCTUnwrap(transcriber.workerPID)

        let second = try await transcriber.transcribe([0, 0.25, -0.25])
        XCTAssertEqual(second.text, "Secondo tentativo ok")
        XCTAssertEqual(second.detectedLanguage, "it")
        XCTAssertEqual(transcriber.workerPID, keptPID)
        await transcriber.unload()
    }

    func testPCM16WAVWritesValidHeaderClampedSamplesAndSanitizesNonfinite() throws {
        let url = directory.appendingPathComponent("pcm16.wav")
        let samples: [Float] = [0, 0.5, -0.5, 2.0, -2.0, .nan, .infinity]
        try ASRWorkerProcess.writeWAV(samples, to: url, pcm16: true)
        let data = try Data(contentsOf: url)
        XCTAssertEqual(data.count, 44 + samples.count * 2)
        XCTAssertEqual(String(data: data[0..<4], encoding: .ascii), "RIFF")
        XCTAssertEqual(String(data: data[8..<16], encoding: .ascii), "WAVEfmt ")
        XCTAssertEqual(data.subdata(in: 20..<22).withUnsafeBytes { $0.load(as: UInt16.self).littleEndian }, 1)
        XCTAssertEqual(data.subdata(in: 34..<36).withUnsafeBytes { $0.load(as: UInt16.self).littleEndian }, 16)

        var decodedSamples: [Int16] = []
        for idx in 0..<samples.count {
            let start = 44 + idx * 2
            let raw = data.subdata(in: start..<(start + 2)).withUnsafeBytes { $0.load(as: Int16.self) }
            decodedSamples.append(Int16(littleEndian: raw))
        }
        XCTAssertEqual(decodedSamples[0], 0)
        XCTAssertEqual(decodedSamples[1], 16384)
        XCTAssertEqual(decodedSamples[2], -16384)
        XCTAssertEqual(decodedSamples[3], 32767)
        XCTAssertEqual(decodedSamples[4], -32768)
        XCTAssertEqual(decodedSamples[5], 0)
        XCTAssertEqual(decodedSamples[6], 0)

        let reloaded = try WavIO.loadAsFlowSamples(url)
        XCTAssertEqual(reloaded.count, samples.count)
    }

    func testPreferredLanguageCodesDeduplicatesAndCapsAtThree() {
        XCTAssertEqual(
            ASRWorkerProcess.preferredLanguageCodes(from: ["it-IT", "en-US", "it-CH", "fr-FR", "de-DE"]),
            ["it", "en", "fr"]
        )
        XCTAssertEqual(ASRWorkerProcess.preferredLanguageCodes(from: ["", "invalid-tag", "ES_es"]), ["es"])
    }

    func testCohereWorkerProfileKindAndScriptSelection() throws {
        let cfg = try profile(script: responding, extra: ["worker_kind": "mlx-cohere-v2"])
        XCTAssertEqual(cfg.kind, "mlx-cohere-v2")
        XCTAssertEqual(cfg.workerScriptName, "cohere_asr_worker")
        XCTAssertEqual(try profile(script: responding).workerScriptName, "whisper_asr_worker")

        let transcriber = Transcriber(configuration: .worker(cfg))
        XCTAssertEqual(transcriber.backendLabel, "mlx-cohere-v2")
        XCTAssertEqual(transcriber.modelID, .customProfile)
        XCTAssertFalse(transcriber.supportsLivePreview)
    }

    func testWarmUpRunsOnlyForIdleCohereWorkersAndIsNoOpForWhisper() async throws {
        let script = """
        printf '%s\\n' '{"ready":true}'
        while IFS= read -r request; do
          printf '%s\\n' "$request" >> "$FLOW_MOCK_REQUESTS"
          case "$request" in
            *unload*) printf '%s\\n' '{"unloaded":true}'; exit 0 ;;
            *warmup*) printf '%s\\n' '{"warmed":true,"wall_s":0.01}';;
            *) printf '%s\\n' '{"text":"Ok"}' ;;
          esac
        done
        """
        let reqURL = directory.appendingPathComponent("requests.jsonl")
        let whisperProfile = try profile(script: script, extra: ["worker_kind": "mlx-whisper"])
        let whisperTranscriber = Transcriber(configuration: .worker(whisperProfile))
        try await whisperTranscriber.load()
        await whisperTranscriber.warmUpIfIdle(minIdleSeconds: 0)
        await whisperTranscriber.unload()
        let whisperLog = (try? String(contentsOf: reqURL, encoding: .utf8)) ?? ""
        XCTAssertFalse(whisperLog.contains("warmup"))

        try? FileManager.default.removeItem(at: reqURL)
        let cohereProfile = try profile(script: script, extra: ["worker_kind": "mlx-cohere-v2"])
        let cohereTranscriber = Transcriber(configuration: .worker(cohereProfile))
        try await cohereTranscriber.load()
        // Skips when recently active (< minIdleSeconds)
        await cohereTranscriber.warmUpIfIdle(minIdleSeconds: 60)
        let skippedLog = (try? String(contentsOf: reqURL, encoding: .utf8)) ?? ""
        XCTAssertFalse(skippedLog.contains("warmup"))
        // Sends warmup when idle duration threshold is satisfied
        await cohereTranscriber.warmUpIfIdle(minIdleSeconds: 0)
        await cohereTranscriber.unload()
        let warmedLog = try String(contentsOf: reqURL, encoding: .utf8)
        XCTAssertTrue(warmedLog.contains("warmup"))
    }

    func testSwapEvictionHeuristicFlagsSeverelyCompressedWorkersOnly() {
        // Healthy warm worker (~400 MB RSS / 1.83 GB footprint)
        XCTAssertFalse(ASRWorkerProcess.isSwappedOut(residentBytes: 400_000_000, footprintBytes: 1_833_000_000))
        // Severely swapped worker observed on #3314 (2.8 MB RSS / 2.47 GB footprint)
        XCTAssertTrue(ASRWorkerProcess.isSwappedOut(residentBytes: 2_800_000, footprintBytes: 2_473_000_000))
        // Small footprint never triggers recycling
        XCTAssertFalse(ASRWorkerProcess.isSwappedOut(residentBytes: 10_000_000, footprintBytes: 200_000_000))
        // Borderline resident above 48 MB floor stays alive
        XCTAssertFalse(ASRWorkerProcess.isSwappedOut(residentBytes: 50_000_000, footprintBytes: 1_000_000_000))
    }
}
