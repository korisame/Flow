import XCTest
@testable import FlowCore

final class UpdateCheckerAndAudioTests: XCTestCase {
    private var tempDir: URL!

    override func setUpWithError() throws {
        tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("FlowUpdateTests-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: tempDir)
    }

    func testSemanticVersionComparisonAndReleaseJSONParsing() throws {
        XCTAssertTrue(FlowUpdateChecker.isNewerVersion("2.10.0", than: "2.9.0"))
        XCTAssertTrue(FlowUpdateChecker.isNewerVersion("v2.10.1", than: "2.10.0"))
        XCTAssertTrue(FlowUpdateChecker.isNewerVersion("3.0.0", than: "2.99.99"))
        XCTAssertFalse(FlowUpdateChecker.isNewerVersion("2.9.0", than: "2.9.0"))
        XCTAssertFalse(FlowUpdateChecker.isNewerVersion("2.8.5", than: "2.9.0"))

        let newerJSON = """
        {
          "tag_name": "v2.11.0",
          "html_url": "https://github.com/korisame/Flow/releases/tag/v2.11.0",
          "body": "Faster CoreML + UI refresh",
          "draft": false,
          "prerelease": false
        }
        """.data(using: .utf8)!
        let parsed = FlowUpdateChecker.parseReleaseJSON(newerJSON, currentVersion: "2.10.0")
        XCTAssertEqual(parsed?.version, "2.11.0")
        XCTAssertEqual(parsed?.releaseURL.absoluteString, "https://github.com/korisame/Flow/releases/tag/v2.11.0")
        XCTAssertEqual(parsed?.notes, "Faster CoreML + UI refresh")

        let draftJSON = """
        {
          "tag_name": "v9.0.0",
          "html_url": "https://github.com/korisame/Flow/releases/tag/v9.0.0",
          "draft": true,
          "prerelease": false
        }
        """.data(using: .utf8)!
        XCTAssertNil(FlowUpdateChecker.parseReleaseJSON(draftJSON, currentVersion: "2.10.0"))
        XCTAssertNil(FlowUpdateChecker.parseReleaseJSON(newerJSON, currentVersion: "2.11.0"))
    }

    func testConfigDefaultsAndCoreAudioInputEnumeration() throws {
        let cfg = FlowConfig(configURL: tempDir.appendingPathComponent("config.json"))
        XCTAssertEqual(cfg.hotkey, .fn)
        XCTAssertEqual(cfg.inputDeviceUID, FlowAudioDevices.systemDefaultUID)
        XCTAssertTrue(cfg.duckAudioWhileRecording)
        XCTAssertTrue(cfg.checkUpdates)

        cfg.set("hotkey", FlowHotkey.rightCommand.rawValue)
        cfg.set("input_device_uid", "BuiltInMicrophoneDevice")
        cfg.set("duck_audio_while_recording", false)
        XCTAssertEqual(cfg.hotkey, .rightCommand)
        XCTAssertEqual(cfg.inputDeviceUID, "BuiltInMicrophoneDevice")
        XCTAssertFalse(cfg.duckAudioWhileRecording)

        let devices = FlowAudioDevices.listInputDevices()
        for dev in devices {
            XCTAssertFalse(dev.id.isEmpty)
            XCTAssertFalse(dev.name.isEmpty)
        }
        XCTAssertNil(FlowAudioDevices.deviceID(forUID: FlowAudioDevices.systemDefaultUID))
    }

    func testDownloadAndVerifyDMGRequiresHTTPSSHA256Checksums() async {
        let missingSums = FlowUpdateInfo(
            version: "9.9.9",
            releaseURL: URL(string: "https://github.com/korisame/Flow/releases/tag/v9.9.9")!,
            dmgDownloadURL: URL(string: "https://github.com/korisame/Flow/releases/download/v9.9.9/Flow-9.9.9-arm64.dmg")!,
            checksumsURL: nil
        )
        do {
            _ = try await FlowUpdateChecker.downloadAndVerifyDMG(missingSums, destinationDir: tempDir)
            XCTFail("Expected missing SHA256SUMS.txt to be rejected")
        } catch let error as NSError {
            XCTAssertEqual(error.code, 422)
        }

        let insecureDMG = FlowUpdateInfo(
            version: "9.9.9",
            releaseURL: URL(string: "https://github.com/korisame/Flow/releases/tag/v9.9.9")!,
            dmgDownloadURL: URL(string: "http://example.com/Flow-9.9.9-arm64.dmg")!,
            checksumsURL: URL(string: "https://example.com/SHA256SUMS.txt")!
        )
        do {
            _ = try await FlowUpdateChecker.downloadAndVerifyDMG(insecureDMG, destinationDir: tempDir)
            XCTFail("Expected non-HTTPS DMG URL to be rejected")
        } catch let error as NSError {
            XCTAssertEqual(error.code, 422)
        }

        let validHash = String(repeating: "a", count: 64)
        let sums = "\(validHash)  Flow-9.9.9-arm64.dmg\n"
        XCTAssertEqual(FlowUpdateChecker.parseSHA256Sums(sums, matchingFilename: "Flow-9.9.9-arm64.dmg"), validHash)
        XCTAssertNil(FlowUpdateChecker.parseSHA256Sums(sums, matchingFilename: "other.dmg"))
    }
}
