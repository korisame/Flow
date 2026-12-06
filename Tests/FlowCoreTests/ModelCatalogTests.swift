import XCTest
@testable import FlowCore

final class ModelCatalogTests: XCTestCase {
    private var tempDir: URL!
    private var previousDataDir: String?

    override func setUpWithError() throws {
        tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("FlowModelCatalogTests-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        previousDataDir = getenv("FLOW_DATA_DIR").map { String(cString: $0) }
        setenv("FLOW_DATA_DIR", tempDir.path, 1)
    }

    override func tearDownWithError() throws {
        if let prev = previousDataDir {
            setenv("FLOW_DATA_DIR", prev, 1)
        } else {
            unsetenv("FLOW_DATA_DIR")
        }
        try? FileManager.default.removeItem(at: tempDir)
    }

    func testRecommendedDefaultModelDependsOnRAMAndProfile() {
        let ram8GB: UInt64 = 8 * 1024 * 1024 * 1024
        let ram16GB: UInt64 = 16 * 1024 * 1024 * 1024

        XCTAssertEqual(
            FlowModelCatalog.recommendedDefaultModelID(
                physicalMemoryBytes: ram8GB,
                hasWorkerProfile: false,
                preferredLanguages: ["en-US"]
            ),
            .parakeetRedux
        )
        XCTAssertEqual(
            FlowModelCatalog.recommendedDefaultModelID(
                physicalMemoryBytes: ram16GB,
                hasWorkerProfile: false,
                preferredLanguages: ["en-US"]
            ),
            .parakeetUltra
        )
        XCTAssertEqual(
            FlowModelCatalog.recommendedDefaultModelID(
                physicalMemoryBytes: ram16GB,
                hasWorkerProfile: false,
                preferredLanguages: ["zh-Hans-CN"]
            ),
            .senseVoice
        )
        XCTAssertEqual(
            FlowModelCatalog.recommendedDefaultModelID(
                physicalMemoryBytes: ram8GB,
                hasWorkerProfile: false,
                preferredLanguages: ["zh-Hant-TW"]
            ),
            .senseVoice
        )
        XCTAssertEqual(
            FlowModelCatalog.recommendedDefaultModelID(
                physicalMemoryBytes: ram8GB,
                hasWorkerProfile: true,
                preferredLanguages: ["zh-Hans-CN"]
            ),
            .customProfile
        )
        XCTAssertEqual(
            FlowModelCatalog.recommendedDefaultModelID(
                physicalMemoryBytes: ram16GB,
                hasWorkerProfile: true,
                preferredLanguages: ["en-US"]
            ),
            .customProfile
        )
    }

    func testCatalogListsAllCoreMLModelsAndCacheDirectoriesAreUnique() {
        let builtin = FlowModelCatalog.allModels(includeCustomProfile: false)
        XCTAssertEqual(
            Set(builtin.map(\.id)),
            [.parakeetUltra, .parakeetV3, .parakeetRedux, .parakeetV2, .canary1bV2, .senseVoice]
        )

        let withProfile = FlowModelCatalog.allModels(includeCustomProfile: true)
        XCTAssertEqual(withProfile.first?.id, .customProfile)
        XCTAssertEqual(withProfile.count, builtin.count + 1)

        var paths = Set<String>()
        for desc in builtin {
            let dir = FlowModelCatalog.cacheDirectory(for: desc.id)
            XCTAssertNotNil(dir, "CoreML model \(desc.id) must have a cache directory")
            if let path = dir?.path {
                XCTAssertTrue(paths.insert(path).inserted, "Duplicate cache dir for \(desc.id)")
            }
        }
        XCTAssertNil(FlowModelCatalog.cacheDirectory(for: .customProfile))
    }

    func testTranscriberConfigurationResolvesAllModelsAndFallback() {
        let ram8GB: UInt64 = 8 * 1024 * 1024 * 1024
        let ram16GB: UInt64 = 16 * 1024 * 1024 * 1024

        let expected: [(String, FlowModelID)] = [
            ("parakeet-redux", .parakeetRedux),
            ("parakeet-v3", .parakeetV3),
            ("parakeet-ultra", .parakeetUltra),
            ("ultra", .parakeetUltra),
            ("parakeet-v2", .parakeetV2),
            ("canary-1b-v2", .canary1bV2),
            ("sensevoice-small", .senseVoice),
        ]
        for (raw, modelID) in expected {
            let cfg = TranscriberConfiguration.configured(preferredEngine: raw, physicalMemoryBytes: ram16GB)
            let t = Transcriber(configuration: cfg)
            XCTAssertEqual(t.modelID, modelID)
            XCTAssertEqual(t.selectionID, modelID.rawValue)
            XCTAssertEqual(t.supportsLivePreview, modelID != .senseVoice && modelID != .canary1bV2)
        }

        // Without an asr-profile.json in FLOW_DATA_DIR, "profile" falls back to RAM & locale recommendation.
        let fallback8 = Transcriber(configuration: .configured(
            preferredEngine: "profile",
            physicalMemoryBytes: ram8GB,
            preferredLanguages: ["en-US"]
        ))
        XCTAssertEqual(fallback8.modelID, .parakeetRedux)

        let fallback16 = Transcriber(configuration: .configured(
            preferredEngine: "profile",
            physicalMemoryBytes: ram16GB,
            preferredLanguages: ["en-US"]
        ))
        XCTAssertEqual(fallback16.modelID, .parakeetUltra)

        let fallbackChinese = Transcriber(configuration: .configured(
            preferredEngine: "profile",
            physicalMemoryBytes: ram16GB,
            preferredLanguages: ["zh-Hans-CN"]
        ))
        XCTAssertEqual(fallbackChinese.modelID, .senseVoice)
    }

    func testOnboardingMigrationAndPreferredEngineValidation() throws {
        let freshURL = tempDir.appendingPathComponent("fresh-config.json")
        let fresh = FlowConfig(configURL: freshURL)
        XCTAssertFalse(fresh.onboardingCompleted)

        for id in FlowModelID.allCases {
            fresh.set("preferred_asr_engine", id.rawValue)
            XCTAssertEqual(fresh.preferredAsrEngine, id.rawValue)
        }
        fresh.set("preferred_asr_engine", "ultra")
        XCTAssertEqual(fresh.preferredAsrEngine, FlowModelID.parakeetUltra.rawValue)

        // Existing user with non-empty dictionary auto-skips onboarding.
        let upgradeDir = tempDir.appendingPathComponent("upgrade", isDirectory: true)
        try FileManager.default.createDirectory(at: upgradeDir, withIntermediateDirectories: true)
        let upgradeURL = upgradeDir.appendingPathComponent("config.json")
        try JSONSerialization.data(withJSONObject: ["user_dictionary": ["FlowSwift"]])
            .write(to: upgradeURL, options: .atomic)
        let upgraded = FlowConfig(configURL: upgradeURL)
        XCTAssertTrue(upgraded.onboardingCompleted)

        // Explicit onboarding_completed = false stays false even with dictionary present.
        let explicitURL = upgradeDir.appendingPathComponent("explicit-config.json")
        try JSONSerialization.data(withJSONObject: [
            "user_dictionary": ["FlowSwift"],
            "onboarding_completed": false,
        ]).write(to: explicitURL, options: .atomic)
        let explicit = FlowConfig(configURL: explicitURL)
        XCTAssertFalse(explicit.onboardingCompleted)
    }

    func testCustomProfileSizeSafetyAndDeletionBehavior() throws {
        let modelDir = tempDir.appendingPathComponent("models/whisper-test", isDirectory: true)
        try FileManager.default.createDirectory(at: modelDir, withIntermediateDirectories: true)
        let weightsURL = modelDir.appendingPathComponent("model.safetensors")
        let payload = Data(repeating: 0xAB, count: 4096)
        try payload.write(to: weightsURL)

        let binaryURL = tempDir.appendingPathComponent("FlowMockSpeech")
        try "#!/bin/sh\nexit 0\n".write(to: binaryURL, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes([.posixPermissions: 0o700], ofItemAtPath: binaryURL.path)

        let profileURL = TranscriberConfiguration.profileURL
        func writeProfile(modelPath: String) throws {
            let profile: [String: Any] = [
                "version": 1,
                "display_name": "Whisper Large v3 ·6bit",
                "model_label": "whisper-test",
                "selection_id": "whisper-test",
                "executable": binaryURL.path,
                "worker_kind": "mlx-whisper",
                "engine_config": ["model_path": modelPath],
            ]
            try JSONSerialization.data(withJSONObject: profile).write(to: profileURL, options: .atomic)
        }

        try writeProfile(modelPath: modelDir.path)
        XCTAssertEqual(FlowModelCatalog.customProfileModelDirectory(profileURL: profileURL)?.path, modelDir.standardizedFileURL.path)
        XCTAssertEqual(FlowModelCatalog.diskUsageBytes(for: .customProfile), 4096)

        XCTAssertTrue(FlowModelCatalog.isSafeDeletableModelDirectory(modelDir))
        XCTAssertFalse(FlowModelCatalog.isSafeDeletableModelDirectory(URL(fileURLWithPath: "/", isDirectory: true)))
        let home = FileManager.default.homeDirectoryForCurrentUser
        XCTAssertFalse(FlowModelCatalog.isSafeDeletableModelDirectory(home))
        XCTAssertFalse(FlowModelCatalog.isSafeDeletableModelDirectory(home.appendingPathComponent("Desktop", isDirectory: true)))
        XCTAssertFalse(FlowModelCatalog.isSafeDeletableModelDirectory(FlowConfig.flowDir))

        // Removing profile only leaves model weights on disk intact.
        try FlowModelCatalog.deleteCustomProfile(deleteModelFiles: false, profileURL: profileURL) { _ in
            XCTFail("trashHandler must not be called when deleteModelFiles is false")
        }
        XCTAssertFalse(FileManager.default.fileExists(atPath: profileURL.path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: weightsURL.path))

        // Removing with deleteModelFiles passes the exact modelDir to trashHandler and unlinks profile.
        try writeProfile(modelPath: modelDir.path)
        var trashedURLs: [URL] = []
        try FlowModelCatalog.deleteCustomProfile(deleteModelFiles: true, profileURL: profileURL) { url in
            trashedURLs.append(url)
            try FileManager.default.removeItem(at: url)
        }
        XCTAssertEqual(trashedURLs.map(\.path), [modelDir.standardizedFileURL.path])
        XCTAssertFalse(FileManager.default.fileExists(atPath: profileURL.path))
        XCTAssertFalse(FileManager.default.fileExists(atPath: modelDir.path))

        // Protected directory refuses deletion and preserves both profile and directory.
        try writeProfile(modelPath: FlowConfig.flowDir.path)
        XCTAssertThrowsError(
            try FlowModelCatalog.deleteCustomProfile(deleteModelFiles: true, profileURL: profileURL) { _ in
                XCTFail("trashHandler must not run for protected directories")
            }
        )
        XCTAssertTrue(FileManager.default.fileExists(atPath: profileURL.path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: FlowConfig.flowDir.path))
    }
}
