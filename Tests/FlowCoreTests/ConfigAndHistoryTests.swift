import XCTest
import SQLite3
@testable import FlowCore

final class ConfigAndHistoryTests: XCTestCase {
    private var tempDir: URL!

    override func setUpWithError() throws {
        tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("FlowConfigHistory-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: tempDir)
    }

    func testIsolatedConfigLoadsDefaultsAndMigratesObsoleteKeys() throws {
        let configURL = tempDir.appendingPathComponent("config.json")
        let fresh = FlowConfig(configURL: configURL)
        XCTAssertEqual(fresh.aiBackend, "local")
        XCTAssertEqual(fresh.preferredAsrEngine, "profile")
        XCTAssertTrue(fresh.incrementalLongDictation)
        XCTAssertTrue(fresh.bool("instant_paste", default: false))
        XCTAssertTrue(fresh.bool("merge_bursts", default: false))
        XCTAssertTrue(fresh.bool("live_preview", default: false))
        XCTAssertTrue(fresh.bool("keep_cleanup_warm", default: false))
        XCTAssertTrue(fresh.bool("free_model_idle", default: false))
        XCTAssertEqual(fresh.hudPosition, .bottomCenter)
        XCTAssertTrue(fresh.userAliases.isEmpty)

        // Legacy config with obsolete keys & old backend/model labels
        let legacy: [String: Any] = [
            "language": "it",
            "use_context": true,
            "ai_tone": "formal",
            "app_tone_overrides": ["com.apple.Notes": "casual"],
            "asr_model": "ultra",
            "codex_fast_mode": true,
            "codex_timeout_s": 25,
            "hybrid_quality_for_ru_ar": false,
            "openai_extra_cleanup": false,
            "streaming_dictation": false,
            "ai_backend": "openai",
            "backend": "parakeet-mlx",
            "model": "parakeet-tdt-0.6b-v3-coreml",
            "user_dictionary": ["FlowSwift"],
            "user_aliases": ["claudio": "Claude", " ": "ignored", "emptyVal": "  "],
            "preferred_asr_engine": "ULTRA",
            "incremental_long_dictation": false,
            "custom_delay": 1.25,
        ]
        try JSONSerialization.data(withJSONObject: legacy, options: [.prettyPrinted])
            .write(to: configURL, options: .atomic)

        let migrated = FlowConfig(configURL: configURL)
        XCTAssertEqual(migrated.aiBackend, "local")
        XCTAssertEqual(migrated.string("backend"), "fluidaudio")
        XCTAssertEqual(migrated.string("model"), Transcriber.selectedModelLabel)
        XCTAssertEqual(migrated.preferredAsrEngine, FlowModelID.parakeetUltra.rawValue)
        XCTAssertFalse(migrated.incrementalLongDictation)
        XCTAssertEqual(migrated.userDictionary, ["FlowSwift"])
        XCTAssertEqual(migrated.userAliases, ["claudio": "Claude"])
        XCTAssertEqual(migrated.double("custom_delay", default: 0), 1.25, accuracy: 0.0001)

        // Confirm obsolete keys were pruned on disk.
        let persistedData = try Data(contentsOf: configURL)
        let persisted = try XCTUnwrap(JSONSerialization.jsonObject(with: persistedData) as? [String: Any])
        for obsolete in [
            "language", "use_context", "ai_tone", "app_tone_overrides",
            "asr_model", "codex_fast_mode", "codex_timeout_s",
            "hybrid_quality_for_ru_ar", "openai_extra_cleanup", "streaming_dictation",
        ] {
            XCTAssertNil(persisted[obsolete], "Obsolete key \(obsolete) should have been removed")
        }

        migrated.set("preferred_asr_engine", "bogus")
        XCTAssertEqual(migrated.preferredAsrEngine, "profile")

        XCTAssertEqual(FlowHUDPosition.normalized("near_cursor"), .nearCursor)
        XCTAssertEqual(FlowHUDPosition.normalized("invalid_pos"), .bottomCenter)
        migrated.set("hud_position", FlowHUDPosition.nearCursor.rawValue)
        let reloaded = FlowConfig(configURL: configURL)
        XCTAssertEqual(reloaded.hudPosition, .nearCursor)
    }

    func testHistoryDBSnippetsLifecycleAndSearch() throws {
        let dbURL = tempDir.appendingPathComponent("flow.sqlite")
        let store = try XCTUnwrap(HistoryDB(path: dbURL.path))

        // Auto-created snippets table works immediately on a brand-new database.
        XCTAssertEqual(store.listSnippets(), [])
        store.upsertSnippet(phrase: "mia mail", replacement: "shaun@example.com")
        store.upsertSnippet(phrase: "indirizzo ufficio", replacement: "Via Roma 1")
        XCTAssertEqual(store.listSnippets().count, 2)

        // Second upsert updates replacement and invalidates cache.
        store.upsertSnippet(phrase: "mia mail", replacement: "shaun.gori@example.com")
        let updated = store.listSnippets()
        XCTAssertEqual(updated.first(where: { $0.phrase == "mia mail" })?.replacement, "shaun.gori@example.com")

        // markSnippetUsed invalidates cache & bumps useCount / stats count.
        store.markSnippetUsed("mia mail")
        XCTAssertEqual(store.listSnippets().first(where: { $0.phrase == "mia mail" })?.useCount, 1)
        XCTAssertEqual(store.stats().snippetCount, 2)

        store.deleteSnippet(phrase: "indirizzo ufficio")
        XCTAssertEqual(store.listSnippets().map(\.phrase), ["mia mail"])

        // Search escapes % and _ wildcards and respects limit.
        store.insert(HistoryRecord(createdAt: "2026-12-03T10:00:00", text: "100% test_alpha"))
        store.insert(HistoryRecord(createdAt: "2026-12-03T10:00:01", text: "1000 testXalpha"))
        store.insert(HistoryRecord(createdAt: "2026-12-03T10:00:02", text: "Seconda nota percento"))

        let percentHits = store.search(query: "100%", limit: 10)
        XCTAssertEqual(percentHits.map(\.1), ["100% test_alpha"])
        let underscoreHits = store.search(query: "test_alpha", limit: 10)
        XCTAssertEqual(underscoreHits.map(\.1), ["100% test_alpha"])
        XCTAssertEqual(store.search(query: "   ", limit: 2).count, 2)

        store.checkpoint(truncate: true)
        let attrs = try FileManager.default.attributesOfItem(atPath: dbURL.path)
        let perms = (attrs[.posixPermissions] as? NSNumber)?.intValue
        XCTAssertEqual(perms, 0o600)
        let walPath = dbURL.path + "-wal"
        if FileManager.default.fileExists(atPath: walPath) {
            let walAttrs = try FileManager.default.attributesOfItem(atPath: walPath)
            XCTAssertEqual((walAttrs[.size] as? NSNumber)?.int64Value ?? -1, 0)
        }
    }
}
