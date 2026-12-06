import XCTest
@testable import FlowCore

final class LocalizationTests: XCTestCase {
    private var tempDir: URL!

    override func setUpWithError() throws {
        tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("FlowL10nTests-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        FlowLocalization.setPreference(FlowLocalization.systemPreference)
        try? FileManager.default.removeItem(at: tempDir)
    }

    func testAllSixLanguagesCoverEveryKeyAndKeepPlaceholders() {
        XCTAssertEqual(
            FlowAppLanguage.allCases.map(\.rawValue),
            ["en", "zh-Hans", "es", "fr", "de", "it"]
        )

        let singleArgKeys: Set<FlowL10nKey> = [
            .preparingForANE,
            .modelActive,
            .downloadingModel,
            .switchingModel,
            .localModelCache,
            .downloadPhaseDownloadingFiles,
            .downloadPhaseCompilingCoreML,
            .dictionaryUpdatedBody,
            .aliasesUpdatedBody,
            .suggestedTermsMessage,
            .hintHotkeyShortcuts,
            .grantPermissionsSubtitleDynamic,
            .inputMonitoringSubtitleDynamic,
            .tryFirstDictationSubtitleDynamic,
            .snippetsUpdatedBody,
            .updateAvailableBanner,
            .upToDateBody,
            .removeCustomProfileTitle,
            .meetingsTranscribingProgress,
            .menuWhatsNew,
            .whatsNewWindowTitle,
        ]

        let twoArgKeys: Set<FlowL10nKey> = [
            .removeCustomProfileWithFilesBody,
        ]

        for lang in FlowAppLanguage.allCases {
            for key in FlowL10nKey.allCases {
                let raw = FlowLocalization.string(key, language: lang)
                XCTAssertFalse(
                    raw.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
                    "Empty string for \(key.rawValue) in \(lang.rawValue)"
                )
                XCTAssertFalse(
                    raw.contains("\u{2014}") || raw.contains("\u{2013}"),
                    "Found forbidden em/en-dash in \(key.rawValue) for \(lang.rawValue): \(raw)"
                )
                if singleArgKeys.contains(key) {
                    XCTAssertTrue(
                        raw.contains("{0}"),
                        "Missing {0} placeholder for \(key.rawValue) in \(lang.rawValue)"
                    )
                    let formatted = FlowLocalization.format(key, ["VALUE"], language: lang)
                    XCTAssertTrue(formatted.contains("VALUE"))
                    XCTAssertFalse(formatted.contains("{0}"))
                }
                if twoArgKeys.contains(key) {
                    XCTAssertTrue(raw.contains("{0}") && raw.contains("{1}"))
                    let formatted = FlowLocalization.format(key, ["ARG0", "ARG1"], language: lang)
                    XCTAssertTrue(formatted.contains("ARG0") && formatted.contains("ARG1"))
                    XCTAssertFalse(formatted.contains("{0}") || formatted.contains("{1}"))
                }
            }
        }
    }

    func testSystemLanguageResolutionAndExplicitOverrides() {
        let regionalCases: [([String], FlowAppLanguage)] = [
            (["en-GB"], .en),
            (["zh-Hans-CN"], .zhHans),
            (["zh-Hant-TW"], .zhHans),
            (["es-MX"], .es),
            (["fr-CA"], .fr),
            (["de-AT"], .de),
            (["it-IT"], .it),
            (["nl-NL", "de-DE"], .de),
            (["ja-JP", "ko-KR"], .en),
            ([], .en),
        ]
        for (preferred, expected) in regionalCases {
            XCTAssertEqual(
                FlowLocalization.resolve(preference: FlowLocalization.systemPreference, preferredLanguages: preferred),
                expected,
                "Failed resolving \(preferred)"
            )
        }

        // Explicit user choice overrides system locale list.
        XCTAssertEqual(
            FlowLocalization.resolve(preference: "fr", preferredLanguages: ["it-IT"]),
            .fr
        )
        XCTAssertEqual(
            FlowLocalization.resolve(preference: "zh-CN", preferredLanguages: ["en-US"]),
            .zhHans
        )
        XCTAssertEqual(FlowLocalization.normalizePreference("invalid-tag"), "system")
        XCTAssertEqual(FlowLocalization.normalizePreference("AUTO"), "system")
    }

    func testConfigUILanguagePreferencePersistenceAndNormalization() throws {
        let configURL = tempDir.appendingPathComponent("config.json")
        let cfg = FlowConfig(configURL: configURL)
        XCTAssertEqual(cfg.uiLanguage, FlowLocalization.systemPreference)

        for lang in FlowAppLanguage.allCases {
            cfg.set("ui_language", lang.rawValue)
            XCTAssertEqual(cfg.uiLanguage, lang.rawValue)
        }

        cfg.set("ui_language", "unknown_lang")
        XCTAssertEqual(cfg.uiLanguage, FlowLocalization.systemPreference)

        cfg.set("ui_language", "zh-Hans")
        let reloaded = FlowConfig(configURL: configURL)
        XCTAssertEqual(reloaded.uiLanguage, "zh-Hans")
    }
}
