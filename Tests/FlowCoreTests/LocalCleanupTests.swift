import XCTest
@testable import FlowCore

final class LocalCleanupTests: XCTestCase {
    func testMissingPromptFailsSafely() {
        XCTAssertNil(LocalCleanupModel().generate(messages: [], maxTokens: 12))
    }
    func testOversizedPromptFailsWithoutLaunching() {
        XCTAssertNil(LocalCleanupModel().generate(messages: [("user", String(repeating: "x", count: 16001))], maxTokens: 12))
    }
    func testMissingRuntimePreservesText() {
        setenv("FLOW_PUNCTUATION_WORKER", "/nonexistent/flow-worker.py", 1)
        defer { unsetenv("FLOW_PUNCTUATION_WORKER") }
        let model = LocalCleanupModel()
        XCTAssertNil(model.generate(messages: [("user", "ciao come stai")], maxTokens: 12))
        model.unload()
    }
    func testConservativeFiltersKeepLegitimateSpeech() {
        XCTAssertEqual(stripStockPhrases("grazie per tutto"), "grazie per tutto")
        XCTAssertEqual(stripTrailingEcho("Vieni qui. Vieni qui."), "Vieni qui. Vieni qui.")
        XCTAssertFalse(isHallucination("Il cliente ha detto grazie", expectedLanguage: "it"))
        XCTAssertTrue(isHallucination(String(repeating: "a", count: 25), expectedLanguage: nil))
        XCTAssertTrue(isHallucination("Эпой", expectedLanguage: "ru"))
        XCTAssertTrue(isHallucination("Эпой", expectedLanguage: "it"))
        XCTAssertFalse(isHallucination("Привет мир, как твои дела", expectedLanguage: "ru"))
    }
    func testLanguageDetection() {
        XCTAssertEqual(FlowLanguage.detect("Buongiorno, vorrei sapere quando arriveranno i documenti richiesti."), "it")
    }

    func testAICleanupTwoPhaseFlagAndWouldRunModelAlignment() throws {
        final class MockLLM: CleanupLLM, @unchecked Sendable {
            var called = false
            func generate(messages: [(role: String, content: String)], maxTokens: Int) -> String? {
                called = true
                return "Mocked."
            }
        }

        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("FlowCleanupTest-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let cfg = FlowConfig(configURL: dir.appendingPathComponent("config.json"))
        cfg.set("ai_backend", "local")

        let localAI = AICleanup(cfg: cfg, llm: LocalCleanupModel())
        XCTAssertFalse(localAI.prefersTwoPhasePaste)
        XCTAssertTrue(localAI.wouldRunModel("ciao come stai", language: "it"))
        XCTAssertFalse(localAI.wouldRunModel("   ", language: "it"))
        XCTAssertFalse(localAI.wouldRunModel("privet mir", language: "ru"))
        XCTAssertTrue(localAI.wouldRunModel("privet mir", language: "ru", force: true))
        XCTAssertFalse(localAI.wouldRunModel(String(repeating: "a", count: 16_001), language: "it"))

        let mock = MockLLM()
        let customAI = AICleanup(cfg: cfg, llm: mock)
        XCTAssertTrue(customAI.prefersTwoPhasePaste)
        XCTAssertEqual(customAI.clean("ciao"), "Mocked.")
        XCTAssertTrue(mock.called)

        cfg.set("ai_backend", "none")
        XCTAssertFalse(localAI.wouldRunModel("ciao come stai", language: "it"))
        let untouched = customAI.clean("ciao come stai")
        XCTAssertEqual(untouched, "ciao come stai")
    }
}
