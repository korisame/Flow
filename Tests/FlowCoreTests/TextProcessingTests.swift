import XCTest
@testable import FlowCore

final class TextProcessingTests: XCTestCase {
    func testDestructiveCommandsOnlyActAsStandaloneUtterances() {
        for command in ["cancella", "Cancella.", "annulla!", "Scratch that.", "Delete that!"] {
            XCTAssertEqual(processText(command, verbalCommands: true, removeFillers: false), DELETE_SENTINEL, command)
        }
        for phrase in ["cancella i file vecchi", "non annulla il contratto", "please delete that file", "questo periodo è importante"] {
            XCTAssertEqual(processText(phrase, verbalCommands: true, removeFillers: false), phrase, phrase)
        }
    }

    func testExplicitPunctuationCommandsStillWork() {
        XCTAssertEqual(processText("ciao virgola come stai punto interrogativo", verbalCommands: true, removeFillers: false), "ciao, come stai?")
        XCTAssertEqual(processText("ciao punto fermo", verbalCommands: true, removeFillers: false), "ciao.")
        XCTAssertEqual(processText("cancella.", verbalCommands: false, removeFillers: false), "cancella.")
    }

    func testFillerRemovalCleansItalianAndEnglishFillersAndCapitalizesStarts() {
        XCTAssertEqual(processText("ehm", verbalCommands: true, removeFillers: true), "")
        XCTAssertEqual(processText("Uhm...", verbalCommands: true, removeFillers: true), "")
        XCTAssertEqual(processText("ehm ciao a tutti", verbalCommands: true, removeFillers: true), "Ciao a tutti")
        XCTAssertEqual(processText("Uhm, possiamo iniziare", verbalCommands: true, removeFillers: true), "Possiamo iniziare")
        XCTAssertEqual(
            processText("Prima frase. Ehm, seconda frase.", verbalCommands: true, removeFillers: true),
            "Prima frase. Seconda frase."
        )
        XCTAssertEqual(
            processText("Vorrei, ehm, partire domani", verbalCommands: true, removeFillers: true),
            "Vorrei partire domani"
        )
        XCTAssertEqual(
            processText("Andiamo adesso, uhm", verbalCommands: true, removeFillers: true),
            "Andiamo adesso"
        )
        XCTAssertEqual(
            processText("Umberto usa um per test", verbalCommands: true, removeFillers: true),
            "Umberto usa per test"
        )
        XCTAssertEqual(
            processText("ehm ciao", verbalCommands: true, removeFillers: false),
            "ehm ciao"
        )
    }

    func testVerbalCommandGuardsPreserveNaturalItalianPhrases() {
        let natural = [
            "non cambiare una virgola",
            "ho due punti di vista diversi",
            "è a capo del progetto",
            "ripartiamo da capo domani",
            "mancano due punti per vincere",
        ]
        for phrase in natural {
            XCTAssertEqual(processText(phrase, verbalCommands: true, removeFillers: false), phrase, phrase)
        }
        XCTAssertEqual(
            processText("nota due punti importante", verbalCommands: true, removeFillers: false),
            "nota: importante"
        )
        XCTAssertEqual(
            processText("prima riga a capo seconda riga", verbalCommands: true, removeFillers: false),
            "prima riga\nseconda riga"
        )
    }

    func testMultilingualFillersAndVerbalCommandsAcrossSixLanguages() {
        // French & German fillers + Unicode capitalization
        XCTAssertEqual(processText("euh bonjour à tous", verbalCommands: true, removeFillers: true), "Bonjour à tous")
        XCTAssertEqual(processText("Euh, étape suivante", verbalCommands: true, removeFillers: true), "Étape suivante")
        XCTAssertEqual(processText("Ähm, übermorgen geht es los", verbalCommands: true, removeFillers: true), "Übermorgen geht es los")
        XCTAssertEqual(processText("Das ist, ähm, gut", verbalCommands: true, removeFillers: true), "Das ist gut")

        // Spanish verbal commands & natural phrase guard
        XCTAssertEqual(processText("borra eso.", verbalCommands: true, removeFillers: false), DELETE_SENTINEL)
        XCTAssertEqual(
            processText("hola nueva línea qué tal signo de interrogación", verbalCommands: true, removeFillers: false),
            "hola\nqué tal?"
        )
        XCTAssertEqual(
            processText("tengo dos puntos de vista distintos", verbalCommands: true, removeFillers: false),
            "tengo dos puntos de vista distintos"
        )
        XCTAssertEqual(
            processText("nota dos puntos importante", verbalCommands: true, removeFillers: false),
            "nota: importante"
        )

        // German verbal commands & guard
        XCTAssertEqual(processText("lösch das!", verbalCommands: true, removeFillers: false), DELETE_SENTINEL)
        XCTAssertEqual(
            processText("hallo komma welt fragezeichen", verbalCommands: true, removeFillers: false),
            "hallo, welt?"
        )
        XCTAssertEqual(
            processText("ohne komma bitte", verbalCommands: true, removeFillers: false),
            "ohne komma bitte"
        )

        // Chinese verbal commands (CJK punctuation & standalone delete)
        XCTAssertEqual(processText("删除刚才。", verbalCommands: true, removeFillers: false), DELETE_SENTINEL)
        XCTAssertEqual(
            processText("你好换行谢谢问号", verbalCommands: true, removeFillers: false),
            "你好\n谢谢?"
        )
        XCTAssertEqual(
            processText("第一段新段落第二段句号", verbalCommands: true, removeFillers: false),
            "第一段\n\n第二段."
        )
    }

    func testStutterCleanupAndSixLanguageSnippetVoiceTriggers() throws {
        // False-start aborted fragment & repeated function word cleanup
        XCTAssertEqual(
            stripSpeechStutters("di orecchini fammi un pd fammi un html"),
            "di orecchini fammi un html"
        )
        XCTAssertEqual(
            stripSpeechStutters("send an em send an email"),
            "send an email"
        )
        XCTAssertEqual(
            processText("in in poco tempo", verbalCommands: true, removeFillers: true),
            "in poco tempo"
        )
        // Guard against rewriting legitimate phrases
        XCTAssertEqual(stripSpeechStutters("giorno dopo giorno lavoriamo"), "giorno dopo giorno lavoriamo")
        XCTAssertEqual(stripSpeechStutters("We had had enough"), "We had had enough")

        // 6-language voice snippet expansion triggers
        let tmpDir = FileManager.default.temporaryDirectory.appendingPathComponent("FlowSnippetTests-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }
        let store = try XCTUnwrap(HistoryDB(path: tmpDir.appendingPathComponent("flow.sqlite").path))
        store.upsertSnippet(phrase: "mail", replacement: "shaun@example.com")

        for trigger in [
            "insert snippet mail",
            "inserisci snippet mail",
            "insertar fragmento mail",
            "insérer raccourci mail",
            "textbaustein mail",
            "插入短语 mail",
            "插入短语mail",
        ] {
            let (expanded, count) = applySnippets(trigger, store: store, enabled: true)
            XCTAssertEqual(expanded, "shaun@example.com", trigger)
            XCTAssertEqual(count, 1, trigger)
        }
    }
}
