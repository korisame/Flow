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
}
