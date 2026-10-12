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
}
