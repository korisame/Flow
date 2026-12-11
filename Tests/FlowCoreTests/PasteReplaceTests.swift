import XCTest
import AppKit
@testable import FlowCore

private final class FakeReplaceField {
    enum SelectionBehavior {
        case normal
        case ignoreNonEmpty
        case corruptAndFailCollapse
    }

    var text: String
    var caret: CFRange
    var pid: pid_t? = 4242
    var selectionBehavior: SelectionBehavior = .normal
    var dropCaretToZeroOnPaste = false
    var selectionTextSupported = true
    var setSelectionCalls: [CFRange] = []
    var backspacesSent = 0
    var pastedStrings: [String] = []
    let board: NSPasteboard

    init(text: String, caretLocation: Int, board: NSPasteboard) {
        self.text = text
        self.caret = CFRange(location: caretLocation, length: 0)
        self.board = board
    }

    func access() -> ReplaceAccess {
        ReplaceAccess(
            focusedPid: { [weak self] in self?.pid },
            readValue: { [weak self] in self?.text },
            readSelectedRange: { [weak self] in self?.caret },
            readSelectedText: { [weak self] in
                guard let self, self.selectionTextSupported else { return nil }
                let utf16 = self.text.utf16
                guard self.caret.location >= 0,
                      self.caret.length >= 0,
                      self.caret.location + self.caret.length <= utf16.count else {
                    return nil
                }
                let startIdx = utf16.index(utf16.startIndex, offsetBy: self.caret.location)
                let endIdx = utf16.index(startIdx, offsetBy: self.caret.length)
                guard let start = String.Index(startIdx, within: self.text),
                      let end = String.Index(endIdx, within: self.text) else {
                    return nil
                }
                return String(self.text[start..<end])
            },
            setSelectedRange: { [weak self] range in
                guard let self else { return false }
                self.setSelectionCalls.append(range)
                switch self.selectionBehavior {
                case .normal:
                    self.caret = range
                    return true
                case .ignoreNonEmpty:
                    if range.length > 0 {
                        return true
                    }
                    self.caret = range
                    return true
                case .corruptAndFailCollapse:
                    if range.length > 0 {
                        self.caret = CFRange(location: 0, length: min(2, self.text.utf16.count))
                        return true
                    }
                    return false
                }
            },
            sendBackspaces: { [weak self] count in
                guard let self else { return }
                self.backspacesSent += count
                for _ in 0..<count {
                    let utf16 = self.text.utf16
                    if self.caret.length > 0,
                       self.caret.location + self.caret.length <= utf16.count {
                        let startIdx = utf16.index(utf16.startIndex, offsetBy: self.caret.location)
                        let endIdx = utf16.index(startIdx, offsetBy: self.caret.length)
                        if let start = String.Index(startIdx, within: self.text),
                           let end = String.Index(endIdx, within: self.text) {
                            self.text.removeSubrange(start..<end)
                            self.caret = CFRange(location: self.caret.location, length: 0)
                            continue
                        }
                    }
                    guard self.caret.location > 0,
                          self.caret.location <= utf16.count else { continue }
                    let idx = utf16.index(utf16.startIndex, offsetBy: self.caret.location)
                    guard let caretPos = String.Index(idx, within: self.text),
                          caretPos > self.text.startIndex else { continue }
                    let prev = self.text.index(before: caretPos)
                    let removedUTF16 = self.text[prev..<caretPos].utf16.count
                    self.text.remove(at: prev)
                    self.caret = CFRange(location: self.caret.location - removedUTF16, length: 0)
                }
            },
            postPaste: { [weak self] _ in
                guard let self else { return }
                let clip = self.board.string(forType: .string) ?? ""
                self.pastedStrings.append(clip)
                let utf16 = self.text.utf16
                let startOffset = max(0, min(self.caret.location, utf16.count))
                let endOffset = max(startOffset, min(startOffset + self.caret.length, utf16.count))
                let startIdx = utf16.index(utf16.startIndex, offsetBy: startOffset)
                let endIdx = utf16.index(utf16.startIndex, offsetBy: endOffset)
                guard let start = String.Index(startIdx, within: self.text),
                      let end = String.Index(endIdx, within: self.text) else { return }
                self.text.replaceSubrange(start..<end, with: clip)
                if self.dropCaretToZeroOnPaste {
                    self.caret = CFRange(location: 0, length: 0)
                } else {
                    self.caret = CFRange(location: startOffset + clip.utf16.count, length: 0)
                }
            },
            sleep: { _ in }
        )
    }
}

final class PasteReplaceTests: XCTestCase {
    private func makeTestBoard() -> NSPasteboard {
        NSPasteboard(name: .init("flow-replace-test-" + UUID().uuidString))
    }

    func testPathA1ReplacesOnlyDifferingTailWithSinglePaste() {
        let board = makeTestBoard()
        defer { board.releaseGlobally() }
        let field = FakeReplaceField(text: "Ciao. tutto bene ro\n", caretLocation: 19, board: board)
        let paster = Paster(pasteboard: board, replaceAccess: field.access())

        let outcome = paster.replaceDraft("tutto bene ro", with: "tutto bene so!", expectedPid: 4242)

        XCTAssertEqual(outcome, .replaced)
        XCTAssertEqual(field.text, "Ciao. tutto bene so!\n")
        XCTAssertEqual(field.backspacesSent, 0)
        XCTAssertEqual(field.pastedStrings, ["so!"])
        XCTAssertEqual(field.setSelectionCalls.first?.location, 17)
        XCTAssertEqual(field.setSelectionCalls.first?.length, 2)
        XCTAssertEqual(field.caret.location, 20)
        XCTAssertEqual(field.caret.length, 0)
    }

    func testPathA0PureAppendPastesOnlySuffixWithoutBackspaces() {
        let board = makeTestBoard()
        defer { board.releaseGlobally() }
        let field = FakeReplaceField(text: "ciao mondo", caretLocation: 10, board: board)
        let paster = Paster(pasteboard: board, replaceAccess: field.access())

        let outcome = paster.replaceDraft("ciao mondo", with: "ciao mondo!", expectedPid: 4242)

        XCTAssertEqual(outcome, .replaced)
        XCTAssertEqual(field.text, "ciao mondo!")
        XCTAssertEqual(field.backspacesSent, 0)
        XCTAssertEqual(field.pastedStrings, ["!"])
        XCTAssertTrue(field.setSelectionCalls.isEmpty)
        XCTAssertEqual(field.caret.location, 11)
        XCTAssertEqual(field.caret.length, 0)
    }

    func testPathA1PureDeleteSelectsTailAndSendsSingleBackspace() {
        let board = makeTestBoard()
        defer { board.releaseGlobally() }
        let field = FakeReplaceField(text: "ciao mondo!", caretLocation: 11, board: board)
        let paster = Paster(pasteboard: board, replaceAccess: field.access())

        let outcome = paster.replaceDraft("ciao mondo!", with: "ciao mondo", expectedPid: 4242)

        XCTAssertEqual(outcome, .replaced)
        XCTAssertEqual(field.text, "ciao mondo")
        XCTAssertEqual(field.backspacesSent, 1)
        XCTAssertTrue(field.pastedStrings.isEmpty)
        XCTAssertEqual(field.setSelectionCalls.first?.location, 10)
        XCTAssertEqual(field.setSelectionCalls.first?.length, 1)
        XCTAssertEqual(field.caret.location, 10)
    }

    func testFallsBackToPathBWhenElectronIgnoresAXSelection() {
        let board = makeTestBoard()
        defer { board.releaseGlobally() }
        let field = FakeReplaceField(text: "ciao monro\n", caretLocation: 10, board: board)
        field.selectionBehavior = .ignoreNonEmpty
        let paster = Paster(pasteboard: board, replaceAccess: field.access())

        let outcome = paster.replaceDraft("ciao monro", with: "ciao mondo!", expectedPid: 4242)

        XCTAssertEqual(outcome, .replaced)
        XCTAssertEqual(field.text, "ciao mondo!\n")
        XCTAssertEqual(field.backspacesSent, 2)
        XCTAssertEqual(field.pastedStrings, ["do!"])
        XCTAssertEqual(field.caret.location, 11)
        XCTAssertEqual(field.caret.length, 0)
    }

    func testWrongSelectionAndFailedCollapseReturnsCaretMovedWithoutBackspaces() {
        let board = makeTestBoard()
        defer { board.releaseGlobally() }
        let field = FakeReplaceField(text: "ciao monro", caretLocation: 10, board: board)
        field.selectionBehavior = .corruptAndFailCollapse
        let paster = Paster(pasteboard: board, replaceAccess: field.access())

        let outcome = paster.replaceDraft("ciao monro", with: "ciao mondo", expectedPid: 4242)

        XCTAssertEqual(outcome, .caretMoved)
        XCTAssertEqual(field.text, "ciao monro")
        XCTAssertEqual(field.backspacesSent, 0)
        XCTAssertTrue(field.pastedStrings.isEmpty)
    }

    func testAllowBackspacesFalseSkipsPathBWithoutDeleting() {
        let board = makeTestBoard()
        defer { board.releaseGlobally() }
        let field = FakeReplaceField(text: "ciao monro", caretLocation: 10, board: board)
        field.selectionBehavior = .ignoreNonEmpty
        let paster = Paster(pasteboard: board, replaceAccess: field.access())

        let outcome = paster.replaceDraft(
            "ciao monro",
            with: "ciao mondo",
            expectedPid: 4242,
            allowBackspaces: false
        )

        XCTAssertEqual(outcome, .caretMoved)
        XCTAssertEqual(field.text, "ciao monro")
        XCTAssertEqual(field.backspacesSent, 0)
        XCTAssertTrue(field.pastedStrings.isEmpty)
    }

    func testLongDiffTailReturnsTooLongToRetypeInPathB() {
        let board = makeTestBoard()
        defer { board.releaseGlobally() }
        let longDraft = "a" + String(repeating: "b", count: 305)
        let longFinal = "A" + String(repeating: "b", count: 305)
        let field = FakeReplaceField(text: longDraft, caretLocation: longDraft.utf16.count, board: board)
        field.selectionBehavior = .ignoreNonEmpty
        let paster = Paster(pasteboard: board, replaceAccess: field.access())

        let outcome = paster.replaceDraft(longDraft, with: longFinal, expectedPid: 4242)

        XCTAssertEqual(outcome, .tooLongToRetype)
        XCTAssertEqual(field.text, longDraft)
        XCTAssertEqual(field.backspacesSent, 0)
        XCTAssertTrue(field.pastedStrings.isEmpty)
    }

    func testPostPasteCaretDropToZeroIsRecoveredSoBurstContinuesStaysAccurate() {
        let board = makeTestBoard()
        defer { board.releaseGlobally() }
        let field = FakeReplaceField(text: "scusa, giusto\n", caretLocation: 13, board: board)
        field.dropCaretToZeroOnPaste = true
        let paster = Paster(pasteboard: board, replaceAccess: field.access())

        let outcome = paster.replaceDraft("scusa, giusto", with: "Scusa, giusto.", expectedPid: 4242)

        XCTAssertEqual(outcome, .replaced)
        XCTAssertEqual(field.text, "Scusa, giusto.\n")
        XCTAssertEqual(field.caret.location, 14)
        XCTAssertEqual(field.caret.length, 0)
        XCTAssertTrue(paster.focusedTextEndsWith("Scusa, giusto."))
    }

    func testFocusedTextEndsWithRejectsCaretAtZeroAndAcceptsTrailingNewline() {
        let board = makeTestBoard()
        defer { board.releaseGlobally() }
        let field = FakeReplaceField(text: "Prima frase.\n", caretLocation: 0, board: board)
        let paster = Paster(pasteboard: board, replaceAccess: field.access())

        XCTAssertFalse(paster.focusedTextEndsWith("Prima frase."))

        field.caret = CFRange(location: 12, length: 0)
        XCTAssertTrue(paster.focusedTextEndsWith("Prima frase."))

        field.caret = CFRange(location: 4, length: 0)
        XCTAssertFalse(paster.focusedTextEndsWith("Prima frase."))
    }
}
