import XCTest
import AppKit
@testable import FlowCore

private final class FakeReplaceField {
    enum SelectionBehavior {
        case normal
        case rejectSetSelection
        case asyncSelection(delayReads: Int)
        case unverifiedSelectionWithDelayedApply(delayReads: Int, cancelDelay: Int)
        case corruptAndFailCollapse
    }

    var text: String
    var caret: CFRange
    var pid: pid_t? = 4242
    var isSelectedRangeSettable = true
    var selectionBehavior: SelectionBehavior = .normal
    var dropCaretToZeroOnPaste = false
    var selectionTextSupported = true
    var replaceSpacesWithNBSPInSelectedText = false
    var setSelectionCalls: [CFRange] = []
    var backspacesSent = 0
    var pastedStrings: [String] = []
    let board: NSPasteboard

    private var readCount = 0
    private var pendingSelections: [(range: CFRange, applyAtRead: Int)] = []

    init(text: String, caretLocation: Int, board: NSPasteboard) {
        self.text = text
        self.caret = CFRange(location: caretLocation, length: 0)
        self.board = board
    }

    func flushPendingReads(_ count: Int = 1) {
        for _ in 0..<count {
            readCount += 1
            while let first = pendingSelections.first, readCount >= first.applyAtRead {
                caret = first.range
                pendingSelections.removeFirst()
            }
        }
    }

    func access() -> ReplaceAccess {
        ReplaceAccess(
            focusedPid: { [weak self] in self?.pid },
            isSelectedRangeSettable: { [weak self] in self?.isSelectedRangeSettable ?? false },
            readValue: { [weak self] in self?.text },
            readSelectedRange: { [weak self] in
                guard let self else { return nil }
                self.flushPendingReads(1)
                return self.caret
            },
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
                let rawSelected = String(self.text[start..<end])
                if self.replaceSpacesWithNBSPInSelectedText {
                    return rawSelected.replacingOccurrences(of: " ", with: "\u{00A0}")
                }
                return rawSelected
            },
            setSelectedRange: { [weak self] range in
                guard let self else { return false }
                self.setSelectionCalls.append(range)
                switch self.selectionBehavior {
                case .normal:
                    self.caret = range
                    return true
                case .rejectSetSelection:
                    return false
                case .asyncSelection(let delayReads):
                    let base = max(self.pendingSelections.last?.applyAtRead ?? self.readCount, self.readCount)
                    self.pendingSelections.append((range: range, applyAtRead: base + max(1, delayReads)))
                    return true
                case .unverifiedSelectionWithDelayedApply(let delayReads, let cancelDelay):
                    if range.length > 0 {
                        let base = max(self.pendingSelections.last?.applyAtRead ?? self.readCount, self.readCount)
                        self.pendingSelections.append((range: range, applyAtRead: base + max(1, delayReads)))
                    } else {
                        let base = max(self.pendingSelections.last?.applyAtRead ?? self.readCount, self.readCount)
                        self.pendingSelections.append((range: range, applyAtRead: base + max(1, cancelDelay)))
                    }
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

    func testPathA1WaitsForAsyncElectronSelectionAndReplacesWithSinglePaste() {
        let board = makeTestBoard()
        defer { board.releaseGlobally() }
        let prefix = String(repeating: "codex ", count: 38)
        let longTailDraft = "parte da correggere " + String(repeating: "abcde ", count: 105)
        let longTailFinal = "Parte da correggere " + String(repeating: "abcde ", count: 105)
        let fullText = prefix + longTailDraft
        let field = FakeReplaceField(text: fullText, caretLocation: fullText.utf16.count, board: board)
        field.selectionBehavior = .asyncSelection(delayReads: 3)
        let paster = Paster(pasteboard: board, replaceAccess: field.access())

        let outcome = paster.replaceDraft(longTailDraft, with: longTailFinal, expectedPid: 4242)

        XCTAssertEqual(outcome, .replaced)
        XCTAssertEqual(field.backspacesSent, 0)
        XCTAssertEqual(field.pastedStrings, [longTailFinal])
        XCTAssertEqual(field.text, prefix + longTailFinal)
        XCTAssertEqual(field.caret.location, (prefix + longTailFinal).utf16.count)
        XCTAssertEqual(field.caret.length, 0)
    }

    func testAsyncSelectionUnverifiedCancelsUnconditionallyAndNeverRunsBackspaces() {
        let board = makeTestBoard()
        defer { board.releaseGlobally() }
        board.setString("keep-me", forType: .string)
        let field = FakeReplaceField(text: "ciao monro\n", caretLocation: 10, board: board)
        field.selectionBehavior = .asyncSelection(delayReads: 20)
        let paster = Paster(pasteboard: board, replaceAccess: field.access())

        let outcome = paster.replaceDraft("ciao monro", with: "ciao mondo!", expectedPid: 4242)

        XCTAssertEqual(outcome, .caretMoved)
        XCTAssertEqual(field.backspacesSent, 0)
        XCTAssertTrue(field.pastedStrings.isEmpty)
        XCTAssertEqual(field.text, "ciao monro\n")
        XCTAssertEqual(field.setSelectionCalls.last?.location, 10)
        XCTAssertEqual(field.setSelectionCalls.last?.length, 0)
        XCTAssertEqual(field.caret.location, 10)
        XCTAssertEqual(field.caret.length, 0)
        XCTAssertEqual(board.string(forType: .string), "keep-me")
    }

    func testDelayedSelectionSurfacingDuringCancelIsReCancelled() {
        let board = makeTestBoard()
        defer { board.releaseGlobally() }
        board.setString("keep-me", forType: .string)
        let field = FakeReplaceField(text: "Nell'ultimo dettato scusa mondo\n", caretLocation: 31, board: board)
        // Match read = 1, 11 verify attempts = reads 2..12, diag read = 13 -> surfaces at read 15 (cancel attempt 1).
        field.selectionBehavior = .unverifiedSelectionWithDelayedApply(delayReads: 14, cancelDelay: 2)
        let paster = Paster(pasteboard: board, replaceAccess: field.access())

        let outcome = paster.replaceDraft(
            "scusa mondo",
            with: "Scusa mondo.",
            expectedPid: 4242
        )

        XCTAssertEqual(outcome, .caretMoved)
        XCTAssertEqual(field.backspacesSent, 0)
        XCTAssertTrue(field.pastedStrings.isEmpty)
        XCTAssertEqual(field.text, "Nell'ultimo dettato scusa mondo\n")
        XCTAssertGreaterThanOrEqual(
            field.setSelectionCalls.filter { $0.location == 31 && $0.length == 0 }.count,
            2
        )
        XCTAssertEqual(field.caret.location, 31)
        XCTAssertEqual(field.caret.length, 0)
        field.flushPendingReads(10)
        XCTAssertEqual(field.caret.location, 31)
        XCTAssertEqual(field.caret.length, 0)
        XCTAssertEqual(board.string(forType: .string), "keep-me")
    }

    func testFallsBackToPathBWhenAXSelectionNotSettableOrRejected() {
        for useNotSettable in [true, false] {
            let board = makeTestBoard()
            defer { board.releaseGlobally() }
            let field = FakeReplaceField(text: "ciao monro\n", caretLocation: 10, board: board)
            if useNotSettable {
                field.isSelectedRangeSettable = false
            } else {
                field.selectionBehavior = .rejectSetSelection
            }
            let paster = Paster(pasteboard: board, replaceAccess: field.access())

            let outcome = paster.replaceDraft("ciao monro", with: "ciao mondo!", expectedPid: 4242)

            XCTAssertEqual(outcome, .replaced)
            XCTAssertEqual(field.text, "ciao mondo!\n")
            XCTAssertEqual(field.backspacesSent, 2)
            XCTAssertEqual(field.pastedStrings, ["do!"])
            XCTAssertEqual(field.caret.location, 11)
            XCTAssertEqual(field.caret.length, 0)
        }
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
        board.setString("orig-clip", forType: .string)
        let field = FakeReplaceField(text: "ciao monro", caretLocation: 10, board: board)
        field.isSelectedRangeSettable = false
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
        XCTAssertEqual(board.string(forType: .string), "orig-clip")
    }

    func testLongDiffTailReturnsTooLongToRetypeInPathB() {
        let board = makeTestBoard()
        defer { board.releaseGlobally() }
        board.setString("orig-clip", forType: .string)
        let longDraft = "a" + String(repeating: "b", count: 305)
        let longFinal = "A" + String(repeating: "b", count: 305)
        let field = FakeReplaceField(text: longDraft, caretLocation: longDraft.utf16.count, board: board)
        field.isSelectedRangeSettable = false
        let paster = Paster(pasteboard: board, replaceAccess: field.access())

        let outcome = paster.replaceDraft(longDraft, with: longFinal, expectedPid: 4242)

        XCTAssertEqual(outcome, .tooLongToRetype)
        XCTAssertEqual(field.text, longDraft)
        XCTAssertEqual(field.backspacesSent, 0)
        XCTAssertTrue(field.pastedStrings.isEmpty)
        XCTAssertEqual(board.string(forType: .string), "orig-clip")
    }

    func testPureDeleteWithAllowBackspacesFalseDoesNotTouchSelection() {
        let board = makeTestBoard()
        defer { board.releaseGlobally() }
        let field = FakeReplaceField(text: "ciao mondo!", caretLocation: 11, board: board)
        let paster = Paster(pasteboard: board, replaceAccess: field.access())

        let outcome = paster.replaceDraft(
            "ciao mondo!",
            with: "ciao mondo",
            expectedPid: 4242,
            allowBackspaces: false
        )

        XCTAssertEqual(outcome, .caretMoved)
        XCTAssertTrue(field.setSelectionCalls.isEmpty)
        XCTAssertEqual(field.backspacesSent, 0)
        XCTAssertEqual(field.text, "ciao mondo!")
    }

    func testPathA1NormalizesNBSPInSelectedTextVerification() {
        let board = makeTestBoard()
        defer { board.releaseGlobally() }
        let field = FakeReplaceField(text: "Ciao ro\u{00A0}bene", caretLocation: 12, board: board)
        field.replaceSpacesWithNBSPInSelectedText = true
        let paster = Paster(pasteboard: board, replaceAccess: field.access())

        let outcome = paster.replaceDraft("ro bene", with: "so bene", expectedPid: 4242)

        XCTAssertEqual(outcome, .replaced)
        XCTAssertEqual(field.text, "Ciao so bene")
        XCTAssertEqual(field.backspacesSent, 0)
        XCTAssertEqual(field.pastedStrings, ["so bene"])
    }

    func testPathA0AsyncCaretMoveBeforeTrailingNewline() {
        let board = makeTestBoard()
        defer { board.releaseGlobally() }
        let field = FakeReplaceField(text: "ciao mondo\n", caretLocation: 11, board: board)
        field.selectionBehavior = .asyncSelection(delayReads: 2)
        let paster = Paster(pasteboard: board, replaceAccess: field.access())

        let outcome = paster.replaceDraft("ciao mondo", with: "ciao mondo!", expectedPid: 4242)

        XCTAssertEqual(outcome, .replaced)
        XCTAssertEqual(field.text, "ciao mondo!\n")
        XCTAssertEqual(field.backspacesSent, 0)
        XCTAssertEqual(field.pastedStrings, ["!"])
        XCTAssertEqual(field.caret.location, 11)
        XCTAssertEqual(field.caret.length, 0)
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
