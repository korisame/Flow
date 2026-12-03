import XCTest
import AppKit
@testable import FlowCore

final class PasteLatencyTests: XCTestCase {
    private let transcript = "Non inviare 125,50 euro a Shaun. Codice AB-42. 👋"

    private func exercise(delay: Double?, verify: Bool = true,
                          role: String = "AXTextArea") -> (PasteResult, Double, Int, String?) {
        let board = NSPasteboard(name: .init("flow-latency-test-" + UUID().uuidString))
        defer { board.releaseGlobally() }
        board.setString("original clipboard", forType: .string)
        var clock = 0.0
        var sent = 0
        let access = PasteAccess(focusedInfo: {
            let landed = sent > 0 && delay.map { clock >= $0 } == true
            return (role, landed ? "prefix " + self.transcript : "prefix ")
        }, focusedPid: { 42 }, sendPaste: {
            // The text must already be available when the paste command fires.
            XCTAssertEqual(board.string(forType: .string), self.transcript)
            sent += 1
        }, now: { clock }, sleep: { clock += $0 })
        let paster = Paster(pasteboard: board, access: access)
        paster.verifyPaste = verify
        let result = paster.paste(transcript)
        let staged = board.string(forType: .string)
        paster.restoreClipboardIfUnchanged()
        if result.ok != false {
            XCTAssertEqual(board.string(forType: .string), "original clipboard")
        } else {
            XCTAssertEqual(board.string(forType: .string), transcript)
        }
        return (result, clock, sent, staged)
    }

    func testImmediatelyVisiblePasteHasNoMandatoryDelay() {
        let (result, elapsed, sent, staged) = exercise(delay: 0)
        XCTAssertEqual(result.ok, true)
        XCTAssertEqual(result.method, "ax-text-match")
        XCTAssertEqual(result.targetPid, 42)
        XCTAssertEqual(elapsed, 0)
        XCTAssertEqual(result.pasteS, 0)
        XCTAssertEqual(result.dispatchedAt, 0)
        XCTAssertEqual(result.confirmedAt, 0)
        XCTAssertEqual(sent, 1)
        XCTAssertEqual(staged, transcript)
    }

    func testEarlyConfirmationDoesNotPayOld180msFloor() {
        let (result, elapsed, sent, _) = exercise(delay: 0.04)
        XCTAssertEqual(result.ok, true)
        XCTAssertEqual(elapsed, 0.04, accuracy: 0.001)
        XCTAssertEqual(sent, 1)
    }

    func testSlowComposerStillConfirmedWithoutResending() {
        let (result, elapsed, sent, _) = exercise(delay: 1.30)
        XCTAssertEqual(result.ok, true)
        XCTAssertEqual(elapsed, 1.32, accuracy: 0.001)
        XCTAssertEqual(sent, 1)
    }

    func testMissingTextRetainsFullVerificationBudgetAndRecoveryCopy() {
        let (result, elapsed, sent, _) = exercise(delay: nil)
        XCTAssertEqual(result.ok, false)
        XCTAssertEqual(result.method, "ax-text-missing")
        XCTAssertEqual(result.dispatchedAt, 0)
        XCTAssertNil(result.confirmedAt)
        XCTAssertEqual(elapsed, 1.32, accuracy: 0.001)
        XCTAssertEqual(sent, 1)
    }

    func testDisabledVerificationDoesNotWaitOrClaimSuccess() {
        let (result, elapsed, sent, _) = exercise(delay: nil, verify: false)
        XCTAssertNil(result.ok)
        XCTAssertEqual(result.dispatchedAt, 0)
        XCTAssertNil(result.confirmedAt)
        XCTAssertEqual(elapsed, 0)
        XCTAssertEqual(sent, 1)
    }

    func testMenuTargetDoesNotReceivePaste() {
        let (result, elapsed, sent, _) = exercise(delay: nil, role: "AXMenuItem")
        XCTAssertEqual(result.ok, false)
        XCTAssertEqual(result.method, "target-not-editable")
        XCTAssertNil(result.dispatchedAt)
        XCTAssertNil(result.confirmedAt)
        XCTAssertEqual(elapsed, 0)
        XCTAssertEqual(sent, 0)
    }

    func testRepeatedTextCannotConfirmOldValueBeforePasteIsConsumed() {
        let board = NSPasteboard(name: .init("flow-repeat-test-" + UUID().uuidString))
        defer { board.releaseGlobally() }
        var clock = 0.0
        var sent = false
        let access = PasteAccess(focusedInfo: {
            let text = sent && clock >= 0.04 ? self.transcript + " " + self.transcript : self.transcript
            return ("AXTextArea", text)
        }, focusedPid: { 42 }, sendPaste: { sent = true },
           now: { clock }, sleep: { clock += $0 })
        let paster = Paster(pasteboard: board, access: access)
        XCTAssertEqual(paster.paste(transcript).ok, true)
        XCTAssertEqual(clock, 0.04, accuracy: 0.001)
    }

    func testIdenticalReplacementKeepsPreviousSettleBudget() {
        let board = NSPasteboard(name: .init("flow-identical-test-" + UUID().uuidString))
        defer { board.releaseGlobally() }
        var clock = 0.0
        let access = PasteAccess(focusedInfo: { ("AXTextArea", self.transcript) },
                                 focusedPid: { 42 }, sendPaste: {},
                                 now: { clock }, sleep: { clock += $0 })
        let paster = Paster(pasteboard: board, access: access)
        XCTAssertEqual(paster.paste(transcript).ok, true)
        XCTAssertEqual(clock, 0.12, accuracy: 0.001)
    }

    func testCharCountDeltaConfirmsElectronStyleTargetsWithoutAXValue() {
        let board = NSPasteboard(name: .init("flow-charcount-test-" + UUID().uuidString))
        defer { board.releaseGlobally() }
        var clock = 0.0
        var sent = false
        let access = PasteAccess(
            focusedSnapshot: {
                FocusedSnapshot(
                    pid: 88,
                    role: "AXTextArea",
                    text: nil,
                    charCount: sent && clock >= 0.04 ? 100 + self.transcript.count : 100,
                    selectedRange: nil
                )
            },
            sendPaste: { sent = true },
            now: { clock },
            sleep: { clock += $0 }
        )
        let paster = Paster(pasteboard: board, access: access)
        let result = paster.paste(transcript)
        XCTAssertEqual(result.ok, true)
        XCTAssertEqual(result.method, "ax-char-count-delta")
        XCTAssertEqual(result.targetPid, 88)
        XCTAssertEqual(clock, 0.04, accuracy: 0.001)
    }

    func testSelectedRangeDeltaConfirmsWhenTextAndCharCountUnavailable() {
        let board = NSPasteboard(name: .init("flow-range-test-" + UUID().uuidString))
        defer { board.releaseGlobally() }
        var clock = 0.0
        var sent = false
        let access = PasteAccess(
            focusedSnapshot: {
                FocusedSnapshot(
                    pid: 99,
                    role: "AXTextField",
                    text: nil,
                    charCount: nil,
                    selectedRange: CFRange(
                        location: sent && clock >= 0.02 ? 10 + self.transcript.count : 10,
                        length: 0
                    )
                )
            },
            sendPaste: { sent = true },
            now: { clock },
            sleep: { clock += $0 }
        )
        let paster = Paster(pasteboard: board, access: access)
        let result = paster.paste(transcript)
        XCTAssertEqual(result.ok, true)
        XCTAssertEqual(result.method, "ax-char-count-delta")
        XCTAssertEqual(result.targetPid, 99)
        XCTAssertEqual(clock, 0.02, accuracy: 0.001)
    }
}
