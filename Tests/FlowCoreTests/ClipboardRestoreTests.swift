import XCTest
import AppKit
@testable import FlowCore

final class ClipboardRestoreTests: XCTestCase {
    func testRestoresOriginalTextAfterUnchangedFlowPaste() {
        let board = NSPasteboard(name: .init("flow-test-" + UUID().uuidString))
        defer { board.releaseGlobally() }
        board.setString("original", forType: .string)
        let paster = Paster(pasteboard: board)
        paster.saveClipboard(); paster.writeClipboard("dictation")
        paster.restoreClipboardIfUnchanged()
        XCTAssertEqual(board.string(forType: .string), "original")
    }

    func testDoesNotOverwriteNewUserCopy() {
        let board = NSPasteboard(name: .init("flow-test-" + UUID().uuidString))
        defer { board.releaseGlobally() }
        board.setString("original", forType: .string)
        let paster = Paster(pasteboard: board)
        paster.saveClipboard(); paster.writeClipboard("dictation")
        board.clearContents(); board.setString("new user copy", forType: .string)
        paster.restoreClipboardIfUnchanged()
        XCTAssertEqual(board.string(forType: .string), "new user copy")
    }

    func testPreservesNonTextAndMultipleClipboardItems() {
        let board = NSPasteboard(name: .init("flow-test-" + UUID().uuidString))
        defer { board.releaseGlobally() }
        let image = NSPasteboardItem(); let bytes = Data([0, 1, 2, 3, 255])
        image.setData(bytes, forType: .png)
        let file = NSPasteboardItem(); file.setString("file:///tmp/example.png", forType: .fileURL)
        board.writeObjects([image, file])
        let paster = Paster(pasteboard: board)
        paster.saveClipboard(); paster.writeClipboard("dictation")
        paster.restoreClipboardIfUnchanged()
        XCTAssertEqual(board.pasteboardItems?.count, 2)
        XCTAssertEqual(board.pasteboardItems?.first?.data(forType: .png), bytes)
        XCTAssertEqual(board.pasteboardItems?.last?.string(forType: .fileURL), "file:///tmp/example.png")
    }

    func testNewCopyBetweenFragmentsBecomesTheRestoredClipboard() {
        let board = NSPasteboard(name: .init("flow-test-" + UUID().uuidString))
        defer { board.releaseGlobally() }
        board.setString("original", forType: .string)
        let paster = Paster(pasteboard: board)
        paster.saveClipboard(); paster.writeClipboard("first fragment")
        board.clearContents(); board.setString("new user copy", forType: .string)
        paster.saveClipboard(); paster.writeClipboard("second fragment")
        paster.restoreClipboardIfUnchanged()
        XCTAssertEqual(board.string(forType: .string), "new user copy")
    }
}
