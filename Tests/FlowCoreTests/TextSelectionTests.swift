import XCTest
@testable import FlowCore

final class TextSelectionTests: XCTestCase {
    func testCaretEndUsesUTF16ForEmojiAndCombiningMarks() {
        for text in ["ciao 🐈", "cafe\u{301}", "famiglia 👨‍👩‍👧‍👦"] {
            XCTAssertTrue(FlowTextSelection.isCaretAtEnd(CFRange(location: text.utf16.count, length: 0), of: text))
            XCTAssertFalse(FlowTextSelection.isCaretAtEnd(CFRange(location: text.count, length: 0), of: text))
        }
    }

    func testMovedSelectedAndUnavailableCaretsCannotTriggerRewrite() {
        XCTAssertFalse(FlowTextSelection.isCaretAtEnd(CFRange(location: 0, length: 0), of: "ciao"))
        XCTAssertFalse(FlowTextSelection.isCaretAtEnd(CFRange(location: 4, length: 1), of: "ciao"))
        XCTAssertFalse(FlowTextSelection.isCaretAtEnd(CFRange(location: 5, length: 0), of: "ciao"))
        XCTAssertFalse(FlowTextSelection.isCaretAtEnd(nil, of: "ciao"))
        XCTAssertTrue(FlowTextSelection.isCaretAtEnd(CFRange(location: 0, length: 0), of: ""))
    }
}
