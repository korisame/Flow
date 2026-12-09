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

    func testMatchTrailingDraftToleratesEditorNewlinesNBSPAndProtectsEdits() {
        XCTAssertEqual(
            FlowTextSelection.matchTrailingDraft(
                "ciao mondo",
                in: "Testo: ciao mondo",
                caret: CFRange(location: "Testo: ciao mondo".utf16.count, length: 0)
            ),
            .matched(prefix: "Testo: ", logicalEndUTF16: 17, trailingSuffix: "", caretBeforeTrailingSuffix: true)
        )

        // Electron / ProseMirror editors often keep a synthetic trailing newline or ZWSP.
        XCTAssertEqual(
            FlowTextSelection.matchTrailingDraft(
                "ciao mondo",
                in: "ciao mondo\n",
                caret: CFRange(location: "ciao mondo".utf16.count, length: 0)
            ),
            .matched(prefix: "", logicalEndUTF16: 10, trailingSuffix: "\n", caretBeforeTrailingSuffix: true)
        )
        XCTAssertEqual(
            FlowTextSelection.matchTrailingDraft(
                "ciao",
                in: "ciao\r\n",
                caret: CFRange(location: "ciao\r\n".utf16.count, length: 0)
            ),
            .matched(prefix: "", logicalEndUTF16: 4, trailingSuffix: "\r\n", caretBeforeTrailingSuffix: false)
        )
        XCTAssertEqual(
            FlowTextSelection.matchTrailingDraft(
                "ciao",
                in: "ciao\u{200B}\n",
                caret: CFRange(location: 4, length: 0)
            ),
            .matched(prefix: "", logicalEndUTF16: 4, trailingSuffix: "\u{200B}\n", caretBeforeTrailingSuffix: true)
        )

        // Single trailing space added after paste (when draft does not end with space) is tolerated.
        XCTAssertEqual(
            FlowTextSelection.matchTrailingDraft(
                "ciao mondo",
                in: "ciao mondo ",
                caret: CFRange(location: 11, length: 0)
            ),
            .matched(prefix: "", logicalEndUTF16: 10, trailingSuffix: " ", caretBeforeTrailingSuffix: false)
        )
        XCTAssertEqual(
            FlowTextSelection.matchTrailingDraft(
                "ciao mondo",
                in: "ciao mondo ",
                caret: CFRange(location: 10, length: 0)
            ),
            .matched(prefix: "", logicalEndUTF16: 10, trailingSuffix: " ", caretBeforeTrailingSuffix: true)
        )
        // Multiple trailing spaces still abort so real edits stay protected.
        XCTAssertEqual(
            FlowTextSelection.matchTrailingDraft(
                "ciao mondo",
                in: "ciao mondo  ",
                caret: CFRange(location: 12, length: 0)
            ),
            .textChanged
        )

        // NBSP normalized during suffix match while preserving UTF-16 surrogate offsets.
        let emojiWithNBSP = "hi 👋\u{00A0}team\n"
        XCTAssertEqual(
            FlowTextSelection.matchTrailingDraft(
                "👋 team",
                in: emojiWithNBSP,
                caret: CFRange(location: "hi 👋\u{00A0}team".utf16.count, length: 0)
            ),
            .matched(prefix: "hi ", logicalEndUTF16: 10, trailingSuffix: "\n", caretBeforeTrailingSuffix: true)
        )

        // Real edits or moved carets remain rejected.
        XCTAssertEqual(
            FlowTextSelection.matchTrailingDraft("ciao", in: "ciao altro\n", caret: CFRange(location: 10, length: 0)),
            .textChanged
        )
        XCTAssertEqual(
            FlowTextSelection.matchTrailingDraft("ciao", in: "", caret: CFRange(location: 0, length: 0)),
            .textChanged
        )
        XCTAssertEqual(
            FlowTextSelection.matchTrailingDraft("mondo", in: "ciao mondo\n", caret: CFRange(location: 2, length: 0)),
            .caretMoved
        )
        XCTAssertEqual(
            FlowTextSelection.matchTrailingDraft("ciao", in: "ciao\n", caret: CFRange(location: 4, length: 1)),
            .caretMoved
        )
        XCTAssertEqual(
            FlowTextSelection.matchTrailingDraft("ciao", in: "ciao\n", caret: nil),
            .unavailable
        )
        XCTAssertEqual(
            FlowTextSelection.matchTrailingDraft("ciao", in: "altro", caret: nil),
            .textChanged
        )
    }

    func testMatchMidDocumentDraftSupportsSurrogatesNBSPAndSafetyGuards() {
        let doc = "Intro 👋 ciao\u{00A0}mondo : coda 👨‍👩‍👧‍👦 fine"
        let prefixWithDraft = "Intro 👋 ciao\u{00A0}mondo"
        XCTAssertEqual(
            FlowTextSelection.matchTrailingDraft(
                "ciao mondo",
                in: doc,
                caret: CFRange(location: prefixWithDraft.utf16.count, length: 0)
            ),
            .matched(
                prefix: "Intro 👋 ",
                logicalEndUTF16: prefixWithDraft.utf16.count,
                trailingSuffix: " : coda 👨‍👩‍👧‍👦 fine",
                caretBeforeTrailingSuffix: true
            )
        )

        // Caret moved earlier or non-empty selection mid-document must abort rewrite.
        XCTAssertEqual(
            FlowTextSelection.matchTrailingDraft(
                "ciao mondo",
                in: doc,
                caret: CFRange(location: 6, length: 0)
            ),
            .caretMoved
        )
        XCTAssertEqual(
            FlowTextSelection.matchTrailingDraft(
                "ciao mondo",
                in: doc,
                caret: CFRange(location: prefixWithDraft.utf16.count, length: 2)
            ),
            .caretMoved
        )

        // Modified draft or out-of-bounds caret must reject cleanly.
        XCTAssertEqual(
            FlowTextSelection.matchTrailingDraft(
                "ciao universo",
                in: doc,
                caret: CFRange(location: prefixWithDraft.utf16.count, length: 0)
            ),
            .textChanged
        )
        XCTAssertEqual(
            FlowTextSelection.matchTrailingDraft(
                "ciao mondo",
                in: doc,
                caret: nil
            ),
            .unavailable
        )
    }
}
