import Foundation

/// AX text ranges use UTF-16 code units, including surrogate pairs and combining marks.
enum FlowTextSelection {
    enum DraftMatch: Equatable {
        case matched(
            prefix: String,
            logicalEndUTF16: Int,
            trailingSuffix: String,
            caretBeforeTrailingSuffix: Bool
        )
        case textChanged
        case caretMoved
        case unavailable
    }

    static func isCaretAtEnd(_ range: CFRange?, of text: String) -> Bool {
        guard let range else { return false }
        return range.length == 0 && range.location == text.utf16.count
    }

    static func matchTrailingDraft(_ draft: String, in current: String, caret: CFRange?) -> DraftMatch {
        guard !draft.isEmpty else { return .textChanged }
        let allowTrailing = !draft.hasSuffix("\n") && !draft.hasSuffix("\r")
        var trimmed = current
        var strippedChars: [Character] = []
        if allowTrailing {
            while strippedChars.count < 2, let last = trimmed.last,
                  last == "\n" || last == "\r" || last == "\r\n" || last == "\u{200B}" {
                strippedChars.append(trimmed.removeLast())
            }
        }
        let trailingSuffix = String(strippedChars.reversed())
        let logicalCurrent = trimmed
        let normDraft = draft.replacingOccurrences(of: "\u{00A0}", with: " ")
        let normCurrent = logicalCurrent.replacingOccurrences(of: "\u{00A0}", with: " ")
        guard normCurrent.hasSuffix(normDraft) else {
            return .textChanged
        }
        let prefix = String(logicalCurrent.dropLast(normDraft.count))
        guard let caret else { return .unavailable }
        guard caret.length == 0 else { return .caretMoved }
        let logicalEnd = logicalCurrent.utf16.count
        if caret.location == logicalEnd {
            return .matched(
                prefix: prefix,
                logicalEndUTF16: logicalEnd,
                trailingSuffix: trailingSuffix,
                caretBeforeTrailingSuffix: true
            )
        }
        if !trailingSuffix.isEmpty && caret.location == current.utf16.count {
            return .matched(
                prefix: prefix,
                logicalEndUTF16: logicalEnd,
                trailingSuffix: trailingSuffix,
                caretBeforeTrailingSuffix: false
            )
        }
        return .caretMoved
    }
}
