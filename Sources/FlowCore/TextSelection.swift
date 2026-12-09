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
        let allowTrailingSpace = !draft.hasSuffix(" ") && !draft.hasSuffix("\u{00A0}")
        var trimmed = current
        var strippedChars: [Character] = []
        var newlineCount = 0
        var spaceCount = 0
        while let last = trimmed.last {
            if allowTrailing, newlineCount < 2,
               last == "\n" || last == "\r" || last == "\r\n" || last == "\u{200B}" {
                strippedChars.append(trimmed.removeLast())
                newlineCount += 1
            } else if allowTrailingSpace, spaceCount < 1,
                      last == " " || last == "\u{00A0}" {
                strippedChars.append(trimmed.removeLast())
                spaceCount += 1
            } else {
                break
            }
        }
        let trailingSuffix = String(strippedChars.reversed())
        let logicalCurrent = trimmed
        let normDraft = draft.replacingOccurrences(of: "\u{00A0}", with: " ")
        let normCurrent = logicalCurrent.replacingOccurrences(of: "\u{00A0}", with: " ")
        if normCurrent.hasSuffix(normDraft) {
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

        // Support mid-document insertion where existing text trails after the caret.
        let fullNorm = current.replacingOccurrences(of: "\u{00A0}", with: " ")
        guard let caret else {
            return fullNorm.contains(normDraft) ? .unavailable : .textChanged
        }
        guard caret.location >= 0,
              caret.location <= current.utf16.count,
              let utf16Split = current.utf16.index(
                  current.utf16.startIndex,
                  offsetBy: caret.location,
                  limitedBy: current.utf16.endIndex
              ),
              let splitIdx = String.Index(utf16Split, within: current) else {
            return .textChanged
        }
        let beforeCaret = String(current[..<splitIdx])
        let afterCaret = String(current[splitIdx...])
        let normBeforeCaret = beforeCaret.replacingOccurrences(of: "\u{00A0}", with: " ")
        guard normBeforeCaret.hasSuffix(normDraft) else {
            let normAfterCaret = afterCaret.replacingOccurrences(of: "\u{00A0}", with: " ")
            return normAfterCaret.contains(normDraft) ? .caretMoved : .textChanged
        }
        guard caret.length == 0 else { return .caretMoved }
        let prefix = String(beforeCaret.dropLast(normDraft.count))
        return .matched(
            prefix: prefix,
            logicalEndUTF16: caret.location,
            trailingSuffix: afterCaret,
            caretBeforeTrailingSuffix: true
        )
    }
}
