import Foundation

/// AX text ranges use UTF-16 code units, including surrogate pairs and combining marks.
enum FlowTextSelection {
    static func isCaretAtEnd(_ range: CFRange?, of text: String) -> Bool {
        guard let range else { return false }
        return range.length == 0 && range.location == text.utf16.count
    }
}
