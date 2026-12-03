import Foundation

private let SNIPPET_TRIGGER_REGEX = try! NSRegularExpression(
    pattern: "^(?:(?:snippet|insert snippet|expand snippet|inserisci snippet|espandi snippet|insertar fragmento|expandir fragmento|fragmento|insérer raccourci|déplier raccourci|raccourci|textbaustein einfügen|textbaustein)\\s+|(?:插入短语|展开短语|快捷短语)\\s*)(.+)$",
    options: [.caseInsensitive]
)

public func applySnippets(_ text: String, store: HistoryDB, enabled: Bool) -> (String, Int) {
    if text.isEmpty || !enabled { return (text, 0) }
    let snippets = store.listSnippets()
    if snippets.isEmpty { return (text, 0) }
    let stripped = text.trimmingCharacters(in: .whitespacesAndNewlines)

    var lowerMap: [String: HistoryDB.Snippet] = [:]
    for s in snippets {
        lowerMap[s.phrase.trimmingCharacters(in: .whitespaces).lowercased()] = s
    }

    var key = stripped.lowercased()
    let nsStripped = stripped as NSString
    if let m = SNIPPET_TRIGGER_REGEX.firstMatch(in: stripped, range: NSRange(location: 0, length: nsStripped.length)),
       m.numberOfRanges > 1 {
        key = nsStripped.substring(with: m.range(at: 1))
            .trimmingCharacters(in: .whitespaces).lowercased()
    }
    if let s = lowerMap[key] {
        store.markSnippetUsed(s.phrase)
        return (s.replacement, 1)
    }

    var out = text
    var count = 0
    for s in snippets.sorted(by: { $0.phrase.count > $1.phrase.count }) {
        let phrase = s.phrase.trimmingCharacters(in: .whitespaces)
        if phrase.isEmpty { continue }
        let pattern = "(?<!\\w)" + NSRegularExpression.escapedPattern(for: phrase) + "(?!\\w)"
        guard let re = try? NSRegularExpression(pattern: pattern, options: [.caseInsensitive]) else { continue }
        let ns = out as NSString
        let matches = re.numberOfMatches(in: out, range: NSRange(location: 0, length: ns.length))
        if matches > 0 {
            out = re.stringByReplacingMatches(in: out, range: NSRange(location: 0, length: ns.length),
                                              withTemplate: NSRegularExpression.escapedTemplate(for: s.replacement))
            count += matches
            store.markSnippetUsed(phrase)
        }
    }
    return (out, count)
}
