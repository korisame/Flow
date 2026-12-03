import AppKit
import Foundation
import FlowCore

@MainActor
enum DictionaryPanels {
    static func editDictionary(cfg: FlowConfig, onNotify: @escaping (String, String) -> Void) {
        let current = cfg.userDictionary.joined(separator: "\n")
        promptMultiline(
            title: L10n.s(.userDictionaryTitle),
            message: L10n.s(.userDictionaryMessage),
            text: current
        ) { newText in
            guard let newText else { return }
            var seen = Set<String>()
            var terms: [String] = []
            for piece in newText.split(whereSeparator: { "\n,;".contains($0) }) {
                let t = piece.trimmingCharacters(in: .whitespaces)
                if !t.isEmpty && !seen.contains(t.lowercased()) {
                    seen.insert(t.lowercased())
                    terms.append(t)
                }
            }
            cfg.set("user_dictionary", terms)
            onNotify(
                L10n.s(.dictionaryUpdatedTitle),
                L10n.f(.dictionaryUpdatedBody, "\(terms.count)")
            )
        }
    }

    static func editAliases(cfg: FlowConfig, onNotify: @escaping (String, String) -> Void) {
        let sorted = cfg.userAliases.sorted { $0.key.localizedCaseInsensitiveCompare($1.key) == .orderedAscending }
        let current = sorted.map { "\($0.key) = \($0.value)" }.joined(separator: "\n")
        promptMultiline(
            title: L10n.s(.customAliasesTitle),
            message: L10n.s(.customAliasesMessage),
            text: current
        ) { newText in
            guard let newText else { return }
            let updated = parseKeyValueLines(newText)
            cfg.set("user_aliases", updated)
            onNotify(
                L10n.s(.aliasesUpdatedTitle),
                L10n.f(.aliasesUpdatedBody, "\(updated.count)")
            )
        }
    }

    static func editSnippets(store: HistoryDB?, onNotify: @escaping (String, String) -> Void) {
        guard let store else { return }
        let existing = store.listSnippets()
        let sorted = existing.sorted { $0.phrase.localizedCaseInsensitiveCompare($1.phrase) == .orderedAscending }
        let current = sorted.map { "\($0.phrase) = \($0.replacement)" }.joined(separator: "\n")
        promptMultiline(
            title: L10n.s(.snippetsTitle),
            message: L10n.s(.snippetsMessage),
            text: current
        ) { newText in
            guard let newText else { return }
            let updated = parseKeyValueLines(newText)
            let keepKeys = Set(updated.keys)
            for item in existing {
                let norm = item.phrase.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
                if !keepKeys.contains(norm) {
                    store.deleteSnippet(phrase: item.phrase)
                }
            }
            for (phrase, replacement) in updated {
                store.upsertSnippet(phrase: phrase, replacement: replacement)
            }
            onNotify(
                L10n.s(.snippetsUpdatedTitle),
                L10n.f(.snippetsUpdatedBody, "\(updated.count)")
            )
        }
    }

    private static func parseKeyValueLines(_ text: String) -> [String: String] {
        var parsed: [String: String] = [:]
        for line in text.split(whereSeparator: \.isNewline) {
            let raw = line.trimmingCharacters(in: .whitespaces)
            guard !raw.isEmpty, !raw.hasPrefix("#") else { continue }
            let sep: String.Index? = raw.firstIndex(of: "=") ?? raw.range(of: "->")?.lowerBound
            guard let idx = sep else { continue }
            let lhs = String(raw[..<idx]).trimmingCharacters(in: .whitespaces)
            let rhsStart = raw[idx] == "=" ? raw.index(after: idx) : raw.index(idx, offsetBy: 2)
            let rhs = String(raw[rhsStart...]).trimmingCharacters(in: .whitespaces)
            if !lhs.isEmpty && !rhs.isEmpty {
                parsed[lhs.lowercased()] = rhs
            }
        }
        return parsed
    }

    static func suggestDictionary(
        cfg: FlowConfig,
        store: HistoryDB?,
        onNotify: @escaping @Sendable (String, String) -> Void
    ) {
        guard let store else { return }
        let existing = cfg.userDictionary
        let aliases = cfg.userAliases
        Task.detached {
            let transcripts = store.recentTranscripts(limit: 1500)
            let suggestions = suggestDictionaryTerms(from: transcripts, existing: existing, aliases: aliases)
            await MainActor.run {
                guard !suggestions.isEmpty else {
                    onNotify(
                        L10n.s(.dictionaryButton),
                        L10n.s(.noSuggestedTermsBody)
                    )
                    return
                }
                let body = suggestions.map(\.term).joined(separator: "\n")
                let counts = suggestions.map { "\($0.term) (\($0.count)x)" }.joined(separator: ", ")
                flowLog("[dict] suggestions: \(counts)")
                promptMultiline(
                    title: L10n.s(.suggestedTermsTitle),
                    message: L10n.f(.suggestedTermsMessage, "\(transcripts.count)"),
                    text: body
                ) { approved in
                    guard let approved else { return }
                    var seen = Set(existing.map { $0.lowercased() })
                    var terms = existing
                    for line in approved.split(separator: "\n") {
                        let t = line.trimmingCharacters(in: .whitespaces)
                        if !t.isEmpty && !seen.contains(t.lowercased()) {
                            seen.insert(t.lowercased())
                            terms.append(t)
                        }
                    }
                    cfg.set("user_dictionary", terms)
                    onNotify(
                        L10n.s(.dictionaryUpdatedTitle),
                        L10n.f(.dictionaryUpdatedBody, "\(terms.count)")
                    )
                }
            }
        }
    }

    static func openHub(store: HistoryDB?) {
        guard let store else { return }
        let lang = FlowLocalization.current
        let s = store.stats()
        let rows = store.recent(limit: 50).map {
            "<tr><td>\(escapeHTML($0.0))</td><td>\(escapeHTML($0.1))</td></tr>"
        }.joined()
        let apps = s.topApps.map { "<li>\(escapeHTML($0.0)): \($0.1)</li>" }.joined()
        let html = """
        <html lang="\(lang.htmlLang)"><head><meta charset="utf-8"><title>Flow Hub</title>
        <style>body{font-family:-apple-system;margin:36px;color:#222}h1{font-size:22px}
        table{border-collapse:collapse;width:100%}td{border-top:1px solid #eee;padding:6px;font-size:13px}
        .k{display:inline-block;margin-right:28px}</style></head><body>
        <h1>Flow Hub</h1>
        <p><span class="k"><b>\(s.count)</b> \(escapeHTML(L10n.s(.tileDictations, lang: lang)))</span>
        <span class="k"><b>\(s.sumChars / 5)</b> \(escapeHTML(L10n.s(.hubApproxWords, lang: lang)))</span>
        <span class="k"><b>\(String(format: "%.1f", s.avgTotal))s</b> \(escapeHTML(L10n.s(.hubAvgTotal, lang: lang)))</span>
        </p>
        <h2>\(escapeHTML(L10n.s(.hubTopApps, lang: lang)))</h2><ul>\(apps)</ul>
        <h2>\(escapeHTML(L10n.s(.hubRecent, lang: lang)))</h2><table>\(rows)</table>
        </body></html>
        """
        let url = FlowConfig.flowDir.appendingPathComponent("hub.html")
        try? html.write(to: url, atomically: true, encoding: .utf8)
        NSWorkspace.shared.open(url)
    }

    static func escapeHTML(_ text: String) -> String {
        text
            .replacingOccurrences(of: "&", with: "&amp;")
            .replacingOccurrences(of: "<", with: "&lt;")
            .replacingOccurrences(of: ">", with: "&gt;")
            .replacingOccurrences(of: "\"", with: "&quot;")
            .replacingOccurrences(of: "'", with: "&#39;")
    }

    private static func promptMultiline(
        title: String,
        message: String,
        text: String,
        completion: @escaping @MainActor (String?) -> Void
    ) {
        let alert = NSAlert()
        alert.messageText = title
        alert.informativeText = message
        alert.addButton(withTitle: L10n.s(.save))
        alert.addButton(withTitle: L10n.s(.cancel))
        let scroll = NSScrollView(frame: NSRect(x: 0, y: 0, width: 380, height: 180))
        let tv = NSTextView(frame: scroll.bounds)
        tv.string = text
        tv.isRichText = false
        tv.font = NSFont.monospacedSystemFont(ofSize: 12, weight: .regular)
        scroll.documentView = tv
        scroll.hasVerticalScroller = true
        alert.accessoryView = scroll
        NSApp.activate(ignoringOtherApps: true)
        let resp = alert.runModal()
        completion(resp == .alertFirstButtonReturn ? tv.string : nil)
    }
}
