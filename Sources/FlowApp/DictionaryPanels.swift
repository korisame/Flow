import AppKit
import Foundation
import FlowCore

@MainActor
enum DictionaryPanels {
    static func editDictionary(cfg: FlowConfig, onNotify: @escaping (String, String) -> Void) {
        let current = cfg.userDictionary.joined(separator: "\n")
        promptMultiline(
            title: L10n.t("User Dictionary", it: "Dizionario personale"),
            message: L10n.t(
                "Words and proper names the recognizer should favor (one per line).",
                it: "Parole e nomi che il trascrittore deve riconoscere meglio (uno per riga)."
            ),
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
                L10n.t("Dictionary updated", it: "Dizionario aggiornato"),
                L10n.t("\(terms.count) terms — active from next dictation.",
                       it: "\(terms.count) termini — attivi dalla prossima dettatura.")
            )
        }
    }

    static func editAliases(cfg: FlowConfig, onNotify: @escaping (String, String) -> Void) {
        let sorted = cfg.userAliases.sorted { $0.key.localizedCaseInsensitiveCompare($1.key) == .orderedAscending }
        let current = sorted.map { "\($0.key) = \($0.value)" }.joined(separator: "\n")
        promptMultiline(
            title: L10n.t("Custom Aliases", it: "Alias personali"),
            message: L10n.t(
                "Automatic replacements (one per line: wrong = correct, e.g. claudio = Claude).",
                it: "Correzioni automatiche (una per riga nel formato: errore = forma corretta, es. claudio = Claude)."
            ),
            text: current
        ) { newText in
            guard let newText else { return }
            var updated: [String: String] = [:]
            for line in newText.split(whereSeparator: \.isNewline) {
                let raw = line.trimmingCharacters(in: .whitespaces)
                guard !raw.isEmpty, !raw.hasPrefix("#") else { continue }
                let sep: String.Index? = raw.firstIndex(of: "=") ?? raw.range(of: "->")?.lowerBound
                guard let idx = sep else { continue }
                let lhs = String(raw[..<idx]).trimmingCharacters(in: .whitespaces)
                let rhsStart = raw[idx] == "=" ? raw.index(after: idx) : raw.index(idx, offsetBy: 2)
                let rhs = String(raw[rhsStart...]).trimmingCharacters(in: .whitespaces)
                if !lhs.isEmpty && !rhs.isEmpty {
                    updated[lhs.lowercased()] = rhs
                }
            }
            cfg.set("user_aliases", updated)
            onNotify(
                L10n.t("Aliases updated", it: "Alias aggiornati"),
                L10n.t("\(updated.count) rules saved.", it: "\(updated.count) regole salvate.")
            )
        }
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
                        L10n.t("Dictionary", it: "Dizionario"),
                        L10n.t("No recurring new terms found in history yet.",
                               it: "Nessun nuovo termine ricorrente trovato nella cronologia.")
                    )
                    return
                }
                let body = suggestions.map(\.term).joined(separator: "\n")
                let counts = suggestions.map { "\($0.term) (\($0.count)x)" }.joined(separator: ", ")
                flowLog("[dict] suggestions: \(counts)")
                promptMultiline(
                    title: L10n.t("Suggested Terms", it: "Termini suggeriti"),
                    message: L10n.t(
                        "Recurring capitalized words across the last \(transcripts.count) dictations. Remove unwanted entries and press Save.",
                        it: "Parole maiuscole ricorrenti nelle ultime \(transcripts.count) dettature. Cancella quelle che non vuoi e premi Save."
                    ),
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
                        L10n.t("Dictionary updated", it: "Dizionario aggiornato"),
                        L10n.t("\(terms.count) terms — active from next dictation.",
                               it: "\(terms.count) termini — attivi dalla prossima dettatura.")
                    )
                }
            }
        }
    }

    static func openHub(store: HistoryDB?) {
        guard let store else { return }
        let s = store.stats()
        let rows = store.recent(limit: 50).map {
            "<tr><td>\(escapeHTML($0.0))</td><td>\(escapeHTML($0.1))</td></tr>"
        }.joined()
        let apps = s.topApps.map { "<li>\(escapeHTML($0.0)): \($0.1)</li>" }.joined()
        let html = """
        <html><head><meta charset="utf-8"><title>Flow Hub</title>
        <style>body{font-family:-apple-system;margin:36px;color:#222}h1{font-size:22px}
        table{border-collapse:collapse;width:100%}td{border-top:1px solid #eee;padding:6px;font-size:13px}
        .k{display:inline-block;margin-right:28px}</style></head><body>
        <h1>Flow Hub</h1>
        <p><span class="k"><b>\(s.count)</b> dictations</span>
        <span class="k"><b>\(s.sumChars / 5)</b> approx words</span>
        <span class="k"><b>\(String(format: "%.1f", s.avgTotal))s</b> avg total</span>
        </p>
        <h2>Top apps</h2><ul>\(apps)</ul>
        <h2>Recent</h2><table>\(rows)</table>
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
        alert.addButton(withTitle: "Save")
        alert.addButton(withTitle: "Cancel")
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
