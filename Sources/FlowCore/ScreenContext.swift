import Foundation

/// Extracts ephemeral proper nouns, filenames, acronyms, and code identifiers from active screen context
/// so ASR spelling correction adapts automatically to what the user is looking at.
public enum ScreenContextExtractor: Sendable {
    private static let fileExtensions: Set<String> = [
        "swift", "rs", "py", "ts", "tsx", "js", "jsx", "json", "yaml", "yml",
        "toml", "md", "txt", "html", "css", "sql", "sh", "zsh", "pdf", "xlsx",
        "xls", "csv", "docx", "dmg", "app", "plist", "pbxproj", "xml",
    ]

    private static let stopwords: Set<String> = [
        "Allora", "Quindi", "Però", "Perché", "Ciao", "Grazie", "Buongiorno", "Buonasera",
        "Questo", "Questa", "Quello", "Quella", "Quando", "Dove", "Come", "Cosa",
        "Oggi", "Domani", "Ieri", "Sempre", "Ancora", "Invece", "Comunque", "Insomma",
        "The", "This", "That", "Then", "There", "Here", "What", "When", "Where",
        "With", "From", "Have", "Hello", "Please", "Thanks", "Thank", "Sunday", "Monday",
        "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Untitled", "Document",
        "Lunedì", "Martedì", "Mercoledì", "Giovedì", "Venerdì", "Sabato", "Domenica",
        "HTTP", "HTTPS", "UTF", "EOF", "TRUE", "FALSE", "NULL", "NONE", "TODO",
    ]

    private static let fileRegex = try! NSRegularExpression(
        pattern: #"(?<![A-Za-z0-9_])[A-Za-z0-9][A-Za-z0-9._-]{1,60}\.([A-Za-z0-9]{2,8})\b"#
    )
    private static let snakeKebabRegex = try! NSRegularExpression(
        pattern: #"(?<![A-Za-z0-9])[A-Za-z][A-Za-z0-9]*(?:[_-][A-Za-z0-9]+){1,4}\b"#
    )
    private static let camelRegex = try! NSRegularExpression(
        pattern: #"\b[A-Za-z][a-z0-9]{1,20}(?:[A-Z][a-zA-Z0-9]{0,20})+\b"#
    )
    private static let acronymRegex = try! NSRegularExpression(
        pattern: #"\b[A-Z]{2,6}\b"#
    )
    private static let capitalizedWordRegex = try! NSRegularExpression(
        pattern: #"\b[A-ZÀ-ÖØ-Þ][a-zà-öø-ÿ]{2,22}\b"#
    )

    public static func extractTerms(
        from focusedText: String?,
        windowTitle: String?,
        appName: String?,
        limit: Int = 24
    ) -> [String] {
        var sources: [String] = []
        if let title = windowTitle?.trimmingCharacters(in: .whitespacesAndNewlines), !title.isEmpty {
            sources.append(title)
        }
        if let app = appName?.trimmingCharacters(in: .whitespacesAndNewlines), !app.isEmpty {
            sources.append(app)
        }
        if let focused = focusedText?.trimmingCharacters(in: .whitespacesAndNewlines), !focused.isEmpty {
            sources.append(String(focused.suffix(2_500)))
        }
        guard !sources.isEmpty else { return [] }

        var results: [String] = []
        var seenLower: Set<String> = []

        func appendCandidate(_ raw: String) {
            let clean = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            guard clean.count >= 2, clean.count <= 64 else { return }
            guard !looksLikeSecretToken(clean) else { return }
            guard !stopwords.contains(clean), !stopwords.contains(clean.capitalized) else { return }
            let key = clean.lowercased()
            guard seenLower.insert(key).inserted else { return }
            results.append(clean)
        }

        let combined = sources.joined(separator: "\n")
        let ns = combined as NSString
        let fullRange = NSRange(location: 0, length: ns.length)

        // 1. Filenames with known extensions.
        for match in fileRegex.matches(in: combined, range: fullRange) {
            let ext = ns.substring(with: match.range(at: 1)).lowercased()
            if fileExtensions.contains(ext) {
                appendCandidate(ns.substring(with: match.range))
            }
            if results.count >= limit { return results }
        }

        // 2. CamelCase identifiers and snake_case / kebab-case symbols.
        for regex in [camelRegex, snakeKebabRegex] {
            for match in regex.matches(in: combined, range: fullRange) {
                appendCandidate(ns.substring(with: match.range))
                if results.count >= limit { return results }
            }
        }

        // 3. Short uppercase acronyms.
        for match in acronymRegex.matches(in: combined, range: fullRange) {
            appendCandidate(ns.substring(with: match.range))
            if results.count >= limit { return results }
        }

        // 4. Proper nouns from window title / focused text (mid-sentence names & multi-word runs).
        let capMatches = capitalizedWordRegex.matches(in: combined, range: fullRange)
        if !capMatches.isEmpty {
            struct CapToken {
                let word: String
                let range: NSRange
                let sentenceStart: Bool
            }

            func isSentenceBoundaryBefore(_ location: Int) -> Bool {
                var idx = location - 1
                while idx >= 0 {
                    let ch = ns.character(at: idx)
                    if ch == 32 || ch == 9 { // space or tab
                        idx -= 1
                        continue
                    }
                    // '\n', '\r', '.', '!', '?', ':'
                    return ch == 10 || ch == 13 || ch == 46 || ch == 33 || ch == 63 || ch == 58
                }
                return true
            }

            func onlySpacesBetween(_ prev: NSRange, _ next: NSRange) -> Bool {
                let start = prev.location + prev.length
                let end = next.location
                guard start < end else { return false }
                for i in start..<end where ns.character(at: i) != 32 {
                    return false
                }
                return true
            }

            var runs: [[CapToken]] = []
            for m in capMatches {
                let token = CapToken(
                    word: ns.substring(with: m.range),
                    range: m.range,
                    sentenceStart: isSentenceBoundaryBefore(m.range.location)
                )
                if let lastRun = runs.last, let prev = lastRun.last, onlySpacesBetween(prev.range, token.range) {
                    runs[runs.count - 1].append(token)
                } else {
                    runs.append([token])
                }
            }

            for run in runs {
                let effective: [CapToken] = (run.count >= 3 && run[0].sentenceStart) ? Array(run.dropFirst()) : run
                if effective.count >= 2 {
                    for i in 0..<(effective.count - 1) {
                        let first = effective[i].word
                        let second = effective[i + 1].word
                        if !stopwords.contains(first) && !stopwords.contains(second) {
                            appendCandidate("\(first) \(second)")
                            if results.count >= limit { return results }
                        }
                    }
                } else if let only = effective.first, !only.sentenceStart {
                    appendCandidate(only.word)
                    if results.count >= limit { return results }
                }
            }
        }

        return results
    }

    private static func looksLikeSecretToken(_ value: String) -> Bool {
        let prefixes = ["sk-", "pk_", "rk_", "ghp_", "gho_", "ghu_", "xoxb-", "xoxp-", "AIza"]
        if prefixes.contains(where: { value.hasPrefix($0) }) { return true }
        if value.contains("://") { return true }
        let digitCount = value.filter(\.isNumber).count
        let letterCount = value.filter(\.isLetter).count
        if value.count >= 24 && digitCount >= 6 && letterCount >= 6 {
            return true
        }
        return false
    }
}

/// Applies user dictionary first, followed by lower-precedence ephemeral screen-context terms.
public func applyContextualDictionary(
    _ text: String,
    userTerms: [String],
    ephemeralTerms: [String],
    aliases: [String: String]
) -> String {
    guard !text.isEmpty else { return text }
    var mergedTerms = userTerms
    var seen = Set(userTerms.map { $0.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() })
    for term in ephemeralTerms {
        let low = term.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard !low.isEmpty, seen.insert(low).inserted else { continue }
        mergedTerms.append(term)
    }
    return correctDictionaryTerms(text, terms: mergedTerms, aliases: aliases)
}
