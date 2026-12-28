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
        "Trova", "Nuovo", "Nuova", "Tutte", "Tutti", "Tutto", "Solo", "Anche",
        "Dopo", "Prima", "Senza", "Molto", "Bene",
        "The", "This", "That", "Then", "There", "Here", "What", "When", "Where",
        "With", "From", "Have", "Has", "Had", "Are", "Was", "Were", "Been", "Will",
        "Could", "Would", "Should", "All", "You", "Can", "Fly", "For", "Not", "But",
        "And", "Out", "New", "Old", "How", "Why", "Who", "Get", "Find", "Show",
        "Open", "Save", "Edit", "View", "Home", "Page", "File", "Tab", "Mode",
        "Done", "Next", "Back", "Help", "More", "Most", "Many", "Much", "Some",
        "Any", "Every", "Each", "Very", "Just", "Only", "Also", "Even", "Your",
        "Our", "They", "Them", "Into", "Over", "About", "After", "Before",
        "Welcome", "Getting", "Started", "Search", "Settings", "Inbox", "Messages", "Draft",
        "Hello", "Please", "Thanks", "Thank", "Sunday", "Monday",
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
                if effective.count == 2 {
                    let first = effective[0].word
                    let second = effective[1].word
                    if !stopwords.contains(first) && !stopwords.contains(second) {
                        appendCandidate("\(first) \(second)")
                        if results.count >= limit { return results }
                    }
                } else if effective.count == 3 {
                    if effective.allSatisfy({ !stopwords.contains($0.word) }) {
                        appendCandidate(effective.map(\.word).joined(separator: " "))
                        if results.count >= limit { return results }
                    }
                } else if effective.count == 1, let only = effective.first, !only.sentenceStart, !stopwords.contains(only.word) {
                    appendCandidate(only.word)
                    if results.count >= limit { return results }
                }
                // Runs of 4+ capitalized words are usually UI headlines/titles, not entity names.
            }
        }

        return results
    }

    /// Filter captured screen terms down to those that actually appear in or phonetically/orthographically
    /// resemble words or phrases in the dictated transcript, preventing unrelated window titles from
    /// leaking into Apple Intelligence rewrites.
    public static func relevantTerms(_ candidates: [String], for transcript: String, limit: Int = 8) -> [String] {
        guard limit > 0, !candidates.isEmpty else { return [] }
        let transcriptTokens = normalizedTokens(in: transcript)
        guard !transcriptTokens.isEmpty else { return [] }

        var windows = Set<String>()
        windows.reserveCapacity(transcriptTokens.count * 3)
        for i in 0..<transcriptTokens.count {
            let w1 = transcriptTokens[i]
            windows.insert(w1)
            if i + 1 < transcriptTokens.count {
                let w2 = w1 + transcriptTokens[i + 1]
                windows.insert(w2)
                if i + 2 < transcriptTokens.count {
                    windows.insert(w2 + transcriptTokens[i + 2])
                }
            }
        }
        let windowList = Array(windows)

        var kept: [String] = []
        var seen = Set<String>()
        for candidate in candidates {
            let trimmed = candidate.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty, seen.insert(trimmed.lowercased()).inserted else { continue }
            guard candidateMatchesTranscript(trimmed, tokens: transcriptTokens, windows: windowList) else { continue }
            kept.append(trimmed)
            if kept.count >= limit { break }
        }
        return kept
    }

    private static let knownExtensions: Set<String> = [
        "swift", "py", "rs", "ts", "tsx", "js", "jsx", "md", "json", "toml",
        "yaml", "yml", "sqlite", "html", "css", "sh", "plist", "app", "dmg",
    ]

    private static func normalizedTokens(in text: String) -> [String] {
        let folded = text.folding(options: [.diacriticInsensitive, .caseInsensitive], locale: .current)
        var tokens: [String] = []
        var current = ""
        for scalar in folded.unicodeScalars {
            if CharacterSet.alphanumerics.contains(scalar) {
                current.unicodeScalars.append(scalar)
            } else if !current.isEmpty {
                tokens.append(current)
                current = ""
            }
        }
        if !current.isEmpty { tokens.append(current) }
        return tokens
    }

    private static func candidateMatchesTranscript(_ candidate: String, tokens: [String], windows: [String]) -> Bool {
        var parts = normalizedTokens(in: candidate)
        if parts.isEmpty { return false }
        if parts.count >= 2, let last = parts.last, knownExtensions.contains(last) {
            parts.removeLast()
        }
        let squashed = parts.joined()
        guard squashed.count >= 2 else { return false }

        if squashed.count <= 3 {
            return windows.contains(squashed)
        }

        if windows.contains(squashed) {
            return true
        }

        // Prefix/stem match for longer terms (e.g. "ModelCatalog" vs "ModelCatalogs").
        if squashed.count >= 5 {
            for win in windows where win.count >= 5 {
                if win.hasPrefix(squashed) || squashed.hasPrefix(win) {
                    return true
                }
            }
        }

        // Bounded edit-distance match for minor ASR spelling drift (e.g. "Elena Gezzi" -> "Elena Ghezzi").
        guard squashed.count >= 5 else { return false }
        let maxDist = squashed.count <= 7 ? 1 : (squashed.count <= 11 ? 2 : 3)
        for win in windows {
            if abs(win.count - squashed.count) > maxDist { continue }
            if squashed.count <= 7 && win.first != squashed.first { continue }
            if boundedLevenshtein(squashed, win, maxDistance: maxDist) <= maxDist {
                return true
            }
        }
        return false
    }

    private static func consonantSkeleton(_ phonetic: String) -> String {
        String(phonetic.unicodeScalars.filter {
            switch $0.value {
            case 97, 101, 105, 111, 117: return false // a, e, i, o, u
            default: return true
            }
        })
    }

    private static func boundedLevenshtein(_ a: String, _ b: String, maxDistance: Int) -> Int {
        let lhs = Array(a.unicodeScalars)
        let rhs = Array(b.unicodeScalars)
        let n = lhs.count
        let m = rhs.count
        if abs(n - m) > maxDistance { return maxDistance + 1 }
        if n == 0 { return m }
        if m == 0 { return n }

        var prev = Array(0...m)
        var curr = Array(repeating: 0, count: m + 1)
        for i in 1...n {
            curr[0] = i
            var rowMin = curr[0]
            for j in 1...m {
                let cost = lhs[i - 1] == rhs[j - 1] ? 0 : 1
                let val = min(prev[j] + 1, min(curr[j - 1] + 1, prev[j - 1] + cost))
                curr[j] = val
                if val < rowMin { rowMin = val }
            }
            if rowMin > maxDistance { return maxDistance + 1 }
            swap(&prev, &curr)
        }
        return prev[m]
    }

    /// Finds targeted dictionary and screen-context hints ONLY when the transcript contains an OOV
    /// or low-confidence span (or a non-verbatim screen-context match), keeping clean short utterances fast.
    public static func dictionaryRescueHints(
        for transcript: String,
        userTerms: [String],
        ephemeralTerms: [String],
        knownWords: Set<String> = [],
        knownPrimaryWords: Set<String> = [],
        wordConfidences: [String: Float] = [:],
        lowConfidenceThreshold: Float = 0.78,
        limit: Int = 3
    ) -> [String] {
        guard limit > 0, !transcript.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return [] }
        let lowTranscript = transcript.lowercased()
        let transcriptTokens = normalizedTokens(in: transcript)
        guard !transcriptTokens.isEmpty else { return [] }

        func isAlreadyVerbatim(_ term: String) -> Bool {
            let t = term.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !t.isEmpty else { return false }
            let escaped = NSRegularExpression.escapedPattern(for: t)
            guard let re = try? NSRegularExpression(pattern: "\\b\(escaped)\\b", options: [.caseInsensitive]) else {
                return lowTranscript.contains(t.lowercased())
            }
            return re.firstMatch(in: transcript, range: NSRange(location: 0, length: (transcript as NSString).length)) != nil
        }

        var hints: [String] = []
        var seen: Set<String> = []

        func addHint(_ term: String) {
            let clean = term.trimmingCharacters(in: .whitespacesAndNewlines)
            guard clean.count >= 4, seen.insert(clean.lowercased()).inserted else { return }
            guard !isAlreadyVerbatim(clean) else { return }
            hints.append(clean)
        }

        // 1. Screen-context terms that match the utterance but are not yet spelled cleanly.
        for term in relevantTerms(ephemeralTerms, for: transcript, limit: limit) {
            addHint(term)
            if hints.count >= limit { return hints }
        }

        // 2. Phonetic candidates against uncertain (OOV or low-confidence) transcript spans.
        let knownDictWordSet: Set<String> = Set((userTerms + ephemeralTerms).flatMap { term in
            let parts = normalizedTokens(in: term)
            let joined = parts.joined()
            return parts + (joined.isEmpty ? [] : [joined])
        })
        var uncertainSpans: [String] = []
        for i in 0..<transcriptTokens.count {
            let tok = transcriptTokens[i]
            guard tok.count >= 4,
                  !FlowLexiconGuard.commonWordsITEN.contains(tok),
                  !knownDictWordSet.contains(tok) else { continue }
            let isOOV = !knownWords.contains(tok)
            let isLowConf = (wordConfidences[tok] ?? 1.0) < lowConfidenceThreshold && !knownPrimaryWords.contains(tok)
            if isOOV || isLowConf {
                uncertainSpans.append(tok)
            }
            if i + 1 < transcriptTokens.count {
                let next = transcriptTokens[i + 1]
                guard !knownDictWordSet.contains(next) else { continue }
                let nextUncertain = !FlowLexiconGuard.commonWordsITEN.contains(next)
                    && (!knownWords.contains(next) || (wordConfidences[next] ?? 1.0) < lowConfidenceThreshold)
                if isOOV || isLowConf || nextUncertain {
                    uncertainSpans.append(tok + next)
                }
            }
        }
        guard !uncertainSpans.isEmpty else { return hints }

        let allTerms = userTerms + ephemeralTerms
        var scored: [(term: String, score: Double)] = []
        var candidateSeen: Set<String> = []
        for rawTerm in allTerms {
            let clean = rawTerm.trimmingCharacters(in: .whitespacesAndNewlines)
            let key = clean.lowercased()
            guard clean.count >= 4, candidateSeen.insert(key).inserted else { continue }
            guard !seen.contains(key), !isAlreadyVerbatim(clean) else { continue }

            let termJoined = normalizedTokens(in: clean).joined()
            guard termJoined.count >= 4 else { continue }
            let pkTerm = phoneticKeyITEN(termJoined)
            guard pkTerm.count >= 4 else { continue }
            let consTerm = consonantSkeleton(pkTerm)

            var bestSim = 0.0
            for span in uncertainSpans {
                let pkSpan = phoneticKeyITEN(span)
                guard pkSpan.count >= 4 else { continue }
                let maxLen = max(pkTerm.count, pkSpan.count)
                let minLen = min(pkTerm.count, pkSpan.count)
                guard Double(minLen) / Double(maxLen) >= 0.75 else { continue }

                let distLimit = maxLen <= 5 ? 1 : 2
                let dist = boundedLevenshtein(pkSpan, pkTerm, maxDistance: distLimit)
                guard dist <= distLimit else { continue }

                let sim = 1.0 - Double(dist) / Double(maxLen)
                let consSpan = consonantSkeleton(pkSpan)
                let consDist = boundedLevenshtein(consSpan, consTerm, maxDistance: 2)

                let matches: Bool
                if maxLen <= 5 {
                    matches = dist <= 1
                        && sim >= 0.75
                        && (dist == 0 || consDist == 0 || (consDist <= 1 && pkSpan.first == pkTerm.first))
                } else if maxLen <= 7 {
                    matches = dist == 0
                        || (dist == 1 && sim >= 0.80 && consDist <= 1)
                        || (dist == 2 && sim >= 0.66 && consDist == 0 && consTerm.count >= 3)
                } else {
                    matches = dist <= 2 && sim >= 0.75 && consDist <= 1
                }
                guard matches else { continue }

                if sim > bestSim {
                    bestSim = sim
                }
            }
            if bestSim > 0.0 {
                scored.append((clean, bestSim))
            }
        }

        for item in scored.sorted(by: { $0.score > $1.score }) {
            addHint(item.term)
            if hints.count >= limit { break }
        }
        return hints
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
    aliases: [String: String],
    knownWords: Set<String> = [],
    knownPrimaryWords: Set<String> = [],
    wordConfidences: [String: Float] = [:],
    lowConfidenceThreshold: Float = 0.80,
    enablePhoneticEditDist1: Bool = true,
    language: String? = nil,
    customRescues: [FlowCustomRescueRule] = []
) -> String {
    guard !text.isEmpty else { return text }
    var mergedTerms = userTerms
    var seen = Set(userTerms.map { $0.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() })
    for term in ephemeralTerms {
        let low = term.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard !low.isEmpty, seen.insert(low).inserted else { continue }
        mergedTerms.append(term)
    }
    let rescued = applySafeASRRescues(text, terms: mergedTerms, language: language)
    let customRescued = applyCustomASRRescues(rescued, rules: customRescues, terms: mergedTerms, language: language)
    return correctDictionaryTerms(
        customRescued,
        terms: mergedTerms,
        aliases: aliases,
        knownWords: knownWords,
        knownPrimaryWords: knownPrimaryWords,
        wordConfidences: wordConfidences,
        lowConfidenceThreshold: lowConfidenceThreshold,
        enablePhoneticEditDist1: enablePhoneticEditDist1
    )
}
