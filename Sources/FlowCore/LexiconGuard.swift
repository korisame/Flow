import AppKit
import Foundation
@preconcurrency import FluidAudio

/// Aggregates token-level TDT confidences from `TokenTiming` spans into lowercase word minimums.
public enum FlowWordConfidence: Sendable {
    /// Extracts the minimum TDT token confidence observed for each lowercased alphanumeric word.
    public static func extractWordConfidences(from timings: [TokenTiming]) -> [String: Float] {
        guard !timings.isEmpty else { return [:] }
        var result: [String: Float] = [:]
        var currentWord = ""
        var currentMinConf: Float = 1.0
        var hasLetter = false

        func flushCurrent() {
            let trimmed = currentWord.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty, hasLetter else {
                currentWord = ""
                currentMinConf = 1.0
                hasLetter = false
                return
            }
            let normalized = trimmed.filter { $0.isLetter || $0.isNumber }.lowercased()
            if !normalized.isEmpty {
                if let existing = result[normalized] {
                    result[normalized] = min(existing, currentMinConf)
                } else {
                    result[normalized] = currentMinConf
                }
            }
            currentWord = ""
            currentMinConf = 1.0
            hasLetter = false
        }

        for timing in timings {
            let raw = timing.token
            let startsWord = raw.first == " " || raw.first == "\u{2581}"
            let stripped = raw.replacingOccurrences(of: "\u{2581}", with: "")
                .trimmingCharacters(in: .whitespacesAndNewlines)

            if startsWord {
                flushCurrent()
            }

            if stripped.isEmpty { continue }

            let alnum = stripped.filter { $0.isLetter || $0.isNumber }
            if alnum.isEmpty {
                // Pure punctuation token inside/after a word does not count against word confidence.
                continue
            }

            currentWord += alnum
            if alnum.contains(where: \.isLetter) {
                hasLetter = true
            }
            currentMinConf = min(currentMinConf, timing.confidence)
        }
        flushCurrent()
        return result
    }

    /// Returns lowercased words whose minimum token confidence fell strictly below `threshold`.
    public static func lowConfidenceWords(from timings: [TokenTiming], threshold: Float) -> Set<String> {
        let confidences = extractWordConfidences(from: timings)
        return Set(confidences.compactMap { word, conf in
            conf < threshold ? word : nil
        })
    }
}

/// Thread-safe IT+EN lexicon guard combining a static fallback stopword/trap set with cached `NSSpellChecker`.
public enum FlowLexiconGuard: Sendable {
    public struct LexiconResult: Sendable, Equatable {
        public let anyLanguage: Set<String>
        public let primaryOnly: Set<String>

        public init(anyLanguage: Set<String>, primaryOnly: Set<String>) {
            self.anyLanguage = anyLanguage
            self.primaryOnly = primaryOnly
        }
    }

    /// Static fallback set of frequent Italian & English common words and real-history false-positive traps
    /// so protection stays active even in stripped test/CI environments without an Italian spell dictionary.
    public static let commonWordsITEN: Set<String> = [
        // Italian function words, prepositions, pronouns, auxiliaries
        "a", "ad", "ai", "al", "all", "alla", "alle", "allo", "agli", "anche", "ancora", "allora",
        "avere", "abbiamo", "avete", "avuto", "bene", "che", "chi", "ci", "cioè", "come", "con",
        "cosa", "cose", "così", "cui", "da", "dai", "dal", "dall", "dalla", "dalle", "dallo", "dagli",
        "de", "dei", "del", "dell", "della", "delle", "dello", "degli", "di", "do", "dopo", "dove",
        "e", "ed", "egli", "era", "erano", "essere", "è", "fa", "fai", "fare", "fatto", "fino", "fra",
        "gli", "ha", "hai", "hanno", "ho", "i", "il", "in", "invece", "io", "la", "le", "lei", "li",
        "lo", "loro", "lui", "ma", "me", "meglio", "meno", "mi", "mia", "mie", "miei", "mio", "molto",
        "ne", "nei", "nel", "nell", "nella", "nelle", "nello", "negli", "nessun", "nessuno", "no", "noi",
        "non", "nostra", "nostro", "o", "od", "oggi", "ogni", "ok", "ora", "per", "perché", "perche",
        "però", "più", "poco", "poi", "potrebbe", "potremmo", "prima", "proprio", "può", "puoi",
        "qual", "quale", "quali", "quando", "quanto", "quasi", "quei", "quel", "quella", "quelle",
        "quelli", "quello", "questa", "queste", "questi", "questo", "qui", "quindi", "sara", "sarà",
        "se", "sei", "sempre", "senza", "si", "sia", "siamo", "siete", "solo", "sono", "sopra",
        "sotto", "sta", "stai", "stanno", "stato", "stessa", "stesso", "su", "sua", "sue", "sui",
        "sul", "sull", "sulla", "sulle", "sullo", "sugli", "suo", "suoi", "tanto", "te", "ti", "tra",
        "tu", "tua", "tue", "tuo", "tuoi", "tutta", "tutte", "tutti", "tutto", "un", "una", "uno",
        "va", "vai", "vedere", "vero", "vi", "via", "voi", "vostra", "vostro",
        // Real IT/EN content words observed as dictionary/CTC traps in Flow history
        "agenti", "altro", "altra", "altri", "altre", "app", "aziendale", "casa", "cara", "caro",
        "carrella", "carrelli", "carrello", "cartella", "cartelle", "chat", "check", "clara", "chiara",
        "codes", "coded", "colla", "colpa", "core", "documento", "documenti", "email", "fidanzata",
        "file", "firma", "flora", "flusso", "flow", "gioco", "gioielliere", "gioiellerie", "grazie",
        "lavoro", "libro", "mail", "metodo", "metodi", "modelli", "modello", "modo", "nota", "note",
        "parla", "parte", "pdf", "porta", "posta", "primo", "prima", "preparare", "profilo", "scelta",
        "senso", "serio", "studio", "studiare", "subito", "swift", "tempo", "testo", "vista", "python",
        "claude", "codex",
        // English common function words and traps
        "about", "after", "all", "also", "am", "an", "and", "any", "are", "as", "at", "back", "be",
        "been", "before", "being", "between", "but", "by", "came", "can", "come", "comes", "could",
        "did", "do", "does", "down", "each", "even", "every", "first", "for", "from", "get", "go",
        "goes", "good", "got", "great", "had", "has", "have", "he", "her", "here", "him", "his",
        "how", "if", "in", "into", "is", "it", "its", "just", "knew", "know", "last", "made", "make",
        "me", "more", "most", "my", "new", "no", "not", "now", "of", "old", "on", "only", "or",
        "our", "out", "over", "own", "said", "saw", "say", "see", "she", "shell", "should", "so",
        "some", "sort", "still", "such", "take", "than", "that", "the", "their", "them", "then",
        "there", "these", "they", "think", "this", "those", "thought", "to", "too", "took", "under",
        "up", "us", "very", "was", "way", "we", "well", "went", "were", "what", "when", "where",
        "which", "while", "who", "why", "will", "with", "would", "you", "your",
    ]

    private static let maxCacheEntries = 4096
    @MainActor private static var lookupCache: [String: Bool] = [:]
    @MainActor private static var availableLangSet: Set<String>? = nil

    @MainActor
    private static func isSupportedSpellLanguage(_ lang: String) -> Bool {
        if availableLangSet == nil {
            availableLangSet = Set(NSSpellChecker.shared.availableLanguages.map { $0.lowercased() })
        }
        guard let langs = availableLangSet else { return false }
        let low = lang.lowercased()
        if langs.contains(low) { return true }
        let base = low.split(separator: "_").first.map(String.init) ?? low
        return langs.contains(where: { $0 == base || $0.hasPrefix(base + "_") || $0.hasPrefix(base + "-") })
    }

    @MainActor
    private static func isSpellKnown(_ word: String, language: String, deadline: TimeInterval) -> Bool {
        let low = word.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard low.count >= 2 else { return false }
        let lang = language.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let key = "\(low)|\(lang)"
        if let cached = lookupCache[key] {
            return cached
        }
        guard ProcessInfo.processInfo.systemUptime < deadline else {
            return false
        }

        var known = false
        if isSupportedSpellLanguage(lang) {
            let ns = low as NSString
            let range = NSSpellChecker.shared.checkSpelling(
                of: low,
                startingAt: 0,
                language: lang,
                wrap: false,
                inSpellDocumentWithTag: 0,
                wordCount: nil
            )
            if range.location == NSNotFound {
                known = true
            } else if low != word, word.count == ns.length, ProcessInfo.processInfo.systemUptime < deadline {
                let casedRange = NSSpellChecker.shared.checkSpelling(
                    of: word,
                    startingAt: 0,
                    language: lang,
                    wrap: false,
                    inSpellDocumentWithTag: 0,
                    wordCount: nil
                )
                known = (casedRange.location == NSNotFound)
            }
        }
        if lookupCache.count >= maxCacheEntries {
            lookupCache.removeAll(keepingCapacity: true)
        }
        lookupCache[key] = known
        return known
    }

    @MainActor
    public static func knownWords(
        in words: [String],
        languages: [String] = ["it", "en"],
        maxBudgetSeconds: Double = 0.12
    ) -> Set<String> {
        let deadline = ProcessInfo.processInfo.systemUptime + max(0.0, maxBudgetSeconds)
        var out: Set<String> = []
        for raw in words {
            let trimmed = raw.trimmingCharacters(in: .punctuationCharacters.union(.whitespacesAndNewlines))
            guard !trimmed.isEmpty else { continue }
            let low = trimmed.lowercased()
            if commonWordsITEN.contains(low) {
                out.insert(low)
                continue
            }
            for lang in languages {
                if isSpellKnown(trimmed, language: lang, deadline: deadline) {
                    out.insert(low)
                    break
                }
            }
        }
        return out
    }

    @MainActor
    public static func knownWords(
        in words: [String],
        primaryLanguage: String?,
        maxBudgetSeconds: Double = 0.12
    ) -> LexiconResult {
        let deadline = ProcessInfo.processInfo.systemUptime + max(0.0, maxBudgetSeconds)
        let primary = primaryLanguage?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let validPrimary = (primary == "it" || primary == "en") ? primary : nil
        let remainingBudget = max(0.0, deadline - ProcessInfo.processInfo.systemUptime)
        let anySet = knownWords(in: words, languages: ["it", "en"], maxBudgetSeconds: remainingBudget)
        var primarySet: Set<String> = []
        if let validPrimary {
            for raw in words {
                let trimmed = raw.trimmingCharacters(in: .punctuationCharacters.union(.whitespacesAndNewlines))
                guard !trimmed.isEmpty else { continue }
                let low = trimmed.lowercased()
                if isSpellKnown(trimmed, language: validPrimary, deadline: deadline) {
                    primarySet.insert(low)
                } else if validPrimary == "it",
                          commonWordsITEN.contains(low),
                          !isSpellKnown(trimmed, language: "en", deadline: deadline) {
                    primarySet.insert(low)
                }
            }
        } else {
            primarySet = anySet
        }
        return LexiconResult(anyLanguage: anySet, primaryOnly: primarySet)
    }

    private static func boundedEditDistance(_ a: String, _ b: String, maxd: Int) -> Int {
        let ca = Array(a), cb = Array(b)
        let la = ca.count, lb = cb.count
        if abs(la - lb) > maxd { return maxd + 1 }
        if la == 0 { return lb }
        if lb == 0 { return la }
        var prev = Array(0...lb)
        for i in 1...la {
            var cur = [Int](repeating: 0, count: lb + 1)
            cur[0] = i
            var rowBest = cur[0]
            let ai = ca[i - 1]
            for k in 1...lb {
                let cost = ai == cb[k - 1] ? 0 : 1
                cur[k] = min(prev[k] + 1, cur[k - 1] + 1, prev[k - 1] + cost)
                if cur[k] < rowBest { rowBest = cur[k] }
            }
            if rowBest > maxd { return maxd + 1 }
            prev = cur
        }
        return prev[lb]
    }

    /// Filters unique words down to tokens that could plausibly be evaluated against configured
    /// dictionary/ephemeral terms, avoiding unnecessary NSSpellChecker IPC on unrelated words.
    public static func candidateWordsNeedingSpellCheck(from words: [String], terms: [String]) -> [String] {
        guard !words.isEmpty, !terms.isEmpty else { return [] }
        var singleKeys: [String] = []
        var singlePKs: [String] = []
        var multiComponents: Set<String> = []
        var multiComponentPKs: [String] = []
        var longSingleKeys: [(key: String, pk: String)] = []

        for rawTerm in terms {
            let trimmed = rawTerm.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty else { continue }
            let parts = trimmed.split(whereSeparator: { $0.isWhitespace || $0 == "-" }).map { $0.lowercased() }
            guard !parts.isEmpty else { continue }
            if parts.count == 1 {
                let key = parts[0]
                guard key.count >= 5 else { continue }
                let pk = phoneticKeyITEN(key)
                singleKeys.append(key)
                if !pk.isEmpty { singlePKs.append(pk) }
                if key.count >= 6 && !pk.isEmpty {
                    longSingleKeys.append((key, pk))
                }
            } else {
                let joinedTerm = parts.joined()
                let joinedPK = phoneticKeyITEN(joinedTerm)
                if joinedTerm.count >= 6 && !joinedPK.isEmpty {
                    longSingleKeys.append((joinedTerm, joinedPK))
                }
                for p in parts where p.count >= 3 {
                    multiComponents.insert(p)
                    let pk = phoneticKeyITEN(p)
                    if !pk.isEmpty { multiComponentPKs.append(pk) }
                }
            }
        }

        if singleKeys.isEmpty && multiComponents.isEmpty { return [] }

        var out: [String] = []
        let lows = words.map { $0.lowercased() }
        for (idx, word) in words.enumerated() {
            let low = lows[idx]
            guard low.count >= 2, !commonWordsITEN.contains(low) else { continue }
            var needed = false

            if low.count >= 4 {
                if let first = low.first {
                    for key in singleKeys where key.first == first && abs(key.count - low.count) <= 2 {
                        if boundedEditDistance(low, key, maxd: 2) <= 2 {
                            needed = true
                            break
                        }
                    }
                }
                let pkLow = needed ? "" : phoneticKeyITEN(low)
                if !needed && pkLow.count >= 4 {
                    for pk in singlePKs where abs(pk.count - pkLow.count) <= 1 {
                        if pk == pkLow || boundedEditDistance(pkLow, pk, maxd: 1) <= 1 {
                            needed = true
                            break
                        }
                    }
                }
                if !needed && multiComponents.contains(low) {
                    needed = true
                }
                if !needed && pkLow.count >= 4 {
                    for pk in multiComponentPKs where abs(pk.count - pkLow.count) <= 1 {
                        if pk == pkLow || boundedEditDistance(pkLow, pk, maxd: 1) <= 1 {
                            needed = true
                            break
                        }
                    }
                }
            }

            if !needed && !longSingleKeys.isEmpty {
                let neighbors: [String] = [
                    idx > 0 ? lows[idx - 1] + low : "",
                    idx + 1 < lows.count ? low + lows[idx + 1] : "",
                ]
                for joined in neighbors where joined.count >= 6 {
                    let pkJoined = phoneticKeyITEN(joined)
                    guard pkJoined.count >= 5 else { continue }
                    if longSingleKeys.contains(where: {
                        abs($0.pk.count - pkJoined.count) <= 1 && boundedEditDistance(pkJoined, $0.pk, maxd: 1) <= 1
                    }) {
                        needed = true
                        break
                    }
                }
            }

            if needed {
                out.append(word)
            }
        }
        return out
    }

    /// Extracts unique alphabetic tokens from raw text in order of appearance.
    public static func extractUniqueWords(from text: String) -> [String] {
        var seen: Set<String> = []
        var out: [String] = []
        for part in text.split(whereSeparator: { !$0.isLetter }) {
            let token = String(part)
            let low = token.lowercased()
            if low.count >= 2 && seen.insert(low).inserted {
                out.append(token)
            }
        }
        return out
    }
}
