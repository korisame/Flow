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
    private static func isSpellKnown(_ word: String, language: String) -> Bool {
        let low = word.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard low.count >= 2 else { return false }
        let lang = language.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let key = "\(low)|\(lang)"
        if let cached = lookupCache[key] {
            return cached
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
            } else if low != word, word.count == ns.length {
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
        lookupCache[key] = known
        return known
    }

    @MainActor
    public static func knownWords(in words: [String], languages: [String] = ["it", "en"]) -> Set<String> {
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
                if isSpellKnown(trimmed, language: lang) {
                    out.insert(low)
                    break
                }
            }
        }
        return out
    }

    @MainActor
    public static func knownWords(in words: [String], primaryLanguage: String?) -> LexiconResult {
        let primary = primaryLanguage?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let validPrimary = (primary == "it" || primary == "en") ? primary : nil
        let anySet = knownWords(in: words, languages: ["it", "en"])
        var primarySet: Set<String> = []
        if let validPrimary {
            for raw in words {
                let trimmed = raw.trimmingCharacters(in: .punctuationCharacters.union(.whitespacesAndNewlines))
                guard !trimmed.isEmpty else { continue }
                let low = trimmed.lowercased()
                if isSpellKnown(trimmed, language: validPrimary) {
                    primarySet.insert(low)
                } else if validPrimary == "it", commonWordsITEN.contains(low), !isSpellKnown(trimmed, language: "en") {
                    primarySet.insert(low)
                }
            }
        } else {
            primarySet = anySet
        }
        return LexiconResult(anyLanguage: anySet, primaryOnly: primarySet)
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
