import Foundation
import NaturalLanguage
@preconcurrency import FluidAudio

public enum FlowLanguage {
    private static let italianDiacritics = CharacterSet(charactersIn: "àèéìòùÀÈÉÌÒÙ")
    private static let italianFunctionMarkers: Set<String> = [
        "per", "poi", "che", "della", "dello", "degli", "delle", "nella", "nelle",
        "nel", "nei", "non", "sono", "questo", "questa", "questi", "queste",
        "quello", "quella", "quelli", "quelle", "anche", "molto", "tutto", "tutti",
        "allora", "quindi", "perché", "perche", "ciao", "grazie", "sulla", "sulle",
        "sullo", "dalla", "dalle", "dallo", "alla", "alle", "allo", "agli",
        "fra", "tra", "puoi", "può", "fatto", "essere", "hanno", "abbiamo",
        "potremmo", "fidanzata", "vorrei", "comunque", "invece", "proprio",
    ]

    public static func detect(
        _ text: String,
        preferredLanguages: [String] = Locale.preferredLanguages
    ) -> String? {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return nil }
        let recognizer = NLLanguageRecognizer()
        recognizer.processString(trimmed)
        let dominant = recognizer.dominantLanguage
        let hyps = recognizer.languageHypotheses(withMaximum: 5)
        let topScore = dominant.flatMap { hyps[$0] } ?? 0

        var preferredCodes: [String] = []
        var seen: Set<String> = []
        for raw in preferredLanguages {
            let primary = String(
                raw.trimmingCharacters(in: .whitespacesAndNewlines)
                    .lowercased()
                    .split(whereSeparator: { $0 == "-" || $0 == "_" })
                    .first ?? ""
            )
            guard primary.count == 2, primary.allSatisfy({ $0.isASCII && $0.isLetter }) else { continue }
            if seen.insert(primary).inserted {
                preferredCodes.append(primary)
                if preferredCodes.count >= 3 { break }
            }
        }

        if let dominant, preferredCodes.contains(dominant.rawValue) {
            return dominant.rawValue
        }

        if !preferredCodes.isEmpty && (trimmed.count < 35 || topScore < 0.75) {
            let words = trimmed.split(whereSeparator: { !$0.isLetter }).map { $0.lowercased() }
            let looksItalian = trimmed.rangeOfCharacter(from: italianDiacritics) != nil
                || words.contains(where: { italianFunctionMarkers.contains($0) })
            if looksItalian && (preferredCodes.contains("it") || dominant == nil) {
                return "it"
            }

            var bestPrefCode: String? = nil
            var bestPrefScore = 0.0
            for code in preferredCodes {
                let score = hyps[NLLanguage(rawValue: code)] ?? 0
                if score > bestPrefScore {
                    bestPrefScore = score
                    bestPrefCode = code
                }
            }
            if let bestPrefCode, bestPrefScore >= 0.15 {
                return bestPrefCode
            }

            let letters = trimmed.unicodeScalars.filter { CharacterSet.letters.contains($0) }
            let isLatinOnly = !letters.isEmpty && letters.allSatisfy { $0.value <= 0x024F }
            if isLatinOnly && words.count <= 2 && trimmed.count < 25 && topScore < 0.97 {
                if let bestPrefCode, bestPrefScore >= 0.02 {
                    return bestPrefCode
                }
                if let firstPref = preferredCodes.first {
                    return firstPref
                }
            }
            if trimmed.count < 25 && topScore < 0.70, let firstPref = preferredCodes.first {
                return firstPref
            }
        }

        return dominant?.rawValue
    }

    public static func isConfidentlyEnglish(_ text: String, detectedLanguage: String? = nil) -> Bool {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return false }

        if let detected = detectedLanguage?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
           !detected.isEmpty,
           detected != "en" {
            return false
        }

        if trimmed.rangeOfCharacter(from: italianDiacritics) != nil {
            return false
        }

        let words = trimmed.split(whereSeparator: { !$0.isLetter })
            .map { $0.lowercased() }
            .filter { !$0.isEmpty }
        guard !words.isEmpty else { return false }

        if words.contains(where: { italianFunctionMarkers.contains($0) }) {
            return false
        }

        let recognizer = NLLanguageRecognizer()
        recognizer.processString(trimmed)
        let hyps = recognizer.languageHypotheses(withMaximum: 4)
        let enScore = hyps[.english] ?? 0
        let itScore = hyps[.italian] ?? 0
        let esScore = hyps[.spanish] ?? 0

        guard itScore < 0.15, esScore < 0.15 else { return false }

        let topOther = hyps.filter { $0.key != .english }.values.max() ?? 0

        if words.count <= 2 {
            if enScore >= 0.60 { return true }
            if detectedLanguage?.lowercased() == "en", (enScore >= 0.40 || topOther < 0.70) {
                return true
            }
            if recognizer.dominantLanguage == .english, enScore >= 0.40 {
                return true
            }
            return false
        }

        return enScore >= 0.70
    }
}

public enum WavIO {
    public static func loadAsFlowSamples(_ url: URL) throws -> [Float] {
        try AudioConverter().resampleAudioFile(url)
    }
}

private let STOCK_PHRASE_REGEX = try! NSRegularExpression(
    pattern: "(?i)\\[(musica|applausi|risate|music|applause)\\]"
)

public func stripStockPhrases(_ text: String) -> String {
    regexReplace(text, re: STOCK_PHRASE_REGEX, with: "")
}

public func stripTrailingRepeat(_ text: String) -> String { stripRepeatLoop(text) }

public func stripTrailingEcho(_ text: String) -> String {
    text
}

public func isHallucination(_ text: String, expectedLanguage: String?) -> Bool {
    let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
    guard !trimmed.isEmpty else { return false }
    let compact = trimmed.filter { !$0.isWhitespace }
    if compact.count >= 20 && Set(compact).count <= 2 {
        return true
    }

    // Catch isolated single-token Cyrillic hallucinations (e.g. "Эпой") emitted on Latin dictations.
    let latinLangs: Set<String> = ["it", "en", "es", "fr", "de", "pt", "nl", "pl"]
    let lang = expectedLanguage?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    let allowedLang = (lang == nil || lang == "ru" || latinLangs.contains(lang ?? ""))
    let words = trimmed.split(whereSeparator: { $0.isWhitespace })
    if allowedLang, words.count == 1, compact.unicodeScalars.count <= 8 {
        let letters = compact.unicodeScalars.filter { CharacterSet.letters.contains($0) }
        if !letters.isEmpty && letters.allSatisfy({ (0x0400...0x052F).contains($0.value) }) {
            return true
        }
    }
    return false
}
