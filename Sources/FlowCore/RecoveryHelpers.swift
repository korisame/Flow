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

    public static func detect(_ text: String) -> String? {
        let recognizer = NLLanguageRecognizer()
        recognizer.processString(text)
        return recognizer.dominantLanguage?.rawValue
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

        if words.count <= 2 {
            if enScore >= 0.60 { return true }
            if (detectedLanguage?.lowercased() == "en" || recognizer.dominantLanguage == .english),
               enScore >= 0.40 {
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
