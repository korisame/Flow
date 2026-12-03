import Foundation
import NaturalLanguage
@preconcurrency import FluidAudio

public enum FlowLanguage {
    public static func detect(_ text: String) -> String? {
        let recognizer = NLLanguageRecognizer()
        recognizer.processString(text)
        return recognizer.dominantLanguage?.rawValue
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
    let compact = text.filter { !$0.isWhitespace }
    return compact.count >= 20 && Set(compact).count <= 2
}
