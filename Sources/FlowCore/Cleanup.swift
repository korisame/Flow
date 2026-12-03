import Foundation

public protocol CleanupLLM: Sendable {
    func generate(messages: [(role: String, content: String)], maxTokens: Int) -> String?
}

public struct ChatMessage: Sendable, Equatable {
    public let role: String
    public let content: String

    public init(role: String, content: String) {
        self.role = role
        self.content = content
    }
}

/// Optional offline punctuation cleanup wrapper.
public final class AICleanup: @unchecked Sendable {
    public static let supportedPunctuationLanguages: Set<String> = ["it", "en", "fr", "de", "nl"]

    let cfg: FlowConfig
    public var llm: CleanupLLM?

    public init(cfg: FlowConfig, llm: CleanupLLM? = nil) {
        self.cfg = cfg
        self.llm = llm
    }

    public var backend: String {
        let b = cfg.aiBackend
        if b == "none" || b == "local" { return b }
        return "local"
    }

    public func isEnabled() -> Bool { backend != "none" }

    /// FullStop inserts punctuation in ~20ms, so two-phase draft replacement is unnecessary
    /// and reserved strictly for slow multi-second generative models.
    public var prefersTwoPhasePaste: Bool {
        !(llm is LocalCleanupModel)
    }

    /// Mirrors `clean(_:language:force:)` preconditions so callers never trigger
    /// speculative draft replacement when cleanup will not actually run.
    public func wouldRunModel(_ input: String, language: String? = nil, force: Bool = false) -> Bool {
        let text = input.trimmingCharacters(in: .whitespacesAndNewlines)
        if text.isEmpty || !isEnabled() || llm == nil { return false }
        if llm is LocalCleanupModel {
            if text.utf8.count > 16_000 { return false }
            if !force, let language = language?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
               !language.isEmpty,
               !Self.supportedPunctuationLanguages.contains(language) {
                return false
            }
        }
        return true
    }

    public func clean(
        _ input: String,
        appBundle: String? = nil,
        language: String? = nil,
        force: Bool = false
    ) -> String {
        let text = input.trimmingCharacters(in: .whitespacesAndNewlines)
        guard wouldRunModel(text, language: language, force: force), let llm else {
            return text
        }
        return llm.generate(messages: [("user", text)], maxTokens: 0) ?? text
    }
}
