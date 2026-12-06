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

/// Optional offline cleanup wrapper supporting FullStop punctuation and Apple FoundationModels.
public final class AICleanup: @unchecked Sendable {
    public static let supportedPunctuationLanguages: Set<String> = ["it", "en", "fr", "de", "nl"]
    public static let autoPromptMinChars = 140

    let cfg: FlowConfig
    public var llm: CleanupLLM?
    public var appleLLM: FlowAppleIntelligence?

    public init(cfg: FlowConfig, llm: CleanupLLM? = nil, appleLLM: FlowAppleIntelligence? = nil) {
        self.cfg = cfg
        self.llm = llm
        self.appleLLM = appleLLM
    }

    public var backend: String {
        let b = cfg.aiBackend
        if b == "none" || b == "local" { return b }
        if b == "apple" {
            return FlowAppleIntelligence.isAvailable ? "apple" : "local"
        }
        return "local"
    }

    public func isEnabled() -> Bool { backend != "none" }

    /// FullStop inserts punctuation in ~20ms, so two-phase draft replacement is reserved
    /// strictly for multi-second generative models (such as Apple Intelligence or external LLMs).
    public var prefersTwoPhasePaste: Bool {
        if backend == "apple" { return true }
        return !(llm is LocalCleanupModel)
    }

    /// Mirrors `clean(_:language:force:)` preconditions so callers never trigger
    /// speculative draft replacement when cleanup will not actually run.
    public func wouldRunModel(
        _ input: String,
        mode: FlowDictationMode = .normal,
        language: String? = nil,
        force: Bool = false
    ) -> Bool {
        let text = input.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty, text.utf8.count <= 16_000 else { return false }
        if mode == .prompt && appleLLM != nil && FlowAppleIntelligence.isAvailable {
            return true
        }
        if !isEnabled() { return false }
        if backend == "apple" {
            return appleLLM != nil && FlowAppleIntelligence.isAvailable
        }
        guard let llm else { return false }
        if llm is LocalCleanupModel {
            if !force, let language = language?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
               !language.isEmpty,
               !Self.supportedPunctuationLanguages.contains(language) {
                return false
            }
        }
        return true
    }

    /// Returns whether `clean(_:mode:appBundle:appName:...)` will route the utterance
    /// through Apple Intelligence Prompt Mode formatting.
    public func willUsePromptMode(
        _ input: String,
        mode: FlowDictationMode,
        appBundle: String? = nil,
        appName: String? = nil,
        smartAppModes: Bool = true
    ) -> Bool {
        let text = input.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty, text.utf8.count <= 16_000 else { return false }
        guard appleLLM != nil && FlowAppleIntelligence.isAvailable else { return false }
        if mode == .prompt { return true }
        guard backend == "apple", smartAppModes else { return false }
        let appMode = FlowAppModeClassifier.classify(bundleId: appBundle, appName: appName)
        return appMode == .codingAI && text.count >= Self.autoPromptMinChars
    }

    public func clean(
        _ input: String,
        appBundle: String? = nil,
        language: String? = nil,
        force: Bool = false
    ) -> String {
        let text = input.trimmingCharacters(in: .whitespacesAndNewlines)
        guard wouldRunModel(text, language: language, force: force) else {
            return text
        }
        if backend == "apple", let appleLLM {
            return appleLLM.generate(messages: [("user", text)], maxTokens: 0) ?? text
        }
        guard let llm else { return text }
        return llm.generate(messages: [("user", text)], maxTokens: 0) ?? text
    }

    public func clean(
        _ input: String,
        mode: FlowDictationMode,
        appBundle: String? = nil,
        appName: String? = nil,
        language: String? = nil,
        contextTerms: [String] = [],
        smartAppModes: Bool = true,
        force: Bool = false
    ) async -> String {
        let text = input.trimmingCharacters(in: .whitespacesAndNewlines)
        guard wouldRunModel(text, mode: mode, language: language, force: force) else {
            return text
        }
        let appMode = smartAppModes
            ? FlowAppModeClassifier.classify(bundleId: appBundle, appName: appName)
            : .general

        if willUsePromptMode(
            text,
            mode: mode,
            appBundle: appBundle,
            appName: appName,
            smartAppModes: smartAppModes
        ), let appleLLM {
            switch await appleLLM.formatPromptAttempt(
                text,
                contextTerms: contextTerms,
                languageHint: language
            ) {
            case .formatted(let formatted):
                return formatted
            case .failed:
                return text
            case .rejected:
                if !isEnabled() { return text }
            }
        }
        if backend == "apple", let appleLLM {
            if let polished = await appleLLM.cleanup(
                text,
                contextTerms: contextTerms,
                appMode: appMode,
                languageHint: language
            ) {
                return polished
            }
            return text
        }
        guard let llm else { return text }
        return llm.generate(messages: [("user", text)], maxTokens: 0) ?? text
    }
}
