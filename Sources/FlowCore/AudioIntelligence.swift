import Foundation
@preconcurrency import FluidAudio

/// Optional neural noise suppression & dereverberation powered by FluidAudio's LocalVQE.
/// Lazy-loaded only when enabled and automatically evicted when freeing memory.
public actor FlowAudioEnhancer {
    private var manager: LocalVqeManager?
    private var failed = false

    public init() {}

    public func enhance(_ samples: [Float], enabled: Bool) async -> [Float] {
        guard enabled, !failed, samples.count >= LocalVqeManager.hopSize else { return samples }
        do {
            let vqe: LocalVqeManager
            if let existing = manager {
                vqe = existing
            } else {
                let loaded = try await LocalVqeManager()
                manager = loaded
                vqe = loaded
                flowLog("[vqe] LocalVQE neural speech enhancement ready")
            }
            let silenceRef = [Float](repeating: 0, count: samples.count)
            let cleaned = try await vqe.process(mic: samples, reference: silenceRef)
            return cleaned.count == samples.count ? cleaned : samples
        } catch {
            failed = true
            flowLog("[vqe] enhancement unavailable (\(error.localizedDescription)); using raw mic audio")
            return samples
        }
    }

    public func unload() {
        manager = nil
    }
}

/// Optional acoustic CTC keyword rescorer (`parakeet-ctc-110m`) paired with Parakeet TDT
/// token timings for high-precision proper noun / vocabulary boosting.
public actor FlowAcousticVocabBooster {
    public struct Options: Sendable, Equatable {
        public var cbw: Float
        public var minSimilarity: Float
        public var spotterRescueEnabled: Bool
        public var spotterRescueMinSimilarity: Float
        public var spotterRescueMultiWordMinSimilarity: Float
        public var confidentWordBiasGate: Bool
        public var englishOnly: Bool
        public var usePreflight: Bool
        public var applyLexiconVeto: Bool
        public var lexiconVetoMinConfidence: Float
        public var lexiconVetoCloseSimilarity: Float

        public static let `default` = Options()

        public init(
            cbw: Float = 0.0,
            minSimilarity: Float = 0.72,
            spotterRescueEnabled: Bool = false,
            spotterRescueMinSimilarity: Float = 0.70,
            spotterRescueMultiWordMinSimilarity: Float = 0.75,
            confidentWordBiasGate: Bool = true,
            englishOnly: Bool = true,
            usePreflight: Bool = true,
            applyLexiconVeto: Bool = true,
            lexiconVetoMinConfidence: Float = 0.92,
            lexiconVetoCloseSimilarity: Float = 0.80
        ) {
            self.cbw = cbw
            self.minSimilarity = minSimilarity
            self.spotterRescueEnabled = spotterRescueEnabled
            self.spotterRescueMinSimilarity = spotterRescueMinSimilarity
            self.spotterRescueMultiWordMinSimilarity = spotterRescueMultiWordMinSimilarity
            self.confidentWordBiasGate = confidentWordBiasGate
            self.englishOnly = englishOnly
            self.usePreflight = usePreflight
            self.applyLexiconVeto = applyLexiconVeto
            self.lexiconVetoMinConfidence = lexiconVetoMinConfidence
            self.lexiconVetoCloseSimilarity = lexiconVetoCloseSimilarity
        }

        var cacheSignature: String {
            [
                String(format: "%.3f", cbw),
                String(format: "%.3f", minSimilarity),
                spotterRescueEnabled ? "1" : "0",
                String(format: "%.3f", spotterRescueMinSimilarity),
                String(format: "%.3f", spotterRescueMultiWordMinSimilarity),
                confidentWordBiasGate ? "1" : "0",
            ].joined(separator: "|")
        }
    }

    public struct ReplacementEvent: Sendable, Equatable {
        public let original: String
        public let replacement: String
        public let reason: String

        public init(original: String, replacement: String, reason: String) {
            self.original = original
            self.replacement = replacement
            self.reason = reason
        }
    }

    public struct RescoreDetail: Sendable, Equatable {
        public let text: String
        public let applied: [ReplacementEvent]
        public let vetoed: [ReplacementEvent]
        public let skippedReason: String?

        public init(
            text: String,
            applied: [ReplacementEvent] = [],
            vetoed: [ReplacementEvent] = [],
            skippedReason: String? = nil
        ) {
            self.text = text
            self.applied = applied
            self.vetoed = vetoed
            self.skippedReason = skippedReason
        }
    }

    private var ctcModels: CtcModels?
    private var cachedSession: VocabularyBoostingSession?
    private var cachedKey: String = ""
    private var failed = false

    public init() {}

    public func rescoreDetailed(
        text: String,
        tokenTimings: [TokenTiming]?,
        audioSamples: [Float],
        terms: [String],
        enabled: Bool,
        language: String? = nil,
        wordConfidences: [String: Float] = [:],
        knownWords: Set<String> = [],
        options: Options = .default
    ) async -> RescoreDetail {
        guard enabled else { return RescoreDetail(text: text, skippedReason: "disabled") }
        guard !failed else { return RescoreDetail(text: text, skippedReason: "failed") }
        guard let tokenTimings, !tokenTimings.isEmpty, !audioSamples.isEmpty else {
            return RescoreDetail(text: text, skippedReason: "missing_inputs")
        }

        if options.englishOnly && !FlowLanguage.isConfidentlyEnglish(text, detectedLanguage: language) {
            return RescoreDetail(text: text, skippedReason: "non_english")
        }

        let cleanedTerms = Array(
            Set(terms.map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }.filter { $0.count >= 3 })
        ).sorted()
        guard !cleanedTerms.isEmpty else { return RescoreDetail(text: text, skippedReason: "empty_terms") }

        do {
            let key = options.cacheSignature + "\n" + cleanedTerms.joined(separator: "\n")
            let session: VocabularyBoostingSession
            if let existing = cachedSession, cachedKey == key {
                session = existing
            } else {
                let models: CtcModels
                if let loaded = ctcModels {
                    models = loaded
                } else {
                    models = try await CtcModels.downloadAndLoad(variant: .ctc110m)
                    ctcModels = models
                }
                let customTerms = cleanedTerms.map { CustomVocabularyTerm(text: $0) }
                let context = CustomVocabularyContext(terms: customTerms, minTermLength: 3)
                let rescorerConfig = VocabularyRescorer.Config(
                    spotterRescueMinSimilarity: options.spotterRescueMinSimilarity,
                    spotterRescueMultiWordMinSimilarity: options.spotterRescueMultiWordMinSimilarity,
                    spotterRescueEnabled: options.spotterRescueEnabled,
                    confidentWordBiasGate: options.confidentWordBiasGate
                )
                let created = try await VocabularyBoostingSession(
                    vocabulary: context,
                    ctcModels: models,
                    config: rescorerConfig,
                    thresholds: VocabularyBoostingSession.Thresholds(
                        cbw: options.cbw,
                        minSimilarity: options.minSimilarity
                    )
                )
                cachedSession = created
                cachedKey = key
                session = created
                flowLog("[vocab-ctc] CTC keyword boosting ready (\(cleanedTerms.count) terms)")
            }

            if options.usePreflight,
               !session.hasCTCRescoringCandidates(text: text, tokenTimings: tokenTimings) {
                return RescoreDetail(text: text, skippedReason: "preflight_no_candidates")
            }

            guard let output = await session.rescore(
                text: text,
                tokenTimings: tokenTimings,
                audioSamples: audioSamples
            ), output.wasModified else {
                return RescoreDetail(text: text)
            }

            let candidates = output.replacements.filter { $0.shouldReplace }
            guard !candidates.isEmpty else {
                return RescoreDetail(text: text)
            }

            var accepted: [ReplacementEvent] = []
            var vetoed: [ReplacementEvent] = []

            for r in candidates {
                let orig = r.originalWord
                let repl = (r.replacementWord ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
                let event = ReplacementEvent(original: orig, replacement: repl, reason: r.reason)
                if options.applyLexiconVeto,
                   let vetoReason = Self.vetoReason(
                       original: orig,
                       replacement: repl,
                       wordConfidences: wordConfidences,
                       knownWords: knownWords,
                       options: options
                   ) {
                    vetoed.append(ReplacementEvent(original: orig, replacement: repl, reason: "\(r.reason) [\(vetoReason)]"))
                    flowLog("[vocab-ctc] vetoed '\(orig)' -> '\(repl)' (\(vetoReason))")
                } else if !repl.isEmpty {
                    accepted.append(event)
                    flowLog("[vocab-ctc] '\(orig)' -> '\(repl)' (\(r.reason))")
                }
            }

            if accepted.isEmpty {
                return RescoreDetail(text: text, applied: [], vetoed: vetoed)
            }
            if vetoed.isEmpty {
                let cleanedOut = output.text.trimmingCharacters(in: .whitespacesAndNewlines)
                return RescoreDetail(
                    text: cleanedOut.isEmpty ? text : cleanedOut,
                    applied: accepted,
                    vetoed: []
                )
            }

            let selectivelyApplied = Self.applySelectedReplacements(accepted, to: text)
            return RescoreDetail(
                text: selectivelyApplied.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ? text : selectivelyApplied,
                applied: accepted,
                vetoed: vetoed
            )
        } catch {
            failed = true
            flowLog("[vocab-ctc] CTC boosting unavailable (\(error.localizedDescription)); using text dictionary")
            return RescoreDetail(text: text, skippedReason: "error")
        }
    }

    public func rescoreIfBeneficial(
        text: String,
        tokenTimings: [TokenTiming]?,
        audioSamples: [Float],
        terms: [String],
        enabled: Bool,
        language: String? = nil,
        wordConfidences: [String: Float] = [:],
        knownWords: Set<String> = [],
        options: Options = .default
    ) async -> String {
        await rescoreDetailed(
            text: text,
            tokenTimings: tokenTimings,
            audioSamples: audioSamples,
            terms: terms,
            enabled: enabled,
            language: language,
            wordConfidences: wordConfidences,
            knownWords: knownWords,
            options: options
        ).text
    }

    private static func vetoReason(
        original: String,
        replacement: String,
        wordConfidences: [String: Float],
        knownWords: Set<String>,
        options: Options
    ) -> String? {
        guard !replacement.isEmpty else { return "empty_replacement" }
        let origWords = original.split(whereSeparator: { !$0.isLetter && !$0.isNumber })
            .map { $0.lowercased() }
            .filter { !$0.isEmpty }
        guard !origWords.isEmpty else { return "no_alpha_words" }

        let origJoined = origWords.joined(separator: "")
        let replJoined = replacement.filter { $0.isLetter || $0.isNumber }.lowercased()
        if origJoined == replJoined {
            // Case-only normalization is safe to accept.
            return nil
        }

        if origWords.count == 1, let w = origWords.first {
            if FlowLexiconGuard.commonWordsITEN.contains(w) {
                return "common_word"
            }
            let sim = normalizedCharSimilarity(origJoined, replJoined)
            if knownWords.contains(w),
               (wordConfidences[w] ?? 0) >= options.lexiconVetoMinConfidence,
               sim < options.lexiconVetoCloseSimilarity {
                return String(format: "confident_known_word(conf=%.2f,sim=%.2f)", wordConfidences[w] ?? 0, sim)
            }
        } else {
            if origWords.allSatisfy({ FlowLexiconGuard.commonWordsITEN.contains($0) }) {
                return "all_common_words"
            }
            let sim = normalizedCharSimilarity(origJoined, replJoined)
            if origWords.allSatisfy({ knownWords.contains($0) && (wordConfidences[$0] ?? 0) >= options.lexiconVetoMinConfidence }),
               sim < options.lexiconVetoCloseSimilarity {
                return String(format: "confident_known_phrase(sim=%.2f)", sim)
            }
        }
        return nil
    }

    private static func normalizedCharSimilarity(_ a: String, _ b: String) -> Float {
        let ca = Array(a), cb = Array(b)
        let maxLen = max(ca.count, cb.count)
        guard maxLen > 0 else { return 1.0 }
        var prev = Array(0...cb.count)
        for i in 1...ca.count {
            var cur = [Int](repeating: 0, count: cb.count + 1)
            cur[0] = i
            for j in 1...cb.count {
                let cost = ca[i - 1] == cb[j - 1] ? 0 : 1
                cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
            }
            prev = cur
        }
        return 1.0 - Float(prev[cb.count]) / Float(maxLen)
    }

    private static func applySelectedReplacements(_ events: [ReplacementEvent], to text: String) -> String {
        var result = text
        let sorted = events.sorted { $0.original.count > $1.original.count }
        for ev in sorted {
            let cleanOrig = ev.original.trimmingCharacters(in: .punctuationCharacters.union(.whitespacesAndNewlines))
            guard !cleanOrig.isEmpty else { continue }
            let escaped = NSRegularExpression.escapedPattern(for: cleanOrig)
                .replacingOccurrences(of: "\\ ", with: "\\s+")
            guard let re = try? NSRegularExpression(pattern: "\\b\(escaped)\\b", options: []) else { continue }
            let ns = result as NSString
            let replaced = re.stringByReplacingMatches(
                in: result,
                range: NSRange(location: 0, length: ns.length),
                withTemplate: NSRegularExpression.escapedTemplate(for: ev.replacement)
            )
            result = replaced
        }
        return result
    }

    public func unload() {
        cachedSession = nil
        cachedKey = ""
        ctcModels = nil
    }
}
