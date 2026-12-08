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
    private var ctcModels: CtcModels?
    private var cachedSession: VocabularyBoostingSession?
    private var cachedKey: String = ""
    private var failed = false

    public init() {}

    public func rescoreIfBeneficial(
        text: String,
        tokenTimings: [TokenTiming]?,
        audioSamples: [Float],
        terms: [String],
        enabled: Bool
    ) async -> String {
        guard enabled, !failed else { return text }
        guard let tokenTimings, !tokenTimings.isEmpty, !audioSamples.isEmpty else { return text }

        let cleanedTerms = Array(
            Set(terms.map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }.filter { $0.count >= 3 })
        ).sorted()
        guard !cleanedTerms.isEmpty else { return text }

        do {
            let key = cleanedTerms.joined(separator: "\n")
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
                    spotterRescueMinSimilarity: 0.60,
                    spotterRescueMultiWordMinSimilarity: 0.65,
                    confidentWordBiasGate: true
                )
                let created = try await VocabularyBoostingSession(
                    vocabulary: context,
                    ctcModels: models,
                    config: rescorerConfig,
                    thresholds: VocabularyBoostingSession.Thresholds(cbw: nil, minSimilarity: 0.65)
                )
                cachedSession = created
                cachedKey = key
                session = created
                flowLog("[vocab-ctc] CTC keyword boosting ready (\(cleanedTerms.count) terms)")
            }

            if let output = await session.rescore(
                text: text,
                tokenTimings: tokenTimings,
                audioSamples: audioSamples
            ), output.wasModified, !output.text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                return output.text
            }
        } catch {
            failed = true
            flowLog("[vocab-ctc] CTC boosting unavailable (\(error.localizedDescription)); using text dictionary")
        }
        return text
    }

    public func unload() {
        cachedSession = nil
        cachedKey = ""
        ctcModels = nil
    }
}
