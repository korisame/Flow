import Foundation
import FluidAudio

/// ASR engine: Parakeet Ultra (CoreML via FluidAudio).
public final class Transcriber {
    public static let modelRepository = "FluidInference/parakeet-ultra-coreml"
    public static let modelRevision = "95eaa59a39d4394f047a4dc5cce480388a60d1b6"
    public static let selectedModelLabel = "\(modelRepository)@\(modelRevision)"
    public let modelLabel = Transcriber.selectedModelLabel

    private struct LoadedModel {
        let manager: AsrManager
        let decoderLayers: Int
    }

    private let session = ModelSession<LoadedModel>(load: {
        var revisionOverrides = ModelRegistry.revisionOverrides
        revisionOverrides[Transcriber.modelRepository] = Transcriber.modelRevision
        ModelRegistry.revisionOverrides = revisionOverrides
        let models = try await AsrModels.downloadAndLoad(version: .ultra)
        let manager = AsrManager(config: .default)
        try await manager.loadModels(models)
        return LoadedModel(manager: manager, decoderLayers: await manager.decoderLayerCount)
    }, dispose: { await $0.manager.cleanup() })

    public init() {}
    public var isLoaded: Bool { session.isLoaded }
    public var activityGeneration: UInt64 { session.activityGeneration }
    public func prepareForUse() { session.markUsed() }

    /// Concurrent warmups share one materialization; reload also waits for the
    /// previous manager's cleanup before allocating its successor.
    public func load() async throws { try await session.withResource { _ in } }
    public func ensureLoaded() async throws { try await load() }

    public struct Result {
        public let text: String
        public let transcribeS: Double
        /// Queue/residency wait, separate from actual decode time.
        public let loadS: Double
    }

    /// Same weights, compute units, language hint and fresh decoder state as before.
    public func transcribe(_ samples: [Float], language: String? = nil) async throws -> Result {
        let tLoad = Date()
        return try await session.withResource { loaded in
            let loadS = -tLoad.timeIntervalSinceNow
            if loadS > 0.5 {
                flowLog(String(format: "[asr] model/queue wait took %.2fs", loadS))
            }
            let lang = language.flatMap { Language(rawValue: $0.lowercased()) }
            var state = TdtDecoderState.make(decoderLayers: loaded.decoderLayers)
            let t0 = Date()
            let result = try await loaded.manager.transcribe(samples, decoderState: &state, language: lang)
            return Result(text: result.text, transcribeS: -t0.timeIntervalSinceNow, loadS: loadS)
        }
    }

    @discardableResult
    public func unload(ifUnusedSince generation: UInt64? = nil) async -> Bool {
        await session.unload(ifUnusedSince: generation)
    }
}
