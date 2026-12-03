import Foundation
@preconcurrency import FluidAudio

/// Serialized local ASR. Ultra remains the default without a worker profile.
public final class Transcriber: @unchecked Sendable {
    public static let modelRepository = "FluidInference/parakeet-ultra-coreml"
    public static let modelRevision = "95eaa59a39d4394f047a4dc5cce480388a60d1b6"
    public static let selectedModelLabel = "\(modelRepository)@\(modelRevision)"
    public let modelLabel: String
    public let displayName: String
    public let selectionID: String
    public let isOnDemand: Bool
    public var backendLabel: String { isOnDemand ? "mlx-whisper" : "fluidaudio-coreml" }
    public var supportsLivePreview: Bool { !isOnDemand }
    public let idleUnloadSeconds: Double
    private let configuration: TranscriberConfiguration
    private let dictionary: @Sendable () -> [String]

    private enum LoadedModel: @unchecked Sendable {
        case ultra(AsrManager, Int)
        case worker(ASRWorkerProcess)
    }

    private let session: ModelSession<LoadedModel>
    private let workerState: ASRWorkerState

    public init(configuration: TranscriberConfiguration = .ultra,
                dictionary: @escaping @Sendable () -> [String] = { FlowConfig().userDictionary }) {
        self.configuration = configuration; self.dictionary = dictionary
        let state = ASRWorkerState(); self.workerState = state
        switch configuration {
        case .ultra:
            modelLabel = Self.selectedModelLabel; displayName = "Parakeet Ultra"
            selectionID = "ultra"; isOnDemand = false; idleUnloadSeconds = 900
        case .worker(let profile):
            modelLabel = profile.modelLabel; displayName = profile.displayName
            selectionID = profile.selectionID; isOnDemand = true; idleUnloadSeconds = profile.idleUnloadSeconds
        case .invalid:
            modelLabel = "invalid-local-asr-profile"; displayName = "Modello locale"
            selectionID = "invalid"; isOnDemand = true; idleUnloadSeconds = 30
        }
        session = ModelSession<LoadedModel>(load: {
            switch configuration {
            case .ultra:
                var revisionOverrides = ModelRegistry.revisionOverrides
                revisionOverrides[Transcriber.modelRepository] = Transcriber.modelRevision
                ModelRegistry.revisionOverrides = revisionOverrides
                let models = try await AsrModels.downloadAndLoad(version: .ultra)
                let manager = AsrManager(config: .default)
                try await manager.loadModels(models)
                return .ultra(manager, await manager.decoderLayerCount)
            case .worker(let profile):
                let worker = ASRWorkerProcess(configuration: profile)
                state.set(worker)
                do { try await worker.start() }
                catch { state.set(nil); throw error }
                return .worker(worker)
            case .invalid(let error): throw ASRWorkerError.reported(error)
            }
        }, dispose: { resource in
            switch resource {
            case .ultra(let manager, _): await manager.cleanup()
            case .worker(let worker): await worker.shutdown(); state.set(nil)
            }
        })
    }

    public var isLoaded: Bool { session.isLoaded && (!isOnDemand || workerState.current?.isRunning == true) }
    public var workerPID: Int? { workerState.current?.pid }
    public func stopExternalWorker() { workerState.current?.stopNow() }

    public func validateInstallation() throws {
        switch configuration {
        case .worker(let profile): try profile.validateInstallation()
        case .invalid(let error): throw ASRWorkerError.reported(error)
        case .ultra: break
        }
    }

    public var activityGeneration: UInt64 { session.activityGeneration }
    public func prepareForUse() { session.markUsed() }

    public func load() async throws {
        await discardExitedWorker()
        try await session.withResource { _ in }
    }

    public func ensureLoaded() async throws { try await load() }

    public struct Result: Sendable {
        public let text: String
        public let detectedLanguage: String?
        public let transcribeS: Double
        /// Queue/residency wait, separate from actual decode time.
        public let loadS: Double
        public var workerStartup: [String: Double]? = nil
        public var workerRecognition: [String: Double]? = nil
        public var recognitionStartedAt: Double? = nil
        public var recognitionCompleteAt: Double? = nil

        public init(
            text: String,
            detectedLanguage: String? = nil,
            transcribeS: Double,
            loadS: Double,
            workerStartup: [String: Double]? = nil,
            workerRecognition: [String: Double]? = nil,
            recognitionStartedAt: Double? = nil,
            recognitionCompleteAt: Double? = nil
        ) {
            self.text = text
            self.detectedLanguage = detectedLanguage
            self.transcribeS = transcribeS
            self.loadS = loadS
            self.workerStartup = workerStartup
            self.workerRecognition = workerRecognition
            self.recognitionStartedAt = recognitionStartedAt
            self.recognitionCompleteAt = recognitionCompleteAt
        }
    }

    public func transcribe(_ samples: [Float], language: String? = nil) async throws -> Result {
        let tLoad = DictationTiming.now
        await discardExitedWorker()
        do {
            return try await session.withResource { loaded in
                let loadS = DictationTiming.now - tLoad
                if loadS > 0.5 {
                    flowLog(String(format: "[asr] model/queue wait took %.2fs", loadS))
                }
                let t0 = DictationTiming.now
                switch loaded {
                case .ultra(let manager, let decoderLayers):
                    let lang = language.flatMap { Language(rawValue: $0.lowercased()) }
                    var state = TdtDecoderState.make(decoderLayers: decoderLayers)
                    let result = try await manager.transcribe(samples, decoderState: &state, language: lang)
                    let finished = DictationTiming.now
                    return Result(text: result.text, detectedLanguage: nil,
                                  transcribeS: finished - t0, loadS: loadS,
                                  recognitionStartedAt: t0, recognitionCompleteAt: finished)
                case .worker(let worker):
                    let transcript = try await worker.transcribe(samples, dictionary: dictionary(), language: language)
                    let finished = DictationTiming.now
                    return Result(text: transcript.text,
                                  detectedLanguage: transcript.language,
                                  transcribeS: finished - t0, loadS: loadS,
                                  workerStartup: worker.startupTiming,
                                  workerRecognition: worker.recognitionTiming,
                                  recognitionStartedAt: t0, recognitionCompleteAt: finished)
                }
            }
        } catch {
            await discardExitedWorker()
            throw error
        }
    }

    private func discardExitedWorker() async {
        guard isOnDemand else { return }
        await session.discardResource { resource in
            if case .worker(let worker) = resource { return !worker.isRunning }
            return false
        }
    }

    @discardableResult
    public func unload(ifUnusedSince generation: UInt64? = nil) async -> Bool {
        await session.unload(ifUnusedSince: generation)
    }
}

private final class ASRWorkerState: @unchecked Sendable {
    private let lock = NSLock()
    private var worker: ASRWorkerProcess?
    var current: ASRWorkerProcess? { lock.lock(); defer { lock.unlock() }; return worker }
    func set(_ value: ASRWorkerProcess?) { lock.lock(); worker = value; lock.unlock() }
}
