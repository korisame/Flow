import Foundation
@preconcurrency import FluidAudio

/// Serialized local ASR across built-in FluidAudio CoreML models and optional MLX workers.
public final class Transcriber: @unchecked Sendable {
    public static let modelRepository = "FluidInference/parakeet-ultra-coreml"
    public static let modelRevision = "95eaa59a39d4394f047a4dc5cce480388a60d1b6"
    public static let selectedModelLabel = "\(modelRepository)@\(modelRevision)"
    public let modelLabel: String
    public let displayName: String
    public let selectionID: String
    public let modelID: FlowModelID?
    public let isOnDemand: Bool
    public let backendLabel: String
    public let supportsLivePreview: Bool
    public let idleUnloadSeconds: Double
    private let configuration: TranscriberConfiguration
    private let dictionary: @Sendable () -> [String]

    private enum LoadedModel: @unchecked Sendable {
        case parakeet(AsrManager, Int)
        case canary(CanaryModels)
        case senseVoice(SenseVoiceManager)
        case worker(ASRWorkerProcess)
    }

    private let session: ModelSession<LoadedModel>
    private let workerState: ASRWorkerState

    public init(
        configuration: TranscriberConfiguration = .ultra,
        dictionary: @escaping @Sendable () -> [String] = { FlowConfig().userDictionary },
        onDownloadProgress: (@Sendable (Double, String) -> Void)? = nil
    ) {
        self.configuration = configuration
        self.dictionary = dictionary
        let state = ASRWorkerState()
        self.workerState = state

        switch configuration {
        case .parakeet(let version):
            switch version {
            case .redux:
                modelLabel = "FluidInference/parakeet-redux-coreml"
                displayName = "Parakeet Redux"
                selectionID = FlowModelID.parakeetRedux.rawValue
                modelID = .parakeetRedux
            case .v3:
                modelLabel = "FluidInference/parakeet-tdt-0.6b-v3-coreml"
                displayName = "Parakeet v3"
                selectionID = FlowModelID.parakeetV3.rawValue
                modelID = .parakeetV3
            case .ultra:
                modelLabel = Self.selectedModelLabel
                displayName = "Parakeet Ultra"
                selectionID = FlowModelID.parakeetUltra.rawValue
                modelID = .parakeetUltra
            case .v2:
                modelLabel = "FluidInference/parakeet-tdt-0.6b-v2-coreml"
                displayName = "Parakeet v2 (EN)"
                selectionID = FlowModelID.parakeetV2.rawValue
                modelID = .parakeetV2
            case .phonon2:
                modelLabel = "FluidInference/phonon-2-coreml"
                displayName = "Phonon 2"
                selectionID = "phonon-2"
                modelID = nil
            case .phonon25:
                modelLabel = "FluidInference/phonon-2.5-coreml"
                displayName = "Phonon 2.5"
                selectionID = "phonon-2.5"
                modelID = nil
            case .bark3:
                modelLabel = "FluidInference/bark-3-coreml"
                displayName = "Bark 3"
                selectionID = "bark-3"
                modelID = nil
            case .bark3Clean:
                modelLabel = "FluidInference/bark-3-clean-coreml"
                displayName = "Bark 3 Clean"
                selectionID = "bark-3-clean"
                modelID = nil
            case .tdtCtc110m:
                modelLabel = "FluidInference/parakeet-tdt-ctc-110m-coreml"
                displayName = "Parakeet 110M"
                selectionID = "parakeet-110m"
                modelID = nil
            case .tdtJa:
                modelLabel = "FluidInference/parakeet-0.6b-ja-coreml"
                displayName = "Parakeet JA"
                selectionID = "parakeet-ja"
                modelID = nil
            }
            isOnDemand = false
            backendLabel = "fluidaudio-coreml"
            supportsLivePreview = true
            idleUnloadSeconds = 900

        case .canary1bV2:
            modelLabel = "FluidInference/canary-1b-v2-coreml"
            displayName = "Canary 1B v2"
            selectionID = FlowModelID.canary1bV2.rawValue
            modelID = .canary1bV2
            isOnDemand = false
            backendLabel = "fluidaudio-canary"
            supportsLivePreview = false
            idleUnloadSeconds = 900

        case .senseVoice:
            modelLabel = "FluidInference/sensevoice-small-coreml"
            displayName = "SenseVoice Small"
            selectionID = FlowModelID.senseVoice.rawValue
            modelID = .senseVoice
            isOnDemand = false
            backendLabel = "fluidaudio-sensevoice"
            supportsLivePreview = false
            idleUnloadSeconds = 900

        case .worker(let profile):
            modelLabel = profile.modelLabel
            displayName = profile.displayName
            selectionID = profile.selectionID
            modelID = .customProfile
            isOnDemand = true
            backendLabel = profile.kind
            supportsLivePreview = false
            idleUnloadSeconds = profile.idleUnloadSeconds

        case .invalid:
            modelLabel = "invalid-local-asr-profile"
            displayName = "Modello locale"
            selectionID = "invalid"
            modelID = nil
            isOnDemand = true
            backendLabel = "mlx-whisper"
            supportsLivePreview = false
            idleUnloadSeconds = 30
        }

        let handler = FlowModelCatalog.makeProgressHandler(onDownloadProgress)
        session = ModelSession<LoadedModel>(load: {
            switch configuration {
            case .parakeet(let version):
                if version == .ultra {
                    FlowModelCatalog.applyUltraRevisionOverride()
                }
                let models = try await AsrModels.downloadAndLoad(version: version, progressHandler: handler)
                let manager = AsrManager(config: .default)
                try await manager.loadModels(models)
                return .parakeet(manager, await manager.decoderLayerCount)
            case .canary1bV2:
                let models = try await CanaryModels.downloadAndLoad(precision: .int4, progressHandler: handler)
                return .canary(models)
            case .senseVoice:
                let manager = try await SenseVoiceManager.load(precision: .int8, progressHandler: handler)
                return .senseVoice(manager)
            case .worker(let profile):
                let worker = ASRWorkerProcess(configuration: profile)
                state.set(worker)
                do { try await worker.start() }
                catch { state.set(nil); throw error }
                return .worker(worker)
            case .invalid(let error):
                throw ASRWorkerError.reported(error)
            }
        }, dispose: { resource in
            switch resource {
            case .parakeet(let manager, _): await manager.cleanup()
            case .canary, .senseVoice: break
            case .worker(let worker): await worker.shutdown(); state.set(nil)
            }
        })
    }

    public var isLoaded: Bool { session.isLoaded && (!isOnDemand || workerState.current?.isRunning == true) }
    public var workerPID: Int? { workerState.current?.pid }
    public func stopExternalWorker() { workerState.current?.stopNow() }
    public func cancelActiveWork() { workerState.current?.cancelActiveRequest() }

    public func validateInstallation() throws {
        switch configuration {
        case .worker(let profile): try profile.validateInstallation()
        case .invalid(let error): throw ASRWorkerError.reported(error)
        case .parakeet, .canary1bV2, .senseVoice: break
        }
    }

    public var activityGeneration: UInt64 { session.activityGeneration }
    public func prepareForUse() { session.markUsed() }

    public func load() async throws {
        await discardExitedWorker()
        try await session.withResource { _ in }
    }

    public func ensureLoaded() async throws { try await load() }

    /// Recycles an on-demand worker when macOS has compressed/swapped almost all of its
    /// resident pages, avoiding multi-second swap-in stalls after release.
    @discardableResult
    public func recycleIfSwappedOut() async -> Bool {
        guard isOnDemand, isLoaded else { return false }
        let recycledBox = SwapRecycleFlag()
        await session.discardResource { resource in
            if case .worker(let worker) = resource,
               let stats = worker.memoryStats(),
               ASRWorkerProcess.isSwappedOut(residentBytes: stats.residentBytes, footprintBytes: stats.footprintBytes) {
                flowLog(String(format: "[asr] recycling swapped-out worker (rss=%.1fMB foot=%.1fMB)",
                               Double(stats.residentBytes) / 1e6,
                               Double(stats.footprintBytes) / 1e6))
                recycledBox.set()
                return true
            }
            return false
        }
        return recycledBox.value
    }

    /// Sends a lightweight warmup ping to an already-running idle MLX worker so paged weights
    /// fault back into RAM/Metal while the user is still dictating.
    public func warmUpIfIdle(minIdleSeconds: Double = 15.0) async {
        guard isLoaded, isOnDemand else { return }
        _ = try? await session.withResource { resource in
            if case .worker(let worker) = resource {
                await worker.warmUp(ifIdleFor: minIdleSeconds)
            }
        }
    }

    public struct Result: Sendable {
        public let text: String
        public let detectedLanguage: String?
        public let transcribeS: Double
        /// Queue/residency wait, separate from actual decode time.
        public let loadS: Double
        public var tokenTimings: [TokenTiming]? = nil
        public var workerStartup: [String: Double]? = nil
        public var workerRecognition: [String: Double]? = nil
        public var recognitionStartedAt: Double? = nil
        public var recognitionCompleteAt: Double? = nil

        public init(
            text: String,
            detectedLanguage: String? = nil,
            transcribeS: Double,
            loadS: Double,
            tokenTimings: [TokenTiming]? = nil,
            workerStartup: [String: Double]? = nil,
            workerRecognition: [String: Double]? = nil,
            recognitionStartedAt: Double? = nil,
            recognitionCompleteAt: Double? = nil
        ) {
            self.text = text
            self.detectedLanguage = detectedLanguage
            self.transcribeS = transcribeS
            self.loadS = loadS
            self.tokenTimings = tokenTimings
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
                case .parakeet(let manager, let decoderLayers):
                    let lang = language.flatMap { Language(rawValue: $0.lowercased()) }
                    var state = TdtDecoderState.make(decoderLayers: decoderLayers)
                    let result = try await manager.transcribe(samples, decoderState: &state, language: lang)
                    let finished = DictationTiming.now
                    return Result(text: result.text, detectedLanguage: nil,
                                  transcribeS: finished - t0, loadS: loadS,
                                  tokenTimings: result.tokenTimings,
                                  recognitionStartedAt: t0, recognitionCompleteAt: finished)
                case .canary(let models):
                    let resolvedLang = Self.resolveCanaryLanguage(explicit: language)
                    let manager = try CanaryManager(models: models, source: resolvedLang, target: resolvedLang, pnc: true)
                    let text = try await manager.transcribe(audio: samples)
                    let finished = DictationTiming.now
                    return Result(text: text, detectedLanguage: resolvedLang.rawValue,
                                  transcribeS: finished - t0, loadS: loadS,
                                  recognitionStartedAt: t0, recognitionCompleteAt: finished)
                case .senseVoice(let manager):
                    let maxChunkSamples = 90 * FlowAudio.sampleRate
                    var chunksTexts: [String] = []
                    var firstLanguage: String? = nil
                    var offset = 0
                    while offset < samples.count {
                        let end = min(offset + maxChunkSamples, samples.count)
                        let slice = offset == 0 && end == samples.count ? samples : Array(samples[offset..<end])
                        let detailed = try await manager.transcribeDetailed(audio: slice)
                        if !detailed.text.isEmpty {
                            chunksTexts.append(detailed.text)
                        }
                        if firstLanguage == nil,
                           let lang = detailed.language?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
                           !lang.isEmpty,
                           lang != "nospeech" {
                            firstLanguage = lang
                        }
                        offset = end
                    }
                    let combined = chunksTexts.count <= 1
                        ? (chunksTexts.first ?? "")
                        : ChunkSplitter.stitchTranscripts(chunksTexts)
                    let finished = DictationTiming.now
                    return Result(text: combined, detectedLanguage: firstLanguage,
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

    private static func resolveCanaryLanguage(explicit: String?) -> CanaryLanguage {
        if let explicit = explicit?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
           let matched = CanaryLanguage(rawValue: explicit) {
            return matched
        }
        for pref in Locale.preferredLanguages {
            let prefix = pref.split(whereSeparator: { $0 == "-" || $0 == "_" }).first?.lowercased() ?? ""
            if let matched = CanaryLanguage(rawValue: prefix) {
                return matched
            }
        }
        return .english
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

private final class SwapRecycleFlag: @unchecked Sendable {
    private let lock = NSLock()
    private var flag = false
    var value: Bool { lock.lock(); defer { lock.unlock() }; return flag }
    func set() { lock.lock(); flag = true; lock.unlock() }
}
