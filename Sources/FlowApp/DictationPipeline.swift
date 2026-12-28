import Foundation
import os
import FlowCore

/// Serial async dictation processing pipeline with cooperative cancellation,
/// optional incremental chunk decoding for long (>25s) recordings, Voice Command
/// editing, screen-context grounding, and self-learning dictionary observation.
final class DictationPipeline: @unchecked Sendable {
    struct DictationJobContext: Sendable {
        let mode: FlowDictationMode
        let selectedText: SelectedTextSnapshot?
        let ephemeralTerms: [String]

        static let standard = DictationJobContext(mode: .normal, selectedText: nil, ephemeralTerms: [])
    }

    struct IncrementalSummary: Sendable {
        let committedOffset: Int
        let committedTexts: [String]
        let lockedLanguage: String?
        let accumulatedTranscribeS: Double
        let maxLoadS: Double
        let firstStartedAt: Double?
        let hadError: Bool
    }

    struct Hooks: Sendable {
        var currentTranscriber: @Sendable () -> Transcriber
        var currentConfig: @Sendable () -> FlowConfig
        var store: @Sendable () -> HistoryDB?
        var audioRecovery: @Sendable () -> AudioRecoveryStore
        var paster: @Sendable () -> Paster
        var ai: @Sendable () -> AICleanup
        var memory: @Sendable () -> MemoryLifecycleManager?
        var recorder: @Sendable () -> Recorder
        var audioEnhancer: @Sendable () -> FlowAudioEnhancer? = { nil }
        var vocabBooster: @Sendable () -> FlowAcousticVocabBooster? = { nil }
        var onStateChange: @Sendable (_ legacyState: String) -> Void
        var onPreviewChange: @Sendable (_ preview: String, _ state: String?) -> Void
        var onHistoryChanged: @Sendable () -> Void
        var onBusyChanged: @Sendable (_ isBusy: Bool) -> Void
        var onNotify: @Sendable (_ title: String, _ message: String) -> Void
        var onPlaySound: @Sendable (_ path: String) -> Void
        var onDeliveryReady: @Sendable (_ info: LastDeliveryInfo) -> Void = { _ in }
        var onDeliveryFeedback: @Sendable (_ feedback: String) -> Void = { _ in }
        var onLearnedCorrectionsChanged: @Sendable () -> Void = {}
        var onIPCEvent: @Sendable (_ event: FlowIPCEvent) -> Void
        var isIPCCancelled: @Sendable (_ correlationID: String) -> Bool
        var finishIPCCorrelation: @Sendable (_ correlationID: String) -> Void
    }

    private struct QueueState: Sendable {
        var pendingCount: Int = 0
        var activeGeneration: UInt64 = 0
        var tailTask: Task<Void, Never>? = nil
        var tasks: [UUID: Task<Void, Never>] = [:]
        var firstFragmentPasted: Bool = false
    }

    private struct BurstState: Sendable {
        var pid: pid_t
        var textInField: String
        var lastActivity: Date
    }

    private final class IncrementalSession: @unchecked Sendable {
        private struct State: Sendable {
            var committedOffset: Int = 0
            var committedTexts: [String] = []
            var lockedLanguage: String? = nil
            var accumulatedTranscribeS: Double = 0
            var maxLoadS: Double = 0
            var firstStartedAt: Double? = nil
            var hadError: Bool = false
            var stopping: Bool = false
            var cancelled: Bool = false
        }

        private let stateLock = OSAllocatedUnfairLock(initialState: State())
        private let transcriber: Transcriber
        private let recorder: Recorder
        private let onPreview: @Sendable (String) -> Void
        private var loopTask: Task<Void, Never>?

        init(transcriber: Transcriber, recorder: Recorder, onPreview: @escaping @Sendable (String) -> Void) {
            self.transcriber = transcriber
            self.recorder = recorder
            self.onPreview = onPreview
        }

        func start() {
            loopTask = Task.detached(priority: .utility) { [weak self] in
                while let self {
                    do { try await Task.sleep(nanoseconds: 500_000_000) }
                    catch { break }

                    let flags = self.stateLock.withLock { ($0.stopping, $0.cancelled, $0.hadError, $0.committedOffset, $0.lockedLanguage) }
                    if flags.0 || flags.1 || flags.2 || !self.recorder.isRecording { break }

                    let snapshot = self.recorder.audioSnapshot(fromSample: 0)
                    guard let splitAt = ChunkSplitter.findSplitSample(
                        in: snapshot,
                        from: flags.3,
                        minChunkSeconds: 10.0,
                        targetChunkSeconds: 14.0,
                        maxChunkSeconds: 18.0,
                        minPauseSeconds: 0.30
                    ),
                          splitAt > flags.3,
                          splitAt <= snapshot.count else {
                        continue
                    }

                    let chunk = Array(snapshot[flags.3..<splitAt])
                    let chunkActivity = voiceActivity(in: chunk)
                    guard chunkActivity.hasVoice else {
                        flowLog(String(format: "[incremental] skipped silent chunk (%.2fs, peak RMS %.4f)",
                                       Double(chunk.count) / Double(FlowAudio.sampleRate),
                                       Double(chunkActivity.peakRMS)))
                        self.stateLock.withLock { $0.committedOffset = splitAt }
                        continue
                    }

                    do {
                        let r = try await self.transcriber.transcribe(normalizeQuietAudio(chunk), language: flags.4)
                        let previewSnippet: String? = self.stateLock.withLock { state in
                            guard !state.cancelled else { return nil }
                            if state.lockedLanguage == nil {
                                state.lockedLanguage = r.detectedLanguage ?? FlowLanguage.detect(r.text)
                            }
                            state.committedOffset = splitAt
                            state.committedTexts.append(r.text)
                            state.accumulatedTranscribeS += r.transcribeS
                            state.maxLoadS = max(state.maxLoadS, r.loadS)
                            if state.firstStartedAt == nil { state.firstStartedAt = r.recognitionStartedAt }
                            return String(ChunkSplitter.stitchTranscripts(state.committedTexts).suffix(160))
                        }
                        if let previewSnippet, !previewSnippet.isEmpty {
                            self.onPreview(previewSnippet)
                        }
                    } catch {
                        self.stateLock.withLock { $0.hadError = true }
                        flowLog("[incremental] chunk transcribe failed (\(error.localizedDescription)); will decode full audio on stop")
                        break
                    }
                }
            }
        }

        func finishGracefully() async -> IncrementalSummary {
            stateLock.withLock { $0.stopping = true }
            _ = await loopTask?.result
            return stateLock.withLock { state in
                IncrementalSummary(
                    committedOffset: state.committedOffset,
                    committedTexts: state.committedTexts,
                    lockedLanguage: state.lockedLanguage,
                    accumulatedTranscribeS: state.accumulatedTranscribeS,
                    maxLoadS: state.maxLoadS,
                    firstStartedAt: state.firstStartedAt,
                    hadError: state.hadError || state.cancelled
                )
            }
        }

        func cancelImmediately() {
            stateLock.withLock { $0.cancelled = true }
            loopTask?.cancel()
            loopTask = nil
        }
    }

    private let hooks: Hooks
    private let stateLock = OSAllocatedUnfairLock(initialState: QueueState())
    private let burstLock = OSAllocatedUnfairLock<BurstState?>(initialState: nil)
    private let incrementalLock = OSAllocatedUnfairLock<IncrementalSession?>(initialState: nil)
    private let learningTaskLock = OSAllocatedUnfairLock<Task<Void, Never>?>(initialState: nil)
    private let burstWindowSeconds: Double =
        Double(ProcessInfo.processInfo.environment["FLOW_BURST_WINDOW"] ?? "") ?? 25

    private let csvQueue = DispatchQueue(label: "flow.timings.csv")

    init(hooks: Hooks) {
        self.hooks = hooks
    }

    var pendingCount: Int {
        stateLock.withLock { $0.pendingCount }
    }

    var isBusy: Bool {
        pendingCount > 0
    }

    func resetFragmentFlag() {
        stateLock.withLock { $0.firstFragmentPasted = false }
    }

    func startIncrementalIfNeeded() {
        let cfg = hooks.currentConfig()
        let transcriber = hooks.currentTranscriber()
        guard cfg.incrementalLongDictation, transcriber.isOnDemand else { return }
        let session = IncrementalSession(
            transcriber: transcriber,
            recorder: hooks.recorder()
        ) { [weak self] preview in
            guard let self else { return }
            let rec = self.hooks.recorder()
            guard rec.isRecording else { return }
            self.hooks.onPreviewChange(preview, rec.isHandsFree ? "rec_hf" : "rec")
        }
        let previous = incrementalLock.withLock { current -> IncrementalSession? in
            let old = current
            current = session
            return old
        }
        previous?.cancelImmediately()
        session.start()
    }

    @discardableResult
    func cancelIncrementalOnly() -> Bool {
        let session = incrementalLock.withLock { current -> IncrementalSession? in
            let old = current
            current = nil
            return old
        }
        session?.cancelImmediately()
        return session != nil
    }

    func enqueue(
        audio: [Float],
        keepRecordingState: Bool = false,
        correlationID: String? = nil,
        pasteOutput: Bool = true,
        latency: DictationTiming = DictationTiming(),
        recoveryURL: URL? = nil,
        copyOutput: Bool = false,
        context: DictationJobContext = .standard
    ) {
        let incrementalSession = incrementalLock.withLock { current -> IncrementalSession? in
            let old = current
            current = nil
            return old
        }

        var queuedTiming = latency
        queuedTiming.enqueued = DictationTiming.now

        let taskID = UUID()
        let generationSnapshot = stateLock.withLock { state -> (UInt64, Task<Void, Never>?) in
            state.pendingCount += 1
            return (state.activeGeneration, state.tailTask)
        }
        hooks.onBusyChanged(true)

        let task = Task.detached(priority: .userInitiated) { [weak self] in
            if let prev = generationSnapshot.1 {
                _ = await prev.result
            }
            guard let self else {
                incrementalSession?.cancelImmediately()
                return
            }

            defer {
                let remaining = self.stateLock.withLock { state -> Int in
                    state.pendingCount = max(0, state.pendingCount - 1)
                    state.tasks.removeValue(forKey: taskID)
                    return state.pendingCount
                }
                self.hooks.onBusyChanged(remaining > 0 || self.hooks.recorder().isRecording)

                if let correlationID {
                    if !self.hooks.isIPCCancelled(correlationID) {
                        self.hooks.onIPCEvent(.init(type: .status, correlationId: correlationID, state: "idle"))
                    }
                    self.hooks.finishIPCCorrelation(correlationID)
                }

                if remaining <= 0 && !self.hooks.recorder().isRecording {
                    let cfg = self.hooks.currentConfig()
                    if self.hooks.ai().isEnabled() {
                        if cfg.bool("keep_cleanup_warm", default: true) {
                            self.hooks.memory()?.scheduleCleanupIdleUnload()
                        } else {
                            self.hooks.memory()?.unloadCleanupImmediately()
                        }
                    }
                    self.hooks.memory()?.scheduleAsrIdleUnload()
                    self.hooks.onStateChange("idle")
                } else if keepRecordingState && self.hooks.recorder().isRecording {
                    self.hooks.onStateChange(self.hooks.recorder().isHandsFree ? "rec_hf" : "rec")
                }
            }

            if Task.isCancelled || self.currentGeneration != generationSnapshot.0 {
                incrementalSession?.cancelImmediately()
                return
            }

            let incrementalSummary: IncrementalSummary?
            if let incrementalSession {
                incrementalSummary = await incrementalSession.finishGracefully()
            } else {
                incrementalSummary = nil
            }

            if Task.isCancelled || self.currentGeneration != generationSnapshot.0 {
                return
            }

            await self.processAudio(
                audio,
                incremental: incrementalSummary,
                generation: generationSnapshot.0,
                correlationID: correlationID,
                pasteOutput: pasteOutput,
                initialTiming: queuedTiming,
                recoveryURL: recoveryURL,
                copyOutput: copyOutput,
                context: context
            )
        }

        stateLock.withLock { state in
            state.tailTask = task
            state.tasks[taskID] = task
        }
    }

    func cancelCurrent() {
        let toCancel = stateLock.withLock { state -> [Task<Void, Never>] in
            state.activeGeneration &+= 1
            state.firstFragmentPasted = false
            let tasks = Array(state.tasks.values)
            state.tasks.removeAll()
            state.tailTask = nil
            return tasks
        }
        burstLock.withLock { $0 = nil }
        learningTaskLock.withLock {
            $0?.cancel()
            $0 = nil
        }
        let hadIncremental = cancelIncrementalOnly()
        for task in toCancel {
            task.cancel()
        }
        if !toCancel.isEmpty || hadIncremental {
            hooks.currentTranscriber().cancelActiveWork()
        }
    }

    private var currentGeneration: UInt64 {
        stateLock.withLock { $0.activeGeneration }
    }

    private func isCancelled(generation: UInt64, correlationID: String?) -> Bool {
        if Task.isCancelled || currentGeneration != generation { return true }
        if let correlationID, hooks.isIPCCancelled(correlationID) { return true }
        return false
    }

    // MARK: - Processing pipeline

    private func processAudio(
        _ rawAudio: [Float],
        incremental: IncrementalSummary?,
        generation: UInt64,
        correlationID: String?,
        pasteOutput: Bool,
        initialTiming: DictationTiming,
        recoveryURL: URL?,
        copyOutput: Bool,
        context: DictationJobContext
    ) async {
        let tStart = DictationTiming.now
        var latency = initialTiming
        latency.processingStarted = tStart
        var timing: [String: Double] = [:]

        let audio = trimTrailingSilence(rawAudio)
        let activity = voiceActivity(in: audio)
        guard activity.hasVoice else {
            flowLog(String(format: "[worker] skipped silent audio (peak RMS %.4f)", Double(activity.peakRMS)))
            if let correlationID, !hooks.isIPCCancelled(correlationID) {
                hooks.onIPCEvent(.init(type: .error, correlationId: correlationID, message: "silent_audio"))
            }
            return
        }

        let audioS = Double(audio.count) / Double(FlowAudio.sampleRate)
        timing["audio_s"] = audioS

        var savedAudio = recoveryURL
        do {
            if savedAudio == nil { savedAudio = try hooks.audioRecovery().save(rawAudio) }
            hooks.onHistoryChanged()
        } catch {
            hooks.onNotify(
                FlowLocalization.string(.audioNotSavedTitle),
                FlowLocalization.string(.audioNotSavedBody)
            )
        }

        let cfg = hooks.currentConfig()
        let transcriber = hooks.currentTranscriber()
        let showsProgress = !hooks.recorder().isRecording
        if showsProgress && !transcriber.isLoaded {
            hooks.onStateChange("load")
        }

        var audioForASR = normalizeQuietAudio(audio)
        if cfg.noiseSuppression, let enhancer = hooks.audioEnhancer(), incremental == nil {
            audioForASR = await enhancer.enhance(audioForASR, enabled: true)
        }

        var raw = ""
        var asrLanguage: String? = nil
        var wordConfidences: [String: Float] = [:]

        do {
            latency.modelWaitStarted = DictationTiming.now
            let result: Transcriber.Result
            if let incremental,
               incremental.committedOffset > 0,
               !incremental.hadError,
               incremental.committedOffset <= rawAudio.count {
                let tailSlice = Array(rawAudio[incremental.committedOffset...])
                let tailTrimmed = trimTrailingSilence(tailSlice)
                let tailActivity = voiceActivity(in: tailTrimmed)
                if tailActivity.hasVoice {
                    let tailRes = try await transcriber.transcribe(normalizeQuietAudio(tailTrimmed), language: incremental.lockedLanguage)
                    let combined = ChunkSplitter.stitchTranscripts(incremental.committedTexts + [tailRes.text])
                    result = Transcriber.Result(
                        text: combined,
                        detectedLanguage: incremental.lockedLanguage ?? tailRes.detectedLanguage,
                        transcribeS: incremental.accumulatedTranscribeS + tailRes.transcribeS,
                        loadS: max(incremental.maxLoadS, tailRes.loadS),
                        workerStartup: tailRes.workerStartup,
                        workerRecognition: tailRes.workerRecognition,
                        recognitionStartedAt: tailRes.recognitionStartedAt ?? incremental.firstStartedAt,
                        recognitionCompleteAt: tailRes.recognitionCompleteAt
                    )
                } else {
                    if !tailTrimmed.isEmpty {
                        flowLog(String(format: "[incremental] skipped silent tail (%.2fs, peak RMS %.4f)",
                                       Double(tailTrimmed.count) / Double(FlowAudio.sampleRate),
                                       Double(tailActivity.peakRMS)))
                    }
                    let combined = ChunkSplitter.stitchTranscripts(incremental.committedTexts)
                    result = Transcriber.Result(
                        text: combined,
                        detectedLanguage: incremental.lockedLanguage,
                        transcribeS: incremental.accumulatedTranscribeS,
                        loadS: incremental.maxLoadS,
                        recognitionStartedAt: incremental.firstStartedAt,
                        recognitionCompleteAt: DictationTiming.now
                    )
                }
                flowLog(String(format: "[incremental] stitched %d committed chunks (offset=%.1fs/%.1fs)",
                               incremental.committedTexts.count,
                               Double(incremental.committedOffset) / Double(FlowAudio.sampleRate),
                               audioS))
            } else {
                var fullRes = try await transcriber.transcribe(audioForASR, language: nil)
                let rawASR = fullRes.text
                let preLang = fullRes.detectedLanguage ?? FlowLanguage.detect(rawASR)

                if cfg.acousticVocabBoost,
                   let booster = hooks.vocabBooster(),
                   let timings = fullRes.tokenTimings,
                   FlowLanguage.isConfidentlyEnglish(rawASR, detectedLanguage: preLang) {
                    let wordConfidences = FlowWordConfidence.extractWordConfidences(from: timings)
                    let uniqueWords = FlowLexiconGuard.extractUniqueWords(from: rawASR)
                    let lexicon = await FlowLexiconGuard.knownWords(in: uniqueWords, primaryLanguage: preLang)
                    let ephemeralAll = cfg.screenContextGrounding ? context.ephemeralTerms : []
                    let relevantEphemeral = ScreenContextExtractor.relevantTerms(ephemeralAll, for: rawASR)
                    let terms = cfg.userDictionary + relevantEphemeral
                    let detail = await booster.rescoreDetailed(
                        text: rawASR,
                        tokenTimings: timings,
                        audioSamples: audioForASR,
                        terms: terms,
                        enabled: true,
                        language: preLang,
                        wordConfidences: wordConfidences,
                        knownWords: lexicon.anyLanguage
                    )
                    if detail.text != rawASR {
                        fullRes = Transcriber.Result(
                            text: detail.text,
                            detectedLanguage: fullRes.detectedLanguage,
                            transcribeS: fullRes.transcribeS,
                            loadS: fullRes.loadS,
                            tokenTimings: fullRes.tokenTimings,
                            workerStartup: fullRes.workerStartup,
                            workerRecognition: fullRes.workerRecognition,
                            recognitionStartedAt: fullRes.recognitionStartedAt,
                            recognitionCompleteAt: fullRes.recognitionCompleteAt
                        )
                    }
                }
                result = fullRes
            }

            latency.recognitionStarted = result.recognitionStartedAt
            latency.recognitionComplete = result.recognitionCompleteAt
            latency.modelWaitS = result.loadS
            latency.workerStartup = result.workerStartup
            latency.workerRecognition = result.workerRecognition
            raw = result.text
            asrLanguage = result.detectedLanguage
            wordConfidences = FlowWordConfidence.extractWordConfidences(from: result.tokenTimings ?? [])
            timing["transcribe_s"] = result.transcribeS
            timing["load_s"] = result.loadS
        } catch {
            if isCancelled(generation: generation, correlationID: correlationID) {
                flowLog("[worker] transcription aborted after cancellation")
                return
            }
            if showsProgress { hooks.onStateChange("proc") }
            flowLog("[worker] transcription failed: \(error)")
            hooks.onNotify(
                FlowLocalization.string(.transcriptionErrorTitle),
                "\(error.localizedDescription)" + (savedAudio == nil ? "" : FlowLocalization.string(.audioSavedInRecentSuffix))
            )
            if let correlationID {
                hooks.onIPCEvent(.init(type: .error, correlationId: correlationID, message: error.localizedDescription))
            }
            return
        }

        if showsProgress { hooks.onStateChange("proc") }
        if isCancelled(generation: generation, correlationID: correlationID) { return }

        let logTranscripts = cfg.bool("log_transcripts", default: false)
            || ProcessInfo.processInfo.environment["FLOW_LOG_TRANSCRIPTS"] == "1"
        if logTranscripts {
            flowLog("[transcribe] raw: \(raw)")
        } else {
            flowLog("[transcribe] raw chars=\(raw.count)")
        }
        if raw.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            hooks.onNotify(
                FlowLocalization.string(.emptyTranscriptionTitle),
                savedAudio == nil
                    ? FlowLocalization.string(.emptyTranscriptionBody)
                    : FlowLocalization.string(.emptyTranscriptionSavedBody)
            )
            if let correlationID {
                hooks.onIPCEvent(.init(type: .error, correlationId: correlationID, message: "empty_transcription"))
            }
            return
        }
        if let correlationID {
            hooks.onIPCEvent(.init(type: .partial, correlationId: correlationID, text: raw))
        }

        let language = asrLanguage ?? FlowLanguage.detect(raw)
        if let language { flowLog("[lang] detected: \(language)\(asrLanguage != nil ? " (asr)" : " (nl)")") }

        var text = raw
        text = stripStockPhrases(text)
        text = stripTrailingRepeat(text)
        text = stripTrailingEcho(text)
        text = stripRepeatLoop(text)
        if isHallucination(text, expectedLanguage: language) {
            hooks.onNotify(
                FlowLocalization.string(.unreliableTranscriptionTitle),
                savedAudio == nil
                    ? FlowLocalization.string(.unreliableTranscriptionBody)
                    : FlowLocalization.string(.unreliableTranscriptionSavedBody)
            )
            flowLog(logTranscripts ? "[worker] hallucination discarded: \(text)" : "[worker] hallucination discarded chars=\(text.count)")
            if let correlationID {
                hooks.onIPCEvent(.init(type: .error, correlationId: correlationID, message: "hallucination_discarded"))
            }
            return
        }

        let paster = hooks.paster()
        text = processText(
            text,
            verbalCommands: context.mode != .command && cfg.bool("verbal_commands", default: true),
            removeFillers: cfg.removeFillers
        )
        if text == DELETE_SENTINEL {
            if pasteOutput { paster.undo() }
            if let correlationID {
                hooks.onIPCEvent(.init(type: .final, correlationId: correlationID, text: ""))
                hooks.onIPCEvent(.init(type: .cleanup, correlationId: correlationID, text: ""))
            }
            return
        }

        let ai = hooks.ai()
        let aiEnabled = ai.isEnabled()
        let uniqueWords = FlowLexiconGuard.extractUniqueWords(from: text)
        let ephemeralAll = cfg.screenContextGrounding ? context.ephemeralTerms : []
        let ephemeral = ScreenContextExtractor.relevantTerms(ephemeralAll, for: text)
        let spellTargets = aiEnabled
            ? uniqueWords
            : FlowLexiconGuard.candidateWordsNeedingSpellCheck(from: uniqueWords, terms: cfg.userDictionary + ephemeral)
        let lexicon = spellTargets.isEmpty
            ? FlowLexiconGuard.LexiconResult(anyLanguage: [], primaryOnly: [])
            : await FlowLexiconGuard.knownWords(in: spellTargets, primaryLanguage: language)

        text = applyContextualDictionary(
            text,
            userTerms: cfg.userDictionary,
            ephemeralTerms: ephemeral,
            aliases: cfg.userAliases,
            knownWords: lexicon.anyLanguage,
            knownPrimaryWords: lexicon.primaryOnly,
            wordConfidences: wordConfidences,
            language: language,
            customRescues: cfg.customASRRescues
        )
        let aiContextTerms = aiEnabled
            ? ScreenContextExtractor.dictionaryRescueHints(
                for: text,
                userTerms: cfg.userDictionary,
                ephemeralTerms: ephemeral,
                knownWords: lexicon.anyLanguage,
                knownPrimaryWords: lexicon.primaryOnly,
                wordConfidences: wordConfidences
            )
            : []
        if context.mode != .command {
            text = applySmartITN(text, language: language, enabled: cfg.smartITN)
        }

        // Voice Command Mode: rewrite selected text using spoken instruction.
        if context.mode == .command,
           let selection = context.selectedText,
           let appleAI = ai.appleLLM,
           FlowAppleIntelligence.isAvailable {
            if showsProgress { hooks.onStateChange("ai") }
            let t0 = DictationTiming.now
            let instructionText = text
            let rewritten = await appleAI.executeCommand(
                selectedText: selection.text,
                instruction: instructionText,
                contextTerms: ScreenContextExtractor.relevantTerms(
                    ephemeralAll,
                    for: instructionText + " " + selection.text
                )
            )
            timing["cleanup_s"] = DictationTiming.now - t0
            guard !isCancelled(generation: generation, correlationID: correlationID) else { return }

            guard let rewritten, !rewritten.isEmpty else {
                if let savedAudio {
                    do { try hooks.audioRecovery().saveTranscript(instructionText, for: savedAudio) }
                    catch {}
                }
                let ctx = paster.captureContext(includeText: false, includeURL: false)
                var rec = HistoryRecord(createdAt: Self.timestamp(), text: instructionText)
                rec.rawText = "[Command: \(instructionText)] \(selection.text.prefix(400))"
                rec.language = language
                rec.appBundle = ctx.bundleId
                rec.appName = ctx.appName
                rec.audioS = audioS
                rec.transcribeS = timing["transcribe_s"]
                rec.cleanupS = timing["cleanup_s"]
                rec.totalS = DictationTiming.now - tStart
                rec.charsIn = selection.text.count
                rec.charsOut = 0
                rec.backend = transcriber.backendLabel
                rec.model = transcriber.modelLabel
                rec.aiBackend = "apple-command"
                rec.aiUsed = 1
                rec.aiKept = 0
                rec.pasteOk = 0
                rec.pasteMethod = "skipped-command"
                hooks.store()?.insert(rec)
                hooks.onHistoryChanged()
                hooks.onNotify(L10n.s(.voiceCommandFailedTitle), L10n.s(.voiceCommandFailedMessage))
                flowLog(logTranscripts
                    ? "[command] skipped/no-rewrite instruction='\(instructionText)' chars=\(selection.text.count)"
                    : "[command] skipped/no-rewrite instructionChars=\(instructionText.count) chars=\(selection.text.count)")
                return
            }

            let pasteTargetSameWindow = (selection.pid == 0 || paster.focusedTargetPid() == selection.pid)
            var pasteResult: PasteResult? = nil

            if pasteOutput && pasteTargetSameWindow {
                pasteResult = paster.paste(rewritten)
            } else {
                paster.stageOnClipboard(rewritten)
            }

            if let savedAudio {
                do { try hooks.audioRecovery().saveTranscript(rewritten, for: savedAudio) }
                catch {}
            }

            let ctx = paster.captureContext(includeText: false, includeURL: false)
            var rec = HistoryRecord(createdAt: Self.timestamp(), text: rewritten)
            rec.rawText = "[Command: \(instructionText)] \(selection.text.prefix(400))"
            rec.language = language
            rec.appBundle = ctx.bundleId
            rec.appName = ctx.appName
            rec.audioS = audioS
            rec.transcribeS = timing["transcribe_s"]
            rec.cleanupS = timing["cleanup_s"]
            rec.pasteS = pasteResult?.pasteS
            rec.totalS = DictationTiming.now - tStart
            rec.charsIn = selection.text.count
            rec.charsOut = rewritten.count
            rec.backend = transcriber.backendLabel
            rec.model = transcriber.modelLabel
            rec.aiBackend = "apple-command"
            rec.aiUsed = 1
            rec.aiKept = 1
            rec.pasteOk = pasteResult?.ok.map { $0 ? 1 : 0 }
            rec.pasteMethod = pasteResult?.method ?? "clipboard-command"
            hooks.store()?.insert(rec)
            hooks.onHistoryChanged()

            let landedPaste = pasteResult?.ok != false && pasteTargetSameWindow
            hooks.onDeliveryReady(
                LastDeliveryInfo(
                    finalText: rewritten,
                    rawText: selection.text,
                    aiModified: true,
                    pasted: landedPaste,
                    targetPid: pasteResult?.targetPid ?? selection.pid
                )
            )
            hooks.onDeliveryFeedback(landedPaste ? "pasted" : "copied")
            flowLog(logTranscripts
                ? "[command] instruction='\(instructionText)' rewritten=true chars=\(selection.text.count)->\(rewritten.count)"
                : "[command] instructionChars=\(instructionText.count) rewritten=true chars=\(selection.text.count)->\(rewritten.count)")
            return
        }

        var snippetCount = 0
        if let store = hooks.store() {
            let (expanded, count) = applySnippets(
                text,
                store: store,
                enabled: cfg.bool("snippet_expansion", default: true)
            )
            text = expanded
            snippetCount = count
        }

        if text.isEmpty { return }
        if let correlationID {
            hooks.onIPCEvent(.init(type: .final, correlationId: correlationID, text: text))
        }
        if isCancelled(generation: generation, correlationID: correlationID) { return }

        var ctx = paster.captureContext(includeText: cfg.bool("verify_paste", default: true), includeURL: false)

        let continuing = pasteOutput && burstContinues(pid: paster.focusedTargetPid())
        let hadFirstFragment = stateLock.withLock { $0.firstFragmentPasted }
        let prefix = (continuing || hadFirstFragment) ? " " : ""
        let priorInField = continuing ? (burstLock.withLock { $0?.textInField } ?? "") : ""
        if !continuing && !hadFirstFragment && Self.isFreshSentenceContext(ctx.focusedText) {
            text = capitalizeLeadingSentenceIfSafe(text)
        }
        let cleanupInput = priorInField.isEmpty ? text : priorInField + " " + text

        let hasBurstPrior = !priorInField.isEmpty
        let instantPaste = pasteOutput
            && cfg.bool("instant_paste", default: true)
            && ai.prefersTwoPhasePaste
            && ai.wouldRunModel(
                cleanupInput,
                mode: context.mode,
                language: language,
                contextTerms: aiContextTerms,
                isBurstContinuation: hasBurstPrior
            )
        var draftPasted: String? = nil
        var draftResult: PasteResult? = nil
        if instantPaste {
            draftResult = await paster.pasteAsync(prefix + text, contextBefore: ctx)
            if draftResult?.ok != false { stateLock.withLock { $0.firstFragmentPasted = true } }
            draftPasted = prefix + text
        }

        var aiUsed = 0
        var aiKept = 0
        var cleaned = cleanupInput
        if ai.wouldRunModel(
            cleanupInput,
            mode: context.mode,
            language: language,
            contextTerms: aiContextTerms,
            isBurstContinuation: hasBurstPrior
        ) {
            if showsProgress && (draftPasted != nil || ai.backend == "apple") {
                hooks.onStateChange("ai")
            }
            let t0 = DictationTiming.now
            cleaned = await ai.clean(
                cleanupInput,
                mode: context.mode,
                appBundle: ctx.bundleId,
                appName: ctx.appName,
                language: language,
                contextTerms: aiContextTerms,
                smartAppModes: cfg.smartAppModes,
                isBurstContinuation: hasBurstPrior
            )
            timing["cleanup_s"] = DictationTiming.now - t0
            aiUsed = 1
            aiKept = (cleaned != cleanupInput) ? 1 : 0
        }
        if isCancelled(generation: generation, correlationID: correlationID) { return }

        let burstText = cleaned
        let finalText = priorInField.isEmpty
            ? cleaned
            : Self.tailContribution(of: cleaned, after: priorInField.count, fallback: text)

        if isCancelled(generation: generation, correlationID: correlationID) { return }

        if let correlationID {
            hooks.onIPCEvent(.init(type: .cleanup, correlationId: correlationID, text: finalText))
        }

        var pasteResult: PasteResult? = draftResult
        var textNowInField = priorInField.isEmpty ? text : priorInField + " " + text
        var deliveredText = finalText
        if let draft = draftPasted, draftResult?.ok != false {
            let oldTail = priorInField.isEmpty ? draft : priorInField + draft
            let targetTail = priorInField.isEmpty ? prefix + finalText : burstText
            let outcome = await paster.replaceDraftAsync(
                oldTail,
                with: targetTail,
                expectedPid: draftResult?.targetPid ?? 0,
                allowBackspaces: !hooks.recorder().isRecording
            )
            if outcome != .identical {
                flowLog("[paste] polish: \(outcome.rawValue)\(continuing ? " (burst)" : "")")
            }
            if outcome == .replaced || outcome == .identical {
                pasteResult = PasteResult(ok: true, method: "instant+polish", error: nil)
                textNowInField = finalText
            } else {
                // Phase 2 could not replace the draft (e.g. user moved focus or kept typing),
                // so record the Phase 1 raw draft that actually stayed in the field.
                pasteResult?.method = "instant(\(outcome.rawValue))"
                deliveredText = text
                if aiKept == 1 && deliveredText != finalText {
                    flowLog("[paste] polish dropped AI edit (chars=\(text.count)->\(finalText.count))")
                }
            }
            pasteResult?.pasteS = draftResult?.pasteS ?? 0
            pasteResult?.targetPid = draftResult?.targetPid ?? 0
        } else if pasteOutput {
            pasteResult = await paster.pasteAsync(prefix + finalText, contextBefore: ctx)
            if pasteResult?.ok != false { stateLock.withLock { $0.firstFragmentPasted = true } }
            textNowInField = priorInField.isEmpty ? finalText : priorInField + " " + finalText
        }

        if let savedAudio {
            do { try hooks.audioRecovery().saveTranscript(deliveredText, for: savedAudio) }
            catch { flowLog("[audio-recovery] could not save transcript sidecar") }
        }

        if pasteOutput, pasteResult?.ok != false {
            noteBurstPaste(text: textNowInField, pid: pasteResult?.targetPid ?? 0)
        } else {
            burstLock.withLock { $0 = nil }
        }

        if pasteResult?.ok == false {
            if draftPasted != nil { paster.stageOnClipboard(finalText) }
            hooks.onPlaySound("/System/Library/Sounds/Basso.aiff")
            hooks.onNotify(
                FlowLocalization.string(.pasteUnconfirmedTitle),
                FlowLocalization.string(.pasteUnconfirmedBody)
            )
        }

        let pasteCompletedAt = DictationTiming.now
        if let bundle = ctx.bundleId {
            ctx.url = await paster.captureBrowserURLAsync(bundleId: bundle)
        }

        var rec = HistoryRecord(createdAt: Self.timestamp(), text: deliveredText)
        rec.rawText = raw
        rec.language = language
        rec.appBundle = ctx.bundleId
        rec.appName = ctx.appName
        rec.url = ctx.url
        rec.focusedRole = ctx.focusedRole
        rec.focusedText = ctx.focusedText.map { String($0.prefix(1200)) }
        rec.audioS = audioS
        rec.transcribeS = timing["transcribe_s"]
        rec.cleanupS = timing["cleanup_s"]
        rec.pasteS = pasteResult?.pasteS
        rec.totalS = pasteCompletedAt - tStart
        latency.pasteDispatched = draftResult?.dispatchedAt ?? pasteResult?.dispatchedAt
        latency.pasteConfirmed = draftResult?.confirmedAt ?? pasteResult?.confirmedAt
        rec.latency = latency
        rec.charsIn = raw.count
        rec.charsOut = deliveredText.count
        rec.backend = transcriber.backendLabel
        rec.model = transcriber.modelLabel
        rec.aiBackend = ai.backend
        let actuallyKeptAI = (aiKept == 1 && deliveredText == finalText) ? 1 : 0
        rec.aiUsed = aiUsed
        rec.aiKept = actuallyKeptAI
        rec.snippetCount = snippetCount
        rec.pasteOk = pasteResult?.ok.map { $0 ? 1 : 0 }
        rec.pasteMethod = pasteResult?.method ?? (pasteOutput ? nil : "ipc")
        rec.pasteError = pasteResult?.error
        hooks.store()?.insert(rec)
        hooks.onHistoryChanged()

        emitTiming(rec, loadS: timing["load_s"] ?? 0)

        let deliveredPid = pasteResult?.targetPid ?? 0
        let deliveryInfo = LastDeliveryInfo(
            finalText: deliveredText,
            rawText: priorInField.isEmpty ? text : text,
            aiModified: actuallyKeptAI == 1,
            pasted: !copyOutput && pasteOutput && pasteResult?.ok != false,
            targetPid: deliveredPid
        )
        hooks.onDeliveryReady(deliveryInfo)

        if copyOutput {
            paster.stageOnClipboard(finalText)
            hooks.onDeliveryFeedback("copied")
            hooks.onNotify(
                FlowLocalization.string(.audioRetranscribedTitle),
                FlowLocalization.string(.audioRetranscribedBody)
            )
        } else if pasteOutput, pasteResult?.ok != false {
            hooks.onDeliveryFeedback("pasted")
            if cfg.autoLearnDictionary && deliveredPid != 0 {
                scheduleSelfLearningCheck(pastedText: deliveredText, targetPid: deliveredPid)
            }
        }
    }

    private func scheduleSelfLearningCheck(pastedText: String, targetPid: pid_t) {
        guard pastedText.count >= 3, pastedText.count <= 1200 else { return }
        let paster = hooks.paster()
        let task = Task.detached(priority: .utility) { [weak self] in
            // Two-stage probe: catch fast edits before users hit Enter in chat apps,
            // then confirm/prefer settled edits at 4.5s.
            do { try await Task.sleep(nanoseconds: 2_000_000_000) }
            catch { return }
            guard let self, !Task.isCancelled else { return }
            let earlyObserved = paster.readFocusedFieldText(expectedPid: targetPid)
            let earlyEdits = earlyObserved.map { SelfLearningDiff.extractEdits(pasted: pastedText, observed: $0) } ?? []

            do { try await Task.sleep(nanoseconds: 2_500_000_000) }
            catch { return }
            guard !Task.isCancelled else { return }
            let lateObserved = paster.readFocusedFieldText(expectedPid: targetPid)
            let lateEdits = lateObserved.map { SelfLearningDiff.extractEdits(pasted: pastedText, observed: $0) } ?? []
            let edits = !lateEdits.isEmpty ? lateEdits : earlyEdits
            guard !edits.isEmpty, let store = self.hooks.store() else { return }
            let cfg = self.hooks.currentConfig()
            let nowStamp = Self.timestamp()
            var anyUpdated = false
            for edit in edits {
                if let saved = store.recordLearnedCorrection(wrong: edit.wrong, right: edit.right, at: nowStamp) {
                    anyUpdated = true
                    if cfg.autoLearnAutopromote, saved.status == "pending", saved.count >= 2 {
                        let checkWords = FlowLexiconGuard.extractUniqueWords(from: "\(saved.wrong) \(saved.right)")
                        let known = await FlowLexiconGuard.knownWords(in: checkWords)
                        if SelfLearningDiff.isSafeToAutoPromote(
                            wrong: saved.wrong,
                            right: saved.right,
                            knownWords: known,
                            userDictionary: cfg.userDictionary
                        ) {
                            var aliases = cfg.userAliases
                            let aliasKey = saved.wrong.lowercased()
                            if aliases[aliasKey] == nil {
                                aliases[aliasKey] = saved.right
                                cfg.set("user_aliases", aliases)
                            }
                            store.setLearnedCorrectionStatus(id: saved.id, status: "promoted")
                            flowLog("[self-learn] auto-promoted '\(saved.wrong)' -> '\(saved.right)'")
                        } else {
                            flowLog("[self-learn] skipped auto-promote (unsafe): '\(saved.wrong)' -> '\(saved.right)'")
                        }
                    }
                }
            }
            if anyUpdated {
                self.hooks.onLearnedCorrectionsChanged()
            }
        }
        learningTaskLock.withLock { current in
            current?.cancel()
            current = task
        }
    }

    private func burstContinues(pid: pid_t) -> Bool {
        let cfg = hooks.currentConfig()
        guard cfg.bool("merge_bursts", default: true),
              let b = burstLock.withLock({ $0 }) else { return false }
        guard pid != 0, pid == b.pid else { return false }
        guard -b.lastActivity.timeIntervalSinceNow < burstWindowSeconds else { return false }
        guard !b.textInField.isEmpty else { return false }
        return hooks.paster().focusedTextEndsWith(b.textInField)
    }

    private func noteBurstPaste(text: String, pid: pid_t) {
        guard pid != 0, !text.isEmpty else {
            burstLock.withLock { $0 = nil }
            return
        }
        burstLock.withLock { $0 = BurstState(pid: pid, textInField: text, lastActivity: Date()) }
    }

    static func isFreshSentenceContext(_ focusedText: String?) -> Bool {
        guard let focusedText, !focusedText.isEmpty else { return true }
        let trimmedEnd = focusedText.reversed().drop(while: { $0.isWhitespace })
        guard let lastNonWS = trimmedEnd.first else { return true }
        return ".!?:;\n".contains(lastNonWS)
    }

    static func tailContribution(of cleaned: String, after priorLength: Int, fallback: String) -> String {
        guard priorLength > 0, priorLength < cleaned.count else { return fallback }
        var idx = cleaned.index(cleaned.startIndex, offsetBy: priorLength)
        while idx < cleaned.endIndex, cleaned[idx] != " " {
            idx = cleaned.index(after: idx)
        }
        let tail = String(cleaned[idx...]).trimmingCharacters(in: .whitespaces)
        guard tail.count >= fallback.count / 2 else { return fallback }
        return tail
    }

    private static func timestamp() -> String {
        let f = DateFormatter()
        f.locale = Locale(identifier: "en_US_POSIX")
        f.dateFormat = "yyyy-MM-dd'T'HH:mm:ss"
        return f.string(from: Date())
    }

    private static func csvField(_ value: String) -> String {
        if value.contains(",") || value.contains("\"") || value.contains("\n") || value.contains("\r") {
            return "\"" + value.replacingOccurrences(of: "\"", with: "\"\"") + "\""
        }
        return value
    }

    private func emitTiming(_ r: HistoryRecord, loadS: Double = 0) {
        let line = String(
            format: "[timing] audio=%.3fs load=%.3fs transcribe=%.3fs cleanup=%.3fs paste=%.3fs total=%.3fs in→out=%d→%d ai=%@ paste=%@",
            r.audioS ?? 0, loadS, r.transcribeS ?? 0, r.cleanupS ?? 0, r.pasteS ?? 0, r.totalS ?? 0,
            r.charsIn ?? 0, r.charsOut ?? 0,
            (r.aiUsed == 1 ? (r.aiKept == 1 ? "✓" : "∅") : "-"),
            "\(r.pasteOk.map { $0 == 1 ? "ok" : "fail" } ?? "?"):\(r.pasteMethod ?? "?")")
        flowLog(line)
        if let latency = r.latency {
            flowLog(String(format: "[latency] capture=%.3fs queue=%.3fs release-dispatch=%.3fs release-confirmed=%.3fs resident-at-stop=%@",
                           latency.captureFinishS ?? -1, latency.queueWaitS ?? -1,
                           latency.releaseToDispatchS ?? -1, latency.releaseToConfirmedS ?? -1,
                           latency.modelWasLoadedAtStop.map { $0 ? "yes" : "no" } ?? "n/a"))
        }

        let row = [
            Self.csvField(r.createdAt),
            String(format: "%.3f", r.audioS ?? 0),
            String(format: "%.3f", r.transcribeS ?? 0),
            String(format: "%.3f", r.cleanupS ?? 0),
            String(format: "%.3f", r.pasteS ?? 0),
            String(format: "%.3f", r.totalS ?? 0),
            String(r.charsIn ?? 0),
            String(r.charsOut ?? 0),
            Self.csvField(r.language ?? ""),
            Self.csvField(r.backend ?? ""),
            Self.csvField(r.model ?? ""),
            Self.csvField(r.aiBackend ?? ""),
            String(r.aiUsed ?? 0),
            String(r.aiKept ?? 0),
        ].joined(separator: ",") + "\n"

        csvQueue.async {
            let csvPath = FlowConfig.flowDir.appendingPathComponent("timings.csv")
            let backupCSVPath = FlowConfig.flowDir.appendingPathComponent("timings.csv.1")
            let fm = FileManager.default
            let header = "timestamp,audio_s,transcribe_s,cleanup_s,paste_s,total_s,chars_in,chars_out,language,backend,model,ai_backend,ai_used,ai_kept\n"
            if let size = (try? csvPath.resourceValues(forKeys: [.fileSizeKey]))?.fileSize,
               size >= 1_048_576 {
                try? fm.removeItem(at: backupCSVPath)
                try? fm.moveItem(at: csvPath, to: backupCSVPath)
                if fm.fileExists(atPath: backupCSVPath.path) {
                    try? fm.setAttributes([.posixPermissions: 0o600], ofItemAtPath: backupCSVPath.path)
                }
            }
            if !fm.fileExists(atPath: csvPath.path) {
                try? header.write(to: csvPath, atomically: true, encoding: .utf8)
            }
            try? fm.setAttributes([.posixPermissions: 0o600], ofItemAtPath: csvPath.path)
            if let fh = try? FileHandle(forWritingTo: csvPath) {
                defer { try? fh.close() }
                _ = try? fh.seekToEnd()
                if let data = row.data(using: .utf8) {
                    try? fh.write(contentsOf: data)
                }
            }
        }
    }
}
