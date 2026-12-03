import Foundation
import os
import FlowCore

/// Serial async dictation processing pipeline with cooperative cancellation
/// and optional incremental chunk decoding for long (>25s) recordings.
final class DictationPipeline: @unchecked Sendable {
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
        var onStateChange: @Sendable (_ legacyState: String) -> Void
        var onPreviewChange: @Sendable (_ preview: String, _ state: String?) -> Void
        var onHistoryChanged: @Sendable () -> Void
        var onBusyChanged: @Sendable (_ isBusy: Bool) -> Void
        var onNotify: @Sendable (_ title: String, _ message: String) -> Void
        var onPlaySound: @Sendable (_ path: String) -> Void
        var onDeliveryFeedback: @Sendable (_ feedback: String) -> Void = { _ in }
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
                    do { try await Task.sleep(nanoseconds: 1_000_000_000) }
                    catch { break }

                    let flags = self.stateLock.withLock { ($0.stopping, $0.cancelled, $0.hadError, $0.committedOffset, $0.lockedLanguage) }
                    if flags.0 || flags.1 || flags.2 || !self.recorder.isRecording { break }

                    let snapshot = self.recorder.audioSnapshot(fromSample: 0)
                    guard let splitAt = ChunkSplitter.findSplitSample(in: snapshot, from: flags.3),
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
                        let r = try await self.transcriber.transcribe(chunk, language: flags.4)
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

    func cancelIncrementalOnly() {
        let session = incrementalLock.withLock { current -> IncrementalSession? in
            let old = current
            current = nil
            return old
        }
        session?.cancelImmediately()
    }

    func enqueue(
        audio: [Float],
        keepRecordingState: Bool = false,
        correlationID: String? = nil,
        pasteOutput: Bool = true,
        latency: DictationTiming = DictationTiming(),
        recoveryURL: URL? = nil,
        copyOutput: Bool = false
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
                    if cfg.bool("keep_cleanup_warm", default: true) {
                        self.hooks.memory()?.scheduleCleanupIdleUnload()
                    } else {
                        self.hooks.memory()?.unloadCleanupImmediately()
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
                copyOutput: copyOutput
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
        cancelIncrementalOnly()
        for task in toCancel {
            task.cancel()
        }
        hooks.currentTranscriber().stopExternalWorker()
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
        copyOutput: Bool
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

        let transcriber = hooks.currentTranscriber()
        let showsProgress = !hooks.recorder().isRecording
        if showsProgress && !transcriber.isLoaded {
            hooks.onStateChange("load")
        }

        var raw = ""
        var asrLanguage: String? = nil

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
                    let tailRes = try await transcriber.transcribe(tailTrimmed, language: incremental.lockedLanguage)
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
                result = try await transcriber.transcribe(audio, language: nil)
            }

            latency.recognitionStarted = result.recognitionStartedAt
            latency.recognitionComplete = result.recognitionCompleteAt
            latency.modelWaitS = result.loadS
            latency.workerStartup = result.workerStartup
            latency.workerRecognition = result.workerRecognition
            raw = result.text
            asrLanguage = result.detectedLanguage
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

        flowLog("[transcribe] raw: \(raw)")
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
            flowLog("[worker] hallucination discarded: \(text)")
            if let correlationID {
                hooks.onIPCEvent(.init(type: .error, correlationId: correlationID, message: "hallucination_discarded"))
            }
            return
        }

        let cfg = hooks.currentConfig()
        let paster = hooks.paster()
        text = processText(
            text,
            verbalCommands: cfg.bool("verbal_commands", default: true),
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
        text = correctDictionaryTerms(text, terms: cfg.userDictionary, aliases: cfg.userAliases)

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

        // Context without blocking osascript before Cmd+V.
        var ctx = paster.captureContext(includeText: cfg.bool("verify_paste", default: true), includeURL: false)

        let continuing = pasteOutput && burstContinues(pid: paster.focusedTargetPid())
        let hadFirstFragment = stateLock.withLock { $0.firstFragmentPasted }
        let prefix = (continuing || hadFirstFragment) ? " " : ""
        let priorInField = continuing ? (burstLock.withLock { $0?.textInField } ?? "") : ""
        let cleanupInput = priorInField.isEmpty ? text : priorInField + " " + text

        let ai = hooks.ai()
        let instantPaste = pasteOutput
            && cfg.bool("instant_paste", default: true)
            && ai.prefersTwoPhasePaste
            && ai.wouldRunModel(cleanupInput, language: language)
        var draftPasted: String? = nil
        var draftResult: PasteResult? = nil
        if instantPaste {
            draftResult = paster.paste(prefix + text, contextBefore: ctx)
            if draftResult?.ok != false { stateLock.withLock { $0.firstFragmentPasted = true } }
            draftPasted = prefix + text
        }

        var aiUsed = 0
        var aiKept = 0
        var cleaned = cleanupInput
        if ai.wouldRunModel(cleanupInput, language: language) {
            if showsProgress && draftPasted != nil { hooks.onStateChange("ai") }
            let t0 = DictationTiming.now
            cleaned = ai.clean(cleanupInput, appBundle: ctx.bundleId, language: language)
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

        if let savedAudio {
            do { try hooks.audioRecovery().saveTranscript(finalText, for: savedAudio) }
            catch { flowLog("[audio-recovery] could not save transcript sidecar") }
        }
        if let correlationID {
            hooks.onIPCEvent(.init(type: .cleanup, correlationId: correlationID, text: finalText))
        }

        var pasteResult: PasteResult? = draftResult
        var textNowInField = priorInField.isEmpty ? text : priorInField + " " + text
        if let draft = draftPasted {
            let oldTail = priorInField.isEmpty ? draft : priorInField + draft
            let newTail = priorInField.isEmpty ? prefix + burstText : burstText
            let outcome = paster.replaceDraft(oldTail, with: newTail, expectedPid: draftResult?.targetPid ?? 0)
            if outcome != .identical {
                flowLog("[paste] polish: \(outcome.rawValue)\(continuing ? " (burst)" : "")")
            }
            if outcome == .replaced || outcome == .identical {
                pasteResult = PasteResult(ok: true, method: "instant+polish", error: nil)
                textNowInField = burstText
            }
            pasteResult?.pasteS = draftResult?.pasteS ?? 0
            pasteResult?.targetPid = draftResult?.targetPid ?? 0
        } else if pasteOutput {
            pasteResult = paster.paste(prefix + finalText, contextBefore: ctx)
            if pasteResult?.ok != false { stateLock.withLock { $0.firstFragmentPasted = true } }
            textNowInField = priorInField.isEmpty ? finalText : priorInField + " " + finalText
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

        // Post-paste metadata (browser URL runs only AFTER paste has landed).
        let pasteCompletedAt = DictationTiming.now
        if let bundle = ctx.bundleId {
            ctx.url = paster.captureBrowserURL(bundleId: bundle)
        }

        var rec = HistoryRecord(createdAt: Self.timestamp(), text: finalText)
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
        rec.charsOut = finalText.count
        rec.backend = transcriber.backendLabel
        rec.model = transcriber.modelLabel
        rec.aiBackend = ai.backend
        rec.aiUsed = aiUsed
        rec.aiKept = aiKept
        rec.snippetCount = snippetCount
        rec.pasteOk = pasteResult?.ok.map { $0 ? 1 : 0 }
        rec.pasteMethod = pasteResult?.method ?? (pasteOutput ? nil : "ipc")
        rec.pasteError = pasteResult?.error
        hooks.store()?.insert(rec)
        hooks.onHistoryChanged()

        emitTiming(rec, loadS: timing["load_s"] ?? 0)
        if copyOutput {
            paster.stageOnClipboard(finalText)
            hooks.onDeliveryFeedback("copied")
            hooks.onNotify(
                FlowLocalization.string(.audioRetranscribedTitle),
                FlowLocalization.string(.audioRetranscribedBody)
            )
        } else if pasteOutput, pasteResult?.ok != false {
            hooks.onDeliveryFeedback("pasted")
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
            let header = "timestamp,audio_s,transcribe_s,cleanup_s,paste_s,total_s,chars_in,chars_out,language,backend,model,ai_backend,ai_used,ai_kept\n"
            if !FileManager.default.fileExists(atPath: csvPath.path) {
                try? header.write(to: csvPath, atomically: true, encoding: .utf8)
            }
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
