import AppKit
import Darwin
import Foundation
import os
import UniformTypeIdentifiers
import FlowCore

let APP_NAME = "Flow"
let APP_VERSION = "3.2.0"
let KOFI_URL = "https://ko-fi.com/shaungori"

@MainActor
final class AppDelegate: NSObject, NSApplicationDelegate {
    private static func majorMinorVersion(_ version: String) -> String {
        let parts = version.split(separator: ".")
        guard parts.count >= 2 else { return version }
        return "\(parts[0]).\(parts[1])"
    }
    enum StatusKind: Sendable {
        case loading
        case permissionRequired
        case ready(String)
        case modelLoadFailed
        case chooseModel
        case downloading(String)
        case switching(String)

        func text(in language: FlowAppLanguage) -> String {
            switch self {
            case .loading: return L10n.s(.loadingModelEllipsis, lang: language)
            case .permissionRequired: return L10n.s(.permissionRequiredStatus, lang: language)
            case .ready(let name): return "\(name) · \(L10n.s(.readyLower, lang: language))"
            case .modelLoadFailed: return L10n.s(.modelLoadFailedStatus, lang: language)
            case .chooseModel: return L10n.s(.chooseModelToBegin, lang: language)
            case .downloading(let name): return L10n.f(.downloadingModel, name, lang: language)
            case .switching(let name): return L10n.f(.switchingModel, name, lang: language)
            }
        }

        var isPermissionWarning: Bool {
            if case .permissionRequired = self { return true }
            return false
        }
    }

    private final class FlowRuntime: @unchecked Sendable {
        var memoryManager: MemoryLifecycleManager?
        var pipeline: DictationPipeline?
        var hotkeyController: HotkeyController?
        var ipcController: IPCController?
    }

    let cfg = FlowConfig()
    let store = HistoryDB()
    let recorder = Recorder()
    let audioDucker = FlowAudioDucker()
    let audioRecovery = AudioRecoveryStore()
    let paster = Paster()
    let cleanupModel: LocalCleanupModel
    let appleIntelligence = FlowAppleIntelligence()
    let audioEnhancer = FlowAudioEnhancer()
    let vocabBooster = FlowAcousticVocabBooster()
    let meetingRecorder = MeetingRecorder()
    let ai: AICleanup
    let ui = FlowUIModel()

    private let transcriberLock: OSAllocatedUnfairLock<Transcriber>
    private let snapshotLock = OSAllocatedUnfairLock(
        initialState: (state: "loading", modelReady: false, statusKind: StatusKind.loading)
    )
    private let pendingJobContextLock = OSAllocatedUnfairLock<DictationPipeline.DictationJobContext>(initialState: .standard)
    private let preloadTaskLock = OSAllocatedUnfairLock<Task<Void, Never>?>(initialState: nil)
    private let runtime = FlowRuntime()

    private var hud: HudPanel?
    private var menuBar: MenuBarController?
    private var onboardingController: OnboardingWindowController?
    private var vocabularyController: VocabularyWindowController?
    private var hubController: FlowHubWindowController?
    private var livePreviewTask: Task<Void, Never>?
    private var meetingMeterTimer: Timer?
    private var sigtermSource: DispatchSourceSignal?

    override init() {
        FlowLocalization.setPreference(cfg.uiLanguage)
        let initialConfig = TranscriberConfiguration.configured(preferredEngine: cfg.preferredAsrEngine)
        let dictProvider: @Sendable () -> [String] = { [cfg] in cfg.userDictionary }
        self.transcriberLock = OSAllocatedUnfairLock(initialState: Transcriber(configuration: initialConfig, dictionary: dictProvider))
        let cleanup = LocalCleanupModel(
            pythonPath: cfg.string("punctuation_python"),
            modelPath: cfg.string("punctuation_model")
        )
        self.cleanupModel = cleanup
        self.ai = AICleanup(cfg: cfg, llm: cleanup, appleLLM: appleIntelligence)
        super.init()
        ui.uiLanguagePreference = cfg.uiLanguage
        ui.activeLanguage = FlowLocalization.current
        ui.statusLine = StatusKind.loading.text(in: FlowLocalization.current)
        ui.asrDisplayName = L10n.s(.localModel)
    }

    nonisolated var currentTranscriber: Transcriber {
        transcriberLock.withLock { $0 }
    }

    nonisolated var isInputHookEnabled: Bool {
        runtime.hotkeyController?.isTapEnabled ?? false
    }

    private nonisolated var stateSnapshot: String {
        snapshotLock.withLock { $0.state }
    }

    private nonisolated var modelReadySnapshot: Bool {
        snapshotLock.withLock { $0.modelReady }
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        #if DEBUG
        if let captureDir = ProcessInfo.processInfo.environment["FLOW_CAPTURE_PREVIEWS_DIR"],
           !captureDir.isEmpty {
            FlowPreviewCapture.runIfRequested(outputDir: captureDir)
            exit(0)
        }
        #endif

        paster.verifyPaste = cfg.bool("verify_paste", default: true)
        recorder.preferredInputDeviceUID = cfg.inputDeviceUID
        setupMainMenu()

        let memoryManager = MemoryLifecycleManager(
            cfg: cfg,
            cleanupModel: cleanupModel,
            currentTranscriber: { [weak self] in
                self?.currentTranscriber ?? Transcriber(configuration: .ultra)
            },
            isBusy: { [weak self] in
                guard let self else { return false }
                return self.recorder.isRecording || (self.runtime.pipeline?.isBusy ?? false)
            },
            onUnloadExtras: { [audioEnhancer, vocabBooster] in
                Task.detached {
                    await audioEnhancer.unload()
                    await vocabBooster.unload()
                }
            }
        )
        runtime.memoryManager = memoryManager

        let pipeline = DictationPipeline(hooks: DictationPipeline.Hooks(
            currentTranscriber: { [weak self] in
                self?.currentTranscriber ?? Transcriber(configuration: .ultra)
            },
            currentConfig: { [cfg] in cfg },
            store: { [store] in store },
            audioRecovery: { [audioRecovery] in audioRecovery },
            paster: { [paster] in paster },
            ai: { [ai] in ai },
            memory: { [weak self] in self?.runtime.memoryManager },
            recorder: { [recorder] in recorder },
            audioEnhancer: { [audioEnhancer] in audioEnhancer },
            vocabBooster: { [vocabBooster] in vocabBooster },
            onStateChange: { [weak self] legacy in
                self?.setState(legacy)
            },
            onPreviewChange: { [weak self] preview, state in
                Task { @MainActor [weak self] in
                    guard let self, self.recorder.isRecording else { return }
                    self.ui.preview = preview
                    if state != nil { self.hud?.show() }
                }
            },
            onHistoryChanged: { [weak self] in
                Task { @MainActor [weak self] in
                    self?.ui.reloadHistory()
                }
            },
            onBusyChanged: { [weak self] busy in
                guard let self else { return }
                self.runtime.hotkeyController?.refreshEscapeEligibility(
                    recording: self.recorder.isRecording,
                    busy: busy
                )
            },
            onNotify: { [weak self] title, message in
                self?.notify(title, message)
            },
            onPlaySound: { [cfg] path in
                SoundPlayer.shared.play(path, enabled: cfg.soundFeedback)
            },
            onDeliveryReady: { [weak self] info in
                Task { @MainActor [weak self] in
                    self?.ui.lastDelivery = info
                }
            },
            onDeliveryFeedback: { [weak self] kind in
                Task { @MainActor [weak self] in
                    guard let self, let fb = FlowHUDFeedback(rawValue: kind) else { return }
                    self.hud?.showConfirmation(fb)
                }
            },
            onLearnedCorrectionsChanged: { [weak self] in
                Task { @MainActor [weak self] in
                    guard let self else { return }
                    self.ui.pendingLearnedCorrections = self.store?.listLearnedCorrections(status: "pending", limit: 40) ?? []
                    self.ui.reloadVocabulary()
                }
            },
            onIPCEvent: { [weak self] event in
                self?.runtime.ipcController?.emit(event)
            },
            isIPCCancelled: { [weak self] cid in
                self?.runtime.ipcController?.isCancelled(cid) ?? false
            },
            finishIPCCorrelation: { [weak self] cid in
                self?.runtime.ipcController?.finishCorrelation(cid)
            }
        ))
        runtime.pipeline = pipeline

        let hotkeyController = HotkeyController(callbacks: HotkeyController.Callbacks(
            onStartRecording: { [weak self] mode, isIPC in
                guard let self else { return }
                try self.beginRecording(mode: mode, isIPC: isIPC)
            },
            onPromoteHandsFree: { [recorder] in
                recorder.setHandsFree(true)
            },
            onPreloadRequested: { [weak self] in
                self?.preloadASR()
            },
            onStopRecording: { [weak self] requestedAt, trigger, skipTail in
                guard let self else { return false }
                return self.stopRecording(requestedAt: requestedAt, trigger: trigger, skipTail: skipTail)
            },
            onDiscardShortTap: { [weak self] _ in
                guard let self else { return }
                self.discardShortTap()
            },
            onCancelActive: { [weak self] trigger in
                guard let self else { return }
                self.cancelActive(trigger: trigger)
            },
            onStateChange: { [weak self] state in
                self?.setState(state)
            },
            onPermissionStatusRequired: { [weak self] in
                self?.updateStatus(.permissionRequired)
            },
            onTapRestored: { [weak self] in
                guard let self else { return }
                let ready = self.modelReadySnapshot
                self.updateStatus(ready ? .ready(self.currentTranscriber.displayName) : .loading)
            },
            onNotify: { [weak self] title, message in
                self?.notify(title, message)
            },
            currentModelReady: { [weak self] in
                self?.modelReadySnapshot ?? false
            },
            currentDisplayName: { [weak self] in
                self?.currentTranscriber.displayName ?? L10n.s(.localModel)
            },
            isSoundEnabled: { [cfg] in cfg.soundFeedback },
            isPipelineBusy: { [weak self] in
                self?.runtime.pipeline?.isBusy ?? false
            },
            isTranscriberLoaded: { [weak self] in
                self?.currentTranscriber.isLoaded ?? false
            },
            isDebugLoggingEnabled: { [cfg] in
                cfg.bool("log_key_events", default: false)
            },
            onTapStatusChanged: { [weak self] enabled in
                Task { @MainActor [weak self] in
                    self?.ui.isInputHookEnabled = enabled
                }
            }
        ))
        runtime.hotkeyController = hotkeyController
        hotkeyController.setHotkey(cfg.hotkey)

        let ipcController = IPCController(
            statusProvider: IPCController.StatusProvider(
                state: { [weak self] in self?.stateSnapshot ?? "idle" },
                modelReady: { [weak self] in self?.modelReadySnapshot ?? false },
                transcriber: { [weak self] in
                    self?.currentTranscriber ?? Transcriber(configuration: .ultra)
                },
                recorder: { [recorder] in recorder },
                pendingItems: { [weak self] in self?.runtime.pipeline?.pendingCount ?? 0 },
                aiBackend: { [cfg] in cfg.aiBackend },
                inputHookEnabled: { [weak self] in self?.runtime.hotkeyController?.isTapEnabled ?? false },
                lastTranscript: { [store] in store?.recent(limit: 1).first }
            ),
            hotkeyController: hotkeyController
        )
        runtime.ipcController = ipcController

        ui.app = self
        hud = HudPanel(model: ui)
        menuBar = MenuBarController(
            ui: ui,
            actions: MenuBarController.Actions(
                onPasteLast: { [weak self] in self?.ui.pasteLast() },
                onFreeMemory: { [weak self] in self?.freeMemory() },
                onReset: { [weak self] in self?.emergencyReset() },
                onOpenHub: { [weak self] in self?.openHub() },
                onOpenWhatsNew: { [weak self] in self?.openGuide(mode: .whatsNew) },
                onOpenSetupGuide: { [weak self] in self?.openGuide(mode: .firstRun) },
                onDropAudioFiles: { [weak self] urls in self?.importAudioFiles(urls) },
                onRestart: { [weak self] in self?.restartApp() },
                onQuit: { NSApp.terminate(nil) }
            )
        )
        menuBar?.setup()
        flowLog("[app] Flow v\(APP_VERSION) launched (appleAI=\(FlowAppleIntelligence.isAvailable))")
        ui.reloadConfig()
        ui.reloadHistory()

        setState("loading")
        updateStatus(.loading)

        let smokeTest = ProcessInfo.processInfo.environment["FLOW_SMOKE_TEST"] == "1"
        if !smokeTest {
            let opts = ["AXTrustedCheckOptionPrompt": true] as CFDictionary
            if !AXIsProcessTrustedWithOptions(opts) {
                updateStatus(.permissionRequired)
            }
        }

        if !cfg.onboardingCompleted && (store?.stats().count ?? 0) > 0 {
            cfg.set("onboarding_completed", true)
        }
        let needsOnboarding = !smokeTest && !cfg.onboardingCompleted
        let currentSeries = Self.majorMinorVersion(APP_VERSION)
        let lastSeenSeries = cfg.lastSeenWelcomeVersion.isEmpty
            ? nil
            : Self.majorMinorVersion(cfg.lastSeenWelcomeVersion)
        let needsWhatsNew = !smokeTest && cfg.onboardingCompleted && lastSeenSeries != currentSeries
        let startupTranscriber = currentTranscriber
        let startupCached = startupTranscriber.isOnDemand
            || startupTranscriber.modelID.map { FlowModelCatalog.isDownloaded($0) } == true

        if startupTranscriber.isOnDemand || startupCached || cfg.onboardingCompleted || smokeTest {
            Task.detached { [weak self] in
                do {
                    if startupTranscriber.isOnDemand {
                        try startupTranscriber.validateInstallation()
                    } else {
                        try await startupTranscriber.load()
                    }
                    guard let self else { return }
                    self.snapshotLock.withLock { $0.modelReady = true }
                    await MainActor.run { self.ui.reloadConfig() }
                    self.setState("idle")
                    self.updateStatus(.ready(startupTranscriber.displayName))
                    self.memoryManagerForIdleUnload()
                    flowLog("[model] ASR ready (\(startupTranscriber.displayName))")
                } catch {
                    guard let self else { return }
                    self.updateStatus(.modelLoadFailed)
                    self.notify(L10n.s(.modelErrorTitle), error.localizedDescription)
                }
            }
        } else {
            setState("idle")
            updateStatus(.chooseModel)
        }

        if !smokeTest {
            LaunchAgentManager.ensureStderrPathIfInstalled()
            hotkeyController.startEventTap()
            if ProcessInfo.processInfo.environment["FLOW_ENABLE_DEBUG_IPC"] == "1" {
                setupDebugIPC()
            }
            if needsOnboarding {
                openGuide(mode: .firstRun)
            } else if needsWhatsNew {
                openGuide(mode: .whatsNew)
            }
            Task.detached(priority: .utility) { [weak self] in
                try? await Task.sleep(nanoseconds: 4_000_000_000)
                guard let self else { return }
                let info = await FlowUpdateChecker.checkIfDue(currentVersion: APP_VERSION, cfg: self.cfg, force: false)
                await MainActor.run { [weak self] in
                    self?.ui.availableUpdate = info
                }
            }
        }
        ipcController.startServer()

        signal(SIGTERM, SIG_IGN)
        let term = DispatchSource.makeSignalSource(signal: SIGTERM, queue: .main)
        term.setEventHandler {
            NSApp.terminate(nil)
        }
        term.resume()
        sigtermSource = term
    }

    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows flag: Bool) -> Bool {
        if menuBar?.isPopoverShown == false { menuBar?.togglePopover() }
        return true
    }

    func closePanel() {
        menuBar?.closePanel()
    }

    private nonisolated func memoryManagerForIdleUnload() {
        runtime.memoryManager?.scheduleAsrIdleUnload()
    }

    // MARK: - Recording & Pipeline control

    private nonisolated func beginRecording(mode requestedMode: FlowDictationMode, isIPC: Bool) throws {
        guard !recorder.isRecording else {
            flowLog("[rec] start ignored: already recording")
            return
        }

        var effectiveMode: FlowDictationMode = requestedMode
        var selectedSnap: SelectedTextSnapshot? = nil
        if requestedMode == .normal && !isIPC && cfg.voiceCommandMode && ai.isEnabled() && FlowAppleIntelligence.isAvailable {
            if let snap = paster.readSelectedText() {
                effectiveMode = .command
                selectedSnap = snap
            }
        }

        let contextEnabled = cfg.screenContextGrounding
        var ephemeralTerms: [String] = []
        if contextEnabled {
            let appCtx = paster.captureContext(includeText: true, includeURL: false)
            let isSelf = (appCtx.bundleId == Bundle.main.bundleIdentifier)
            ephemeralTerms = ScreenContextExtractor.extractTerms(
                from: appCtx.focusedText,
                windowTitle: isSelf ? nil : appCtx.windowTitle,
                appName: isSelf ? nil : appCtx.appName
            )
        }

        let jobContext = DictationPipeline.DictationJobContext(
            mode: effectiveMode,
            selectedText: selectedSnap,
            ephemeralTerms: ephemeralTerms
        )
        pendingJobContextLock.withLock { $0 = jobContext }

        let selChars = selectedSnap?.text.count ?? 0
        Task { @MainActor [weak self] in
            guard let self else { return }
            self.ui.activeDictationMode = effectiveMode
            self.ui.selectedTextCharCount = selChars
        }

        let transcriber = currentTranscriber
        let keepSession = effectiveMode == .normal && transcriber.supportsLivePreview && cfg.bool("live_preview", default: true)
        audioDucker.duckIfNeeded(enabled: cfg.duckAudioWhileRecording)
        do {
            try recorder.start(handsFree: false, keepSessionBuffer: keepSession)
        } catch {
            pendingJobContextLock.withLock { $0 = .standard }
            audioDucker.restore()
            throw error
        }
        runtime.pipeline?.resetFragmentFlag()
        if effectiveMode == .normal {
            runtime.pipeline?.startIncrementalIfNeeded()
        }
        if keepSession {
            startLivePreview()
        }
    }

    @discardableResult
    private nonisolated func stopRecording(
        requestedAt: Double = DictationTiming.now,
        trigger: String = "stop_request",
        skipTail: Bool = false
    ) -> Bool {
        var latency = DictationTiming(stopRequested: requestedAt)
        latency.stopTrigger = trigger
        latency.modelWasLoadedAtStop = currentTranscriber.isLoaded

        stopLivePreview()
        let ipcContext = runtime.ipcController?.takeRecordingContext()
        let jobContext = pendingJobContextLock.withLock { current -> DictationPipeline.DictationJobContext in
            let old = current
            current = .standard
            return old
        }
        let capturedAudio = recorder.stop(skipTail: skipTail)
        audioDucker.restore()
        latency.recordingComplete = DictationTiming.now

        let audio = trimTrailingSilence(capturedAudio)
        let activity = voiceActivity(in: audio)
        let capturedAudioS = Double(capturedAudio.count) / Double(FlowAudio.sampleRate)
        let audioS = Double(audio.count) / Double(FlowAudio.sampleRate)
        flowLog(String(format: "[rec] stopped: %.2fs captured, %.2fs trimmed, voiced=%d/%d mode=%@",
                       capturedAudioS, audioS, activity.voicedWindows, activity.totalWindows, jobContext.mode.rawValue))

        if skipTail || capturedAudio.count <= FlowAudio.sampleRate {
            runtime.pipeline?.cancelIncrementalOnly()
            discardRecording(ipcContext, reason: "audio_too_short")
            return false
        }

        guard activity.hasVoice else {
            runtime.pipeline?.cancelIncrementalOnly()
            flowLog(String(format: "[rec] discarded silent audio (peak RMS %.4f)", Double(activity.peakRMS)))
            if ipcContext == nil {
                SoundPlayer.shared.play("/System/Library/Sounds/Basso.aiff", enabled: cfg.soundFeedback)
                notify(L10n.s(.noVoiceTitle), L10n.s(.noVoiceBody))
            }
            discardRecording(ipcContext, reason: "silent_audio")
            return false
        }

        setState("proc")
        if let cid = ipcContext?.correlationID {
            runtime.ipcController?.emitStatus(cid, "processing")
        }
        runtime.pipeline?.enqueue(
            audio: capturedAudio,
            correlationID: ipcContext?.correlationID,
            pasteOutput: ipcContext?.pasteOutput ?? true,
            latency: latency,
            context: jobContext
        )
        return true
    }

    private nonisolated func discardShortTap() {
        stopLivePreview()
        let ipcContext = runtime.ipcController?.takeRecordingContext()
        pendingJobContextLock.withLock { $0 = .standard }
        _ = recorder.stop(skipTail: true)
        audioDucker.restore()
        runtime.pipeline?.cancelIncrementalOnly()
        Task { @MainActor [weak self] in self?.hud?.hideImmediately() }
        discardRecording(ipcContext, reason: "audio_too_short")
    }

    private nonisolated func discardRecording(_ ipcContext: IPCController.Context?, reason: String) {
        setState(modelReadySnapshot ? "idle" : "loading")
        let busy = runtime.pipeline?.isBusy ?? false
        runtime.hotkeyController?.refreshEscapeEligibility(recording: false, busy: busy)
        if !busy && !recorder.isRecording {
            runtime.memoryManager?.scheduleAsrIdleUnload()
        }
        guard let cid = ipcContext?.correlationID else { return }
        runtime.ipcController?.emit(.init(type: .error, correlationId: cid, message: reason))
        runtime.ipcController?.emitStatus(cid, "idle")
        runtime.ipcController?.finishCorrelation(cid)
    }

    private nonisolated func cancelActive(trigger: String) {
        stopLivePreview()
        let preload = preloadTaskLock.withLock { task -> Task<Void, Never>? in
            let old = task
            task = nil
            return old
        }
        preload?.cancel()
        pendingJobContextLock.withLock { $0 = .standard }
        _ = recorder.stop(skipTail: true)
        audioDucker.restore()
        runtime.ipcController?.clearRecordingContext()
        runtime.pipeline?.cancelCurrent()
        Task { @MainActor [weak self] in self?.hud?.hideImmediately() }
        setState(modelReadySnapshot ? "idle" : "loading")
        if !(runtime.pipeline?.isBusy ?? false) && !recorder.isRecording {
            runtime.memoryManager?.scheduleAsrIdleUnload()
        }
        flowLog("[rec] cancelled (\(trigger))")
    }

    private nonisolated func preloadASR() {
        let transcriber = currentTranscriber
        transcriber.prepareForUse()
        runtime.memoryManager?.cancelAsrIdleUnload()
        if cfg.aiBackend == "local" {
            runtime.memoryManager?.cancelCleanupIdleUnload()
            DispatchQueue.global(qos: .userInitiated).async { [cleanupModel] in
                cleanupModel.warmUp()
            }
        }
        let task = Task.detached { [weak self] in
            do {
                let recycled = await transcriber.recycleIfSwappedOut()
                guard !Task.isCancelled else { return }
                if recycled || !transcriber.isLoaded {
                    try await transcriber.ensureLoaded()
                }
                guard let self, !Task.isCancelled else { return }
                if !self.recorder.isRecording && !(self.runtime.pipeline?.isBusy ?? false) {
                    self.runtime.memoryManager?.scheduleAsrIdleUnload()
                }
            } catch {
                if Task.isCancelled || error is CancellationError {
                    return
                }
                flowLog("[asr] preload failed: \(error)")
            }
        }
        let previous = preloadTaskLock.withLock { current -> Task<Void, Never>? in
            let old = current
            current = task
            return old
        }
        previous?.cancel()
    }

    // MARK: - Live preview

    private nonisolated func startLivePreview() {
        let transcriber = currentTranscriber
        guard transcriber.supportsLivePreview, cfg.bool("live_preview", default: true) else { return }
        Task { @MainActor [weak self] in
            guard let self else { return }
            self.livePreviewTask?.cancel()
            self.ui.preview = ""
            let tailSamples = Int(18.0 * Double(FlowAudio.sampleRate))
            self.livePreviewTask = Task.detached(priority: .utility) { [weak self] in
                while let self, !Task.isCancelled, self.recorder.isRecording {
                    let slice = self.recorder.sessionAudio(maxSamples: tailSamples)
                    if slice.count >= FlowAudio.sampleRate,
                       voiceActivity(in: slice).hasVoice,
                       let text = try? await transcriber.transcribe(slice, language: nil).text,
                       !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
                       !Task.isCancelled,
                       self.recorder.isRecording {
                        let shown = String(text.suffix(160))
                        await MainActor.run {
                            guard self.recorder.isRecording else { return }
                            self.ui.preview = shown
                            self.hud?.show()
                        }
                    }
                    do { try await Task.sleep(nanoseconds: 1_800_000_000) }
                    catch { break }
                }
            }
        }
    }

    private nonisolated func stopLivePreview() {
        Task { @MainActor [weak self] in
            self?.livePreviewTask?.cancel()
            self?.livePreviewTask = nil
            self?.ui.preview = ""
        }
    }

    // MARK: - Interactive HUD Post-Paste Actions

    func undoLastDelivery() {
        guard ui.lastDelivery != nil else { return }
        hud?.hideImmediately()
        DispatchQueue.global(qos: .userInitiated).async { [paster] in
            paster.undo()
        }
    }

    func replaceLastDeliveryWithRaw() {
        guard let info = ui.lastDelivery, info.aiModified else { return }
        hud?.hideImmediately()
        DispatchQueue.global(qos: .userInitiated).async { [paster] in
            let outcome = paster.replaceDraft(info.finalText, with: info.rawText, expectedPid: info.targetPid)
            if outcome != .replaced {
                paster.stageOnClipboard(info.rawText)
            }
        }
        ui.lastDelivery = LastDeliveryInfo(
            finalText: info.rawText,
            rawText: info.rawText,
            aiModified: false,
            pasted: info.pasted,
            targetPid: info.targetPid
        )
    }

    func polishLastDelivery() {
        guard let info = ui.lastDelivery, !info.aiModified, FlowAppleIntelligence.isAvailable else { return }
        hud?.hideImmediately()
        Task.detached(priority: .userInitiated) { [weak self] in
            guard let self,
                  let polished = await self.appleIntelligence.cleanup(info.finalText),
                  polished != info.finalText else { return }
            let outcome = self.paster.replaceDraft(info.finalText, with: polished, expectedPid: info.targetPid)
            if outcome != .replaced {
                self.paster.stageOnClipboard(polished)
            }
            await MainActor.run {
                self.ui.lastDelivery = LastDeliveryInfo(
                    finalText: polished,
                    rawText: info.rawText,
                    aiModified: true,
                    pasted: info.pasted,
                    targetPid: info.targetPid
                )
            }
        }
    }

    // MARK: - Meetings & Audio File Import

    func toggleMeetingRecording() {
        if meetingRecorder.isRecording {
            stopMeetingRecordingAndTranscribe()
        } else {
            startMeetingRecording()
        }
    }

    private func startMeetingRecording() {
        let includeSys = ui.meetingIncludeSystemAudio
        let micUID = cfg.inputDeviceUID
        ui.audioImportError = nil
        Task { @MainActor [weak self] in
            guard let self else { return }
            do {
                let sysActive = try await self.meetingRecorder.start(
                    includeSystemAudio: includeSys,
                    inputDeviceUID: micUID
                )
                self.ui.isRecordingMeeting = true
                self.ui.meetingRecordingSince = Date()
                if includeSys && !sysActive {
                    self.ui.meetingIncludeSystemAudio = false
                }
                self.startMeetingMeter()
            } catch {
                self.ui.audioImportError = error.localizedDescription
            }
        }
    }

    private func stopMeetingRecordingAndTranscribe() {
        stopMeetingMeter()
        ui.isRecordingMeeting = false
        ui.meetingRecordingSince = nil
        ui.meetingMicLevel = 0
        Task { @MainActor [weak self] in
            guard let self else { return }
            guard let wavURL = await self.meetingRecorder.stop() else { return }
            self.importAudioFiles([wavURL], sourceKind: "meeting")
        }
    }

    private func startMeetingMeter() {
        meetingMeterTimer?.invalidate()
        meetingMeterTimer = Timer.scheduledTimer(withTimeInterval: 1.0 / 18.0, repeats: true) { [weak self] _ in
            Task { @MainActor [weak self] in
                guard let self else { return }
                self.ui.meetingMicLevel = Double(self.meetingRecorder.inputLevel)
            }
        }
    }

    private func stopMeetingMeter() {
        meetingMeterTimer?.invalidate()
        meetingMeterTimer = nil
    }

    func importAudioFilesFromPicker() {
        let panel = NSOpenPanel()
        panel.canChooseFiles = true
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = true
        panel.allowedContentTypes = [.audio, .mpeg4Movie, .quickTimeMovie, .movie]
        NSApp.activate(ignoringOtherApps: true)
        guard panel.runModal() == .OK, !panel.urls.isEmpty else { return }
        importAudioFiles(panel.urls, sourceKind: "file")
    }

    func importAudioFiles(_ urls: [URL], sourceKind: String = "file") {
        let audioURLs = urls.filter { AudioFileTranscriber.isSupportedAudioFile($0) }
        guard !audioURLs.isEmpty else { return }
        openHub(tab: .meetings)
        guard !ui.isImportingAudioFile else { return }

        ui.isImportingAudioFile = true
        ui.audioImportProgress = 0.02
        ui.audioImportPhase = "decoding"
        ui.audioImportError = nil

        let diarize = ui.meetingDiarize
        let summarize = ui.meetingSummarize
        let smartITN = cfg.smartITN
        let removeFillers = cfg.removeFillers
        let userDict = cfg.userDictionary
        let userAliases = cfg.userAliases
        let transcriber = currentTranscriber
        let appleAI = appleIntelligence
        let store = store
        let ui = self.ui
        let onProgress: @Sendable (Double, String) -> Void = { fraction, phase in
            Task { @MainActor in
                ui.audioImportProgress = fraction
                ui.audioImportPhase = phase
            }
        }

        Task.detached(priority: .userInitiated) {
            for url in audioURLs {
                do {
                    let options = AudioFileTranscriptionOptions(
                        diarize: diarize,
                        summarize: summarize,
                        smartITN: smartITN,
                        removeFillers: removeFillers,
                        userDictionary: userDict,
                        userAliases: userAliases
                    )
                    let result = try await AudioFileTranscriber.transcribeFile(
                        url: url,
                        transcriber: transcriber,
                        appleAI: appleAI,
                        options: options,
                        onProgress: onProgress
                    )

                    let formatter = DateFormatter()
                    formatter.locale = Locale(identifier: "en_US_POSIX")
                    formatter.dateFormat = "yyyy-MM-dd'T'HH:mm:ss"

                    let rec = HistoryDB.MeetingRecord(
                        createdAt: formatter.string(from: Date()),
                        title: result.title,
                        durationS: result.durationS,
                        sourceKind: sourceKind,
                        audioPath: url.path,
                        transcript: result.transcript,
                        segments: result.segments,
                        summaryMarkdown: result.summaryMarkdown,
                        model: result.modelLabel
                    )
                    store?.insertMeeting(rec)
                } catch {
                    await MainActor.run {
                        ui.audioImportError = error.localizedDescription
                    }
                }
            }
            await MainActor.run {
                ui.isImportingAudioFile = false
                ui.audioImportProgress = 0
                ui.audioImportPhase = ""
                ui.reloadHistory()
            }
        }
    }

    func resummarizeMeeting(_ id: Int64) {
        guard let meeting = ui.meetingsList.first(where: { $0.id == id }),
              FlowAppleIntelligence.isAvailable,
              !meeting.transcript.isEmpty else { return }
        Task.detached(priority: .userInitiated) { [weak self] in
            guard let self,
                  let summary = await self.appleIntelligence.summarizeMeeting(meeting.transcript) else { return }
            self.store?.updateMeetingSummary(id: id, title: summary.title, summaryMarkdown: summary.markdown)
            await MainActor.run {
                self.ui.reloadHistory()
            }
        }
    }

    func exportMeetingMarkdown(_ meeting: HistoryDB.MeetingRecord) {
        let panel = NSSavePanel()
        panel.allowedContentTypes = [UTType.plainText]
        let safeName = meeting.title
            .replacingOccurrences(of: "/", with: "-")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        panel.nameFieldStringValue = "\(safeName.isEmpty ? "meeting" : safeName).md"
        NSApp.activate(ignoringOtherApps: true)
        guard panel.runModal() == .OK, let target = panel.url else { return }

        var md = "# \(meeting.title)\n\n"
        md += "- Date: \(meeting.createdAt)\n"
        md += "- Duration: \(FlowTheme.clockDuration(meeting.durationS))\n"
        if let model = meeting.model { md += "- Model: \(model)\n" }
        md += "\n"
        if let summary = meeting.summaryMarkdown, !summary.isEmpty {
            md += "\(summary)\n\n"
        }
        md += "## Transcript\n\n\(meeting.transcript)\n"
        try? md.write(to: target, atomically: true, encoding: .utf8)
    }

    // MARK: - State, Settings & Actions

    nonisolated func setState(_ s: String) {
        snapshotLock.withLock { $0.state = s }
        Task { @MainActor [weak self] in
            guard let self else { return }
            self.ui.apply(legacyState: s)
            if ["rec", "rec_hf", "proc", "load", "ai"].contains(s) {
                self.hud?.show()
            } else {
                self.hud?.hide()
            }
        }
    }

    nonisolated func updateStatus(_ kind: StatusKind) {
        snapshotLock.withLock { $0.statusKind = kind }
        let lang = FlowLocalization.current
        let line = kind.text(in: lang)
        let warn = kind.isPermissionWarning
        Task { @MainActor [weak self] in
            self?.ui.statusLine = line
            self?.ui.hasPermissionWarning = warn
        }
    }

    func setUILanguage(_ pref: String) {
        let normalized = FlowLocalization.normalizePreference(pref)
        cfg.set("ui_language", normalized)
        FlowLocalization.setPreference(normalized)
        let lang = FlowLocalization.current
        let kind = snapshotLock.withLock { $0.statusKind }
        ui.uiLanguagePreference = normalized
        ui.activeLanguage = lang
        ui.statusLine = kind.text(in: lang)
        ui.hasPermissionWarning = kind.isPermissionWarning
        menuBar?.rebuildContextMenu()
        onboardingController?.updateWindowTitle(language: lang)
        vocabularyController?.updateWindowTitle(language: lang)
        hubController?.updateWindowTitle(language: lang)
    }

    nonisolated func notify(_ title: String, _ message: String) {
        FlowNotifier.shared.post(title: title, message: message, appName: APP_NAME)
    }

    func setFlag(_ key: String, _ value: Bool) {
        if key == "launch_at_login" {
            LaunchAgentManager.setEnabled(value)
        } else {
            cfg.set(key, value)
            if key == "verify_paste" { paster.verifyPaste = value }
            if key == "free_model_idle" {
                if value { runtime.memoryManager?.scheduleAsrIdleUnload() }
                else { runtime.memoryManager?.cancelAsrIdleUnload() }
            }
        }
    }

    func switchAsrEngine(_ mode: String) {
        let normalized = mode.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let resolvedID: FlowModelID = normalized == "ultra"
            ? .parakeetUltra
            : (FlowModelID(rawValue: normalized) ?? .customProfile)
        selectOrDownloadModel(resolvedID)
    }

    func selectOrDownloadModel(_ id: FlowModelID) {
        Task { @MainActor [weak self] in
            _ = await self?.selectOrDownloadModelAndWait(id)
        }
    }

    @discardableResult
    func selectOrDownloadModelAndWait(_ id: FlowModelID) async -> Bool {
        guard !recorder.isRecording,
              !(runtime.pipeline?.isBusy ?? false),
              !ui.isSwitchingEngine,
              ui.downloadingModelID == nil else {
            notify(L10n.s(.flowBusyTitle), L10n.s(.waitBeforeSwitchBody))
            return false
        }

        let previousEngine = cfg.preferredAsrEngine
        let needsDownload = !FlowModelCatalog.isDownloaded(id) && id != .customProfile
        ui.isSwitchingEngine = true
        ui.downloadError = nil
        if needsDownload {
            ui.downloadingModelID = id
            ui.downloadProgress = 0
            ui.downloadPhase = "listing"
        }

        let oldTranscriber = currentTranscriber
        let nextConfig = TranscriberConfiguration.configured(preferredEngine: id.rawValue)
        let dictProvider: @Sendable () -> [String] = { [cfg] in cfg.userDictionary }
        let nextTranscriber = Transcriber(
            configuration: nextConfig,
            dictionary: dictProvider
        ) { [weak self] fraction, phase in
            Task { @MainActor [weak self] in
                guard let self else { return }
                self.ui.downloadProgress = fraction
                self.ui.downloadPhase = phase
            }
        }

        snapshotLock.withLock { $0.modelReady = false }
        setState("loading")
        updateStatus(needsDownload ? .downloading(nextTranscriber.displayName) : .switching(nextTranscriber.displayName))

        let workerTask = Task.detached { () throws -> Void in
            await oldTranscriber.unload()
            if nextTranscriber.isOnDemand {
                try nextTranscriber.validateInstallation()
            } else {
                try await nextTranscriber.load()
            }
        }

        do {
            try await workerTask.value
            cfg.set("preferred_asr_engine", id.rawValue)
            transcriberLock.withLock { $0 = nextTranscriber }
            snapshotLock.withLock { $0.modelReady = true }
            ui.downloadingModelID = nil
            ui.isSwitchingEngine = false
            ui.reloadConfig()
            setState("idle")
            updateStatus(.ready(nextTranscriber.displayName))
            runtime.memoryManager?.scheduleAsrIdleUnload()
            flowLog("[model] active ASR model -> \(nextTranscriber.displayName) (\(nextTranscriber.selectionID))")
            return true
        } catch {
            cfg.set("preferred_asr_engine", previousEngine)
            ui.downloadingModelID = nil
            ui.isSwitchingEngine = false
            ui.downloadError = error.localizedDescription
            ui.reloadConfig()
            setState("idle")
            let fallbackReady = (try? currentTranscriber.validateInstallation()) != nil
            if currentTranscriber.modelID != id && (fallbackReady || currentTranscriber.isLoaded) {
                snapshotLock.withLock { $0.modelReady = true }
            }
            updateStatus(.modelLoadFailed)
            notify(L10n.s(.modelErrorTitle), error.localizedDescription)
            return false
        }
    }

    func deleteModelCache(_ id: FlowModelID) {
        guard id != ui.activeModelID else {
            notify(L10n.s(.modelInUseTitle), L10n.s(.modelInUseBody))
            return
        }
        guard !recorder.isRecording, !(runtime.pipeline?.isBusy ?? false), !ui.isSwitchingEngine else {
            return
        }
        if id == .customProfile {
            confirmAndDeleteCustomProfile()
            return
        }
        do {
            try FlowModelCatalog.deleteCache(for: id)
            ui.refreshModels()
        } catch {
            notify(L10n.s(.deleteFailedTitle), error.localizedDescription)
        }
    }

    private func confirmAndDeleteCustomProfile() {
        let displayName = FlowModelCatalog.descriptor(for: .customProfile)?.name ?? "Custom Local Profile"
        let modelDir = FlowModelCatalog.customProfileModelDirectory()
        let canTrashFiles = modelDir.map { FlowModelCatalog.isSafeDeletableModelDirectory($0) } ?? false

        let alert = NSAlert()
        alert.alertStyle = .warning
        alert.messageText = L10n.f(.removeCustomProfileTitle, displayName)

        let deleteFiles: Bool
        NSApp.activate(ignoringOtherApps: true)
        if canTrashFiles, let modelDir {
            let bytes = FlowModelCatalog.diskUsageBytes(for: .customProfile) ?? 0
            let sizeText = ByteCountFormatter.string(fromByteCount: bytes, countStyle: .file)
            alert.informativeText = L10n.f(.removeCustomProfileWithFilesBody, modelDir.path, sizeText)
            let trashButton = alert.addButton(withTitle: L10n.s(.removeProfileAndTrashFilesButton))
            trashButton.hasDestructiveAction = true
            alert.addButton(withTitle: L10n.s(.removeProfileOnlyButton))
            alert.addButton(withTitle: L10n.s(.cancel))
            switch alert.runModal() {
            case .alertFirstButtonReturn:
                deleteFiles = true
            case .alertSecondButtonReturn:
                deleteFiles = false
            default:
                return
            }
        } else {
            alert.informativeText = L10n.s(.removeCustomProfileOnlyBody)
            alert.addButton(withTitle: L10n.s(.removeProfileOnlyButton))
            alert.addButton(withTitle: L10n.s(.cancel))
            guard alert.runModal() == .alertFirstButtonReturn else { return }
            deleteFiles = false
        }

        do {
            try FlowModelCatalog.deleteCustomProfile(deleteModelFiles: deleteFiles)
            ui.hasWorkerProfile = TranscriberConfiguration.hasWorkerProfile
            ui.refreshModels()
            flowLog("[model] removed custom profile (deleteFiles=\(deleteFiles))")
        } catch {
            notify(L10n.s(.deleteFailedTitle), error.localizedDescription)
        }
    }

    func openOnboarding() {
        openGuide(mode: .firstRun)
    }

    func openGuide(mode: FlowGuideMode) {
        closePanel()
        flowLog("[guide] opened mode=\(mode == .whatsNew ? "whatsNew" : "firstRun")")
        let controller = onboardingController ?? OnboardingWindowController()
        onboardingController = controller
        ui.refreshModels()
        ui.refreshAudioDevices()
        controller.show(model: ui, mode: mode) { [weak self] completedMode in
            guard let self else { return }
            if completedMode == .firstRun {
                self.cfg.set("onboarding_completed", true)
            }
            self.cfg.set("last_seen_welcome_version", APP_VERSION)
            self.ui.reloadConfig()
        }
    }

    func freeMemory() {
        guard !recorder.isRecording, !(runtime.pipeline?.isBusy ?? false) else {
            notify(L10n.s(.flowBusyTitle), L10n.s(.waitBeforeFreeMemBody))
            return
        }
        runtime.memoryManager?.unloadAllNow()
        notify(L10n.s(.memoryFreedTitle), L10n.s(.memoryFreedBody))
    }

    func openRecoveryAudio() {
        openHub(tab: .audio)
    }

    func retranscribeLastAudio() {
        guard let latest = audioRecovery.latest else { return }
        retranscribeAudio(latest)
    }

    func retranscribeAudio(_ url: URL) {
        guard !recorder.isRecording, !(runtime.pipeline?.isBusy ?? false) else { return }
        setState("proc")
        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            guard let self else { return }
            do {
                let samples = try WavIO.loadAsFlowSamples(url)
                self.runtime.pipeline?.enqueue(
                    audio: samples,
                    pasteOutput: false,
                    recoveryURL: url,
                    copyOutput: true
                )
            } catch {
                self.notify(L10n.s(.audioUnavailableTitle), L10n.s(.audioUnavailableBody))
                self.setState("idle")
            }
        }
    }

    func emergencyReset() {
        runtime.hotkeyController?.emergencyReset()
    }

    func toggleHandsFreeFromUI() {
        closePanel()
        NSApp.hide(nil)
        let delay: TimeInterval = recorder.isRecording ? 0.12 : 0.04
        DispatchQueue.main.asyncAfter(deadline: .now() + delay) { [weak self] in
            self?.runtime.hotkeyController?.toggleHandsFreeFromUI()
        }
    }

    func openVocabulary(tab: VocabularyTab) {
        closePanel()
        let controller = vocabularyController ?? VocabularyWindowController()
        vocabularyController = controller
        controller.show(model: ui, tab: tab)
    }

    func setHotkey(_ hotkey: FlowHotkey) {
        cfg.set("hotkey", hotkey.rawValue)
        runtime.hotkeyController?.setHotkey(hotkey)
        ui.selectedHotkey = hotkey
    }

    func setHUDPosition(_ position: FlowHUDPosition) {
        cfg.set("hud_position", position.rawValue)
        ui.hudPosition = position
    }

    func setInputDevice(_ uid: String) {
        let trimmed = uid.trimmingCharacters(in: .whitespacesAndNewlines)
        let resolved = trimmed.isEmpty ? FlowAudioDevices.systemDefaultUID : trimmed
        cfg.set("input_device_uid", resolved)
        recorder.preferredInputDeviceUID = resolved
        ui.selectedInputDeviceUID = resolved
    }

    func checkForUpdates(manual: Bool) {
        guard !ui.isCheckingUpdates else { return }
        ui.isCheckingUpdates = true
        Task.detached(priority: .userInitiated) { [weak self] in
            guard let self else { return }
            do {
                let info = try await FlowUpdateChecker.checkLatest(currentVersion: APP_VERSION)
                self.cfg.set("last_update_check", Date().timeIntervalSince1970)
                if let info {
                    self.cfg.set("available_update_version", info.version)
                    self.cfg.set("available_update_url", info.releaseURL.absoluteString)
                } else {
                    self.cfg.set("available_update_version", "")
                    self.cfg.set("available_update_url", "")
                }
                await MainActor.run { [weak self] in
                    guard let self else { return }
                    self.ui.isCheckingUpdates = false
                    self.ui.availableUpdate = info
                    if manual {
                        if let info {
                            self.notify(APP_NAME, L10n.f(.updateAvailableBanner, info.version))
                        } else {
                            self.notify(L10n.s(.upToDateTitle), L10n.f(.upToDateBody, APP_VERSION))
                        }
                    }
                }
            } catch {
                await MainActor.run { [weak self] in
                    guard let self else { return }
                    self.ui.isCheckingUpdates = false
                    if manual {
                        self.notify(APP_NAME, L10n.s(.updateCheckFailedBody))
                    }
                }
            }
        }
    }

    func installAvailableUpdate() {
        guard let info = ui.availableUpdate, !ui.isDownloadingUpdate else { return }
        guard info.dmgDownloadURL != nil else {
            openUpdateRelease()
            return
        }
        ui.isDownloadingUpdate = true
        ui.updateStatusMessage = L10n.s(.downloadingUpdateStatus, lang: ui.activeLanguage)
        Task.detached(priority: .userInitiated) { [weak self] in
            do {
                let dmgURL = try await FlowUpdateChecker.downloadAndVerifyDMG(info)
                await MainActor.run { [weak self] in
                    self?.ui.isDownloadingUpdate = false
                    self?.ui.updateStatusMessage = nil
                    NSWorkspace.shared.open(dmgURL)
                }
            } catch {
                await MainActor.run { [weak self] in
                    self?.ui.isDownloadingUpdate = false
                    self?.ui.updateStatusMessage = error.localizedDescription
                    self?.openUpdateRelease()
                }
            }
        }
    }

    func openUpdateRelease() {
        guard let url = ui.availableUpdate?.releaseURL else { return }
        NSWorkspace.shared.open(url)
    }

    func openHub(tab: FlowHubTab = .history) {
        closePanel()
        let controller = hubController ?? FlowHubWindowController()
        hubController = controller
        controller.show(model: ui, tab: tab)
    }

    func openKeyboardSettings() {
        notify(L10n.s(.fnKeyTitle), L10n.s(.fnTipBody))
        if let url = URL(string: "x-apple.systempreferences:com.apple.Keyboard-Settings.extension") {
            NSWorkspace.shared.open(url)
        }
    }

    func restartApp() {
        LaunchAgentManager.restartApp()
    }

    // MARK: - Opt-in Debug IPC (`FLOW_ENABLE_DEBUG_IPC=1` only)

    private func setupDebugIPC() {
        DistributedNotificationCenter.default().addObserver(
            forName: NSNotification.Name("com.shaun.flowswift.debug"),
            object: nil, queue: nil
        ) { [weak self] note in
            guard let self else { return }
            let action = (note.userInfo?["action"] as? String) ?? note.object as? String ?? ""
            flowLog("[debug-ipc] action=\(action)")
            switch action {
            case "start": self.runtime.hotkeyController?.triggerDebugStart()
            case "stop": self.runtime.hotkeyController?.triggerDebugStop()
            case let a where a.hasPrefix("asr_file:"):
                let path = String(a.dropFirst("asr_file:".count))
                guard !self.recorder.isRecording, !(self.runtime.pipeline?.isBusy ?? false) else { break }
                let transcriber = self.currentTranscriber
                Task.detached { [weak self] in
                    var report: [String: Any] = ["model": transcriber.modelLabel]
                    do {
                        let samples = try WavIO.loadAsFlowSamples(URL(fileURLWithPath: path))
                        let r = try await transcriber.transcribe(samples)
                        report["text"] = r.text; report["load_s"] = r.loadS; report["asr_s"] = r.transcribeS
                        if let pid = transcriber.workerPID { report["worker_pid"] = pid }
                    } catch { report["error"] = error.localizedDescription }
                    if let data = try? JSONSerialization.data(withJSONObject: report, options: [.sortedKeys]) {
                        let url = FlowConfig.flowDir.appendingPathComponent("asr-qa-last.json")
                        try? data.write(to: url, options: .atomic)
                        try? FileManager.default.setAttributes([.posixPermissions: 0o600], ofItemAtPath: url.path)
                    }
                    self?.runtime.memoryManager?.scheduleAsrIdleUnload()
                }
            default: break
            }
        }
    }

    private func setupMainMenu() {
        let mainMenu = NSMenu()

        let appItem = NSMenuItem()
        let appMenu = NSMenu()
        appMenu.addItem(withTitle: L10n.s(.quit), action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
        appItem.submenu = appMenu
        mainMenu.addItem(appItem)

        let editItem = NSMenuItem()
        let editMenu = NSMenu(title: "Edit")
        editMenu.addItem(withTitle: "Undo", action: Selector(("undo:")), keyEquivalent: "z")
        let redoItem = NSMenuItem(title: "Redo", action: Selector(("redo:")), keyEquivalent: "Z")
        redoItem.keyEquivalentModifierMask = [.command, .shift]
        editMenu.addItem(redoItem)
        editMenu.addItem(.separator())
        editMenu.addItem(withTitle: "Cut", action: #selector(NSText.cut(_:)), keyEquivalent: "x")
        editMenu.addItem(withTitle: "Copy", action: #selector(NSText.copy(_:)), keyEquivalent: "c")
        editMenu.addItem(withTitle: "Paste", action: #selector(NSText.paste(_:)), keyEquivalent: "v")
        editMenu.addItem(withTitle: "Select All", action: #selector(NSText.selectAll(_:)), keyEquivalent: "a")
        editItem.submenu = editMenu
        mainMenu.addItem(editItem)

        let windowItem = NSMenuItem()
        let windowMenu = NSMenu(title: "Window")
        windowMenu.addItem(withTitle: "Close", action: #selector(NSWindow.performClose(_:)), keyEquivalent: "w")
        windowItem.submenu = windowMenu
        mainMenu.addItem(windowItem)

        NSApp.mainMenu = mainMenu
    }

    func applicationWillTerminate(_ notification: Notification) {
        sigtermSource?.cancel()
        sigtermSource = nil
        currentTranscriber.stopExternalWorker()
        runtime.memoryManager?.cancelAll()
        cleanupModel.unload()
        stopLivePreview()
        runtime.pipeline?.cancelCurrent()
        if recorder.isRecording { _ = recorder.stop(skipTail: true) }
        audioDucker.restore()
        runtime.ipcController?.stopServer()
        store?.checkpoint(truncate: true)
    }
}
