import AppKit
import Darwin
import Foundation
import os
import FlowCore

let APP_NAME = "Flow"
let APP_VERSION = "2.11.2"
let KOFI_URL = "https://ko-fi.com/shaungori"

@MainActor
final class AppDelegate: NSObject, NSApplicationDelegate {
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
    let ai: AICleanup
    let ui = FlowUIModel()

    private let transcriberLock: OSAllocatedUnfairLock<Transcriber>
    private let snapshotLock = OSAllocatedUnfairLock(
        initialState: (state: "loading", modelReady: false, statusKind: StatusKind.loading)
    )
    private let runtime = FlowRuntime()

    private var hud: HudPanel?
    private var menuBar: MenuBarController?
    private var onboardingController: OnboardingWindowController?
    private var vocabularyController: VocabularyWindowController?
    private var hubController: FlowHubWindowController?
    private var livePreviewTask: Task<Void, Never>?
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
        self.ai = AICleanup(cfg: cfg, llm: cleanup)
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
        paster.verifyPaste = cfg.bool("verify_paste", default: true)
        recorder.preferredInputDeviceUID = cfg.inputDeviceUID

        let memoryManager = MemoryLifecycleManager(
            cfg: cfg,
            cleanupModel: cleanupModel,
            currentTranscriber: { [weak self] in
                self?.currentTranscriber ?? Transcriber(configuration: .ultra)
            },
            isBusy: { [weak self] in
                guard let self else { return false }
                return self.recorder.isRecording || (self.runtime.pipeline?.isBusy ?? false)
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
            onDeliveryFeedback: { [weak self] kind in
                Task { @MainActor [weak self] in
                    guard let self, let fb = FlowHUDFeedback(rawValue: kind) else { return }
                    self.hud?.showConfirmation(fb)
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
            onStartRecording: { [weak self] isIPC in
                guard let self else { return }
                try self.beginRecording(isIPC: isIPC)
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
                inputHookEnabled: { [weak self] in self?.runtime.hotkeyController?.isTapEnabled ?? false }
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
                onRestart: { [weak self] in self?.restartApp() },
                onQuit: { NSApp.terminate(nil) }
            )
        )
        menuBar?.setup()
        ui.reloadConfig()
        ui.reloadHistory()

        setState("loading")
        updateStatus(.loading)

        #if DEBUG
        if let captureDir = ProcessInfo.processInfo.environment["FLOW_CAPTURE_PREVIEWS_DIR"],
           !captureDir.isEmpty {
            FlowPreviewCapture.runIfRequested(outputDir: captureDir)
            NSApp.terminate(nil)
            return
        }
        #endif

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
                openOnboarding()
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

    // MARK: - Recording & Pipeline control (nonisolated, synchronized on hotkeyQueue / pipeline)

    private nonisolated func beginRecording(isIPC: Bool) throws {
        guard !recorder.isRecording else {
            flowLog("[rec] start ignored: already recording")
            return
        }
        let transcriber = currentTranscriber
        let keepSession = transcriber.supportsLivePreview && cfg.bool("live_preview", default: true)
        audioDucker.duckIfNeeded(enabled: cfg.duckAudioWhileRecording)
        do {
            try recorder.start(handsFree: false, keepSessionBuffer: keepSession)
        } catch {
            audioDucker.restore()
            throw error
        }
        runtime.pipeline?.resetFragmentFlag()
        runtime.pipeline?.startIncrementalIfNeeded()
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
        let capturedAudio = recorder.stop(skipTail: skipTail)
        audioDucker.restore()
        latency.recordingComplete = DictationTiming.now

        let audio = trimTrailingSilence(capturedAudio)
        let activity = voiceActivity(in: audio)
        let capturedAudioS = Double(capturedAudio.count) / Double(FlowAudio.sampleRate)
        let audioS = Double(audio.count) / Double(FlowAudio.sampleRate)
        flowLog(String(format: "[rec] stopped: %.2fs captured, %.2fs trimmed, voiced=%d/%d",
                       capturedAudioS, audioS, activity.voicedWindows, activity.totalWindows))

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
            latency: latency
        )
        return true
    }

    private nonisolated func discardShortTap() {
        stopLivePreview()
        let ipcContext = runtime.ipcController?.takeRecordingContext()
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
        Task.detached { [weak self] in
            do {
                try await transcriber.ensureLoaded()
                guard let self else { return }
                if !self.recorder.isRecording && !(self.runtime.pipeline?.isBusy ?? false) {
                    self.runtime.memoryManager?.scheduleAsrIdleUnload()
                }
            } catch {
                flowLog("[asr] preload failed: \(error)")
            }
        }
    }

    // MARK: - Live preview (Parakeet Ultra)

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
                    do { try await Task.sleep(nanoseconds: 2_500_000_000) }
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
        onboardingController?.updateWindowTitle()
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
        closePanel()
        let controller = onboardingController ?? OnboardingWindowController()
        onboardingController = controller
        ui.refreshModels()
        controller.show(model: ui) { [weak self] in
            guard let self else { return }
            self.cfg.set("onboarding_completed", true)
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
    }
}
