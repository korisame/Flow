import AppKit
import Observation
import FlowCore

/// Ponte osservabile tra AppDelegate e le viste SwiftUI (barra, HUD, pannello).
@MainActor
@Observable
final class FlowUIModel {
    weak var app: AppDelegate?

    var hudVisible: Bool = false
    var state: FlowState = .loading
    var statusLine: String = "Caricamento modello…"
    var recordingSince: Date?
    var micLevel: Double = 0
    var preview: String = ""
    var history: [(stamp: String, text: String)] = []
    var searchResults: [(stamp: String, text: String)] = []
    var searchQuery: String = "" {
        didSet { reloadSearch() }
    }
    var stats: (count: Int, words: Int, avg: Double) = (0, 0, 0)
    var hasRecoveryAudio = false

    private var levelTimer: Timer?

    init(app: AppDelegate? = nil) {
        self.app = app
    }

    var isSearching: Bool {
        !searchQuery.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }

    var displayedHistory: [(stamp: String, text: String)] {
        isSearching ? searchResults : Array(history.dropFirst())
    }

    // MARK: - Aggiornamenti di stato

    func apply(legacyState: String) {
        let new = FlowState(legacy: legacyState)
        state = new
        if new.isLive {
            if recordingSince == nil { recordingSince = .now }
            startLevelPolling()
        } else {
            recordingSince = nil
            stopLevelPolling()
            micLevel = 0
        }
    }

    func reloadHistory() {
        hasRecoveryAudio = app?.audioRecovery.latest != nil
        guard let store = app?.store else { return }
        history = store.recent(limit: 10).map { (stamp: $0.0, text: $0.1) }
        let s = store.stats()
        stats = (s.count, s.sumChars / 5, s.avgTotal)
        if isSearching { reloadSearch() }
    }

    func reloadSearch() {
        let q = searchQuery.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !q.isEmpty, let store = app?.store else {
            searchResults = []
            return
        }
        searchResults = store.search(query: q, limit: 25).map { (stamp: $0.0, text: $0.1) }
    }

    private func startLevelPolling() {
        guard levelTimer == nil else { return }
        levelTimer = Timer.scheduledTimer(withTimeInterval: 1.0 / 24.0, repeats: true) { [weak self] _ in
            Task { @MainActor [weak self] in
                guard let self, let rec = self.app?.recorder else { return }
                self.micLevel = Double(rec.inputLevel)
            }
        }
    }

    private func stopLevelPolling() {
        levelTimer?.invalidate()
        levelTimer = nil
    }

    // MARK: - Config

    var aiBackend: String = "local"
    var flags: [String: Bool] = [:]
    var asrDisplayName: String = "Modello locale"
    var supportsLivePreview: Bool = true
    var hasWorkerProfile: Bool = false
    var selectedAsrEngine: String = "profile"
    var isSwitchingEngine: Bool = false

    func reloadConfig() {
        guard let app else { return }
        let t = app.currentTranscriber
        aiBackend = app.cfg.aiBackend
        asrDisplayName = t.displayName
        supportsLivePreview = t.supportsLivePreview
        hasWorkerProfile = TranscriberConfiguration.hasWorkerProfile
        selectedAsrEngine = app.cfg.preferredAsrEngine

        var next: [String: Bool] = [:]
        for row in FlowPanelView.switches {
            next[row.key] = row.key == "launch_at_login"
                ? LaunchAgentManager.isInstalled()
                : app.cfg.bool(row.key, default: true)
        }
        flags = next
    }

    func flag(_ key: String, default def: Bool = true) -> Bool { flags[key] ?? def }

    func setBackend(_ id: String) {
        app?.cfg.set("ai_backend", id)
        aiBackend = id
    }

    func switchAsrEngine(_ mode: String) {
        app?.switchAsrEngine(mode)
    }

    func toggle(_ key: String) {
        let newValue = !flag(key)
        app?.setFlag(key, newValue)
        flags[key] = key == "launch_at_login" ? LaunchAgentManager.isInstalled() : newValue
    }

    // MARK: - Azioni

    func pasteLast() {
        guard let text = history.first?.text else { return }
        paste(text)
    }

    /// Closes Flow's popover and yields app focus before pasting asynchronously
    /// so Cmd+V lands in the user's underlying application without blocking main.
    func paste(_ text: String) {
        app?.closePanel()
        NSApp.hide(nil)
        guard let paster = app?.paster else { return }
        DispatchQueue.global(qos: .userInitiated).asyncAfter(deadline: .now() + 0.12) {
            _ = paster.paste(text)
        }
    }

    func copy(_ text: String) {
        app?.paster.stageOnClipboard(text)
        app?.notify("Copiato", "Testo copiato negli appunti.")
    }

    func clearHistory() {
        app?.store?.clearHistory()
        searchQuery = ""
        reloadHistory()
    }

    func freeMemory() { app?.freeMemory() }
    func openRecoveryAudio() { app?.openRecoveryAudio() }
    func retranscribeLastAudio() { app?.retranscribeLastAudio() }
    func reset() { app?.emergencyReset() }
    func openHub() { app?.openHub() }
    func editDictionary() { app?.editDictionary() }
    func editAliases() { app?.editAliases() }
    func suggestDictionary() { app?.suggestDictionary() }
    func openKeyboardSettings() { app?.openKeyboardSettings() }
    func kofi() { NSWorkspace.shared.open(URL(string: KOFI_URL)!) }
    func restart() { app?.restartApp() }
    func quit() { NSApp.terminate(nil) }

    func openPermissions() {
        NSWorkspace.shared.open(URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility")!)
        NSWorkspace.shared.open(URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_ListenEvent")!)
    }

    var needsPermission: Bool {
        statusLine.contains("⚠") || statusLine.lowercased().contains("grant") || statusLine.lowercased().contains("concedi")
    }
}
