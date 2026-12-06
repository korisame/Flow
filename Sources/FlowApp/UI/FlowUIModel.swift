import AppKit
import Observation
import FlowCore

/// Observable state bridge between AppDelegate and SwiftUI views (menu bar, HUD, popover, windows).
@MainActor
@Observable
final class FlowUIModel {
    weak var app: AppDelegate?

    var selectedTab: FlowPanelTab = .home
    var hudVisible: Bool = false
    var hudFeedback: FlowHUDFeedback? = nil
    var hudPosition: FlowHUDPosition = .bottomCenter
    var state: FlowState = .loading
    var activeDictationMode: FlowDictationMode = .normal
    var selectedTextCharCount: Int = 0
    var lastDelivery: LastDeliveryInfo? = nil
    var statusLine: String = L10n.s(.loadingModelEllipsis)
    var recordingSince: Date?
    var micLevel: Double = 0
    var preview: String = ""
    var history: [(stamp: String, text: String)] = []
    var searchResults: [(stamp: String, text: String)] = []
    var searchQuery: String = "" {
        didSet { reloadSearch() }
    }
    var stats: (count: Int, words: Int, avg: Double) = (0, 0, 0)
    var topApps: [(name: String, count: Int)] = []
    var activeSnippetCount: Int = 0
    var hasRecoveryAudio = false

    // Native Flow Hub, Meetings & Vocabulary Editor state
    var selectedHubTab: FlowHubTab = .history
    var hubHistory: [(stamp: String, text: String)] = []
    var hubSearchResults: [(stamp: String, text: String)] = []
    var hubSearchQuery: String = "" {
        didSet { reloadHubSearch() }
    }
    var recoveryRecordings: [AudioRecoveryEntry] = []
    var meetingsList: [HistoryDB.MeetingRecord] = []
    var isRecordingMeeting: Bool = false
    var meetingRecordingSince: Date? = nil
    var meetingMicLevel: Double = 0
    var meetingIncludeSystemAudio: Bool = true
    var meetingDiarize: Bool = true
    var meetingSummarize: Bool = true
    var isImportingAudioFile: Bool = false
    var audioImportProgress: Double = 0
    var audioImportPhase: String = ""
    var audioImportError: String? = nil

    var selectedVocabularyTab: VocabularyTab = .dictionary
    var dictionaryTerms: [String] = []
    var aliasesMap: [String: String] = [:]
    var snippetsList: [HistoryDB.Snippet] = []
    var suggestionResults: [DictionarySuggestion] = []
    var pendingLearnedCorrections: [LearnedCorrectionRecord] = []
    var isScanningSuggestions: Bool = false

    // Updates state
    var isDownloadingUpdate: Bool = false
    var updateStatusMessage: String? = nil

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

    var isHubSearching: Bool {
        !hubSearchQuery.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }

    var displayedHubHistory: [(stamp: String, text: String)] {
        isHubSearching ? hubSearchResults : hubHistory
    }

    // MARK: - State updates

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
        guard let app else { return }
        hasRecoveryAudio = app.audioRecovery.latest != nil
        recoveryRecordings = app.audioRecovery.listRecordings()
        guard let store = app.store else { return }
        history = store.recent(limit: 12).map { (stamp: $0.0, text: $0.1) }
        hubHistory = store.recent(limit: 200).map { (stamp: $0.0, text: $0.1) }
        meetingsList = store.listMeetings(limit: 100)
        pendingLearnedCorrections = store.listLearnedCorrections(status: "pending", limit: 40)
        let s = store.stats()
        stats = (s.count, s.sumChars / 5, s.avgTotal)
        topApps = s.topApps.map { (name: $0.0, count: $0.1) }
        activeSnippetCount = s.snippetCount
        if isSearching { reloadSearch() }
        if isHubSearching { reloadHubSearch() }
    }

    func reloadSearch() {
        let q = searchQuery.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !q.isEmpty, let store = app?.store else {
            searchResults = []
            return
        }
        searchResults = store.search(query: q, limit: 25).map { (stamp: $0.0, text: $0.1) }
    }

    func reloadHubSearch() {
        let q = hubSearchQuery.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !q.isEmpty, let store = app?.store else {
            hubSearchResults = []
            return
        }
        hubSearchResults = store.search(query: q, limit: 200).map { (stamp: $0.0, text: $0.1) }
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
    var asrDisplayName: String = L10n.s(.localModel)
    var supportsLivePreview: Bool = true
    var hasWorkerProfile: Bool = false
    var selectedAsrEngine: String = "profile"
    var isSwitchingEngine: Bool = false
    var uiLanguagePreference: String = FlowLocalization.systemPreference
    var activeLanguage: FlowAppLanguage = FlowLocalization.current
    var hasPermissionWarning: Bool = false
    var selectedHotkey: FlowHotkey = .fn
    var selectedPromptHotkey: FlowOptionalHotkey = .none
    var appleIntelligenceAvailable: Bool = FlowAppleIntelligence.isAvailable
    var inputDevices: [FlowAudioInputDevice] = []
    var selectedInputDeviceUID: String = FlowAudioDevices.systemDefaultUID
    var availableUpdate: FlowUpdateInfo? = nil
    var isCheckingUpdates: Bool = false

    // Model selector & download state
    var models: [FlowModelDescriptor] = []
    var downloadedModels: Set<FlowModelID> = []
    var modelSizesMB: [FlowModelID: Int] = [:]
    var activeModelID: FlowModelID? = nil
    var recommendedModelID: FlowModelID = FlowModelCatalog.recommendedDefaultModelID()
    var downloadingModelID: FlowModelID? = nil
    var downloadProgress: Double = 0
    var downloadPhase: String = ""
    var downloadError: String? = nil
    var totalModelCacheMB: Int = 0
    var isInputHookEnabled: Bool = false

    func reloadConfig() {
        guard let app else { return }
        let t = app.currentTranscriber
        aiBackend = app.cfg.aiBackend
        asrDisplayName = t.displayName
        supportsLivePreview = t.supportsLivePreview
        hasWorkerProfile = TranscriberConfiguration.hasWorkerProfile
        selectedAsrEngine = app.cfg.preferredAsrEngine
        uiLanguagePreference = app.cfg.uiLanguage
        activeLanguage = FlowLocalization.current
        selectedHotkey = app.cfg.hotkey
        selectedPromptHotkey = app.cfg.promptHotkey
        appleIntelligenceAvailable = FlowAppleIntelligence.isAvailable
        selectedInputDeviceUID = app.cfg.inputDeviceUID
        hudPosition = app.cfg.hudPosition
        activeModelID = t.modelID
        isInputHookEnabled = app.isInputHookEnabled

        var next: [String: Bool] = [:]
        for row in FlowPanelView.switchDefinitions {
            next[row.key] = row.key == "launch_at_login"
                ? LaunchAgentManager.isInstalled()
                : app.cfg.bool(row.key, default: row.defaultValue)
        }
        flags = next
        refreshModels()
        refreshAudioDevices()
        reloadVocabulary()
    }

    func refreshAudioDevices() {
        inputDevices = FlowAudioDevices.listInputDevices()
    }

    func refreshModels() {
        models = FlowModelCatalog.allModels()
        recommendedModelID = FlowModelCatalog.recommendedDefaultModelID()
        var downloaded = Set<FlowModelID>()
        var sizes: [FlowModelID: Int] = [:]
        for desc in models where FlowModelCatalog.isDownloaded(desc.id) {
            downloaded.insert(desc.id)
            if let bytes = FlowModelCatalog.diskUsageBytes(for: desc.id) {
                sizes[desc.id] = Int(max(1, (bytes + 524_287) / (1024 * 1024)))
            }
        }
        downloadedModels = downloaded
        modelSizesMB = sizes
        let total = FlowModelCatalog.totalCacheBytes()
        totalModelCacheMB = total > 0 ? Int(max(1, (total + 524_287) / (1024 * 1024))) : 0
    }

    func refreshInputHookStatus() {
        isInputHookEnabled = app?.isInputHookEnabled ?? false
    }

    func flag(_ key: String, default def: Bool = true) -> Bool { flags[key] ?? def }

    func setBackend(_ id: String) {
        app?.cfg.set("ai_backend", id)
        aiBackend = id
    }

    func setUILanguage(_ pref: String) {
        app?.setUILanguage(pref)
    }

    func setHotkey(_ hotkey: FlowHotkey) {
        app?.setHotkey(hotkey)
    }

    func setPromptHotkey(_ opt: FlowOptionalHotkey) {
        app?.setPromptHotkey(opt)
    }

    func setInputDevice(_ uid: String) {
        app?.setInputDevice(uid)
    }

    func setHUDPosition(_ position: FlowHUDPosition) {
        app?.setHUDPosition(position)
    }

    func switchAsrEngine(_ mode: String) {
        app?.switchAsrEngine(mode)
    }

    func selectOrDownloadModel(_ id: FlowModelID) {
        app?.selectOrDownloadModel(id)
    }

    func selectModelAndWait(_ id: FlowModelID) async -> Bool {
        await app?.selectOrDownloadModelAndWait(id) ?? false
    }

    func deleteModelCache(_ id: FlowModelID) {
        app?.deleteModelCache(id)
    }

    func openOnboarding() {
        app?.openGuide(mode: .firstRun)
    }

    func openWhatsNew() {
        app?.openGuide(mode: .whatsNew)
    }

    func toggle(_ key: String) {
        let def = FlowPanelView.switchDefinitions.first(where: { $0.key == key })?.defaultValue ?? true
        let newValue = !flag(key, default: def)
        app?.setFlag(key, newValue)
        flags[key] = key == "launch_at_login" ? LaunchAgentManager.isInstalled() : newValue
    }

    func undoLastPaste() { app?.undoLastDelivery() }
    func replaceLastWithRaw() { app?.replaceLastDeliveryWithRaw() }
    func polishLastDelivery() { app?.polishLastDelivery() }
    func copyLastDelivery() {
        guard let text = lastDelivery?.finalText ?? history.first?.text else { return }
        copy(text)
    }

    func promoteLearnedToAlias(_ item: LearnedCorrectionRecord) {
        upsertAlias(spoken: item.wrong, replacement: item.right)
        app?.store?.setLearnedCorrectionStatus(id: item.id, status: "promoted")
        pendingLearnedCorrections.removeAll { $0.id == item.id }
    }

    func addLearnedWordToDictionary(_ item: LearnedCorrectionRecord) {
        addDictionaryTerm(item.right)
        app?.store?.setLearnedCorrectionStatus(id: item.id, status: "promoted")
        pendingLearnedCorrections.removeAll { $0.id == item.id }
    }

    func dismissLearnedCorrection(_ item: LearnedCorrectionRecord) {
        app?.store?.setLearnedCorrectionStatus(id: item.id, status: "dismissed")
        pendingLearnedCorrections.removeAll { $0.id == item.id }
    }

    func toggleMeetingRecording() { app?.toggleMeetingRecording() }
    func importAudioFilesFromPicker() { app?.importAudioFilesFromPicker() }
    func importAudioFiles(_ urls: [URL]) { app?.importAudioFiles(urls) }
    func summarizeMeeting(_ id: Int64) { app?.resummarizeMeeting(id) }
    func deleteMeeting(_ id: Int64) {
        app?.store?.deleteMeeting(id: id)
        reloadHistory()
    }
    func exportMeetingMarkdown(_ meeting: HistoryDB.MeetingRecord) { app?.exportMeetingMarkdown(meeting) }

    // MARK: - Vocabulary CRUD

    func reloadVocabulary() {
        guard let app else { return }
        dictionaryTerms = app.cfg.userDictionary
        aliasesMap = app.cfg.userAliases
        let snippets = app.store?.listSnippets() ?? []
        snippetsList = snippets
        activeSnippetCount = snippets.count
        pendingLearnedCorrections = app.store?.listLearnedCorrections(status: "pending", limit: 40) ?? []
    }

    func addDictionaryTerm(_ raw: String) {
        let cleaned = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !cleaned.isEmpty, let app else { return }
        var terms = app.cfg.userDictionary
        guard !terms.contains(where: { $0.caseInsensitiveCompare(cleaned) == .orderedSame }) else { return }
        terms.append(cleaned)
        app.cfg.set("user_dictionary", terms)
        dictionaryTerms = terms
    }

    func updateDictionaryTerm(_ oldValue: String, to newValue: String) {
        let cleaned = newValue.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !cleaned.isEmpty, let app else { return }
        var terms = app.cfg.userDictionary
        guard let idx = terms.firstIndex(of: oldValue) else { return }
        let duplicate = terms.enumerated().contains { offset, existing in
            offset != idx && existing.caseInsensitiveCompare(cleaned) == .orderedSame
        }
        guard !duplicate else { return }
        terms[idx] = cleaned
        app.cfg.set("user_dictionary", terms)
        dictionaryTerms = terms
    }

    func removeDictionaryTerm(_ term: String) {
        guard let app else { return }
        let updated = app.cfg.userDictionary.filter { $0 != term }
        app.cfg.set("user_dictionary", updated)
        dictionaryTerms = updated
    }

    func upsertAlias(spoken: String, replacement: String, replacingOldKey: String? = nil) {
        let key = spoken.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let val = replacement.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !key.isEmpty, !val.isEmpty, let app else { return }
        var updated = app.cfg.userAliases
        if let replacingOldKey, replacingOldKey.lowercased() != key {
            updated.removeValue(forKey: replacingOldKey)
            updated.removeValue(forKey: replacingOldKey.lowercased())
        }
        updated[key] = val
        app.cfg.set("user_aliases", updated)
        aliasesMap = updated
    }

    func removeAlias(_ spoken: String) {
        guard let app else { return }
        var updated = app.cfg.userAliases
        updated.removeValue(forKey: spoken)
        updated.removeValue(forKey: spoken.lowercased())
        app.cfg.set("user_aliases", updated)
        aliasesMap = updated
    }

    func upsertSnippet(phrase: String, replacement: String, replacingOldPhrase: String? = nil) {
        let p = phrase.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let r = replacement.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !p.isEmpty, !r.isEmpty, let store = app?.store else { return }
        if let replacingOldPhrase, replacingOldPhrase.lowercased() != p {
            store.deleteSnippet(phrase: replacingOldPhrase)
        }
        store.upsertSnippet(phrase: p, replacement: r)
        reloadVocabulary()
    }

    func removeSnippet(_ phrase: String) {
        app?.store?.deleteSnippet(phrase: phrase)
        reloadVocabulary()
    }

    func scanSuggestions() {
        guard let app, let store = app.store, !isScanningSuggestions else { return }
        isScanningSuggestions = true
        let existing = app.cfg.userDictionary
        let aliases = app.cfg.userAliases
        Task.detached { [weak self] in
            let transcripts = store.recentTranscripts(limit: 1500)
            let found = suggestDictionaryTerms(from: transcripts, existing: existing, aliases: aliases)
            await MainActor.run { [weak self] in
                guard let self else { return }
                self.suggestionResults = found
                self.isScanningSuggestions = false
            }
        }
    }

    func approveSuggestion(_ term: String) {
        addDictionaryTerm(term)
        suggestionResults.removeAll { $0.term.caseInsensitiveCompare(term) == .orderedSame }
    }

    func approveAllSuggestions() {
        guard let app else { return }
        var terms = app.cfg.userDictionary
        var seen = Set(terms.map { $0.lowercased() })
        for suggestion in suggestionResults {
            if seen.insert(suggestion.term.lowercased()).inserted {
                terms.append(suggestion.term)
            }
        }
        app.cfg.set("user_dictionary", terms)
        dictionaryTerms = terms
        suggestionResults = []
    }

    // MARK: - Actions

    func toggleHandsFreeRecording() {
        app?.toggleHandsFreeFromUI()
    }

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

    func copy(_ text: String, silent: Bool = true) {
        app?.paster.stageOnClipboard(text)
        if !silent {
            app?.notify(L10n.s(.copiedTitle), L10n.s(.copiedBody))
        }
    }

    func clearHistory() {
        app?.store?.clearHistory()
        searchQuery = ""
        hubSearchQuery = ""
        reloadHistory()
    }

    func freeMemory() { app?.freeMemory() }
    func openRecoveryAudio() { openHub(tab: .audio) }
    func revealAudioFile(_ url: URL) { NSWorkspace.shared.activateFileViewerSelecting([url]) }
    func retranscribeLastAudio() { app?.retranscribeLastAudio() }
    func retranscribeAudio(_ url: URL) { app?.retranscribeAudio(url) }
    func reset() { app?.emergencyReset() }
    func openHub(tab: FlowHubTab = .history) { app?.openHub(tab: tab) }
    func editDictionary() { app?.openVocabulary(tab: .dictionary) }
    func editAliases() { app?.openVocabulary(tab: .aliases) }
    func editSnippets() { app?.openVocabulary(tab: .snippets) }
    func suggestDictionary() { app?.openVocabulary(tab: .suggestions) }
    func checkForUpdates(manual: Bool = true) { app?.checkForUpdates(manual: manual) }
    func installAvailableUpdate() { app?.installAvailableUpdate() }
    func openUpdateRelease() { app?.openUpdateRelease() }
    func dismissUpdateBanner() { availableUpdate = nil }
    func openKeyboardSettings() { app?.openKeyboardSettings() }
    func kofi() { NSWorkspace.shared.open(URL(string: KOFI_URL)!) }
    func restart() { app?.restartApp() }
    func quit() { NSApp.terminate(nil) }

    func openPermissions() {
        NSWorkspace.shared.open(URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility")!)
        NSWorkspace.shared.open(URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_ListenEvent")!)
    }

    var needsPermission: Bool {
        hasPermissionWarning || statusLine.contains("⚠")
    }
}
