import Foundation
import os

/// Supported application UI languages (top 5 most widely used + Italian).
public enum FlowAppLanguage: String, CaseIterable, Codable, Sendable, Identifiable {
    case en = "en"
    case zhHans = "zh-Hans"
    case es = "es"
    case fr = "fr"
    case de = "de"
    case it = "it"

    public var id: String { rawValue }

    public var nativeName: String {
        switch self {
        case .en: return "English"
        case .zhHans: return "简体中文"
        case .es: return "Español"
        case .fr: return "Français"
        case .de: return "Deutsch"
        case .it: return "Italiano"
        }
    }

    public var shortCode: String {
        switch self {
        case .en: return "EN"
        case .zhHans: return "中文"
        case .es: return "ES"
        case .fr: return "FR"
        case .de: return "DE"
        case .it: return "IT"
        }
    }

    public var htmlLang: String {
        switch self {
        case .en: return "en"
        case .zhHans: return "zh-Hans"
        case .es: return "es"
        case .fr: return "fr"
        case .de: return "de"
        case .it: return "it"
        }
    }
}

/// All localized UI, notification, menu, and Flow Hub string identifiers.
public enum FlowL10nKey: String, CaseIterable, Sendable {
    // Window / Welcome / Onboarding
    case welcomeToFlow
    case stepModel
    case stepAccess
    case stepTest
    case chooseOfflineModel
    case onboardingModelSubtitle
    case recommended
    case ready
    case readyLower
    case preparingForANE
    case grantPermissionsTitle
    case grantPermissionsSubtitle
    case microphone
    case microphoneSubtitle
    case allow
    case accessibility
    case accessibilitySubtitle
    case openSettings
    case inputMonitoring
    case inputMonitoringSubtitle
    case granted
    case fnTipTitle
    case fnTipBody
    case openKeyboardSettings
    case tryFirstDictation
    case tryFirstDictationSubtitle
    case modelActive
    case back
    case skipForNow
    case continueButton
    case activateAndContinue
    case downloadAndContinue
    case startUsingFlow

    // States & Hints
    case stateLoadingModel
    case stateReady
    case stateListening
    case stateHandsFree
    case stateTranscribing
    case statePolishing
    case hintLoadingModel
    case hintPressEsc
    case hintFnShortcuts
    case loadingModelEllipsis
    case localModel
    case chooseModelToBegin
    case permissionRequiredStatus
    case modelLoadFailedStatus
    case downloadingModel
    case switchingModel

    // Panel Header, Tiles, History, Models, Settings, Footer
    case openFlowHub
    case permissionBanner
    case tileDictations
    case tileWords
    case tileAvg
    case recentDictations
    case paste
    case copyToClipboard
    case copy
    case noDictationsYet
    case retranscribeLastAudio
    case recentAudio
    case recoveryPrivacyNote
    case searchHistoryPlaceholder
    case clearHistory
    case modelsSection
    case settingsSection
    case languageSection
    case languageAuto
    case punctuationCleanup
    case punctuationNoneChip
    case punctuationLocalChip
    case punctuationDescription
    case dictionaryButton
    case aliasesButton
    case suggestButton
    case fnEmojiSettingsLink
    case setupGuideLink
    case pasteLast
    case freeMemoryHelp
    case stopResetHelp
    case kofiHelp
    case restartFlow
    case quit

    // Settings Switches
    case switchIncrementalTitle
    case switchIncrementalSubtitle
    case switchInstantPasteTitle
    case switchInstantPasteSubtitle
    case switchMergeBurstsTitle
    case switchMergeBurstsSubtitle
    case switchLivePreviewTitle
    case switchRemoveFillersTitle
    case switchVerbalCommandsTitle
    case switchSnippetsTitle
    case switchSoundsTitle
    case switchShowHUDTitle
    case switchVerifyPasteTitle
    case switchKeepCleanupWarmTitle
    case switchKeepCleanupWarmSubtitle
    case switchFreeModelIdleTitle
    case switchFreeModelIdleSubtitle
    case switchLaunchAtLoginTitle

    // Model Selector & Model Catalog
    case active
    case useButton
    case deleteDownloadedModel
    case removeCustomProfile
    case removeCustomProfileTitle
    case removeCustomProfileWithFilesBody
    case removeCustomProfileOnlyBody
    case removeProfileAndTrashFilesButton
    case removeProfileOnlyButton
    case downloadButton
    case localModelCache
    case downloadPhasePreparing
    case downloadPhaseDownloadingFiles
    case downloadPhaseCompilingCoreML
    case downloadPhaseGeneric
    case taglineParakeetUltra
    case taglineParakeetV3
    case taglineParakeetRedux
    case taglineParakeetV2
    case taglineSenseVoice
    case taglineCustomProfile
    case langsEuropean25
    case langsEnglishOnly
    case langsGlobal50Plus
    case langsMultilingual99
    case modelParakeetV2Name

    // Menu Bar Context Menu
    case menuFreeMemory
    case menuStopReset
    case menuOpenHub

    // Dictionary, Aliases, Suggest & Flow Hub HTML
    case save
    case cancel
    case userDictionaryTitle
    case userDictionaryMessage
    case dictionaryUpdatedTitle
    case dictionaryUpdatedBody
    case customAliasesTitle
    case customAliasesMessage
    case aliasesUpdatedTitle
    case aliasesUpdatedBody
    case noSuggestedTermsBody
    case suggestedTermsTitle
    case suggestedTermsMessage
    case hubApproxWords
    case hubAvgTotal
    case hubTopApps
    case hubRecent

    // Notifications & Alerts
    case copiedTitle
    case copiedBody
    case modelErrorTitle
    case flowBusyTitle
    case waitBeforeSwitchBody
    case waitBeforeFreeMemBody
    case modelInUseTitle
    case modelInUseBody
    case deleteFailedTitle
    case memoryFreedTitle
    case memoryFreedBody
    case audioUnavailableTitle
    case audioUnavailableBody
    case fnKeyTitle
    case actionRequiredTitle
    case actionRequiredPermissionsBody
    case resetCompleteTitle
    case readySentence
    case modelLoadingTitle
    case modelLoadingBody
    case noVoiceTitle
    case noVoiceBody
    case transcriptionErrorTitle
    case audioSavedInRecentSuffix
    case audioNotSavedTitle
    case audioNotSavedBody
    case emptyTranscriptionTitle
    case emptyTranscriptionBody
    case emptyTranscriptionSavedBody
    case unreliableTranscriptionTitle
    case unreliableTranscriptionBody
    case unreliableTranscriptionSavedBody
    case pasteUnconfirmedTitle
    case pasteUnconfirmedBody
    case audioRetranscribedTitle
    case audioRetranscribedBody

    // Hotkey, Snippets, Microphone & Updates (v2.10.0)
    case hotkeySection
    case hotkeyFn
    case hotkeyRightOption
    case hotkeyRightCommand
    case hotkeyRightControl
    case hintHotkeyShortcuts
    case grantPermissionsSubtitleDynamic
    case inputMonitoringSubtitleDynamic
    case tryFirstDictationSubtitleDynamic
    case snippetsButton
    case snippetsTitle
    case snippetsMessage
    case snippetsUpdatedTitle
    case snippetsUpdatedBody
    case microphoneSection
    case systemDefaultMic
    case switchDuckAudioTitle
    case switchDuckAudioSubtitle
    case updateAvailableBanner
    case checkUpdatesButton
    case upToDateTitle
    case upToDateBody
    case updateCheckFailedBody

    // Native GUI Redesign (v2.11.0)
    case tabHome
    case tabModels
    case tabSettings
    case settingsCardDictation
    case settingsCardTextCommands
    case settingsCardSystem
    case stageClickToDictate
    case stageClickToStop
    case keycapHold
    case keycapHandsFree
    case keycapCancel
    case hudPositionSection
    case hudPositionBottomCenter
    case hudPositionNearCursor
    case hudPasted
    case hudCopied
    case badgeUltraFast
    case badgeBalanced
    case badgeHighestAccuracy
    case badgeEnglishFast
    case badgeChinesePlus50
    case badgeLocalMLX
    case vocabularyWindowTitle
    case tabDictionary
    case tabAliases
    case tabSnippets
    case tabSuggestions
    case addButton
    case doneButton
    case editButton
    case deleteButton
    case dictionaryPlaceholder
    case aliasSpokenPlaceholder
    case aliasTargetPlaceholder
    case snippetTriggerPlaceholder
    case snippetExpansionPlaceholder
    case emptyDictionaryHint
    case emptyAliasesHint
    case emptySnippetsHint
    case scanningSuggestions
    case rescanButton
    case addAllButton
    case savedBadge
    case filterPlaceholder
    case hubWindowTitle
    case hubTabHistory
    case hubTabAudio
    case hubActiveSnippets
    case hubRefresh
    case hubNoAudioYet
    case hubPlay
    case hubPause
    case hubRevealInFinder
    case hubRetranscribe
    case hubNoMatchingHistory
    case hubClearHistoryConfirm

    // Flow v3.0 Features & Interactive Guide
    case taglineCanary1b
    case badgeCanaryBeta
    case aiBackendAppleChip
    case aiBackendAppleUnavailableChip
    case aiBackendAppleDescription
    case promptHotkeySection
    case promptHotkeyNone
    case switchVoiceCommandTitle
    case switchVoiceCommandSubtitle
    case switchSmartAppModesTitle
    case switchSmartAppModesSubtitle
    case promptModeCapabilitySubtitle
    case switchPromptVoiceSendTitle
    case switchPromptVoiceSendSubtitle
    case switchScreenContextTitle
    case switchScreenContextSubtitle
    case switchAutoLearnTitle
    case switchAutoLearnSubtitle
    case switchAutoPromoteTitle
    case switchAutoPromoteSubtitle
    case switchSmartITNTitle
    case switchSmartITNSubtitle
    case switchNoiseSuppressionTitle
    case switchNoiseSuppressionSubtitle
    case switchAcousticBoostTitle
    case switchAcousticBoostSubtitle
    case hudPromptMode
    case hudCommandMode
    case hudActionUndo
    case hudActionRaw
    case hudActionPolish
    case hudActionCopy
    case hubTabMeetings
    case meetingsDropBanner
    case meetingsRecordButton
    case meetingsStopButton
    case meetingsSystemAudioChip
    case meetingsImportButton
    case meetingsDiarizeChip
    case meetingsSummarizeChip
    case meetingsCopySummary
    case meetingsCopyTranscript
    case meetingsExportMarkdown
    case meetingsEmptyHint
    case meetingsSourceMeeting
    case meetingsSourceFile
    case meetingsTranscribingProgress
    case vocabLearnedSectionTitle
    case vocabPromoteAlias
    case vocabAddWord
    case installUpdateButton
    case downloadingUpdateStatus
    case menuWhatsNew
    case menuSetupGuide
    case whatsNewLink
    case whatsNewWindowTitle
    case guideStepWelcome
    case guideStepShortcuts
    case guideStepIntelligence
    case guideStepModelsAccess
    case guideStepTryIt
    case whatsNewTabOverview
    case whatsNewTabConfigure
    case whatsNewTabTry
    case guideHeadline30
    case whatsNewSubtitle
    case welcomeSubtitle30
    case guideShortcutTitle
    case guideShortcutSubtitle
    case guidePressKeyToBind
    case guidePromptShortcutTitle
    case guidePromptShortcutSubtitle
    case guideHardwareTitle
    case guideIntelligenceTitle
    case guideIntelligenceSubtitle
    case guideHowToUse
    case guideShowMeModeCleanup
    case guideShowMeModeCommand
    case guideShowMeModePrompt
    case guideShowMeModeMeetings
    case guideBeforeLabel
    case guideAfterLabel
    case guideCommandSampleText
    case guideCommandInstructionHint
    case guideOpenMeetingsHub
    case guideFullSetupTour
    case guidePreFillCommandSample
    case screenRecordingPermissionTitle
    case screenRecordingPermissionSubtitle
    case guideCapabilityModelsDetail
    case guideCapabilityHudDetail
    case guideCapabilityCanaryTitle
    case guideCapabilityCanaryDetail
    case guideCapabilityAutomationTitle
    case guideCapabilityAutomationDetail
    case voiceCommandFailedTitle
    case voiceCommandFailedMessage
}

private struct LocalizedEntry: Sendable {
    let en: String
    let zhHans: String
    let es: String
    let fr: String
    let de: String
    let it: String

    init(_ en: String, zh: String, es: String, fr: String, de: String, it: String) {
        self.en = en
        self.zhHans = zh
        self.es = es
        self.fr = fr
        self.de = de
        self.it = it
    }

    func value(for lang: FlowAppLanguage) -> String {
        switch lang {
        case .en: return en
        case .zhHans: return zhHans
        case .es: return es
        case .fr: return fr
        case .de: return de
        case .it: return it
        }
    }
}

/// Thread-safe runtime localization resolver supporting automatic macOS language
/// matching and instant in-app switching across all 6 supported languages.
public enum FlowLocalization: Sendable {
    public static let systemPreference = "system"

    private static let preferenceLock = OSAllocatedUnfairLock(initialState: systemPreference)

    public static var preference: String {
        preferenceLock.withLock { $0 }
    }

    public static var current: FlowAppLanguage {
        resolve(preference: preference)
    }

    public static func setPreference(_ raw: String?) {
        let normalized = normalizePreference(raw)
        preferenceLock.withLock { $0 = normalized }
    }

    public static func normalizePreference(_ raw: String?) -> String {
        guard let trimmed = raw?.trimmingCharacters(in: .whitespacesAndNewlines),
              !trimmed.isEmpty else {
            return systemPreference
        }
        let lower = trimmed.lowercased()
        if lower == systemPreference || lower == "auto" {
            return systemPreference
        }
        if let matched = matchLanguageTag(lower) {
            return matched.rawValue
        }
        return systemPreference
    }

    public static func resolve(
        preference: String?,
        preferredLanguages: [String] = Locale.preferredLanguages
    ) -> FlowAppLanguage {
        let normalized = normalizePreference(preference)
        if normalized != systemPreference, let explicit = FlowAppLanguage(rawValue: normalized) {
            return explicit
        }
        for tag in preferredLanguages {
            if let matched = matchLanguageTag(tag) {
                return matched
            }
        }
        return .en
    }

    private static func matchLanguageTag(_ raw: String) -> FlowAppLanguage? {
        let lower = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
            .replacingOccurrences(of: "_", with: "-")
        guard !lower.isEmpty else { return nil }
        if lower == "en" || lower.hasPrefix("en-") { return .en }
        if lower == "zh" || lower.hasPrefix("zh-") { return .zhHans }
        if lower == "es" || lower.hasPrefix("es-") { return .es }
        if lower == "fr" || lower.hasPrefix("fr-") { return .fr }
        if lower == "de" || lower.hasPrefix("de-") { return .de }
        if lower == "it" || lower.hasPrefix("it-") { return .it }
        return nil
    }

    public static func string(_ key: FlowL10nKey, language: FlowAppLanguage = current) -> String {
        entry(for: key).value(for: language)
    }

    public static func format(_ key: FlowL10nKey, _ args: [String], language: FlowAppLanguage = current) -> String {
        var result = string(key, language: language)
        for (idx, value) in args.enumerated() {
            result = result.replacingOccurrences(of: "{\(idx)}", with: value)
        }
        return result
    }

    public static func format(_ key: FlowL10nKey, _ args: String..., language: FlowAppLanguage = current) -> String {
        format(key, args, language: language)
    }

    public static func formatDownloadPhase(_ token: String, language: FlowAppLanguage = current) -> String {
        if token == "listing" {
            return string(.downloadPhasePreparing, language: language)
        }
        if token.hasPrefix("downloading:") {
            let counts = String(token.dropFirst("downloading:".count))
            return format(.downloadPhaseDownloadingFiles, [counts], language: language)
        }
        if token.hasPrefix("compiling:") {
            let name = String(token.dropFirst("compiling:".count))
            return format(.downloadPhaseCompilingCoreML, [name], language: language)
        }
        return string(.downloadPhaseGeneric, language: language)
    }

    public static func modelTagline(for id: FlowModelID, language: FlowAppLanguage = current) -> String {
        switch id {
        case .parakeetUltra: return string(.taglineParakeetUltra, language: language)
        case .parakeetV3: return string(.taglineParakeetV3, language: language)
        case .parakeetRedux: return string(.taglineParakeetRedux, language: language)
        case .parakeetV2: return string(.taglineParakeetV2, language: language)
        case .canary1bV2: return string(.taglineCanary1b, language: language)
        case .senseVoice: return string(.taglineSenseVoice, language: language)
        case .customProfile: return string(.taglineCustomProfile, language: language)
        }
    }

    public static func modelLanguages(for id: FlowModelID, language: FlowAppLanguage = current) -> String {
        switch id {
        case .parakeetUltra, .parakeetV3, .parakeetRedux, .canary1bV2:
            return string(.langsEuropean25, language: language)
        case .parakeetV2:
            return string(.langsEnglishOnly, language: language)
        case .senseVoice:
            return string(.langsGlobal50Plus, language: language)
        case .customProfile:
            return string(.langsMultilingual99, language: language)
        }
    }

    public static func modelDisplayName(for descriptor: FlowModelDescriptor, language: FlowAppLanguage = current) -> String {
        if descriptor.id == .parakeetV2 {
            return string(.modelParakeetV2Name, language: language)
        }
        return descriptor.name
    }

    public static func modelBadge(for id: FlowModelID, language: FlowAppLanguage = current) -> String {
        switch id {
        case .parakeetRedux: return string(.badgeUltraFast, language: language)
        case .parakeetV3: return string(.badgeBalanced, language: language)
        case .parakeetUltra: return string(.badgeHighestAccuracy, language: language)
        case .parakeetV2: return string(.badgeEnglishFast, language: language)
        case .canary1bV2: return string(.badgeCanaryBeta, language: language)
        case .senseVoice: return string(.badgeChinesePlus50, language: language)
        case .customProfile: return string(.badgeLocalMLX, language: language)
        }
    }

    // MARK: - Complete 6-language translation table

    private static func entry(for key: FlowL10nKey) -> LocalizedEntry {
        switch key {
        // Window / Welcome / Onboarding
        case .welcomeToFlow:
            return LocalizedEntry(
                "Welcome to Flow",
                zh: "欢迎使用 Flow",
                es: "Bienvenido a Flow",
                fr: "Bienvenue dans Flow",
                de: "Willkommen bei Flow",
                it: "Benvenuto in Flow"
            )
        case .stepModel:
            return LocalizedEntry("Model", zh: "模型", es: "Modelo", fr: "Modèle", de: "Modell", it: "Modello")
        case .stepAccess:
            return LocalizedEntry("Access", zh: "权限", es: "Permisos", fr: "Accès", de: "Zugriff", it: "Permessi")
        case .stepTest:
            return LocalizedEntry("Test", zh: "测试", es: "Prueba", fr: "Test", de: "Test", it: "Prova")
        case .chooseOfflineModel:
            return LocalizedEntry(
                "Choose your offline speech model",
                zh: "选择你的本地语音识别模型",
                es: "Elige tu modelo de voz sin conexión",
                fr: "Choisissez votre modèle vocal hors ligne",
                de: "Wähle dein Offline-Sprachmodell",
                it: "Scegli il modello di dettatura offline"
            )
        case .onboardingModelSubtitle:
            return LocalizedEntry(
                "Runs 100% locally on your Mac. Pick a lighter model for instant speed or Ultra for maximum accuracy. Switch anytime.",
                zh: "100% 在 Mac 本地运行。轻量模型启动更快，SenseVoice 适合中文及多语种，Ultra 精度更高，随时可切换。",
                es: "Funciona 100% en local en tu Mac. Elige un modelo ligero para máxima velocidad o Ultra para mayor precisión; puedes cambiar cuando quieras.",
                fr: "Fonctionne 100 % en local sur votre Mac. Choisissez un modèle léger pour la vitesse ou Ultra pour la précision, modifiable à tout moment.",
                de: "Läuft 100 % lokal auf deinem Mac. Wähle ein leichtes Modell für Tempo oder Ultra für maximale Genauigkeit, jederzeit wechselbar.",
                it: "Funziona al 100% in locale sul tuo Mac. Scegli un modello leggero per la massima rapidità o Ultra per la precisione, puoi cambiare quando vuoi."
            )
        case .recommended:
            return LocalizedEntry("Recommended", zh: "推荐", es: "Recomendado", fr: "Recommandé", de: "Empfohlen", it: "Consigliato")
        case .ready:
            return LocalizedEntry("Ready", zh: "就绪", es: "Listo", fr: "Prêt", de: "Bereit", it: "Pronto")
        case .readyLower:
            return LocalizedEntry("ready", zh: "就绪", es: "listo", fr: "prêt", de: "bereit", it: "pronto")
        case .preparingForANE:
            return LocalizedEntry(
                "Preparing {0} for local Apple Neural Engine…",
                zh: "正在为 Apple Neural Engine 准备 {0}…",
                es: "Preparando {0} para Apple Neural Engine local…",
                fr: "Préparation de {0} pour l'Apple Neural Engine…",
                de: "{0} wird für die Apple Neural Engine vorbereitet…",
                it: "Preparazione di {0} per Apple Neural Engine…"
            )
        case .grantPermissionsTitle:
            return LocalizedEntry(
                "Grant macOS permissions",
                zh: "授予 macOS 权限",
                es: "Conceder permisos de macOS",
                fr: "Autoriser les accès macOS",
                de: "macOS-Berechtigungen erteilen",
                it: "Concedi i permessi macOS"
            )
        case .grantPermissionsSubtitle:
            return LocalizedEntry(
                "Flow only listens while you hold the Fn key and types locally into your active app.",
                zh: "Flow 仅在你按住 Fn 键时聆听，并在本地将文字输入到当前应用。",
                es: "Flow solo escucha mientras mantienes pulsada la tecla Fn y escribe en local en tu app activa.",
                fr: "Flow n'écoute que lorsque vous maintenez Fn et saisit le texte localement dans l'app active.",
                de: "Flow hört nur zu, solange du Fn gedrückt hältst, und fügt Text lokal in deine aktive App ein.",
                it: "Flow ascolta solo mentre tieni premuto Fn e incolla localmente nell'app attiva."
            )
        case .microphone:
            return LocalizedEntry("Microphone", zh: "麦克风", es: "Micrófono", fr: "Microphone", de: "Mikrofon", it: "Microfono")
        case .microphoneSubtitle:
            return LocalizedEntry(
                "Required to capture voice dictation.",
                zh: "用于采集语音听写音频。",
                es: "Necesario para capturar tu voz.",
                fr: "Requis pour capturer votre dictée vocale.",
                de: "Erforderlich für die Sprachaufnahme.",
                it: "Necessario per acquisire la voce."
            )
        case .allow:
            return LocalizedEntry("Allow", zh: "允许", es: "Permitir", fr: "Autoriser", de: "Erlauben", it: "Consenti")
        case .accessibility:
            return LocalizedEntry("Accessibility", zh: "辅助功能", es: "Accesibilidad", fr: "Accessibilité", de: "Bedienungshilfen", it: "Accessibilità")
        case .accessibilitySubtitle:
            return LocalizedEntry(
                "Needed to paste transcribed text into any app.",
                zh: "用于将识别文本粘贴到任意应用中。",
                es: "Necesario para pegar texto en cualquier app.",
                fr: "Nécessaire pour coller le texte dans vos apps.",
                de: "Nötig, um Text in jede App einzufügen.",
                it: "Serve per incollare il testo in qualsiasi app."
            )
        case .openSettings:
            return LocalizedEntry("Open Settings", zh: "打开设置", es: "Abrir Ajustes", fr: "Ouvrir Réglages", de: "Einstellungen", it: "Apri Impostazioni")
        case .inputMonitoring:
            return LocalizedEntry("Input Monitoring", zh: "输入监听", es: "Monitor. entrada", fr: "Surveil. entrée", de: "Eingabeüberwachung", it: "Monitoraggio Input")
        case .inputMonitoringSubtitle:
            return LocalizedEntry(
                "Detects the global Fn hold / double-tap shortcut.",
                zh: "用于检测全局 Fn 长按和双击快捷键。",
                es: "Detecta mantener o pulsar dos veces Fn.",
                fr: "Détecte le raccourci global Fn (maintien / double appui).",
                de: "Erkennt den globalen Fn-Kurzbefehl (Halten / Doppeltippen).",
                it: "Rileva la scorciatoia globale del tasto Fn."
            )
        case .granted:
            return LocalizedEntry("Granted", zh: "已授予", es: "Concedido", fr: "Accordé", de: "Erteilt", it: "Attivo")
        case .fnTipTitle:
            return LocalizedEntry(
                "Recommended: disable the Emoji popup on Fn",
                zh: "建议：关闭按下 Fn 键时弹出的表情面板",
                es: "Recomendado: desactiva el selector de emojis en Fn",
                fr: "Conseil : désactivez le menu Emoji sur la touche Fn",
                de: "Empfohlen: Emoji-Popup auf der Fn-Taste deaktivieren",
                it: "Consigliato: disattiva il popup Emoji su Fn"
            )
        case .fnTipBody:
            return LocalizedEntry(
                "System Settings → Keyboard → \"Press 🌐 key to\" → Do Nothing",
                zh: "系统设置 → 键盘 → “按下 🌐 键时” → 不执行任何操作",
                es: "Ajustes del Sistema → Teclado → \"Al pulsar la tecla 🌐\" → No hacer nada",
                fr: "Réglages Système → Clavier → « Appuyer sur 🌐 pour » → Ne rien faire",
                de: "Systemeinstellungen → Tastatur → „Taste 🌐 drücken, um“ → Nichts unternehmen",
                it: "Impostazioni di Sistema → Tastiera → \"Premi il tasto 🌐 per\" → Non eseguire alcuna azione"
            )
        case .openKeyboardSettings:
            return LocalizedEntry(
                "Open Keyboard Settings…",
                zh: "打开键盘设置…",
                es: "Abrir Ajustes de Teclado…",
                fr: "Ouvrir Réglages Clavier…",
                de: "Tastatureinstellungen öffnen…",
                it: "Apri Impostazioni Tastiera…"
            )
        case .tryFirstDictation:
            return LocalizedEntry(
                "Try your first dictation",
                zh: "试试你的第一次语音听写",
                es: "Prueba tu primer dictado",
                fr: "Essayez votre première dictée",
                de: "Teste dein erstes Diktat",
                it: "Fai la tua prima dettatura"
            )
        case .tryFirstDictationSubtitle:
            return LocalizedEntry(
                "Click in the box below, hold Fn while speaking (or double-tap Fn for hands-free), then release.",
                zh: "点击下方文本框，按住 Fn 键说话（或双击 Fn 开启免提模式），说完松开即可。",
                es: "Haz clic en el recuadro, mantén Fn mientras hablas (o doble toque en Fn para manos libres) y suelta.",
                fr: "Cliquez dans le cadre ci-dessous, maintenez Fn en parlant (ou double-tapez Fn en mains libres), puis relâchez.",
                de: "Klicke unten ins Feld, halte Fn beim Sprechen (oder zweimal Fn für Freihand) und lass wieder los.",
                it: "Clicca nel riquadro qui sotto, tieni premuto Fn mentre parli (o doppio Fn per mani libere), poi rilascia."
            )
        case .modelActive:
            return LocalizedEntry(
                "Model active: {0}",
                zh: "当前模型：{0}",
                es: "Modelo activo: {0}",
                fr: "Modèle actif : {0}",
                de: "Aktives Modell: {0}",
                it: "Modello attivo: {0}"
            )
        case .back:
            return LocalizedEntry("Back", zh: "上一步", es: "Atrás", fr: "Retour", de: "Zurück", it: "Indietro")
        case .skipForNow:
            return LocalizedEntry("Skip for now", zh: "暂时跳过", es: "Omitir por ahora", fr: "Passer", de: "Überspringen", it: "Salta per ora")
        case .continueButton:
            return LocalizedEntry("Continue", zh: "继续", es: "Continuar", fr: "Continuer", de: "Weiter", it: "Continua")
        case .activateAndContinue:
            return LocalizedEntry("Activate & Continue", zh: "启用并继续", es: "Activar y continuar", fr: "Activer et continuer", de: "Aktivieren & weiter", it: "Attiva e continua")
        case .downloadAndContinue:
            return LocalizedEntry("Download & Continue", zh: "下载并继续", es: "Descargar y continuar", fr: "Télécharger et continuer", de: "Laden & weiter", it: "Scarica e continua")
        case .startUsingFlow:
            return LocalizedEntry("Start Using Flow", zh: "开始使用 Flow", es: "Empezar a usar Flow", fr: "Commencer à utiliser Flow", de: "Flow starten", it: "Inizia a usare Flow")

        // States & Hints
        case .stateLoadingModel:
            return LocalizedEntry("Loading model", zh: "正在加载模型", es: "Cargando modelo", fr: "Chargement du modèle", de: "Modell wird geladen", it: "Caricamento modello")
        case .stateReady:
            return LocalizedEntry("Ready", zh: "就绪", es: "Listo", fr: "Prêt", de: "Bereit", it: "Pronto")
        case .stateListening:
            return LocalizedEntry("Listening", zh: "聆听中", es: "Escuchando", fr: "À l'écoute", de: "Hört zu", it: "In ascolto")
        case .stateHandsFree:
            return LocalizedEntry("Hands-free", zh: "免提模式", es: "Manos libres", fr: "Mains libres", de: "Freihand", it: "Mani libere")
        case .stateTranscribing:
            return LocalizedEntry("Transcribing", zh: "转写中", es: "Transcribiendo", fr: "Transcription", de: "Transkribiert", it: "Trascrizione")
        case .statePolishing:
            return LocalizedEntry("Polishing", zh: "润色中", es: "Puliendo", fr: "Finition", de: "Feinschliff", it: "Rifinitura")
        case .hintLoadingModel:
            return LocalizedEntry("Loading speech model…", zh: "正在加载语音模型…", es: "Cargando modelo de voz…", fr: "Chargement du modèle vocal…", de: "Sprachmodell wird geladen…", it: "Il modello si sta caricando")
        case .hintPressEsc:
            return LocalizedEntry("Press Esc to cancel", zh: "按 Esc 取消", es: "Pulsa Esc para cancelar", fr: "Appuyez sur Échap pour annuler", de: "Esc zum Abbrechen drücken", it: "Premi Esc per annullare")
        case .hintFnShortcuts:
            return LocalizedEntry(
                "Hold Fn to dictate · Double-tap Fn for hands-free",
                zh: "按住 Fn 听写 · 双击 Fn 免提",
                es: "Mantén Fn para dictar · Doble toque Fn manos libres",
                fr: "Maintenir Fn : dicter · Double-tap Fn : mains libres",
                de: "Fn halten: diktieren · 2× Fn: Freihand",
                it: "Fn premuto = detta · doppio Fn = mani libere"
            )
        case .loadingModelEllipsis:
            return LocalizedEntry("Loading model…", zh: "正在加载模型…", es: "Cargando modelo…", fr: "Chargement du modèle…", de: "Modell wird geladen…", it: "Caricamento modello…")
        case .localModel:
            return LocalizedEntry("Local model", zh: "本地模型", es: "Modelo local", fr: "Modèle local", de: "Lokales Modell", it: "Modello locale")
        case .chooseModelToBegin:
            return LocalizedEntry("Choose a model to begin", zh: "选择一个模型以开始", es: "Elige un modelo para empezar", fr: "Choisissez un modèle pour commencer", de: "Modell zum Starten wählen", it: "Scegli un modello per iniziare")
        case .permissionRequiredStatus:
            return LocalizedEntry(
                "⚠️  Grant Accessibility & Input Monitoring (click)",
                zh: "⚠️  请授予“辅助功能”和“输入监听”权限（点击设置）",
                es: "⚠️  Concede Accesibilidad y Monitorización de entrada (clic)",
                fr: "⚠️  Autorisez Accessibilité et Surveillance d'entrée (cliquer)",
                de: "⚠️  Bedienungshilfen & Eingabeüberwachung erlauben (klicken)",
                it: "⚠️  Concedi Accessibilità e Monitoraggio Input (clicca)"
            )
        case .modelLoadFailedStatus:
            return LocalizedEntry("⚠️  Model load failed", zh: "⚠️  模型加载失败", es: "⚠️  Error al cargar el modelo", fr: "⚠️  Échec du chargement", de: "⚠️  Modellfehler", it: "⚠️  Errore caricamento modello")
        case .downloadingModel:
            return LocalizedEntry("Downloading {0}…", zh: "正在下载 {0}…", es: "Descargando {0}…", fr: "Téléchargement de {0}…", de: "Lade {0}…", it: "Download {0}…")
        case .switchingModel:
            return LocalizedEntry("Switching to {0}…", zh: "正在切换到 {0}…", es: "Cambiando a {0}…", fr: "Passage à {0}…", de: "Wechsle zu {0}…", it: "Cambio motore ({0})…")

        // Panel Header, Tiles, History, Models, Settings, Footer
        case .openFlowHub:
            return LocalizedEntry("Open Flow Hub", zh: "打开 Flow Hub", es: "Abrir Flow Hub", fr: "Ouvrir Flow Hub", de: "Flow Hub öffnen", it: "Apri Flow Hub")
        case .permissionBanner:
            return LocalizedEntry(
                "Grant Accessibility & Input Monitoring",
                zh: "授予“辅助功能”和“输入监听”权限",
                es: "Conceder Accesibilidad y Monitorización de entrada",
                fr: "Autoriser Accessibilité et Surveillance d'entrée",
                de: "Bedienungshilfen & Eingabeüberwachung erlauben",
                it: "Concedi Accessibilità e Input Monitoring"
            )
        case .tileDictations:
            return LocalizedEntry("dictations", zh: "听写", es: "dictados", fr: "dictées", de: "Diktate", it: "dettature")
        case .tileWords:
            return LocalizedEntry("words", zh: "字词", es: "palabras", fr: "mots", de: "Wörter", it: "parole")
        case .tileAvg:
            return LocalizedEntry("avg", zh: "平均", es: "media", fr: "moy.", de: "Ø", it: "media")
        case .recentDictations:
            return LocalizedEntry("Recent Dictations", zh: "最近听写", es: "Dictados recientes", fr: "Dictées récentes", de: "Letzte Diktate", it: "Ultime dettature")
        case .paste:
            return LocalizedEntry("Paste", zh: "粘贴", es: "Pegar", fr: "Coller", de: "Einfügen", it: "Incolla")
        case .copyToClipboard:
            return LocalizedEntry("Copy to clipboard", zh: "复制到剪贴板", es: "Copiar al portapapeles", fr: "Copier dans le presse-papiers", de: "In Zwischenablage kopieren", it: "Copia negli appunti")
        case .copy:
            return LocalizedEntry("Copy", zh: "复制", es: "Copiar", fr: "Copier", de: "Kopieren", it: "Copia")
        case .noDictationsYet:
            return LocalizedEntry("No dictations yet", zh: "暂无听写记录", es: "Aún no hay dictados", fr: "Aucune dictée pour le moment", de: "Noch keine Diktate", it: "Nessuna dettatura ancora")
        case .retranscribeLastAudio:
            return LocalizedEntry("Retranscribe last audio", zh: "重新转写最近音频", es: "Retranscribir último audio", fr: "Retranscrire le dernier audio", de: "Letzte Aufnahme neu transkribieren", it: "Ritrascrivi ultimo audio")
        case .recentAudio:
            return LocalizedEntry("Recent audio", zh: "最近音频", es: "Audios recientes", fr: "Audio récent", de: "Letzte Aufnahmen", it: "Audio recenti")
        case .recoveryPrivacyNote:
            return LocalizedEntry(
                "Last 5 recordings kept privately on this Mac",
                zh: "最近 5 条录音仅私密保存在此 Mac 本地",
                es: "Las últimas 5 grabaciones se guardan solo en este Mac",
                fr: "Les 5 derniers enregistrements restent privés sur ce Mac",
                de: "Die letzten 5 Aufnahmen bleiben privat auf diesem Mac",
                it: "Ultimi 5 audio conservati solo su questo Mac"
            )
        case .searchHistoryPlaceholder:
            return LocalizedEntry("Search history…", zh: "搜索历史记录…", es: "Buscar en el historial…", fr: "Rechercher…", de: "Verlauf durchsuchen…", it: "Cerca nella cronologia…")
        case .clearHistory:
            return LocalizedEntry("Clear history", zh: "清空历史", es: "Borrar historial", fr: "Effacer l'historique", de: "Verlauf löschen", it: "Svuota cronologia")
        case .modelsSection:
            return LocalizedEntry("Models", zh: "语音模型", es: "Modelos", fr: "Modèles", de: "Modelle", it: "Modelli")
        case .settingsSection:
            return LocalizedEntry("Settings", zh: "设置", es: "Ajustes", fr: "Réglages", de: "Einstellungen", it: "Impostazioni")
        case .languageSection:
            return LocalizedEntry("Language", zh: "界面语言", es: "Idioma", fr: "Langue", de: "Sprache", it: "Lingua")
        case .languageAuto:
            return LocalizedEntry("Auto", zh: "自动", es: "Auto", fr: "Auto", de: "Auto", it: "Auto")
        case .punctuationCleanup:
            return LocalizedEntry("Punctuation cleanup", zh: "标点整理", es: "Puntuación automática", fr: "Ponctuation auto", de: "Zeichensetzung", it: "Rifinitura punteggiatura")
        case .punctuationNoneChip:
            return LocalizedEntry("Raw", zh: "原始", es: "Sin formato", fr: "Brut", de: "Roh", it: "Grezza")
        case .punctuationLocalChip:
            return LocalizedEntry("Local", zh: "本地", es: "Local", fr: "Local", de: "Lokal", it: "Locale")
        case .punctuationDescription:
            return LocalizedEntry(
                "FullStop inserts local punctuation without rewriting your words.",
                zh: "FullStop 在本地补全标点，不会改写你的原话。",
                es: "FullStop añade puntuación en local sin reescribir tus palabras.",
                fr: "FullStop ajoute la ponctuation en local sans réécrire vos mots.",
                de: "FullStop ergänzt Satzzeichen lokal, ohne deine Wörter umzuschreiben.",
                it: "FullStop inserisce la punteggiatura in locale senza riscrivere le parole."
            )
        case .dictionaryButton:
            return LocalizedEntry("Dictionary", zh: "词典", es: "Diccionario", fr: "Dictionnaire", de: "Wörterbuch", it: "Dizionario")
        case .aliasesButton:
            return LocalizedEntry("Aliases", zh: "别名替换", es: "Alias", fr: "Alias", de: "Aliase", it: "Alias")
        case .suggestButton:
            return LocalizedEntry("Suggest", zh: "智能建议", es: "Sugerir", fr: "Suggérer", de: "Vorschlagen", it: "Suggerisci")
        case .fnEmojiSettingsLink:
            return LocalizedEntry(
                "Fn key opening Emoji? Keyboard Settings…",
                zh: "Fn 键触发了表情？打开键盘设置…",
                es: "¿Fn abre emojis? Ajustes de Teclado…",
                fr: "Fn ouvre les émojis ? Réglages Clavier…",
                de: "Fn öffnet Emojis? Tastatureinstellungen…",
                it: "Tasto Fn apre le emoji? Impostazioni Tastiera…"
            )
        case .setupGuideLink:
            return LocalizedEntry("Setup Guide…", zh: "设置向导…", es: "Guía de inicio…", fr: "Guide d'installation…", de: "Einrichtung…", it: "Guida…")
        case .pasteLast:
            return LocalizedEntry("Paste Last", zh: "粘贴上次", es: "Pegar último", fr: "Coller dernier", de: "Letztes einfügen", it: "Incolla ultimo")
        case .freeMemoryHelp:
            return LocalizedEntry(
                "Free memory (unload models)",
                zh: "释放内存（卸载模型）",
                es: "Liberar memoria (descargar modelos)",
                fr: "Libérer la mémoire (décharger les modèles)",
                de: "Speicher freigeben (Modelle entladen)",
                it: "Libera memoria (scarica i modelli)"
            )
        case .stopResetHelp:
            return LocalizedEntry("Stop / reset", zh: "停止 / 重置", es: "Detener / reiniciar", fr: "Arrêter / réinitialiser", de: "Stopp / Zurücksetzen", it: "Stop / reset")
        case .kofiHelp:
            return LocalizedEntry("Buy a coffee on Ko-fi", zh: "在 Ko-fi 请作者喝杯咖啡", es: "Invita a un café en Ko-fi", fr: "Offrir un café sur Ko-fi", de: "Einen Kaffee auf Ko-fi spendieren", it: "Offri un caffè su Ko-fi")
        case .restartFlow:
            return LocalizedEntry("Restart Flow", zh: "重启 Flow", es: "Reiniciar Flow", fr: "Redémarrer Flow", de: "Flow neu starten", it: "Riavvia Flow")
        case .quit:
            return LocalizedEntry("Quit", zh: "退出", es: "Salir", fr: "Quitter", de: "Beenden", it: "Esci")

        // Settings Switches
        case .switchIncrementalTitle:
            return LocalizedEntry("Incremental transcription", zh: "分段流式转写", es: "Transcripción incremental", fr: "Transcription incrémentale", de: "Inkrementelle Transkription", it: "Trascrizione incrementale")
        case .switchIncrementalSubtitle:
            return LocalizedEntry("cuts wait on dictations >30s", zh: "大幅减少超 30 秒长听写等待时间", es: "reduce espera en dictados >30s", fr: "réduit l'attente dès >30 s", de: "verkürzt Wartezeit ab >30 s", it: "riduce l'attesa sulle dettature >30s")
        case .switchInstantPasteTitle:
            return LocalizedEntry("Instant paste", zh: "即时粘贴", es: "Pegado instantáneo", fr: "Collage instantané", de: "Sofortiges Einfügen", it: "Incolla immediato")
        case .switchInstantPasteSubtitle:
            return LocalizedEntry("before async cleanup polish", zh: "先粘贴草稿再后台异步标点润色", es: "antes del pulido asíncrono", fr: "avant la finition asynchrone", de: "vor asynchronem Feinschliff", it: "per rifinitura asincrona")
        case .switchMergeBurstsTitle:
            return LocalizedEntry("Merge nearby dictations", zh: "合并连续听写", es: "Unir dictados cercanos", fr: "Fusionner les dictées proches", de: "Nahe Diktate verbinden", it: "Unisci dettature vicine")
        case .switchMergeBurstsSubtitle:
            return LocalizedEntry("keeps context within 25s", zh: "25 秒内续说保持上下文标点连贯", es: "mantiene contexto en 25s", fr: "garde le contexte sous 25 s", de: "hält Kontext für 25 s", it: "punteggiatura continua entro 25s")
        case .switchLivePreviewTitle:
            return LocalizedEntry("Live preview", zh: "实时预览", es: "Vista previa en vivo", fr: "Aperçu en direct", de: "Live-Vorschau", it: "Anteprima dal vivo")
        case .switchRemoveFillersTitle:
            return LocalizedEntry("Remove filler words", zh: "过滤语气词", es: "Quitar muletillas", fr: "Supprimer les hésitations", de: "Füllwörter entfernen", it: "Togli intercalari")
        case .switchVerbalCommandsTitle:
            return LocalizedEntry("Verbal commands", zh: "语音标点指令", es: "Comandos de voz", fr: "Commandes vocales", de: "Sprachbefehle", it: "Comandi vocali")
        case .switchSnippetsTitle:
            return LocalizedEntry("Expand snippets", zh: "快捷短语展开", es: "Expandir fragmentos", fr: "Déplier les raccourcis", de: "Textbausteine erweitern", it: "Espandi snippet")
        case .switchSoundsTitle:
            return LocalizedEntry("Sound effects", zh: "提示音效", es: "Efectos de sonido", fr: "Effets sonores", de: "Toneffekte", it: "Suoni")
        case .switchShowHUDTitle:
            return LocalizedEntry("Show floating HUD", zh: "显示悬浮状态胶囊", es: "Mostrar cápsula flotante", fr: "Afficher le HUD flottant", de: "Schwebendes HUD zeigen", it: "Mostra HUD")
        case .switchVerifyPasteTitle:
            return LocalizedEntry("Verify paste landed", zh: "校验粘贴是否成功", es: "Verificar pegado", fr: "Vérifier le collage", de: "Einfügen prüfen", it: "Verifica l'incolla")
        case .switchKeepCleanupWarmTitle:
            return LocalizedEntry("Keep cleanup model warm", zh: "保持标点模型常驻热启", es: "Mantener modelo de puntuación activo", fr: "Garder le modèle de ponctuation actif", de: "Bereinigungsmodell warm halten", it: "Modello di rifinitura caldo")
        case .switchKeepCleanupWarmSubtitle:
            return LocalizedEntry("faster, uses extra RAM", zh: "响应更快，但占用额外内存", es: "más rápido, usa más RAM", fr: "plus rapide, utilise plus de RAM", de: "schneller, braucht mehr RAM", it: "più veloce, più RAM")
        case .switchFreeModelIdleTitle:
            return LocalizedEntry("Unload model when idle", zh: "空闲时自动卸载模型", es: "Descargar modelo en reposo", fr: "Décharger si inactif", de: "Bei Leerlauf entladen", it: "Libera il modello da fermo")
        case .switchFreeModelIdleSubtitle:
            return LocalizedEntry("saves RAM automatically", zh: "自动释放系统内存", es: "ahorra RAM automáticamente", fr: "libère de la RAM automatiquement", de: "spart automatisch RAM", it: "meno RAM")
        case .switchLaunchAtLoginTitle:
            return LocalizedEntry("Launch at login", zh: "开机自动启动", es: "Abrir al iniciar sesión", fr: "Ouvrir à l'ouverture de session", de: "Bei Anmeldung starten", it: "Avvia al login")

        // Model Selector & Catalog
        case .active:
            return LocalizedEntry("Active", zh: "使用中", es: "Activo", fr: "Actif", de: "Aktiv", it: "Attivo")
        case .useButton:
            return LocalizedEntry("Use", zh: "使用", es: "Usar", fr: "Utiliser", de: "Nutzen", it: "Usa")
        case .deleteDownloadedModel:
            return LocalizedEntry("Delete downloaded model", zh: "删除已下载模型", es: "Eliminar modelo descargado", fr: "Supprimer le modèle téléchargé", de: "Geladenes Modell löschen", it: "Elimina modello scaricato")
        case .removeCustomProfile:
            return LocalizedEntry("Remove custom model", zh: "移除自定义模型", es: "Quitar modelo personalizado", fr: "Supprimer le modèle personnalisé", de: "Eigenes Modell entfernen", it: "Rimuovi modello personalizzato")
        case .removeCustomProfileTitle:
            return LocalizedEntry("Remove {0}?", zh: "要移除 {0} 吗？", es: "¿Quitar {0}?", fr: "Supprimer {0} ?", de: "{0} entfernen?", it: "Rimuovere {0}?")
        case .removeCustomProfileWithFilesBody:
            return LocalizedEntry(
                "This model points to a local folder ({0}, {1}). Move those model files to the Trash, or only remove this profile from Flow?",
                zh: "此模型指向本地文件夹（{0}，{1}）。要将模型文件移至废纸篓，还是仅从 Flow 中移除此配置？",
                es: "Este modelo apunta a una carpeta local ({0}, {1}). ¿Quieres mover esos archivos a la Papelera o solo quitar el perfil de Flow?",
                fr: "Ce modèle pointe vers un dossier local ({0}, {1}). Déplacer ces fichiers vers la Corbeille ou seulement retirer ce profil de Flow ?",
                de: "Dieses Modell verweist auf einen lokalen Ordner ({0}, {1}). Dateien in den Papierkorb legen oder nur das Profil aus Flow entfernen?",
                it: "Questo modello punta a una cartella locale ({0}, {1}). Vuoi spostare questi file nel Cestino o rimuovere solo il profilo da Flow?"
            )
        case .removeCustomProfileOnlyBody:
            return LocalizedEntry(
                "This removes the custom profile link from Flow. External files on disk will not be deleted.",
                zh: "此操作仅从 Flow 中移除自定义配置，磁盘上的外部文件不会被删除。",
                es: "Esto solo elimina el enlace del perfil personalizado en Flow. No se borrarán archivos externos.",
                fr: "Cela retire uniquement le profil personnalisé de Flow. Les fichiers externes sur le disque ne seront pas supprimés.",
                de: "Dadurch wird nur die Verknüpfung des eigenen Profils in Flow entfernt. Externe Dateien bleiben erhalten.",
                it: "Questa azione rimuove solo il collegamento del profilo personalizzato da Flow. I file esterni su disco non verranno eliminati."
            )
        case .removeProfileAndTrashFilesButton:
            return LocalizedEntry("Move files to Trash", zh: "移至废纸篓", es: "Mover archivos a la Papelera", fr: "Mettre les fichiers à la Corbeille", de: "Dateien in Papierkorb", it: "Sposta file nel Cestino")
        case .removeProfileOnlyButton:
            return LocalizedEntry("Remove from Flow only", zh: "仅从 Flow 移除", es: "Quitar solo de Flow", fr: "Retirer seulement de Flow", de: "Nur aus Flow entfernen", it: "Rimuovi solo da Flow")
        case .downloadButton:
            return LocalizedEntry("Download", zh: "下载", es: "Descargar", fr: "Télécharger", de: "Laden", it: "Scarica")
        case .localModelCache:
            return LocalizedEntry("Local model cache: {0} MB", zh: "本地模型缓存：{0} MB", es: "Caché local de modelos: {0} MB", fr: "Cache local des modèles : {0} Mo", de: "Lokaler Modell-Cache: {0} MB", it: "Cache modelli locale: {0} MB")
        case .downloadPhasePreparing:
            return LocalizedEntry("Preparing download…", zh: "准备下载…", es: "Preparando descarga…", fr: "Préparation du téléchargement…", de: "Download wird vorbereitet…", it: "Preparazione download…")
        case .downloadPhaseDownloadingFiles:
            return LocalizedEntry("Downloading files ({0})…", zh: "正在下载文件 ({0})…", es: "Descargando archivos ({0})…", fr: "Téléchargement ({0})…", de: "Lade Dateien ({0})…", it: "Download file ({0})…")
        case .downloadPhaseCompilingCoreML:
            return LocalizedEntry("Compiling CoreML ({0})…", zh: "正在编译 CoreML ({0})…", es: "Compilando CoreML ({0})…", fr: "Compilation CoreML ({0})…", de: "CoreML kompilieren ({0})…", it: "Compilazione CoreML ({0})…")
        case .downloadPhaseGeneric:
            return LocalizedEntry("Downloading…", zh: "下载中…", es: "Descargando…", fr: "Téléchargement…", de: "Wird geladen…", it: "Download in corso…")
        case .taglineParakeetUltra:
            return LocalizedEntry("Highest Parakeet accuracy", zh: "Parakeet 最高精度识别", es: "Máxima precisión Parakeet", fr: "Précision Parakeet maximale", de: "Höchste Parakeet-Genauigkeit", it: "Massima precisione Parakeet")
        case .taglineParakeetV3:
            return LocalizedEntry("Balanced speed & accuracy", zh: "速度与精度兼顾", es: "Equilibrio entre velocidad y precisión", fr: "Équilibre vitesse & précision", de: "Balance aus Tempo & Genauigkeit", it: "Equilibrio tra velocità e precisione")
        case .taglineParakeetRedux:
            return LocalizedEntry("Ultra-light 2-bit · Instant start", zh: "超轻量 2-bit · 秒开", es: "Ultraligero 2-bit · Arranque instantáneo", fr: "Ultra-léger 2-bit · Démarrage instantané", de: "Ultraleicht 2-Bit · Sofortstart", it: "Ultra-leggero 2-bit · Avvio istantaneo")
        case .taglineParakeetV2:
            return LocalizedEntry("Fast English-only accuracy", zh: "仅英文高速高精度", es: "Alta velocidad solo en inglés", fr: "Rapide et précis (anglais seul)", de: "Schnell & präzise (nur Englisch)", it: "Massima velocità solo inglese")
        case .taglineSenseVoice:
            return LocalizedEntry("Compact global multilingual", zh: "轻量全球多语种识别", es: "Multilingüe compacto global", fr: "Multilingue compact mondial", de: "Kompakt & weltweit mehrsprachig", it: "Multilingua compatto globale")
        case .taglineCustomProfile:
            return LocalizedEntry("Custom local runtime", zh: "自定义本地引擎", es: "Motor local personalizado", fr: "Moteur local personnalisé", de: "Eigene lokale Laufzeit", it: "Runtime locale personalizzato")
        case .langsEuropean25:
            return LocalizedEntry("25 European languages", zh: "25 种欧洲语言", es: "25 idiomas europeos", fr: "25 langues européennes", de: "25 europäische Sprachen", it: "25 lingue europee")
        case .langsEnglishOnly:
            return LocalizedEntry("English only", zh: "仅英文", es: "Solo inglés", fr: "Anglais uniquement", de: "Nur Englisch", it: "Solo inglese")
        case .langsGlobal50Plus:
            return LocalizedEntry("50+ languages (EU & Asia)", zh: "50+ 种语言（含中文/欧亚）", es: "Más de 50 idiomas (UE y Asia)", fr: "50+ langues (UE & Asie)", de: "50+ Sprachen (EU & Asien)", it: "50+ lingue (Europa e Asia)")
        case .langsMultilingual99:
            return LocalizedEntry("Multilingual (99 langs)", zh: "多语言（99 种）", es: "Multilingüe (99 idiomas)", fr: "Multilingue (99 langues)", de: "Mehrsprachig (99 Sprachen)", it: "Multilingua (99 lingue)")
        case .modelParakeetV2Name:
            return LocalizedEntry("Parakeet v2 (English)", zh: "Parakeet v2（仅英文）", es: "Parakeet v2 (Inglés)", fr: "Parakeet v2 (Anglais)", de: "Parakeet v2 (Englisch)", it: "Parakeet v2 (Inglese)")

        // Menu Bar Context Menu
        case .menuFreeMemory:
            return LocalizedEntry("Free Memory (Unload Models)", zh: "释放内存（卸载模型）", es: "Liberar memoria (descargar modelos)", fr: "Libérer la mémoire (décharger)", de: "Speicher freigeben (Modelle entladen)", it: "Libera memoria (scarica modelli)")
        case .menuStopReset:
            return LocalizedEntry("Stop / Reset", zh: "停止 / 重置", es: "Detener / Reiniciar", fr: "Arrêter / Réinitialiser", de: "Stopp / Zurücksetzen", it: "Stop / Reset")
        case .menuOpenHub:
            return LocalizedEntry("Open Flow Hub…", zh: "打开 Flow Hub…", es: "Abrir Flow Hub…", fr: "Ouvrir Flow Hub…", de: "Flow Hub öffnen…", it: "Apri Flow Hub…")

        // Dictionary, Aliases, Suggest & Flow Hub HTML
        case .save:
            return LocalizedEntry("Save", zh: "保存", es: "Guardar", fr: "Enregistrer", de: "Speichern", it: "Salva")
        case .cancel:
            return LocalizedEntry("Cancel", zh: "取消", es: "Cancelar", fr: "Annuler", de: "Abbrechen", it: "Annulla")
        case .userDictionaryTitle:
            return LocalizedEntry("User Dictionary", zh: "个人词典", es: "Diccionario personal", fr: "Dictionnaire personnel", de: "Eigenes Wörterbuch", it: "Dizionario personale")
        case .userDictionaryMessage:
            return LocalizedEntry(
                "Words and proper names the recognizer should favor (one per line).",
                zh: "希望识别器优先匹配的专有名词与术语（每行一个）。",
                es: "Palabras y nombres propios que el reconocedor debe priorizar (uno por línea).",
                fr: "Mots et noms propres à privilégier lors de la reconnaissance (un par ligne).",
                de: "Wörter und Eigennamen, die bevorzugt erkannt werden sollen (eins pro Zeile).",
                it: "Parole e nomi che il trascrittore deve riconoscere meglio (uno per riga)."
            )
        case .dictionaryUpdatedTitle:
            return LocalizedEntry("Dictionary updated", zh: "词典已更新", es: "Diccionario actualizado", fr: "Dictionnaire mis à jour", de: "Wörterbuch aktualisiert", it: "Dizionario aggiornato")
        case .dictionaryUpdatedBody:
            return LocalizedEntry(
                "{0} terms, active from next dictation.",
                zh: "已保存 {0} 个词条，下次听写起生效。",
                es: "{0} términos, activos desde el próximo dictado.",
                fr: "{0} termes, actifs dès la prochaine dictée.",
                de: "{0} Begriffe, ab dem nächsten Diktat aktiv.",
                it: "{0} termini, attivi dalla prossima dettatura."
            )
        case .customAliasesTitle:
            return LocalizedEntry("Custom Aliases", zh: "自定义替换规则", es: "Alias personalizados", fr: "Alias personnalisés", de: "Eigene Aliase", it: "Alias personali")
        case .customAliasesMessage:
            return LocalizedEntry(
                "Automatic replacements (one per line: wrong = correct, e.g. claudio = Claude).",
                zh: "自动纠错替换规则（每行一条：错误写法 = 正确写法，例如 claudio = Claude）。",
                es: "Reemplazos automáticos (uno por línea: error = correcto, p. ej. claudio = Claude).",
                fr: "Remplacements automatiques (un par ligne : erreur = correct, ex. claudio = Claude).",
                de: "Automatische Ersetzungen (eins pro Zeile: falsch = richtig, z. B. claudio = Claude).",
                it: "Correzioni automatiche (una per riga nel formato: errore = forma corretta, es. claudio = Claude)."
            )
        case .aliasesUpdatedTitle:
            return LocalizedEntry("Aliases updated", zh: "替换规则已更新", es: "Alias actualizados", fr: "Alias mis à jour", de: "Aliase aktualisiert", it: "Alias aggiornati")
        case .aliasesUpdatedBody:
            return LocalizedEntry(
                "{0} rules saved.",
                zh: "已保存 {0} 条规则。",
                es: "{0} reglas guardadas.",
                fr: "{0} règles enregistrées.",
                de: "{0} Regeln gespeichert.",
                it: "{0} regole salvate."
            )
        case .noSuggestedTermsBody:
            return LocalizedEntry(
                "No recurring new terms found in history yet.",
                zh: "历史记录中暂未发现新的高频专有词汇。",
                es: "Aún no hay términos nuevos recurrentes en el historial.",
                fr: "Aucun nouveau terme récurrent trouvé dans l'historique.",
                de: "Noch keine neuen wiederkehrenden Begriffe im Verlauf gefunden.",
                it: "Nessun nuovo termine ricorrente trovato nella cronologia."
            )
        case .suggestedTermsTitle:
            return LocalizedEntry("Suggested Terms", zh: "推荐词条", es: "Términos sugeridos", fr: "Termes suggérés", de: "Vorgeschlagene Begriffe", it: "Termini suggeriti")
        case .suggestedTermsMessage:
            return LocalizedEntry(
                "Recurring capitalized words across the last {0} dictations. Remove unwanted entries and press Save.",
                zh: "以下为最近 {0} 条听写中高频出现的大写词汇，删除不需要的条目后点击保存。",
                es: "Palabras en mayúscula frecuentes en los últimos {0} dictados. Quita las que no quieras y pulsa Guardar.",
                fr: "Mots en majuscule fréquents sur les {0} dernières dictées. Retirez ceux à ignorer puis cliquez sur Enregistrer.",
                de: "Wiederkehrende großgeschriebene Begriffe aus den letzten {0} Diktaten. Unerwünschte entfernen und Speichern klicken.",
                it: "Parole maiuscole ricorrenti nelle ultime {0} dettature. Cancella quelle che non vuoi e premi Salva."
            )
        case .hubApproxWords:
            return LocalizedEntry("approx words", zh: "约计字词", es: "palabras aprox.", fr: "mots env.", de: "Wörter (ca.)", it: "parole circa")
        case .hubAvgTotal:
            return LocalizedEntry("avg total", zh: "平均耗时", es: "media total", fr: "moy. totale", de: "Ø Gesamtzeit", it: "media totale")
        case .hubTopApps:
            return LocalizedEntry("Top apps", zh: "常用应用", es: "Apps más usadas", fr: "Apps principales", de: "Top-Apps", it: "App più usate")
        case .hubRecent:
            return LocalizedEntry("Recent", zh: "最近记录", es: "Recientes", fr: "Récentes", de: "Zuletzt", it: "Recenti")

        // Notifications & Alerts
        case .copiedTitle:
            return LocalizedEntry("Copied", zh: "已复制", es: "Copiado", fr: "Copié", de: "Kopiert", it: "Copiato")
        case .copiedBody:
            return LocalizedEntry("Text copied to clipboard.", zh: "文本已复制到剪贴板。", es: "Texto copiado al portapapeles.", fr: "Texte copié dans le presse-papiers.", de: "Text in die Zwischenablage kopiert.", it: "Testo copiato negli appunti.")
        case .modelErrorTitle:
            return LocalizedEntry("Model error", zh: "模型错误", es: "Error del modelo", fr: "Erreur du modèle", de: "Modellfehler", it: "Errore modello")
        case .flowBusyTitle:
            return LocalizedEntry("Flow busy", zh: "Flow 正忙", es: "Flow ocupado", fr: "Flow occupé", de: "Flow beschäftigt", it: "Flow occupato")
        case .waitBeforeSwitchBody:
            return LocalizedEntry(
                "Wait for the current dictation to finish before switching models.",
                zh: "请等待当前听写完成后再切换模型。",
                es: "Espera a que termine el dictado actual antes de cambiar de modelo.",
                fr: "Attendez la fin de la dictée avant de changer de modèle.",
                de: "Warte, bis das aktuelle Diktat beendet ist, bevor du das Modell wechselst.",
                it: "Attendi la fine della dettatura prima di cambiare modello."
            )
        case .waitBeforeFreeMemBody:
            return LocalizedEntry(
                "Wait for the current dictation to finish before freeing memory.",
                zh: "请等待当前听写完成后再释放内存。",
                es: "Espera a que termine el dictado actual antes de liberar memoria.",
                fr: "Attendez la fin de la dictée avant de libérer la mémoire.",
                de: "Warte, bis das aktuelle Diktat beendet ist, bevor du Speicher freigibst.",
                it: "Attendi la fine della dettatura prima di liberare memoria."
            )
        case .modelInUseTitle:
            return LocalizedEntry("Model in use", zh: "模型正在使用中", es: "Modelo en uso", fr: "Modèle utilisé", de: "Modell in Verwendung", it: "Modello in uso")
        case .modelInUseBody:
            return LocalizedEntry(
                "Switch to another model before deleting this one.",
                zh: "请先切换到其他模型后再删除此模型。",
                es: "Cambia a otro modelo antes de eliminar este.",
                fr: "Passez à un autre modèle avant de supprimer celui-ci.",
                de: "Wechsle zuerst zu einem anderen Modell, bevor du dieses löschst.",
                it: "Passa a un altro modello prima di eliminare questo."
            )
        case .deleteFailedTitle:
            return LocalizedEntry("Delete failed", zh: "删除失败", es: "Error al eliminar", fr: "Échec de suppression", de: "Löschen fehlgeschlagen", it: "Eliminazione non riuscita")
        case .memoryFreedTitle:
            return LocalizedEntry("Memory freed", zh: "内存已释放", es: "Memoria liberada", fr: "Mémoire libérée", de: "Speicher freigegeben", it: "Memoria liberata")
        case .memoryFreedBody:
            return LocalizedEntry(
                "Models unloaded; they will reload on next dictation.",
                zh: "模型已卸载，下次听写时将自动重新加载。",
                es: "Modelos descargados; se recargarán en el próximo dictado.",
                fr: "Modèles déchargés ; ils seront rechargés à la prochaine dictée.",
                de: "Modelle entladen; sie werden beim nächsten Diktat neu geladen.",
                it: "Modelli scaricati; verranno ricaricati alla prossima dettatura."
            )
        case .audioUnavailableTitle:
            return LocalizedEntry("Audio unavailable", zh: "音频不可用", es: "Audio no disponible", fr: "Audio indisponible", de: "Audio nicht verfügbar", it: "Audio non disponibile")
        case .audioUnavailableBody:
            return LocalizedEntry(
                "Unable to open the last recording.",
                zh: "无法打开最近一条录音文件。",
                es: "No se pudo abrir la última grabación.",
                fr: "Impossible d'ouvrir le dernier enregistrement.",
                de: "Die letzte Aufnahme konnte nicht geöffnet werden.",
                it: "Impossibile aprire l'ultima registrazione."
            )
        case .fnKeyTitle:
            return LocalizedEntry("Fn Key", zh: "Fn 键设置", es: "Tecla Fn", fr: "Touche Fn", de: "Fn-Taste", it: "Tasto Fn")
        case .actionRequiredTitle:
            return LocalizedEntry("Flow: Action required", zh: "Flow: 需要授权", es: "Flow: Acción requerida", fr: "Flow : Action requise", de: "Flow: Aktion erforderlich", it: "Flow: Azione richiesta")
        case .actionRequiredPermissionsBody:
            return LocalizedEntry(
                "System Settings → Privacy & Security → enable Flow in Accessibility and Input Monitoring",
                zh: "系统设置 → 隐私与安全性 → 在“辅助功能”和“输入监听”中启用 Flow",
                es: "Ajustes del Sistema → Privacidad y seguridad → activa Flow en Accesibilidad y Monitorización de entrada",
                fr: "Réglages Système → Confidentialité et sécurité → activez Flow dans Accessibilité et Surveillance de l'entrée",
                de: "Systemeinstellungen → Datenschutz & Sicherheit → Flow unter „Bedienungshilfen“ und „Eingabeüberwachung“ aktivieren",
                it: "Impostazioni di Sistema → Privacy e Sicurezza → abilita Flow in Accessibilità e Monitoraggio Input"
            )
        case .resetCompleteTitle:
            return LocalizedEntry("Reset complete", zh: "重置完成", es: "Reinicio completado", fr: "Réinitialisation terminée", de: "Zurückgesetzt", it: "Reset completato")
        case .readySentence:
            return LocalizedEntry("Ready.", zh: "就绪。", es: "Listo.", fr: "Prêt.", de: "Bereit.", it: "Pronto.")
        case .modelLoadingTitle:
            return LocalizedEntry("Model loading", zh: "模型加载中", es: "Cargando modelo", fr: "Chargement du modèle", de: "Modell wird geladen", it: "Caricamento in corso")
        case .modelLoadingBody:
            return LocalizedEntry(
                "The speech model is still loading. Try again in a moment.",
                zh: "语音模型仍在加载中，请稍后再试。",
                es: "El modelo de voz sigue cargándose. Inténtalo en un momento.",
                fr: "Le modèle vocal est encore en chargement, réessayez dans un instant.",
                de: "Das Sprachmodell lädt noch. Versuche es gleich noch einmal.",
                it: "Il modello si sta caricando, riprova tra un attimo."
            )
        case .noVoiceTitle:
            return LocalizedEntry("No voice detected", zh: "未检测到人声", es: "No se detectó voz", fr: "Aucune voix détectée", de: "Keine Stimme erkannt", it: "Nessun audio vocale")
        case .noVoiceBody:
            return LocalizedEntry(
                "No speech heard; recording discarded.",
                zh: "未检测到语音输入，已丢弃本次录音。",
                es: "No se escuchó voz; grabación descartada.",
                fr: "Aucune voix entendue, enregistrement annulé.",
                de: "Keine Sprache erkannt, Aufnahme verworfen.",
                it: "Nessuna voce rilevata, registrazione scartata."
            )
        case .transcriptionErrorTitle:
            return LocalizedEntry("Transcription error", zh: "转写出错", es: "Error de transcripción", fr: "Erreur de transcription", de: "Transkriptionsfehler", it: "Errore di trascrizione")
        case .audioSavedInRecentSuffix:
            return LocalizedEntry(
                " Your audio is saved in Recent audio.",
                zh: " 音频已保存在“最近音频”中。",
                es: " El audio se guardó en Audios recientes.",
                fr: " L'audio est conservé dans Audio récent.",
                de: " Die Aufnahme wurde unter Letzte Aufnahmen gesichert.",
                it: " L'audio è conservato in Audio recenti."
            )
        case .audioNotSavedTitle:
            return LocalizedEntry("Audio not saved", zh: "音频未能保存", es: "Audio no guardado", fr: "Audio non enregistré", de: "Audio nicht gespeichert", it: "Audio non salvato")
        case .audioNotSavedBody:
            return LocalizedEntry(
                "Could not save recovery audio on this Mac. Transcription is continuing.",
                zh: "无法在此 Mac 上保存备份音频，但转写仍在继续。",
                es: "No se pudo guardar el audio en este Mac. La transcripción continúa.",
                fr: "Impossible de sauvegarder l'audio sur ce Mac. La transcription continue.",
                de: "Aufnahme konnte auf diesem Mac nicht gesichert werden. Transkription läuft weiter.",
                it: "Impossibile conservare l'audio sul Mac. La trascrizione continua."
            )
        case .emptyTranscriptionTitle:
            return LocalizedEntry("Empty transcription", zh: "转写结果为空", es: "Transcripción vacía", fr: "Transcription vide", de: "Leere Transkription", it: "Trascrizione vuota")
        case .emptyTranscriptionBody:
            return LocalizedEntry("No speech recognized.", zh: "未识别出有效内容。", es: "No se reconoció texto.", fr: "Aucun texte reconnu.", de: "Kein Text erkannt.", it: "Nessun testo riconosciuto.")
        case .emptyTranscriptionSavedBody:
            return LocalizedEntry(
                "No speech recognized. You can retranscribe the recording from Recent audio.",
                zh: "未识别出有效内容。你可以从“最近音频”重新转写。",
                es: "No se reconoció texto. Puedes retranscribirlo desde Audios recientes.",
                fr: "Aucun texte reconnu. Vous pouvez relancer la transcription depuis Audio récent.",
                de: "Kein Text erkannt. Du kannst die Aufnahme unter Letzte Aufnahmen neu transkribieren.",
                it: "Nessun testo riconosciuto. Puoi ritrascrivere l'audio da Audio recenti."
            )
        case .unreliableTranscriptionTitle:
            return LocalizedEntry("Unreliable transcription", zh: "识别结果不可靠", es: "Transcripción poco fiable", fr: "Transcription peu fiable", de: "Unzuverlässige Transkription", it: "Trascrizione non affidabile")
        case .unreliableTranscriptionBody:
            return LocalizedEntry("Recognition failed.", zh: "未能成功识别语音。", es: "No se pudo reconocer correctamente.", fr: "Échec de la reconnaissance.", de: "Erkennung fehlgeschlagen.", it: "Riconoscimento non riuscito.")
        case .unreliableTranscriptionSavedBody:
            return LocalizedEntry(
                "Recognition failed. Your audio is saved in Recent audio.",
                zh: "识别异常。录音已保存在“最近音频”中。",
                es: "No se pudo reconocer. El audio está guardado en Audios recientes.",
                fr: "Échec de la reconnaissance. L'audio est conservé dans Audio récent.",
                de: "Erkennung fehlgeschlagen. Die Aufnahme ist unter Letzte Aufnahmen gesichert.",
                it: "Riconoscimento non riuscito. L'audio è conservato in Audio recenti."
            )
        case .pasteUnconfirmedTitle:
            return LocalizedEntry("Paste not confirmed", zh: "未能确认粘贴结果", es: "Pegado no confirmado", fr: "Collage non confirmé", de: "Einfügen nicht bestätigt", it: "Incolla non confermato")
        case .pasteUnconfirmedBody:
            return LocalizedEntry(
                "Text kept on clipboard. Press ⌘V to paste.",
                zh: "文本已保留在剪贴板中，按 ⌘V 即可粘贴。",
                es: "Texto en el portapapeles, pulsa ⌘V para pegar.",
                fr: "Texte conservé dans le presse-papiers, appuyez sur ⌘V pour coller.",
                de: "Text in der Zwischenablage, mit ⌘V einfügen.",
                it: "Testo negli appunti, premi ⌘V per incollare."
            )
        case .audioRetranscribedTitle:
            return LocalizedEntry("Audio retranscribed", zh: "音频已重新转写", es: "Audio retranscrito", fr: "Audio retranscrit", de: "Aufnahme neu transkribiert", it: "Audio ritrascritto")
        case .audioRetranscribedBody:
            return LocalizedEntry(
                "Full text copied to clipboard and saved to history.",
                zh: "完整文本已复制到剪贴板并存入历史记录。",
                es: "Texto completo copiado al portapapeles y guardado en el historial.",
                fr: "Texte complet copié dans le presse-papiers et enregistré.",
                de: "Vollständiger Text in die Zwischenablage kopiert und im Verlauf gespeichert.",
                it: "Il testo completo è negli appunti e nella cronologia."
            )

        // Hotkey, Snippets, Microphone & Updates (v2.10.0)
        case .hotkeySection:
            return LocalizedEntry("Dictation key", zh: "听写快捷键", es: "Tecla de dictado", fr: "Touche de dictée", de: "Diktattaste", it: "Tasto dettatura")
        case .hotkeyFn:
            return LocalizedEntry("Fn", zh: "Fn", es: "Fn", fr: "Fn", de: "Fn", it: "Fn")
        case .hotkeyRightOption:
            return LocalizedEntry("Right ⌥", zh: "右 ⌥", es: "⌥ derecha", fr: "⌥ droite", de: "Rechte ⌥", it: "⌥ destra")
        case .hotkeyRightCommand:
            return LocalizedEntry("Right ⌘", zh: "右 ⌘", es: "⌘ derecha", fr: "⌘ droite", de: "Rechte ⌘", it: "⌘ destra")
        case .hotkeyRightControl:
            return LocalizedEntry("Right ⌃", zh: "右 ⌃", es: "⌃ derecha", fr: "⌃ droite", de: "Rechte ⌃", it: "⌃ destra")
        case .hintHotkeyShortcuts:
            return LocalizedEntry(
                "Hold {0} to dictate · Double-tap {0} for hands-free",
                zh: "按住 {0} 听写 · 双击 {0} 免提",
                es: "Mantén {0} para dictar · Doble toque {0} manos libres",
                fr: "Maintenir {0} : dicter · Double-tap {0} : mains libres",
                de: "{0} halten: diktieren · 2× {0}: Freihand",
                it: "{0} premuto = detta · doppio {0} = mani libere"
            )
        case .grantPermissionsSubtitleDynamic:
            return LocalizedEntry(
                "Flow only listens while you hold {0} and types locally into your active app.",
                zh: "Flow 仅在你按住 {0} 键时聆听，并在本地将文字输入到当前应用。",
                es: "Flow solo escucha mientras mantienes {0} y escribe en local en tu app activa.",
                fr: "Flow n'écoute que lorsque vous maintenez {0} et saisit le texte localement.",
                de: "Flow hört nur zu, solange du {0} gedrückt hältst, und fügt Text lokal ein.",
                it: "Flow ascolta solo mentre tieni premuto {0} e incolla localmente nell'app attiva."
            )
        case .inputMonitoringSubtitleDynamic:
            return LocalizedEntry(
                "Detects the global {0} hold / double-tap shortcut.",
                zh: "用于检测全局 {0} 长按和双击快捷键。",
                es: "Detecta mantener o pulsar dos veces {0}.",
                fr: "Détecte le raccourci global {0} (maintien / double appui).",
                de: "Erkennt den globalen {0}-Kurzbefehl (Halten / Doppeltippen).",
                it: "Rileva la scorciatoia globale di {0}."
            )
        case .tryFirstDictationSubtitleDynamic:
            return LocalizedEntry(
                "Click in the box below, hold {0} while speaking (or double-tap {0} for hands-free), then release.",
                zh: "点击下方文本框，按住 {0} 说话（或双击 {0} 开启免提模式），说完松开即可。",
                es: "Haz clic en el recuadro, mantén {0} mientras hablas (o doble toque {0} manos libres) y suelta.",
                fr: "Cliquez ci-dessous, maintenez {0} en parlant (ou double-tapez {0} en mains libres), puis relâchez.",
                de: "Klicke unten ins Feld, halte {0} beim Sprechen (oder 2× {0} für Freihand) und lass wieder los.",
                it: "Clicca nel riquadro qui sotto, tieni premuto {0} mentre parli (o doppio {0} per mani libere), poi rilascia."
            )
        case .snippetsButton:
            return LocalizedEntry("Snippets", zh: "短语模板", es: "Fragmentos", fr: "Raccourcis", de: "Bausteine", it: "Snippet")
        case .snippetsTitle:
            return LocalizedEntry("Text Snippets", zh: "文本短语模板", es: "Fragmentos de texto", fr: "Raccourcis texte", de: "Textbausteine", it: "Snippet di testo")
        case .snippetsMessage:
            return LocalizedEntry(
                "Say the trigger phrase (or \"snippet <name>\") to expand it (one per line: trigger = expanded text).",
                zh: "说出触发词（或“插入短语 <名称>”）即可自动展开（每行一条：触发词 = 完整文本）。",
                es: "Di la frase clave (o «insertar fragmento <nombre>») para expandirla (una por línea: clave = texto).",
                fr: "Dites l'expression (ou « raccourci <nom> ») pour l'insérer (une par ligne : clé = texte complet).",
                de: "Sprich das Kürzel (oder „Textbaustein <Name>“) zum Einfügen (eine pro Zeile: Kürzel = Volltext).",
                it: "Pronuncia la frase (o \"snippet <nome>\") per espanderla (una per riga: trigger = testo completo)."
            )
        case .snippetsUpdatedTitle:
            return LocalizedEntry("Snippets updated", zh: "短语模板已更新", es: "Fragmentos actualizados", fr: "Raccourcis mis à jour", de: "Bausteine aktualisiert", it: "Snippet aggiornati")
        case .snippetsUpdatedBody:
            return LocalizedEntry(
                "{0} snippets saved.",
                zh: "已保存 {0} 条短语模板。",
                es: "{0} fragmentos guardados.",
                fr: "{0} raccourcis enregistrés.",
                de: "{0} Textbausteine gespeichert.",
                it: "{0} snippet salvati."
            )
        case .microphoneSection:
            return LocalizedEntry("Microphone", zh: "麦克风输入", es: "Micrófono", fr: "Microphone", de: "Mikrofon", it: "Microfono")
        case .systemDefaultMic:
            return LocalizedEntry("System Default", zh: "系统默认", es: "Predeterminado", fr: "Par défaut", de: "Systemstandard", it: "Predefinito di sistema")
        case .switchDuckAudioTitle:
            return LocalizedEntry("Lower audio while dictating", zh: "听写时自动降低媒体音量", es: "Bajar volumen al dictar", fr: "Baisser le son pendant la dictée", de: "Audio beim Diktieren absenken", it: "Abbassa l'audio mentre detti")
        case .switchDuckAudioSubtitle:
            return LocalizedEntry("ducks music & video output during capture", zh: "录音期间自动调低播放声音，结束后恢复", es: "atenúa música o vídeos mientras hablas", fr: "baisse la musique/vidéo durant la capture", de: "regelt Musik & Videos leiser und stellt sie wieder her", it: "riduce musica/video durante l'ascolto e poi ripristina")
        case .updateAvailableBanner:
            return LocalizedEntry(
                "Flow v{0} available",
                zh: "发现新版本 Flow v{0}",
                es: "Flow v{0} disponible",
                fr: "Flow v{0} disponible",
                de: "Flow v{0} verfügbar",
                it: "Flow v{0} disponibile"
            )
        case .checkUpdatesButton:
            return LocalizedEntry("Check updates…", zh: "检查更新…", es: "Buscar actualizaciones…", fr: "Mises à jour…", de: "Nach Updates suchen…", it: "Cerca aggiornamenti…")
        case .upToDateTitle:
            return LocalizedEntry("Flow is up to date", zh: "Flow 已是最新版本", es: "Flow está actualizado", fr: "Flow est à jour", de: "Flow ist aktuell", it: "Flow è aggiornato")
        case .upToDateBody:
            return LocalizedEntry(
                "You are running the latest release (v{0}).",
                zh: "你当前使用的已是最新版本 (v{0})。",
                es: "Ya tienes la última versión (v{0}).",
                fr: "Vous utilisez déjà la dernière version (v{0}).",
                de: "Du verwendest bereits die neueste Version (v{0}).",
                it: "Stai già usando l'ultima versione (v{0})."
            )
        case .updateCheckFailedBody:
            return LocalizedEntry(
                "Could not reach GitHub Releases right now.",
                zh: "暂时无法连接到 GitHub Releases。",
                es: "No se pudo conectar con GitHub Releases ahora mismo.",
                fr: "Impossible de joindre GitHub Releases pour le moment.",
                de: "GitHub Releases ist derzeit nicht erreichbar.",
                it: "Impossibile contattare GitHub Releases in questo momento."
            )

        // Native GUI Redesign (v2.11.0)
        case .tabHome:
            return LocalizedEntry("Home", zh: "主页", es: "Inicio", fr: "Accueil", de: "Start", it: "Home")
        case .tabModels:
            return LocalizedEntry("Models", zh: "模型", es: "Modelos", fr: "Modèles", de: "Modelle", it: "Modelli")
        case .tabSettings:
            return LocalizedEntry("Settings", zh: "设置", es: "Ajustes", fr: "Réglages", de: "Einstellungen", it: "Impostazioni")
        case .settingsCardDictation:
            return LocalizedEntry("Dictation", zh: "听写与快捷键", es: "Dictado", fr: "Dictée", de: "Diktat", it: "Dettatura")
        case .settingsCardTextCommands:
            return LocalizedEntry("Text & Commands", zh: "文本与指令", es: "Texto y comandos", fr: "Texte et commandes", de: "Text & Befehle", it: "Testo e comandi")
        case .settingsCardSystem:
            return LocalizedEntry("System", zh: "系统与语言", es: "Sistema", fr: "Système", de: "System", it: "Sistema")
        case .stageClickToDictate:
            return LocalizedEntry("Click mic to dictate", zh: "点击麦克风听写", es: "Pulsa el micro para dictar", fr: "Cliquer pour dicter", de: "Klicken zum Diktieren", it: "Clicca il micro per dettare")
        case .stageClickToStop:
            return LocalizedEntry("Click stop or press hotkey to finish", zh: "点击停止或按快捷键结束", es: "Pulsa detener o tu atajo para terminar", fr: "Cliquez sur stop ou votre touche", de: "Klicke Stopp oder die Taste", it: "Clicca stop o ripremi il tasto")
        case .keycapHold:
            return LocalizedEntry("Hold", zh: "按住说话", es: "Mantener", fr: "Maintenir", de: "Halten", it: "Tieni")
        case .keycapHandsFree:
            return LocalizedEntry("Hands-free", zh: "双击免提", es: "Manos libres", fr: "Mains libres", de: "Freihand", it: "Mani libere")
        case .keycapCancel:
            return LocalizedEntry("Cancel", zh: "取消", es: "Cancelar", fr: "Annuler", de: "Abbruch", it: "Annulla")
        case .hudPositionSection:
            return LocalizedEntry("Floating HUD position", zh: "悬浮胶囊位置", es: "Posición del HUD", fr: "Position du HUD", de: "HUD-Position", it: "Posizione HUD")
        case .hudPositionBottomCenter:
            return LocalizedEntry("Bottom center", zh: "屏幕底部居中", es: "Abajo centrado", fr: "Bas centré", de: "Unten zentriert", it: "In basso al centro")
        case .hudPositionNearCursor:
            return LocalizedEntry("Near cursor", zh: "跟随光标附近", es: "Junto al cursor", fr: "Près du curseur", de: "Am Mauszeiger", it: "Vicino al cursore")
        case .hudPasted:
            return LocalizedEntry("Pasted", zh: "已粘贴", es: "Pegado", fr: "Collé", de: "Eingefügt", it: "Incollato")
        case .hudCopied:
            return LocalizedEntry("Copied", zh: "已复制", es: "Copiado", fr: "Copié", de: "Kopiert", it: "Copiato")
        case .badgeUltraFast:
            return LocalizedEntry("Fastest", zh: "极速轻量", es: "Ultrarrápido", fr: "Ultra rapide", de: "Ultraschnell", it: "Velocissimo")
        case .badgeBalanced:
            return LocalizedEntry("Balanced", zh: "均衡推荐", es: "Equilibrado", fr: "Équilibré", de: "Ausgewogen", it: "Equilibrato")
        case .badgeHighestAccuracy:
            return LocalizedEntry("Highest accuracy", zh: "最高精度", es: "Máxima precisión", fr: "Haute précision", de: "Höchste Präzision", it: "Massima precisione")
        case .badgeEnglishFast:
            return LocalizedEntry("English speed", zh: "英文极速", es: "Inglés rápido", fr: "Anglais rapide", de: "Englisch schnell", it: "Inglese rapido")
        case .badgeChinesePlus50:
            return LocalizedEntry("Chinese + 50 langs", zh: "中文及 50+ 语言", es: "Chino + 50 idiomas", fr: "Chinois + 50 langues", de: "Chinesisch + 50 Spr.", it: "Cinese + 50 lingue")
        case .badgeLocalMLX:
            return LocalizedEntry("Local runtime", zh: "本地自定义引擎", es: "Motor local", fr: "Moteur local", de: "Lokale Laufzeit", it: "Motore locale")
        case .vocabularyWindowTitle:
            return LocalizedEntry("Flow Vocabulary", zh: "Flow 词库与短语", es: "Vocabulario de Flow", fr: "Vocabulaire Flow", de: "Flow-Vokabular", it: "Vocabolario Flow")
        case .tabDictionary:
            return LocalizedEntry("Dictionary", zh: "词典", es: "Diccionario", fr: "Dictionnaire", de: "Wörterbuch", it: "Dizionario")
        case .tabAliases:
            return LocalizedEntry("Aliases", zh: "别名替换", es: "Alias", fr: "Alias", de: "Aliase", it: "Alias")
        case .tabSnippets:
            return LocalizedEntry("Snippets", zh: "短语模板", es: "Fragmentos", fr: "Raccourcis", de: "Bausteine", it: "Snippet")
        case .tabSuggestions:
            return LocalizedEntry("Suggestions", zh: "智能建议", es: "Sugerencias", fr: "Suggestions", de: "Vorschläge", it: "Suggerimenti")
        case .addButton:
            return LocalizedEntry("Add", zh: "添加", es: "Añadir", fr: "Ajouter", de: "Hinzufügen", it: "Aggiungi")
        case .doneButton:
            return LocalizedEntry("Done", zh: "完成", es: "Hecho", fr: "Terminé", de: "Fertig", it: "Fatto")
        case .editButton:
            return LocalizedEntry("Edit", zh: "编辑", es: "Editar", fr: "Modifier", de: "Bearbeiten", it: "Modifica")
        case .deleteButton:
            return LocalizedEntry("Delete", zh: "删除", es: "Eliminar", fr: "Supprimer", de: "Löschen", it: "Elimina")
        case .dictionaryPlaceholder:
            return LocalizedEntry("Word, brand, or proper name…", zh: "输入专有名词、品牌或人名…", es: "Palabra, marca o nombre propio…", fr: "Mot, marque ou nom propre…", de: "Wort, Marke oder Eigenname…", it: "Parola, brand o nome proprio…")
        case .aliasSpokenPlaceholder:
            return LocalizedEntry("Spoken form (e.g. air)", zh: "口语识别词 (例如 air)", es: "Forma hablada", fr: "Forme dictée", de: "Gesprochen", it: "Forma dettata")
        case .aliasTargetPlaceholder:
            return LocalizedEntry("Replaced text (e.g. AIR)", zh: "替换为 (例如 AIR)", es: "Texto final", fr: "Texte remplacé", de: "Ersetzen durch", it: "Testo finale")
        case .snippetTriggerPlaceholder:
            return LocalizedEntry("Trigger phrase…", zh: "短语触发词…", es: "Frase clave…", fr: "Expression clé…", de: "Kürzel…", it: "Parola trigger…")
        case .snippetExpansionPlaceholder:
            return LocalizedEntry("Expanded text…", zh: "展开后的完整文本…", es: "Texto expandido…", fr: "Texte développé…", de: "Volltext…", it: "Testo esteso…")
        case .emptyDictionaryHint:
            return LocalizedEntry("No dictionary words yet. Add names, brands, or technical terms.", zh: "暂无自定义词典，可添加人名、品牌或专业术语。", es: "Aún no hay palabras. Añade nombres, marcas o términos.", fr: "Aucun mot enregistré. Ajoutez noms, marques ou termes.", de: "Noch keine Einträge. Füge Namen oder Fachbegriffe hinzu.", it: "Nessun termine nel dizionario. Aggiungi nomi, brand o termini tecnici.")
        case .emptyAliasesHint:
            return LocalizedEntry("No aliases yet. Map misheard words to the exact spelling you want.", zh: "暂无别名规则，可将常见误听词自动替换为指定写法。", es: "Aún no hay alias configurados.", fr: "Aucun alias configuré.", de: "Noch keine Aliase eingerichtet.", it: "Nessun alias configurato.")
        case .emptySnippetsHint:
            return LocalizedEntry("No snippets yet. Say a trigger phrase to insert a reusable template.", zh: "暂无短语模板，说出触发词即可插入完整内容。", es: "Aún no hay fragmentos guardados.", fr: "Aucun raccourci texte enregistré.", de: "Noch keine Textbausteine vorhanden.", it: "Nessuno snippet salvato.")
        case .scanningSuggestions:
            return LocalizedEntry("Scanning recent transcripts…", zh: "正在分析最近听写记录…", es: "Analizando dictados recientes…", fr: "Analyse de l'historique récent…", de: "Durchsuche letzte Diktate…", it: "Analisi delle trascrizioni recenti…")
        case .rescanButton:
            return LocalizedEntry("Rescan", zh: "重新扫描", es: "Reescanear", fr: "Réanalyser", de: "Neu scannen", it: "Analizza di nuovo")
        case .addAllButton:
            return LocalizedEntry("Add all", zh: "全部添加", es: "Añadir todos", fr: "Tout ajouter", de: "Alle hinzufügen", it: "Aggiungi tutti")
        case .savedBadge:
            return LocalizedEntry("Saved", zh: "已保存", es: "Guardado", fr: "Enregistré", de: "Gespeichert", it: "Salvato")
        case .filterPlaceholder:
            return LocalizedEntry("Filter…", zh: "筛选…", es: "Filtrar…", fr: "Filtrer…", de: "Filtern…", it: "Filtra…")
        case .hubWindowTitle:
            return LocalizedEntry("Flow Hub", zh: "Flow 中心", es: "Flow Hub", fr: "Flow Hub", de: "Flow Hub", it: "Flow Hub")
        case .hubTabHistory:
            return LocalizedEntry("History", zh: "历史记录", es: "Historial", fr: "Historique", de: "Verlauf", it: "Cronologia")
        case .hubTabAudio:
            return LocalizedEntry("Recent Audio", zh: "最近录音", es: "Audio reciente", fr: "Audio récent", de: "Letzte Aufnahmen", it: "Audio recenti")
        case .hubActiveSnippets:
            return LocalizedEntry("Snippets", zh: "短语模板", es: "Fragmentos", fr: "Raccourcis", de: "Bausteine", it: "Snippet")
        case .hubRefresh:
            return LocalizedEntry("Refresh", zh: "刷新", es: "Actualizar", fr: "Actualiser", de: "Aktualisieren", it: "Aggiorna")
        case .hubNoAudioYet:
            return LocalizedEntry("No recent audio files stored yet.", zh: "暂无本地保留的录音文件。", es: "No hay grabaciones locales todavía.", fr: "Aucun enregistrement local disponible.", de: "Noch keine lokalen Aufnahmen gespeichert.", it: "Nessun file audio recente salvato.")
        case .hubPlay:
            return LocalizedEntry("Play", zh: "播放", es: "Reproducir", fr: "Lire", de: "Abspielen", it: "Riproduci")
        case .hubPause:
            return LocalizedEntry("Pause", zh: "暂停", es: "Pausar", fr: "Pause", de: "Pause", it: "Pausa")
        case .hubRevealInFinder:
            return LocalizedEntry("Show in Finder", zh: "在访达中显示", es: "Mostrar en Finder", fr: "Afficher dans le Finder", de: "Im Finder zeigen", it: "Mostra nel Finder")
        case .hubRetranscribe:
            return LocalizedEntry("Retranscribe", zh: "重新转写", es: "Retranscribir", fr: "Retranscrire", de: "Neu transkribieren", it: "Ritrascrivi")
        case .hubNoMatchingHistory:
            return LocalizedEntry("No dictations match this search.", zh: "没有匹配的听写记录。", es: "No hay dictados que coincidan.", fr: "Aucune dictée correspondante.", de: "Keine passenden Diktate gefunden.", it: "Nessuna dettatura trovata.")
        case .hubClearHistoryConfirm:
            return LocalizedEntry("Clear all saved dictations?", zh: "确认清空所有历史听写记录？", es: "¿Borrar todo el historial?", fr: "Effacer tout l'historique ?", de: "Gesamten Verlauf löschen?", it: "Cancellare tutta la cronologia?")

        // Flow v3.0 Features & Interactive Guide
        case .taglineCanary1b:
            return LocalizedEntry("1B encoder-decoder (beta) · Deep EU precision", zh: "1B 编码解码模型 (Beta) · 欧洲语言高精度", es: "Codificador-decodificador 1B (beta)", fr: "Encodeur-décodeur 1B (bêta)", de: "1B Encoder-Decoder (Beta)", it: "Encoder-decoder 1B (beta) · Alta precisione EU")
        case .badgeCanaryBeta:
            return LocalizedEntry("Canary Beta", zh: "Canary 测试版", es: "Canary Beta", fr: "Canary Bêta", de: "Canary Beta", it: "Canary Beta")
        case .aiBackendAppleChip:
            return LocalizedEntry("Apple AI", zh: "Apple 智能", es: "Apple AI", fr: "Apple AI", de: "Apple AI", it: "Apple AI")
        case .aiBackendAppleUnavailableChip:
            return LocalizedEntry("Apple AI (macOS 26+)", zh: "Apple 智能 (macOS 26+)", es: "Apple AI (macOS 26+)", fr: "Apple AI (macOS 26+)", de: "Apple AI (macOS 26+)", it: "Apple AI (macOS 26+)")
        case .aiBackendAppleDescription:
            return LocalizedEntry(
                "Apple FoundationModels resolves self-corrections and tailors tone offline; FullStop adds local punctuation.",
                zh: "Apple 本地大模型可在离线状态修正口误并整理语气；FullStop 仅快速补全标点。",
                es: "Apple FoundationModels corrige rectificaciones en local y adapta el tono; FullStop puntúa rápido.",
                fr: "Apple FoundationModels corrige les reprises hors ligne et adapte le ton ; FullStop ponctue rapidement.",
                de: "Apple FoundationModels korrigiert Versprecher offline; FullStop setzt lokal schnelle Satzzeichen.",
                it: "Apple FoundationModels corregge ripensamenti e forma offline; FullStop inserisce solo la punteggiatura."
            )
        case .promptHotkeySection:
            return LocalizedEntry("Prompt Mode key", zh: "提示词模式按键", es: "Tecla Modo Prompt", fr: "Touche Mode Prompt", de: "Prompt-Modus-Taste", it: "Tasto Modalità Prompt")
        case .promptHotkeyNone:
            return LocalizedEntry("Off", zh: "关闭", es: "No", fr: "Désactivé", de: "Aus", it: "Disattivo")
        case .switchVoiceCommandTitle:
            return LocalizedEntry("Voice Command Mode", zh: "语音编辑所选文本", es: "Modo Comando de Voz", fr: "Mode Commande Vocale", de: "Sprachbefehl auf Auswahl", it: "Comandi vocali su testo selezionato")
        case .switchVoiceCommandSubtitle:
            return LocalizedEntry("select text first, speak edit instruction to rewrite inline", zh: "先选中文字再说话，即可按指令就地改写或翻译", es: "selecciona texto y dicta una instrucción para reescribirlo", fr: "sélectionnez un texte puis dictez une retouche", de: "Text markieren und per Sprachbefehl direkt umschreiben", it: "seleziona del testo e dì cosa fare per riscriverlo" )
        case .switchSmartAppModesTitle:
            return LocalizedEntry("Smart app adaptation", zh: "按应用智能调整风格", es: "Adaptación por app", fr: "Adaptation par app", de: "App-spezifischer Stil", it: "Adattamento intelligente per app")
        case .switchSmartAppModesSubtitle:
            return LocalizedEntry("adapts cleanup tone for coding, AI, mail & chat apps", zh: "按编程、AI、邮件与聊天应用自动调整润色风格", es: "adapta el estilo de limpieza en apps de código, IA, correo y chat", fr: "adapte le style de nettoyage selon l'app (code, IA, mail, chat)", de: "passt den Stil für Code-, KI-, Mail- & Chat-Apps an", it: "adatta tono e stile per IDE, app AI, email e chat")
        case .promptModeCapabilitySubtitle:
            return LocalizedEntry("hold your Prompt key to polish speech into clear AI prompts", zh: "按住提示词按键，将口述整理为清晰的 AI 提示词", es: "mantén tu tecla Prompt para pulir el dictado en prompts claros", fr: "maintenez votre touche Prompt pour structurer vos requêtes IA", de: "halte deine Prompt-Taste gedrückt für klare KI-Prompts", it: "tieni premuto il tasto Prompt per trasformare il parlato in prompt chiari")
        case .switchPromptVoiceSendTitle:
            return LocalizedEntry("Send on \"send\" in Prompt Mode", zh: "提示词末尾说“发送”自动提交", es: "Enviar al decir \"envía\" en Prompt", fr: "Envoyer en disant « envoie »", de: "Mit „senden“ im Prompt-Modus abschicken", it: "Invia dicendo \"invia\" in Prompt Mode")
        case .switchPromptVoiceSendSubtitle:
            return LocalizedEntry("presses Return when finishing with send or submit", zh: "说完提示词末尾加上发送即可自动回车提交", es: "pulsa Intro si terminas con envía o send", fr: "appuie sur Entrée si vous terminez par envoie", de: "drückt Enter nach abschließendem „senden“", it: "preme Invio se termini la frase con invia o send")
        case .switchScreenContextTitle:
            return LocalizedEntry("Screen context awareness", zh: "屏幕上下文词库识别", es: "Contexto de pantalla", fr: "Contexte d'écran", de: "Bildschirmkontext", it: "Contesto schermo automatico")
        case .switchScreenContextSubtitle:
            return LocalizedEntry("reads active window title & symbols to fix spelling", zh: "自动读取窗口标题与代码符号以提高专有名词准确率", es: "lee título de ventana y símbolos para ortografía", fr: "lit le titre de fenêtre et symboles pour l'orthographe", de: "nutzt Fenstertitel & Symbole für exakte Schreibung", it: "usa titolo finestra e nomi visibili per evitare refusi")
        case .switchAutoLearnTitle:
            return LocalizedEntry("Self-learning dictionary", zh: "自动从手动修改中学习", es: "Diccionario autoaprendizaje", fr: "Apprentissage automatique", de: "Selbstlernendes Wörterbuch", it: "Dizionario auto-apprendimento")
        case .switchAutoLearnSubtitle:
            return LocalizedEntry("detects post-paste edits and suggests vocabulary fixes", zh: "观察粘贴后的手动修改并推荐加入别名", es: "detecta correcciones tras pegar y sugiere alias", fr: "repère vos corrections et propose des alias", de: "erkennt manuelle Korrekturen nach dem Einfügen", it: "osserva le tue correzioni e propone nuovi alias")
        case .switchAutoPromoteTitle:
            return LocalizedEntry("Auto-save repeated fixes (3x)", zh: "连续 3 次修改后自动保存别名", es: "Guardar alias tras 3 usos", fr: "Enregistrer après 3 corrections", de: "Nach 3× automatisch speichern", it: "Salva alias in automatico dopo 3 volte")
        case .switchAutoPromoteSubtitle:
            return LocalizedEntry("promotes repeated edits to Aliases automatically", zh: "同一修改重复出现 3 次即自动加入替换规则", es: "promueve correcciones repetidas a Alias", fr: "ajoute automatiquement aux Alias après 3 occurrences", de: "übernimmt wiederkehrende Korrekturen in Aliase", it: "aggiunge agli Alias le correzioni ripetute")
        case .switchSmartITNTitle:
            return LocalizedEntry("Format spoken numbers (EN)", zh: "英文口语数字格式化", es: "Números hablados (EN)", fr: "Nombres parlés (EN)", de: "Gesprochene Zahlen (EN)", it: "Numeri automatici (EN)")
        case .switchSmartITNSubtitle:
            return LocalizedEntry("converts English numbers, ordinals and prices", zh: "将英文数字、序数和金额转为标准书写格式", es: "convierte números y precios dictados en inglés", fr: "convertit nombres, ordinaux et devises en anglais", de: "wandelt englische Zahlen und Beträge um", it: "converte numeri e valute quando detti in inglese")
        case .switchNoiseSuppressionTitle:
            return LocalizedEntry("Neural noise cleanup (beta)", zh: "神经降噪与去混响 (Beta)", es: "Reducción de ruido neuronal", fr: "Débruitage neuronal (bêta)", de: "Neuronale Rauschunterdrückung", it: "Riduzione rumore neurale (beta)")
        case .switchNoiseSuppressionSubtitle:
            return LocalizedEntry("filters background noise via LocalVQE before ASR", zh: "使用本地 LocalVQE 预处理背景噪声", es: "limpia ruido ambiental antes de transcribir", fr: "filtre le bruit ambiant via LocalVQE", de: "filtert Hintergrundgeräusche per LocalVQE", it: "pulisce voce e riverbero con LocalVQE prima dell'ASR")
        case .switchAcousticBoostTitle:
            return LocalizedEntry("Acoustic vocabulary boosting", zh: "声学关键词增强", es: "Refuerzo acústico de vocabulario", fr: "Renforcement acoustique du lexique", de: "Akustischer Vokabular-Boost", it: "Boost acustico vocabolario")
        case .switchAcousticBoostSubtitle:
            return LocalizedEntry("uses optional 110M CTC rescoring for your dictionary", zh: "使用 CTC 声学重打分强化自定义词表命中率", es: "usa modelo CTC para reforzar tus palabras clave", fr: "utilise un modèle CTC pour vos termes clés", de: "nutzt optionales CTC-Rescoring für Fachbegriffe", it: "usa il modello CTC opzionale per i termini del dizionario")
        case .hudPromptMode:
            return LocalizedEntry("Prompt", zh: "提示词", es: "Prompt", fr: "Prompt", de: "Prompt", it: "Prompt")
        case .hudCommandMode:
            return LocalizedEntry("Command", zh: "指令改写", es: "Comando", fr: "Commande", de: "Befehl", it: "Comando")
        case .hudActionUndo:
            return LocalizedEntry("Undo", zh: "撤销", es: "Deshacer", fr: "Annuler", de: "Rückgängig", it: "Annulla")
        case .hudActionRaw:
            return LocalizedEntry("Raw", zh: "原文", es: "Sin formato", fr: "Brut", de: "Roh", it: "Grezzo")
        case .hudActionPolish:
            return LocalizedEntry("Polish", zh: "润色", es: "Pulir", fr: "Affiner", de: "Verfeinern", it: "Rifinisci")
        case .hudActionCopy:
            return LocalizedEntry("Copy", zh: "复制", es: "Copiar", fr: "Copier", de: "Kopieren", it: "Copia")
        case .hubTabMeetings:
            return LocalizedEntry("Meetings & Files", zh: "会议与音频文件", es: "Reuniones y archivos", fr: "Réunions et fichiers", de: "Meetings & Dateien", it: "Riunioni e file")
        case .meetingsDropBanner:
            return LocalizedEntry(
                "Drop .m4a, .wav, .mp3, .caf or .mp4 voice notes here or on the menu bar icon",
                zh: "将 .m4a / .wav / .mp3 / .mp4 语音拖放到此处或菜单栏图标上",
                es: "Arrastra notas de voz (.m4a, .wav, .mp3) aquí o sobre el icono de menú",
                fr: "Déposez vos notes vocales (.m4a, .wav, .mp3) ici ou sur l'icône menu",
                de: "Audiodateien (.m4a, .wav, .mp3) hierher oder auf das Menüsymbol ziehen",
                it: "Trascina qui o sull'icona nella barra menu file .m4a, .wav, .mp3 o note vocali"
            )
        case .meetingsRecordButton:
            return LocalizedEntry("Record Meeting", zh: "录制会议", es: "Grabar reunión", fr: "Enregistrer réunion", de: "Meeting aufnehmen", it: "Registra riunione")
        case .meetingsStopButton:
            return LocalizedEntry("Stop & Transcribe", zh: "停止并转写", es: "Detener y transcribir", fr: "Arrêter et transcrire", de: "Stoppen & transkribieren", it: "Ferma e trascrivi")
        case .meetingsSystemAudioChip:
            return LocalizedEntry("System Audio", zh: "系统声音", es: "Audio sistema", fr: "Audio système", de: "Systemaudio", it: "Audio sistema")
        case .meetingsImportButton:
            return LocalizedEntry("Import File…", zh: "导入音频…", es: "Importar archivo…", fr: "Importer fichier…", de: "Datei importieren…", it: "Importa file…")
        case .meetingsDiarizeChip:
            return LocalizedEntry("Speakers", zh: "区分说话人", es: "Hablantes", fr: "Locuteurs", de: "Sprecher", it: "Speaker")
        case .meetingsSummarizeChip:
            return LocalizedEntry("AI Summary", zh: "AI 纪要", es: "Resumen IA", fr: "Résumé IA", de: "KI-Zusammenfassung", it: "Riassunto AI")
        case .meetingsCopySummary:
            return LocalizedEntry("Copy Summary", zh: "复制纪要", es: "Copiar resumen", fr: "Copier résumé", de: "Zusammenfassung kopieren", it: "Copia riassunto")
        case .meetingsCopyTranscript:
            return LocalizedEntry("Copy Transcript", zh: "复制全文", es: "Copiar transcripción", fr: "Copier transcription", de: "Transkript kopieren", it: "Copia trascrizione")
        case .meetingsExportMarkdown:
            return LocalizedEntry("Export .md", zh: "导出 .md", es: "Exportar .md", fr: "Exporter .md", de: "Als .md sichern", it: "Esporta .md")
        case .meetingsEmptyHint:
            return LocalizedEntry(
                "No meetings or audio notes yet. Record a call offline or drop an audio file above.",
                zh: "暂无会议或音频转写记录。点击录制会议或将音频拖放到上方即可。",
                es: "Aún no hay reuniones ni archivos. Graba una llamada o arrastra un audio arriba.",
                fr: "Aucune réunion ni note vocale. Lancez un enregistrement ou déposez un fichier.",
                de: "Noch keine Meetings oder Dateien. Nimm ein Gespräch auf oder ziehe eine Datei hierher.",
                it: "Nessuna riunione o nota vocale. Avvia una registrazione o trascina un file audio qui sopra."
            )
        case .meetingsSourceMeeting:
            return LocalizedEntry("Meeting", zh: "会议录音", es: "Reunión", fr: "Réunion", de: "Meeting", it: "Riunione")
        case .meetingsSourceFile:
            return LocalizedEntry("Audio File", zh: "音频文件", es: "Archivo", fr: "Fichier", de: "Audiodatei", it: "File audio")
        case .meetingsTranscribingProgress:
            return LocalizedEntry("Transcribing audio ({0})…", zh: "正在处理音频 ({0})…", es: "Procesando audio ({0})…", fr: "Traitement audio ({0})…", de: "Verarbeite Audio ({0})…", it: "Elaborazione audio ({0})…")
        case .vocabLearnedSectionTitle:
            return LocalizedEntry("Learned from your edits", zh: "从你的手动修改中学到", es: "Aprendido de tus correcciones", fr: "Appris de vos retouches", de: "Aus deinen Korrekturen gelernt", it: "Imparato dalle tue modifiche")
        case .vocabPromoteAlias:
            return LocalizedEntry("Add Alias", zh: "添加别名", es: "Añadir alias", fr: "Ajouter alias", de: "Als Alias", it: "Crea alias")
        case .vocabAddWord:
            return LocalizedEntry("Add Word", zh: "加入词典", es: "Añadir palabra", fr: "Ajouter mot", de: "Ins Wörterbuch", it: "Aggiungi parola")
        case .installUpdateButton:
            return LocalizedEntry("Install", zh: "安装更新", es: "Instalar", fr: "Installer", de: "Installieren", it: "Installa")
        case .downloadingUpdateStatus:
            return LocalizedEntry("Downloading update…", zh: "正在下载更新…", es: "Descargando actualización…", fr: "Téléchargement…", de: "Update wird geladen…", it: "Download aggiornamento…")
        case .menuWhatsNew:
            return LocalizedEntry("What's New in Flow {0}…", zh: "Flow {0} 新功能介绍…", es: "Novedades en Flow {0}…", fr: "Nouveautés de Flow {0}…", de: "Neu in Flow {0}…", it: "Novità di Flow {0}…")
        case .menuSetupGuide:
            return LocalizedEntry("Setup & Shortcuts Guide…", zh: "引导设置与快捷键指南…", es: "Guía de inicio y atajos…", fr: "Guide d'installation et raccourcis…", de: "Einrichtung & Kurzbefehle…", it: "Configurazione e scorciatoie…")
        case .whatsNewLink:
            return LocalizedEntry("What's New…", zh: "新功能…", es: "Novedades…", fr: "Nouveautés…", de: "Neuheiten…", it: "Novità…")
        case .whatsNewWindowTitle:
            return LocalizedEntry("What's New in Flow {0}", zh: "Flow {0} 新特性", es: "Novedades de Flow {0}", fr: "Nouveautés de Flow {0}", de: "Neu in Flow {0}", it: "Novità di Flow {0}")
        case .guideStepWelcome:
            return LocalizedEntry("Tour", zh: "概览", es: "Tour", fr: "Aperçu", de: "Start", it: "Tour")
        case .guideStepShortcuts:
            return LocalizedEntry("Shortcuts", zh: "快捷键", es: "Atajos", fr: "Touches", de: "Tasten", it: "Tasti")
        case .guideStepIntelligence:
            return LocalizedEntry("Smart AI", zh: "智能", es: "IA", fr: "IA", de: "KI", it: "AI Locale")
        case .guideStepModelsAccess:
            return LocalizedEntry("Models", zh: "模型", es: "Modelos", fr: "Modèles", de: "Modelle", it: "Modelli")
        case .guideStepTryIt:
            return LocalizedEntry("Try It", zh: "体验", es: "Probar", fr: "Tester", de: "Test", it: "Prova")
        case .whatsNewTabOverview:
            return LocalizedEntry("What's New", zh: "更新亮点", es: "Novedades", fr: "Nouveautés", de: "Neuheiten", it: "Novità")
        case .whatsNewTabConfigure:
            return LocalizedEntry("Configure 3.0", zh: "快速配置 3.0", es: "Configurar 3.0", fr: "Configurer 3.0", de: "Einrichten 3.0", it: "Configura 3.0")
        case .whatsNewTabTry:
            return LocalizedEntry("Try It Live", zh: "即时测试", es: "Probar ahora", fr: "Tester en direct", de: "Live testen", it: "Prova subito")
        case .guideHeadline30:
            return LocalizedEntry("Flow 3.0", zh: "Flow 3.0", es: "Flow 3.0", fr: "Flow 3.0", de: "Flow 3.0", it: "Flow 3.0")
        case .whatsNewSubtitle:
            return LocalizedEntry(
                "On-device Apple Intelligence, voice commands on selected text, prompt mode, and offline meeting notes.",
                zh: "本地 Apple 智能润色、选中文字语音改写、结构化提示词模式与离线会议纪要。",
                es: "Apple Intelligence en local, comandos de voz sobre selección, modo prompt y actas de reunión sin conexión.",
                fr: "Apple Intelligence hors ligne, retouche vocale sur sélection, mode prompt et comptes rendus locaux.",
                de: "Lokale Apple Intelligence, Sprachbefehle auf markiertem Text, Prompt-Modus und Offline-Meeting-Notizen.",
                it: "Apple Intelligence sul Mac, comandi vocali sul testo selezionato, Prompt Mode e trascrizione riunioni offline."
            )
        case .welcomeSubtitle30:
            return LocalizedEntry(
                "Private, Apple Silicon voice dictation that cleans up self-corrections, edits text by voice, and transcribes meetings locally.",
                zh: "专为 Apple Silicon 打造的私密本地听写工具：自动修正口误、语音编辑文本，并支持离线会议转写。",
                es: "Dictado privado para Apple Silicon que pule rectificaciones, edita texto por voz y transcribe reuniones en local.",
                fr: "Dictée privée sur Apple Silicon : corrige les reprises, édite par la voix et transcrit vos réunions en local.",
                de: "Privates Diktat auf Apple Silicon: korrigiert Versprecher, bearbeitet per Sprache und transkribiert Meetings lokal.",
                it: "Dettatura privata su Apple Silicon: corregge i ripensamenti, modifica il testo a voce e trascrive riunioni offline."
            )
        case .guideShortcutTitle:
            return LocalizedEntry("Choose your dictation shortcut", zh: "选择听写快捷键", es: "Elige tu atajo de dictado", fr: "Choisissez votre raccourci", de: "Wähle deine Diktattaste", it: "Scegli la scorciatoia di dettatura")
        case .guideShortcutSubtitle:
            return LocalizedEntry(
                "Click a keycap below or press that modifier on your keyboard right now. Hold to dictate, double-tap for hands-free.",
                zh: "点击下方键帽，或直接在键盘上按对应修饰键。按住说话、双击免提。",
                es: "Haz clic en una tecla o púlsala ahora en tu teclado. Mantén para dictar, doble toque para manos libres.",
                fr: "Cliquez sur une touche ou appuyez dessus maintenant. Maintenir pour dicter, double appui pour mains libres.",
                de: "Klicke auf eine Taste oder drücke sie direkt auf der Tastatur. Halten zum Diktieren, 2× für Freihand.",
                it: "Clicca un tasto qui sotto o premilo ora sulla tastiera. Tieni premuto per dettare, doppio tocco per mani libere."
            )
        case .guidePressKeyToBind:
            return LocalizedEntry("Tip: press Fn, Right ⌥, Right ⌘ or Right ⌃ on your keyboard to select it live", zh: "提示：现在按下键盘上的 Fn、右 ⌥、右 ⌘ 或右 ⌃ 即可直接选中", es: "Consejo: pulsa Fn, ⌥ derecha, ⌘ derecha o ⌃ derecha ahora para seleccionarla", fr: "Astuce : appuyez sur Fn, ⌥ droite, ⌘ droite ou ⌃ droite pour la sélectionner", de: "Tipp: Drücke jetzt Fn, Rechte ⌥, Rechte ⌘ oder Rechte ⌃ zum Auswählen", it: "Consiglio: premi ora Fn, ⌥ destra, ⌘ destra o ⌃ destra sulla tastiera per selezionarlo")
        case .guidePromptShortcutTitle:
            return LocalizedEntry("Dedicated Prompt Mode shortcut (optional)", zh: "专用提示词模式按键（可选）", es: "Atajo para Modo Prompt (opcional)", fr: "Raccourci Mode Prompt (optionnel)", de: "Prompt-Modus-Taste (optional)", it: "Scorciatoia dedicata per Prompt Mode (opzionale)")
        case .guidePromptShortcutSubtitle:
            return LocalizedEntry(
                "Use a second modifier key to dictate structured prompts straight into ChatGPT, Codex, Cursor, or Xcode.",
                zh: "设置第二个按键，将口述想法直接整理成清晰提示词并粘贴到 AI 或编程工具。",
                es: "Usa una segunda tecla para dictar prompts estructurados directo a ChatGPT, Cursor o Xcode.",
                fr: "Une seconde touche pour dicter des prompts structurés directement vers l'IA ou le code.",
                de: "Zweite Taste für strukturierte Prompts direkt in KI- und Entwickler-Apps.",
                it: "Usa un secondo tasto per dettare prompt strutturati direttamente in ChatGPT, Antigravity, Cursor o Xcode."
            )
        case .guideHardwareTitle:
            return LocalizedEntry("Microphone & floating HUD", zh: "麦克风与悬浮胶囊", es: "Micrófono y cápsula flotante", fr: "Mikrofon & HUD flottant", de: "Mikrofon & HUD", it: "Microfono e HUD")
        case .guideIntelligenceTitle:
            return LocalizedEntry("On-device intelligence & smart behaviors", zh: "本地智能与自动增强", es: "Inteligencia local y ajustes", fr: "Intelligence locale et options", de: "Lokale Intelligenz & Optionen", it: "Intelligenza locale e automatismi")
        case .guideIntelligenceSubtitle:
            return LocalizedEntry(
                "All processing runs offline on your Mac. Customize how Flow cleans text, handles commands, and learns your terms.",
                zh: "所有处理均在 Mac 离线完成。自由开启润色、语音指令、屏幕上下文与自动学习词典。",
                es: "Todo funciona offline en tu Mac. Elige cómo Flow pule texto, ejecuta comandos y aprende tus palabras.",
                fr: "Tout tourne hors ligne sur votre Mac. Réglez le polissage, les commandes vocales et l'apprentissage.",
                de: "Alles läuft lokal auf deinem Mac. Steuere Feinschliff, Sprachbefehle und selbstlernendes Wörterbuch.",
                it: "Tutto resta offline sul Mac. Scegli come Flow rifinisce i testi, esegue comandi e impara i tuoi termini."
            )
        case .guideHowToUse:
            return LocalizedEntry("How to use", zh: "使用方式", es: "Cómo usarlo", fr: "Mode d'emploi", de: "So funktioniert's", it: "Come si usa")
        case .guideShowMeModeCleanup:
            return LocalizedEntry("Self-Correction Cleanup", zh: "口误纠错与润色", es: "Limpieza inteligente", fr: "Nettoyage intelligent", de: "Intelligente Bereinigung", it: "Rifinitura intelligente")
        case .guideShowMeModeCommand:
            return LocalizedEntry("Voice Command", zh: "语音编辑指令", es: "Comando de voz", fr: "Commande vocale", de: "Sprachbefehl", it: "Comandi vocali")
        case .guideShowMeModePrompt:
            return LocalizedEntry("Prompt Mode", zh: "提示词模式", es: "Modo Prompt", fr: "Mode Prompt", de: "Prompt-Modus", it: "Prompt Mode")
        case .guideShowMeModeMeetings:
            return LocalizedEntry("Meetings & Drop", zh: "会议与音频导入", es: "Reuniones y archivos", fr: "Réunions et fichiers", de: "Meetings & Audio-Drop", it: "Riunioni e file")
        case .guideBeforeLabel:
            return LocalizedEntry("Spoken", zh: "口述原话", es: "Dictado", fr: "Dicté", de: "Gesprochen", it: "Dettato")
        case .guideAfterLabel:
            return LocalizedEntry("Pasted by Flow", zh: "Flow 粘贴结果", es: "Resultado", fr: "Collé", de: "Eingefügt", it: "Risultato Flow")
        case .guideCommandSampleText:
            return LocalizedEntry(
                "Hey Marco, sorry I'm running 20 minutes late because the train stopped outside Florence. Let's move the call to 15:30 if that still works.",
                zh: "嗨 Marco，不好意思火车停在佛罗伦萨附近，我要晚 20 分钟。如果可以的话，我们把通话改到 15:30 吧。",
                es: "Hola Marco, perdona el retraso, el tren paró cerca de Florencia y llegaré 20 minutos tarde. Pasamos la llamada a las 15:30 si te va bien.",
                fr: "Salut Marco, désolé pour le retard, le train s'est arrêté près de Florence. On décale l'appel à 15h30 si ça te convient ?",
                de: "Hallo Marco, sorry für die Verspätung, der Zug steht vor Florenz. Lass uns das Gespräch auf 15:30 Uhr verschieben, falls es passt.",
                it: "Ciao Marco, scusa per il ritardo ma il treno si è fermato vicino a Firenze. Se per te va bene spostiamo la call alle 15:30."
            )
        case .guideCommandInstructionHint:
            return LocalizedEntry(
                "Select any text in the box, hold your hotkey, and say: \"Make this concise and formal\"",
                zh: "选中下方任意文字，按住听写键说：“改成简洁正式的语气”",
                es: "Selecciona texto arriba, mantén tu tecla y di: \"Hazlo más breve y formal\"",
                fr: "Sélectionnez le texte, maintenez la touche et dites : « Rends cela bref et formel »",
                de: "Markiere Text oben, halte die Taste und sag: „Kürzer und formeller“",
                it: "Seleziona il testo qui sotto, tieni premuto il tasto e dì: \"Rendilo breve e formale\""
            )
        case .guideOpenMeetingsHub:
            return LocalizedEntry("Open Meetings Hub", zh: "打开会议与音频中心", es: "Abrir Reuniones", fr: "Ouvrir Réunions", de: "Meetings-Hub öffnen", it: "Apri Hub Riunioni")
        case .guideFullSetupTour:
            return LocalizedEntry("Full Setup & Shortcuts", zh: "完整设置与快捷键", es: "Guía completa y atajos", fr: "Configuration complète", de: "Komplette Einrichtung", it: "Guida completa e tasti")
        case .guidePreFillCommandSample:
            return LocalizedEntry("Load Voice Command Sample", zh: "填入语音指令示例文本", es: "Cargar texto de prueba", fr: "Charger un texte d'essai", de: "Beispieltext laden", it: "Carica testo di prova")
        case .screenRecordingPermissionTitle:
            return LocalizedEntry("System Audio (Meetings)", zh: "系统音频（会议录制）", es: "Audio del sistema (Reuniones)", fr: "Audio système (Réunions)", de: "Systemaudio (Meetings)", it: "Audio di sistema (Riunioni)")
        case .screenRecordingPermissionSubtitle:
            return LocalizedEntry(
                "Optional: lets Flow capture remote voices during calls without virtual drivers.",
                zh: "可选：无需虚拟声卡即可在录制会议时收入对方声音。",
                es: "Opcional: permite grabar la voz de tus llamadas sin drivers extra.",
                fr: "Optionnel : permet de capter vos correspondants sans pilote virtuel.",
                de: "Optional: nimmt Gesprächspartner bei Calls ohne virtuellen Treiber auf.",
                it: "Opzionale: registra anche chi parla in call senza driver audio esterni."
            )
        case .guideCapabilityModelsDetail:
            return LocalizedEntry(
                "Parakeet Ultra and Canary CoreML on Apple Neural Engine",
                zh: "Parakeet Ultra 与 Canary CoreML 本地运行于 Apple 神经网络引擎",
                es: "Parakeet Ultra y Canary CoreML en el Apple Neural Engine",
                fr: "Parakeet Ultra et Canary CoreML sur Apple Neural Engine",
                de: "Parakeet Ultra und Canary CoreML auf der Apple Neural Engine",
                it: "Parakeet Ultra e Canary CoreML su Apple Neural Engine"
            )
        case .guideCapabilityHudDetail:
            return LocalizedEntry(
                "Interactive post-paste HUD pill keeps actions one click away",
                zh: "粘贴后悬浮操作胶囊让撤销、还原与润色一键可达",
                es: "La cápsula interactiva tras pegar deja cada acción a un clic",
                fr: "La pilule HUD interactive garde chaque action à portée de clic",
                de: "Das interaktive HUD hält Aktionen nach dem Einfügen griffbereit",
                it: "La pillola HUD interattiva tiene le azioni a un clic dopo l'incolla"
            )
        case .guideCapabilityCanaryTitle:
            return LocalizedEntry(
                "Canary 1B v2 & LocalVQE",
                zh: "Canary 1B v2 与 LocalVQE 降噪",
                es: "Canary 1B v2 y LocalVQE",
                fr: "Canary 1B v2 et LocalVQE",
                de: "Canary 1B v2 & LocalVQE",
                it: "Canary 1B v2 e LocalVQE"
            )
        case .guideCapabilityCanaryDetail:
            return LocalizedEntry(
                "Optional 1B encoder-decoder model plus neural noise suppression",
                zh: "可选 10 亿参数编码解码模型搭配神经降噪与词表增强",
                es: "Modelo opcional 1B encoder-decoder con supresión neuronal de ruido",
                fr: "Modèle 1B encoder-decoder optionnel avec réduction de bruit neuronale",
                de: "Optionales 1B-Modell plus neuronale Rauschunterdrückung",
                it: "Modello opzionale 1B encoder-decoder e riduzione rumore neurale"
            )
        case .guideCapabilityAutomationTitle:
            return LocalizedEntry(
                "Apple Shortcuts & FlowCLI",
                zh: "Apple 快捷指令与 FlowCLI",
                es: "Atajos de Apple y FlowCLI",
                fr: "Raccourcis Apple et FlowCLI",
                de: "Apple Kurzbefehle & FlowCLI",
                it: "Comandi Rapidi e FlowCLI"
            )
        case .guideCapabilityAutomationDetail:
            return LocalizedEntry(
                "Transcribe files, fetch last text, toggle dictation from Shortcuts or Terminal",
                zh: "在快捷指令或终端中转写音频、获取最近文本与启停听写",
                es: "Transcribe archivos, lee el último texto y dicta desde Atajos o Terminal",
                fr: "Transcrivez des fichiers, lisez le dernier texte et dictez depuis le Terminal",
                de: "Dateien transkribieren, letzten Text laden und Diktat im Terminal steuern",
                it: "Trascrivi file, leggi l'ultimo testo e attiva la dettatura da Comandi Rapidi o Terminale"
            )
        case .voiceCommandFailedTitle:
            return LocalizedEntry(
                "Voice command skipped",
                zh: "已跳过语音编辑指令",
                es: "Comando de voz omitido",
                fr: "Commande vocale ignorée",
                de: "Sprachbefehl übersprungen",
                it: "Comando vocale saltato"
            )
        case .voiceCommandFailedMessage:
            return LocalizedEntry(
                "Apple Intelligence could not rewrite the selection. Your text was left unchanged.",
                zh: "Apple 智能未能改写所选文本，原内容已完整保留。",
                es: "Apple Intelligence no pudo reescribir la selección. El texto sigue intacto.",
                fr: "Apple Intelligence n'a pas pu réécrire la sélection. Le texte reste inchangé.",
                de: "Apple Intelligence konnte die Auswahl nicht umschreiben. Text unverändert.",
                it: "Apple Intelligence non ha potuto riscrivere la selezione. Il testo è rimasto invariato."
            )
        }
    }
}

public extension FlowHotkey {
    func localizedLabel(in language: FlowAppLanguage = FlowLocalization.current) -> String {
        let key: FlowL10nKey
        switch self {
        case .fn: key = .hotkeyFn
        case .rightOption: key = .hotkeyRightOption
        case .rightCommand: key = .hotkeyRightCommand
        case .rightControl: key = .hotkeyRightControl
        }
        return FlowLocalization.string(key, language: language)
    }
}

public extension FlowOptionalHotkey {
    func localizedLabel(in language: FlowAppLanguage = FlowLocalization.current) -> String {
        guard let hotkey else {
            return FlowLocalization.string(.promptHotkeyNone, language: language)
        }
        return hotkey.localizedLabel(in: language)
    }
}

public extension FlowHUDPosition {
    func localizedLabel(in language: FlowAppLanguage = FlowLocalization.current) -> String {
        switch self {
        case .bottomCenter: return FlowLocalization.string(.hudPositionBottomCenter, language: language)
        case .nearCursor: return FlowLocalization.string(.hudPositionNearCursor, language: language)
        }
    }
}
