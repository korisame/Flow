import AVFoundation
import AppKit
import ApplicationServices
import CoreGraphics
import SwiftUI
import FlowCore

enum FlowGuideMode: Equatable, Sendable {
    case firstRun
    case whatsNew
}

/// Hosts the interactive graphical Setup Tour (new installs) and What's New Guide (v3.0 upgrades).
@MainActor
final class OnboardingWindowController: NSObject, NSWindowDelegate {
    private var window: NSWindow?
    private var activeMode: FlowGuideMode = .firstRun
    private var onComplete: ((FlowGuideMode) -> Void)?

    func show(model: FlowUIModel, mode: FlowGuideMode = .firstRun, onComplete: @escaping (FlowGuideMode) -> Void) {
        self.activeMode = mode
        self.onComplete = onComplete
        let title = Self.windowTitle(for: mode, language: model.activeLanguage)

        if let window {
            let hosting = NSHostingController(
                rootView: OnboardingView(model: model, mode: mode) { [weak self] finishedMode in
                    self?.finish(mode: finishedMode)
                }
            )
            window.contentViewController = hosting
            window.title = title
            window.setContentSize(NSSize(width: 740, height: 560))
            window.makeKeyAndOrderFront(nil)
            NSApp.activate(ignoringOtherApps: true)
            return
        }

        let content = OnboardingView(model: model, mode: mode) { [weak self] finishedMode in
            self?.finish(mode: finishedMode)
        }
        let hosting = NSHostingController(rootView: content)
        let win = NSWindow(contentViewController: hosting)
        win.title = title
        win.titlebarAppearsTransparent = true
        win.styleMask = [.titled, .closable, .fullSizeContentView]
        win.isMovableByWindowBackground = true
        win.setContentSize(NSSize(width: 740, height: 560))
        win.center()
        win.isReleasedWhenClosed = false
        win.delegate = self
        self.window = win

        win.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
    }

    func updateWindowTitle(language: FlowAppLanguage = FlowLocalization.current) {
        window?.title = Self.windowTitle(for: activeMode, language: language)
    }

    private static func windowTitle(for mode: FlowGuideMode, language: FlowAppLanguage) -> String {
        switch mode {
        case .firstRun: return L10n.s(.welcomeToFlow, lang: language)
        case .whatsNew: return L10n.f(.whatsNewWindowTitle, APP_VERSION, lang: language)
        }
    }

    private func finish(mode: FlowGuideMode) {
        let callback = onComplete
        onComplete = nil
        callback?(mode)
        window?.close()
    }

    func windowWillClose(_ notification: Notification) {
        let callback = onComplete
        onComplete = nil
        callback?(activeMode)
        window = nil
    }
}

struct OnboardingView: View {
    @Environment(\.colorScheme) private var scheme
    @Bindable var model: FlowUIModel
    let mode: FlowGuideMode
    let onFinish: (FlowGuideMode) -> Void

    @State private var step = 0
    @State private var selectedModel: FlowModelID
    @State private var showcaseMode = 0
    @State private var micGranted = AVCaptureDevice.authorizationStatus(for: .audio) == .authorized
    @State private var axGranted = AXIsProcessTrusted()
    @State private var screenAudioGranted = CGPreflightScreenCaptureAccess()
    @State private var scratchpadText = ""
    @State private var keyMonitor: Any? = nil
    @State private var internalMode: FlowGuideMode
    @FocusState private var isScratchpadFocused: Bool

    init(
        model: FlowUIModel,
        mode: FlowGuideMode = .firstRun,
        initialStep: Int = 0,
        onFinish: @escaping (FlowGuideMode) -> Void
    ) {
        self.model = model
        self.mode = mode
        self.onFinish = onFinish
        self._internalMode = State(initialValue: mode)
        self._step = State(initialValue: initialStep)
        self._selectedModel = State(initialValue: model.activeModelID ?? model.recommendedModelID)
    }

    private var lang: FlowAppLanguage { model.activeLanguage }
    private var maxStep: Int { internalMode == .firstRun ? 4 : 2 }

    private var ramGB: Int {
        Int(max(1, ProcessInfo.processInfo.physicalMemory / (1024 * 1024 * 1024)))
    }

    private var chipLabel: String {
        #if arch(arm64)
        return "Apple Silicon · \(ramGB) GB RAM"
        #else
        return "Intel Mac · \(ramGB) GB RAM"
        #endif
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            headerBar
            Divider().opacity(0.28)

            Group {
                if internalMode == .firstRun {
                    switch step {
                    case 0: welcomeTourStep
                    case 1: shortcutsAndHardwareStep
                    case 2: intelligenceStep
                    case 3: modelsAndAccessStep
                    default: testStep
                    }
                } else {
                    switch step {
                    case 0: whatsNewOverviewStep
                    case 1: whatsNewConfigureStep
                    default: testStep
                    }
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)

            Divider().opacity(0.28)
            footerBar
        }
        .padding(.top, 26)
        .padding(.horizontal, 24)
        .padding(.bottom, 20)
        .frame(width: 740, height: 560)
        .background(FlowBackdrop().ignoresSafeArea())
        .onAppear {
            model.refreshModels()
            model.refreshAudioDevices()
            refreshPermissions()
        }
        .onDisappear {
            stopModifierMonitor()
        }
        .task(id: "\(internalMode)-\(step)") {
            if step == 1 {
                startModifierMonitor()
            } else {
                stopModifierMonitor()
            }
            if step == maxStep {
                try? await Task.sleep(nanoseconds: 120_000_000)
                if !Task.isCancelled {
                    isScratchpadFocused = true
                }
            }
            if internalMode == .firstRun && step == 3 {
                while !Task.isCancelled {
                    refreshPermissions()
                    do { try await Task.sleep(nanoseconds: 1_000_000_000) }
                    catch { break }
                }
            }
        }
    }

    // MARK: - Header

    private var headerBar: some View {
        HStack(spacing: 12) {
            FlowMark(tint: FlowTheme.accent, active: model.state.isLive)
                .frame(width: 34, height: 34)

            VStack(alignment: .leading, spacing: 3) {
                Text(internalMode == .firstRun ? L10n.s(.welcomeToFlow, lang: lang) : L10n.f(.whatsNewWindowTitle, APP_VERSION, lang: lang))
                    .font(.system(size: 16, weight: .bold))
                HStack(spacing: 8) {
                    Text(chipLabel)
                        .font(.system(size: 10.5))
                        .foregroundStyle(.secondary)
                    languageMenu
                }
            }

            Spacer()

            HStack(spacing: 5) {
                if internalMode == .firstRun {
                    stepPill(0, label: L10n.s(.guideStepWelcome, lang: lang))
                    stepPill(1, label: L10n.s(.guideStepShortcuts, lang: lang))
                    stepPill(2, label: L10n.s(.guideStepIntelligence, lang: lang))
                    stepPill(3, label: L10n.s(.guideStepModelsAccess, lang: lang))
                    stepPill(4, label: L10n.s(.guideStepTryIt, lang: lang))
                } else {
                    stepPill(0, label: L10n.s(.whatsNewTabOverview, lang: lang))
                    stepPill(1, label: L10n.s(.whatsNewTabConfigure, lang: lang))
                    stepPill(2, label: L10n.s(.whatsNewTabTry, lang: lang))
                }
            }
        }
    }

    private var languageMenu: some View {
        Menu {
            Button {
                model.setUILanguage(FlowLocalization.systemPreference)
            } label: {
                if model.uiLanguagePreference == FlowLocalization.systemPreference {
                    Label(L10n.s(.languageAuto, lang: lang), systemImage: "checkmark")
                } else {
                    Text(L10n.s(.languageAuto, lang: lang))
                }
            }
            Divider()
            ForEach(FlowAppLanguage.allCases) { option in
                Button {
                    model.setUILanguage(option.rawValue)
                } label: {
                    if model.uiLanguagePreference == option.rawValue {
                        Label(option.nativeName, systemImage: "checkmark")
                    } else {
                        Text(option.nativeName)
                    }
                }
            }
        } label: {
            HStack(spacing: 3) {
                Image(systemName: "globe")
                Text(lang.nativeName)
                Image(systemName: "chevron.down")
                    .font(.system(size: 8, weight: .semibold))
            }
            .font(.system(size: 10, weight: .medium))
            .foregroundStyle(.secondary)
            .padding(.horizontal, 6.5)
            .padding(.vertical, 2.5)
            .background(Capsule().fill(FlowTheme.controlFill(for: scheme)))
        }
        .menuStyle(.borderlessButton)
        .fixedSize()
    }

    private func stepPill(_ index: Int, label: String) -> some View {
        let active = step == index
        let done = step > index
        return Button {
            if model.downloadingModelID == nil && !model.isSwitchingEngine {
                withAnimation(.snappy(duration: 0.18)) { step = index }
            }
        } label: {
            HStack(spacing: 4) {
                Text("\(index + 1)")
                    .font(.system(size: 9.5, weight: .bold, design: .rounded))
                Text(label)
                    .font(.system(size: 10, weight: active ? .semibold : .medium))
                    .lineLimit(1)
            }
            .fixedSize(horizontal: true, vertical: false)
            .padding(.horizontal, 7.5)
            .padding(.vertical, 4)
            .background(
                Capsule().fill(
                    done ? FlowTheme.ready.opacity(0.18)
                        : (active ? FlowTheme.accent.opacity(0.20) : FlowTheme.controlFill(for: scheme))
                )
            )
            .foregroundStyle(done ? FlowTheme.ready : (active ? FlowTheme.accent : .secondary))
        }
        .buttonStyle(.plain)
    }

    // MARK: - First Run Step 0: Welcome & Visual Tour

    private var welcomeTourStep: some View {
        HStack(alignment: .top, spacing: 22) {
            VStack(alignment: .leading, spacing: 14) {
                VStack(alignment: .leading, spacing: 6) {
                    Text(L10n.s(.guideHeadline30, lang: lang))
                        .font(.system(size: 26, weight: .bold))
                        .tracking(-0.5)
                    Text(L10n.s(.welcomeSubtitle30, lang: lang))
                        .font(.system(size: 12.5))
                        .foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                }

                VStack(alignment: .leading, spacing: 0) {
                    capabilityLine(
                        icon: "waveform",
                        tint: FlowTheme.accent,
                        title: L10n.s(.modelsSection, lang: lang),
                        detail: L10n.s(.guideCapabilityModelsDetail, lang: lang)
                    )
                    Divider().opacity(0.24)
                    capabilityLine(
                        icon: "sparkles",
                        tint: FlowTheme.ready,
                        title: L10n.s(.guideShowMeModeCleanup, lang: lang),
                        detail: L10n.s(.aiBackendAppleDescription, lang: lang)
                    )
                    Divider().opacity(0.24)
                    capabilityLine(
                        icon: "wand.and.stars",
                        tint: FlowTheme.commandAccent,
                        title: L10n.s(.switchVoiceCommandTitle, lang: lang),
                        detail: L10n.s(.switchVoiceCommandSubtitle, lang: lang)
                    )
                    Divider().opacity(0.24)
                    capabilityLine(
                        icon: "terminal.fill",
                        tint: FlowTheme.promptAccent,
                        title: L10n.s(.guideShowMeModePrompt, lang: lang),
                        detail: L10n.s(.promptModeCapabilitySubtitle, lang: lang)
                    )
                    Divider().opacity(0.24)
                    capabilityLine(
                        icon: "person.2.wave.2.fill",
                        tint: FlowTheme.accent,
                        title: L10n.s(.hubTabMeetings, lang: lang),
                        detail: L10n.s(.meetingsDropBanner, lang: lang)
                    )
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)

            interactiveShowcasePanel
                .frame(width: 315)
        }
    }

    // MARK: - What's New Page 0: Overview

    private var whatsNewOverviewStep: some View {
        VStack(alignment: .leading, spacing: 14) {
            VStack(alignment: .leading, spacing: 4) {
                Text(L10n.s(.guideHeadline30, lang: lang))
                    .font(.system(size: 24, weight: .bold))
                    .tracking(-0.4)
                Text(L10n.s(.whatsNewSubtitle, lang: lang))
                    .font(.system(size: 12))
                    .foregroundStyle(.secondary)
            }

            HStack(alignment: .top, spacing: 20) {
                interactiveShowcasePanel
                    .frame(width: 345)

                VStack(alignment: .leading, spacing: 0) {
                    capabilityLine(
                        icon: "hand.tap.fill",
                        tint: FlowTheme.ready,
                        title: "\(L10n.s(.hudActionUndo, lang: lang)) · \(L10n.s(.hudActionRaw, lang: lang)) · \(L10n.s(.hudActionPolish, lang: lang))",
                        detail: L10n.s(.guideCapabilityHudDetail, lang: lang)
                    )
                    Divider().opacity(0.24)
                    capabilityLine(
                        icon: "brain.head.profile",
                        tint: FlowTheme.accent,
                        title: L10n.s(.switchAutoLearnTitle, lang: lang),
                        detail: L10n.s(.switchAutoLearnSubtitle, lang: lang)
                    )
                    Divider().opacity(0.24)
                    capabilityLine(
                        icon: "macwindow.and.cursorarrow",
                        tint: FlowTheme.promptAccent,
                        title: L10n.s(.switchScreenContextTitle, lang: lang),
                        detail: L10n.s(.switchScreenContextSubtitle, lang: lang)
                    )
                    Divider().opacity(0.24)
                    capabilityLine(
                        icon: "number.square",
                        tint: FlowTheme.commandAccent,
                        title: L10n.s(.switchSmartITNTitle, lang: lang),
                        detail: L10n.s(.switchSmartITNSubtitle, lang: lang)
                    )
                    Divider().opacity(0.24)
                    capabilityLine(
                        icon: "cpu",
                        tint: FlowTheme.accent,
                        title: L10n.s(.guideCapabilityCanaryTitle, lang: lang),
                        detail: L10n.s(.guideCapabilityCanaryDetail, lang: lang)
                    )
                    Divider().opacity(0.24)
                    capabilityLine(
                        icon: "command.square",
                        tint: .secondary,
                        title: L10n.s(.guideCapabilityAutomationTitle, lang: lang),
                        detail: L10n.s(.guideCapabilityAutomationDetail, lang: lang)
                    )
                }
                .frame(maxWidth: .infinity, alignment: .leading)
            }
        }
    }

    // MARK: - Interactive Feature Showcase (Shared by Welcome & What's New)

    private var interactiveShowcasePanel: some View {
        let tabs: [(Int, String, Color, String)] = [
            (0, L10n.s(.guideShowMeModeCleanup, lang: lang), FlowTheme.ready, "sparkles"),
            (1, L10n.s(.guideShowMeModeCommand, lang: lang), FlowTheme.commandAccent, "wand.and.stars"),
            (2, L10n.s(.guideShowMeModePrompt, lang: lang), FlowTheme.promptAccent, "terminal.fill"),
            (3, L10n.s(.guideShowMeModeMeetings, lang: lang), FlowTheme.accent, "person.2.wave.2"),
        ]
        let activeTint = tabs[showcaseMode].2

        return VStack(alignment: .leading, spacing: 11) {
            FlowWrap(spacing: 5) {
                ForEach(tabs, id: \.0) { idx, label, color, icon in
                    let isSel = showcaseMode == idx
                    Button {
                        withAnimation(.snappy(duration: 0.18)) { showcaseMode = idx }
                    } label: {
                        HStack(spacing: 4) {
                            Image(systemName: icon).font(.system(size: 9.5, weight: .semibold))
                            Text(label).font(.system(size: 10, weight: isSel ? .semibold : .medium))
                        }
                        .padding(.horizontal, 8)
                        .padding(.vertical, 4.5)
                        .background(
                            Capsule().fill(isSel ? color.opacity(scheme == .dark ? 0.22 : 0.14) : FlowTheme.controlFill(for: scheme))
                        )
                        .overlay(
                            Capsule().strokeBorder(isSel ? color.opacity(0.55) : FlowTheme.controlStroke(for: scheme), lineWidth: 0.75)
                        )
                        .foregroundStyle(isSel ? color : .secondary)
                    }
                    .buttonStyle(.plain)
                }
            }

            VStack(alignment: .leading, spacing: 9) {
                showcaseCardContent(activeTint: activeTint)
            }
            .padding(14)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(
                RoundedRectangle(cornerRadius: 14, style: .continuous)
                    .fill(FlowTheme.cardFill(for: scheme))
                    .overlay(
                        RoundedRectangle(cornerRadius: 14, style: .continuous)
                            .strokeBorder(activeTint.opacity(0.32), lineWidth: 0.85)
                    )
            )
        }
    }

    @ViewBuilder
    private func showcaseCardContent(activeTint: Color) -> some View {
        let primaryKey = model.selectedHotkey.localizedLabel(in: lang)
        let promptKey = model.selectedPromptHotkey.hotkey?.localizedLabel(in: lang) ?? "Right ⌥"

        switch showcaseMode {
        case 0:
            HStack(spacing: 6) {
                Image(systemName: "waveform").foregroundStyle(activeTint)
                Waveform(level: 0.48, active: false, bars: 12, tint: activeTint, height: 14)
                    .frame(width: 56)
                Spacer()
                KeycapBadge(text: primaryKey)
            }
            beforeAfterBlock(
                before: lang == .it
                    ? "Allora sposta la call alle 14, anzi no alle 15 con Francesca"
                    : "So move the call to 2 PM, wait no 3 PM with Francesca",
                after: lang == .it
                    ? "Sposta la call alle 15 con Francesca."
                    : "Move the call to 3 PM with Francesca.",
                tint: activeTint
            )
            howToUseFooter(keys: [primaryKey, L10n.s(.keycapHold, lang: lang)], hint: L10n.s(.aiBackendAppleDescription, lang: lang))

        case 1:
            beforeAfterBlock(
                before: lang == .it
                    ? "[Selezionato] \"Ritardo di 20 minuti...\"  +  \"Traduci in inglese formale\""
                    : "[Selected] \"Running 20 mins late...\"  +  \"Translate to Italian\"",
                after: lang == .it
                    ? "I will be running about 20 minutes late. Could we move the meeting?"
                    : "Ritardo di circa 20 minuti. Possiamo spostare la riunione?",
                tint: activeTint
            )
            howToUseFooter(keys: ["Select", primaryKey], hint: L10n.s(.switchVoiceCommandSubtitle, lang: lang))

        case 2:
            beforeAfterBlock(
                before: lang == .it
                    ? "Guarda ModelCatalog punto swift e sistema canary"
                    : "Check ModelCatalog.swift and wire Canary v2 with tests",
                after: "- Inspect `ModelCatalog.swift`\n- Add `canary-1b-v2` CoreML pipeline\n- Run `swift test -j 2`",
                tint: activeTint
            )
            howToUseFooter(keys: [promptKey, "Xcode / ChatGPT"], hint: L10n.s(.guidePromptShortcutSubtitle, lang: lang))

        default:
            beforeAfterBlock(
                before: "standup-arezzo.m4a (18m · Mic + System Audio)",
                after: "Speaker 1: Confermiamo la consegna mercoledì.\nSpeaker 2: Perfetto, invio i dettagli.",
                tint: activeTint
            )
            howToUseFooter(keys: ["Drop", ".m4a / .wav"], hint: L10n.s(.meetingsDropBanner, lang: lang))
        }
    }

    private func beforeAfterBlock(before: String, after: String, tint: Color) -> some View {
        VStack(alignment: .leading, spacing: 7) {
            VStack(alignment: .leading, spacing: 2) {
                Text(L10n.s(.guideBeforeLabel, lang: lang))
                    .font(.system(size: 9.5, weight: .semibold))
                    .foregroundStyle(.secondary)
                Text(before)
                    .font(.system(size: 11.5))
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            Divider().opacity(0.28)
            VStack(alignment: .leading, spacing: 2) {
                Text(L10n.s(.guideAfterLabel, lang: lang))
                    .font(.system(size: 9.5, weight: .semibold))
                    .foregroundStyle(tint)
                Text(after)
                    .font(.system(size: 12, weight: .medium))
                    .foregroundStyle(.primary)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
    }

    private func howToUseFooter(keys: [String], hint: String) -> some View {
        VStack(alignment: .leading, spacing: 5) {
            HStack(spacing: 5) {
                Text(L10n.s(.guideHowToUse, lang: lang))
                    .font(.system(size: 9.5, weight: .semibold))
                    .foregroundStyle(.secondary)
                ForEach(keys, id: \.self) { k in KeycapBadge(text: k) }
            }
            Text(hint)
                .font(.system(size: 10.5))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
        .padding(.top, 2)
    }

    private func capabilityLine(icon: String, tint: Color, title: String, detail: String) -> some View {
        HStack(alignment: .top, spacing: 10) {
            Image(systemName: icon)
                .font(.system(size: 12.5, weight: .semibold))
                .foregroundStyle(tint)
                .frame(width: 22, height: 22)
                .padding(.top, 1)
            VStack(alignment: .leading, spacing: 1.5) {
                Text(title)
                    .font(.system(size: 12, weight: .semibold))
                Text(detail)
                    .font(.system(size: 10.5))
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            Spacer(minLength: 0)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(.vertical, 8)
    }

    // MARK: - First Run Step 1: Shortcuts, Prompt Key & Hardware

    private var shortcutsAndHardwareStep: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                VStack(alignment: .leading, spacing: 4) {
                    Text(L10n.s(.guideShortcutTitle, lang: lang))
                        .font(.system(size: 15, weight: .bold))
                    Text(L10n.s(.guideShortcutSubtitle, lang: lang))
                        .font(.system(size: 11.5))
                        .foregroundStyle(.secondary)
                }

                HStack(spacing: 10) {
                    ForEach(FlowHotkey.allCases) { key in
                        LargeKeycapSelectorButton(
                            symbolText: keycapSymbol(for: key),
                            labelText: key.localizedLabel(in: lang),
                            selected: model.selectedHotkey == key,
                            accent: FlowTheme.accent
                        ) {
                            model.setHotkey(key)
                        }
                    }
                }

                HStack(spacing: 6) {
                    Image(systemName: "keyboard")
                        .font(.system(size: 10.5))
                        .foregroundStyle(FlowTheme.accent)
                    Text(L10n.s(.guidePressKeyToBind, lang: lang))
                        .font(.system(size: 10.5))
                        .foregroundStyle(.secondary)
                }

                Divider().opacity(0.28)

                VStack(alignment: .leading, spacing: 7) {
                    Text(L10n.s(.guidePromptShortcutTitle, lang: lang))
                        .font(.system(size: 13, weight: .semibold))
                    Text(L10n.s(.guidePromptShortcutSubtitle, lang: lang))
                        .font(.system(size: 11))
                        .foregroundStyle(.secondary)

                    HStack(spacing: 8) {
                        ForEach(FlowOptionalHotkey.allCases) { opt in
                            let conflictsPrimary = opt.hotkey == model.selectedHotkey
                            LargeKeycapSelectorButton(
                                symbolText: opt.hotkey.map { keycapSymbol(for: $0) } ?? "×",
                                labelText: opt.localizedLabel(in: lang),
                                selected: model.selectedPromptHotkey == opt,
                                disabled: conflictsPrimary,
                                accent: FlowTheme.promptAccent
                            ) {
                                model.setPromptHotkey(opt)
                            }
                        }
                    }
                }

                Divider().opacity(0.28)

                hardwareAndHUDControls
            }
            .padding(.trailing, 4)
        }
    }

    // MARK: - First Run Step 2 / What's New Page 1: Intelligence & Configuration

    private var intelligenceStep: some View {
        VStack(alignment: .leading, spacing: 12) {
            VStack(alignment: .leading, spacing: 4) {
                Text(L10n.s(.guideIntelligenceTitle, lang: lang))
                    .font(.system(size: 15, weight: .bold))
                Text(L10n.s(.guideIntelligenceSubtitle, lang: lang))
                    .font(.system(size: 11.5))
                    .foregroundStyle(.secondary)
            }

            aiEnginePickerBar

            ScrollView {
                VStack(spacing: 0) {
                    guideSwitchRow("voice_command_mode", title: .switchVoiceCommandTitle, subtitle: .switchVoiceCommandSubtitle)
                    Divider().opacity(0.24)
                    guideSwitchRow("smart_app_modes", title: .switchSmartAppModesTitle, subtitle: .switchSmartAppModesSubtitle)
                    Divider().opacity(0.24)
                    guideSwitchRow("screen_context_grounding", title: .switchScreenContextTitle, subtitle: .switchScreenContextSubtitle)
                    Divider().opacity(0.24)
                    guideSwitchRow("auto_learn_dictionary", title: .switchAutoLearnTitle, subtitle: .switchAutoLearnSubtitle)
                    Divider().opacity(0.24)
                    guideSwitchRow("smart_itn", title: .switchSmartITNTitle, subtitle: .switchSmartITNSubtitle)
                    Divider().opacity(0.24)
                    guideSwitchRow("prompt_voice_send", title: .switchPromptVoiceSendTitle, subtitle: .switchPromptVoiceSendSubtitle)
                    Divider().opacity(0.24)
                    guideSwitchRow("duck_audio_while_recording", title: .switchDuckAudioTitle, subtitle: .switchDuckAudioSubtitle)
                }
                .padding(.horizontal, 12)
                .padding(.vertical, 6)
                .background(cardSurface)
            }
        }
    }

    private var whatsNewConfigureStep: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 11) {
                VStack(alignment: .leading, spacing: 3) {
                    Text(L10n.s(.guideIntelligenceTitle, lang: lang))
                        .font(.system(size: 15, weight: .bold))
                    Text(L10n.s(.guideIntelligenceSubtitle, lang: lang))
                        .font(.system(size: 11.5))
                        .foregroundStyle(.secondary)
                }

                aiEnginePickerBar

                VStack(alignment: .leading, spacing: 6) {
                    Text(L10n.s(.guideShortcutTitle, lang: lang))
                        .font(.system(size: 12.5, weight: .semibold))
                    HStack(spacing: 10) {
                        ForEach(FlowHotkey.allCases) { key in
                            LargeKeycapSelectorButton(
                                symbolText: keycapSymbol(for: key),
                                labelText: key.localizedLabel(in: lang),
                                selected: model.selectedHotkey == key,
                                accent: FlowTheme.accent
                            ) {
                                model.setHotkey(key)
                            }
                        }
                    }
                    HStack(spacing: 6) {
                        Image(systemName: "keyboard")
                            .font(.system(size: 10.5))
                            .foregroundStyle(FlowTheme.accent)
                        Text(L10n.s(.guidePressKeyToBind, lang: lang))
                            .font(.system(size: 10.5))
                            .foregroundStyle(.secondary)
                    }
                }

                VStack(alignment: .leading, spacing: 6) {
                    Text(L10n.s(.guidePromptShortcutTitle, lang: lang))
                        .font(.system(size: 12.5, weight: .semibold))
                    HStack(spacing: 8) {
                        ForEach(FlowOptionalHotkey.allCases) { opt in
                            let conflictsPrimary = opt.hotkey == model.selectedHotkey
                            LargeKeycapSelectorButton(
                                symbolText: opt.hotkey.map { keycapSymbol(for: $0) } ?? "×",
                                labelText: opt.localizedLabel(in: lang),
                                selected: model.selectedPromptHotkey == opt,
                                disabled: conflictsPrimary,
                                accent: FlowTheme.promptAccent
                            ) {
                                model.setPromptHotkey(opt)
                            }
                        }
                    }
                }

                VStack(spacing: 0) {
                    guideSwitchRow("voice_command_mode", title: .switchVoiceCommandTitle, subtitle: .switchVoiceCommandSubtitle)
                    Divider().opacity(0.24)
                    guideSwitchRow("smart_app_modes", title: .switchSmartAppModesTitle, subtitle: .switchSmartAppModesSubtitle)
                    Divider().opacity(0.24)
                    guideSwitchRow("screen_context_grounding", title: .switchScreenContextTitle, subtitle: .switchScreenContextSubtitle)
                    Divider().opacity(0.24)
                    guideSwitchRow("auto_learn_dictionary", title: .switchAutoLearnTitle, subtitle: .switchAutoLearnSubtitle)
                    Divider().opacity(0.24)
                    guideSwitchRow("smart_itn", title: .switchSmartITNTitle, subtitle: .switchSmartITNSubtitle)
                    Divider().opacity(0.24)
                    guideSwitchRow("prompt_voice_send", title: .switchPromptVoiceSendTitle, subtitle: .switchPromptVoiceSendSubtitle)
                }
                .padding(.horizontal, 12)
                .padding(.vertical, 6)
                .background(cardSurface)
            }
            .padding(.trailing, 4)
        }
    }

    private var aiEnginePickerBar: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 7) {
                Chip(
                    label: L10n.s(.punctuationNoneChip, lang: lang),
                    selected: model.aiBackend == "none"
                ) { model.setBackend("none") }

                Chip(
                    label: L10n.s(.punctuationLocalChip, lang: lang),
                    selected: model.aiBackend == "local"
                ) { model.setBackend("local") }

                Button {
                    if model.appleIntelligenceAvailable {
                        model.setBackend("apple")
                    }
                } label: {
                    HStack(spacing: 5) {
                        Image(systemName: "sparkles")
                            .font(.system(size: 10, weight: .semibold))
                        Text(
                            model.appleIntelligenceAvailable
                                ? L10n.s(.aiBackendAppleChip, lang: lang)
                                : L10n.s(.aiBackendAppleUnavailableChip, lang: lang)
                        )
                        .font(.system(size: 10.5, weight: model.aiBackend == "apple" ? .semibold : .regular))
                        if model.appleIntelligenceAvailable {
                            Text(L10n.s(.recommended, lang: lang))
                                .font(.system(size: 9, weight: .semibold))
                                .padding(.horizontal, 5.5)
                                .padding(.vertical, 1.5)
                                .background(Capsule().fill(FlowTheme.ready.opacity(scheme == .dark ? 0.22 : 0.14)))
                                .foregroundStyle(FlowTheme.ready)
                        }
                    }
                    .padding(.horizontal, 9.5)
                    .padding(.vertical, 4)
                    .background(
                        Capsule().fill(
                            model.aiBackend == "apple"
                                ? FlowTheme.ready.opacity(scheme == .dark ? 0.22 : 0.16)
                                : FlowTheme.controlFill(for: scheme)
                        )
                    )
                    .overlay(
                        Capsule().strokeBorder(
                            model.aiBackend == "apple"
                                ? FlowTheme.ready.opacity(0.60)
                                : FlowTheme.controlStroke(for: scheme),
                            lineWidth: 0.75
                        )
                    )
                    .foregroundStyle(model.aiBackend == "apple" ? FlowTheme.ready : (model.appleIntelligenceAvailable ? Color.primary : Color.secondary.opacity(0.5)))
                }
                .buttonStyle(.plain)
                .disabled(!model.appleIntelligenceAvailable)
            }

            Text(L10n.s(.aiBackendAppleDescription, lang: lang))
                .font(.system(size: 10.5))
                .foregroundStyle(.secondary)
        }
    }

    private func guideSwitchRow(_ key: String, title: FlowL10nKey, subtitle: FlowL10nKey) -> some View {
        let def = FlowPanelView.switchDefinitions.first(where: { $0.key == key })?.defaultValue ?? false
        return SwitchRow(
            title: L10n.s(title, lang: lang),
            subtitle: L10n.s(subtitle, lang: lang),
            isOn: model.flag(key, default: def)
        ) {
            model.toggle(key)
        }
        .padding(.vertical, 7)
    }

    // MARK: - First Run Step 3: Models + Permissions

    private var modelsAndAccessStep: some View {
        HStack(alignment: .top, spacing: 18) {
            VStack(alignment: .leading, spacing: 8) {
                Text(L10n.s(.chooseOfflineModel, lang: lang))
                    .font(.system(size: 14, weight: .semibold))
                Text(L10n.s(.onboardingModelSubtitle, lang: lang))
                    .font(.system(size: 10.5))
                    .foregroundStyle(.secondary)

                ScrollView {
                    VStack(spacing: 6) {
                        ForEach(model.models) { desc in
                            let isSelected = selectedModel == desc.id
                            let isDownloaded = model.downloadedModels.contains(desc.id)
                            let isRecommended = model.recommendedModelID == desc.id

                            Button {
                                selectedModel = desc.id
                            } label: {
                                HStack(spacing: 9) {
                                    Image(systemName: isSelected ? "largecircle.fill.circle" : "circle")
                                        .font(.system(size: 13))
                                        .foregroundStyle(isSelected ? FlowTheme.accent : .secondary)

                                    VStack(alignment: .leading, spacing: 1.5) {
                                        HStack(spacing: 5) {
                                            Text(L10n.localizedModelName(for: desc, lang: lang))
                                                .font(.system(size: 11.5, weight: .semibold))
                                            if isRecommended {
                                                Text(L10n.s(.recommended, lang: lang))
                                                    .font(.system(size: 8.5, weight: .semibold))
                                                    .padding(.horizontal, 5)
                                                    .padding(.vertical, 1)
                                                    .background(Capsule().fill(FlowTheme.accent.opacity(0.18)))
                                                    .foregroundStyle(FlowTheme.accent)
                                            }
                                        }
                                        Text("\(L10n.localizedBadge(for: desc.id, lang: lang)) · \(L10n.localizedLanguages(for: desc.id, lang: lang))")
                                            .font(.system(size: 9.5))
                                            .foregroundStyle(.secondary)
                                    }

                                    Spacer()

                                    if isDownloaded {
                                        Text(L10n.s(.ready, lang: lang))
                                            .font(.system(size: 9.5, weight: .semibold))
                                            .foregroundStyle(FlowTheme.ready)
                                    } else if desc.approxDownloadMB > 0 {
                                        Text("~\(desc.approxDownloadMB) MB")
                                            .font(.system(size: 10, weight: .medium, design: .rounded))
                                            .foregroundStyle(.secondary)
                                    }
                                }
                                .padding(8.5)
                                .background(
                                    RoundedRectangle(cornerRadius: 10, style: .continuous)
                                        .fill(isSelected ? FlowTheme.accent.opacity(scheme == .dark ? 0.13 : 0.09) : FlowTheme.cardFill(for: scheme))
                                        .overlay(
                                            RoundedRectangle(cornerRadius: 10, style: .continuous)
                                                .strokeBorder(isSelected ? FlowTheme.accent.opacity(0.45) : FlowTheme.cardStroke(for: scheme), lineWidth: 0.75)
                                        )
                                )
                                .contentShape(Rectangle())
                            }
                            .buttonStyle(.plain)
                            .disabled(model.downloadingModelID != nil || model.isSwitchingEngine)
                        }
                    }
                }

                if let downloading = model.downloadingModelID {
                    VStack(alignment: .leading, spacing: 3) {
                        HStack {
                            Text(L10n.formatDownloadPhase(model.downloadPhase, lang: lang))
                                .font(.system(size: 10.5, weight: .medium))
                            Spacer()
                            Text("\(Int((model.downloadProgress * 100).rounded()))%")
                                .font(.system(size: 10.5, weight: .semibold, design: .rounded))
                                .monospacedDigit()
                        }
                        ProgressView(value: min(max(model.downloadProgress, 0.02), 1.0))
                            .progressViewStyle(.linear)
                            .tint(FlowTheme.accent)
                        Text(L10n.f(.preparingForANE, downloading.rawValue, lang: lang))
                            .font(.system(size: 9))
                            .foregroundStyle(.tertiary)
                    }
                } else if let err = model.downloadError {
                    Text(err).font(.system(size: 10)).foregroundStyle(FlowTheme.warn)
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)

            VStack(alignment: .leading, spacing: 8) {
                let hotkeyLabel = model.selectedHotkey.localizedLabel(in: lang)
                Text(L10n.s(.grantPermissionsTitle, lang: lang))
                    .font(.system(size: 14, weight: .semibold))
                Text(L10n.f(.grantPermissionsSubtitleDynamic, hotkeyLabel, lang: lang))
                    .font(.system(size: 10.5))
                    .foregroundStyle(.secondary)

                permissionRow(
                    icon: "mic.fill",
                    title: L10n.s(.microphone, lang: lang),
                    subtitle: L10n.s(.microphoneSubtitle, lang: lang),
                    granted: micGranted,
                    buttonTitle: L10n.s(.allow, lang: lang)
                ) {
                    let status = AVCaptureDevice.authorizationStatus(for: .audio)
                    if status == .notDetermined {
                        AVCaptureDevice.requestAccess(for: .audio) { granted in
                            Task { @MainActor in self.micGranted = granted }
                        }
                    } else {
                        NSWorkspace.shared.open(URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone")!)
                    }
                }

                permissionRow(
                    icon: "hand.raised.fill",
                    title: L10n.s(.accessibility, lang: lang),
                    subtitle: L10n.s(.accessibilitySubtitle, lang: lang),
                    granted: axGranted,
                    buttonTitle: L10n.s(.openSettings, lang: lang)
                ) {
                    NSWorkspace.shared.open(URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility")!)
                }

                permissionRow(
                    icon: "keyboard",
                    title: L10n.s(.inputMonitoring, lang: lang),
                    subtitle: L10n.f(.inputMonitoringSubtitleDynamic, hotkeyLabel, lang: lang),
                    granted: model.isInputHookEnabled,
                    buttonTitle: L10n.s(.openSettings, lang: lang)
                ) {
                    NSWorkspace.shared.open(URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_ListenEvent")!)
                }

                permissionRow(
                    icon: "rectangle.inset.filled.and.person.filled",
                    title: L10n.s(.screenRecordingPermissionTitle, lang: lang),
                    subtitle: L10n.s(.screenRecordingPermissionSubtitle, lang: lang),
                    granted: screenAudioGranted,
                    buttonTitle: L10n.s(.openSettings, lang: lang)
                ) {
                    _ = CGRequestScreenCaptureAccess()
                    NSWorkspace.shared.open(URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_ScreenCapture")!)
                }

                if model.selectedHotkey == .fn {
                    Button { model.openKeyboardSettings() } label: {
                        HStack(spacing: 6) {
                            Image(systemName: "globe")
                                .font(.system(size: 11, weight: .semibold))
                                .foregroundStyle(FlowTheme.accent)
                            VStack(alignment: .leading, spacing: 1) {
                                Text(L10n.s(.fnTipTitle, lang: lang))
                                    .font(.system(size: 10.5, weight: .semibold))
                                Text(L10n.s(.openKeyboardSettings, lang: lang))
                                    .font(.system(size: 10))
                                    .foregroundStyle(FlowTheme.accent)
                            }
                            Spacer()
                        }
                        .padding(9)
                        .background(cardSurface)
                    }
                    .buttonStyle(.plain)
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
        }
    }

    // MARK: - Test Playground (Shared Final Step)

    private var testStep: some View {
        let look = FlowTheme.look(for: model.state, mode: model.activeDictationMode, language: lang)
        let hotkeyLabel = model.selectedHotkey.localizedLabel(in: lang)

        return VStack(alignment: .leading, spacing: 11) {
            HStack(alignment: .center) {
                VStack(alignment: .leading, spacing: 3) {
                    Text(L10n.s(.tryFirstDictation, lang: lang))
                        .font(.system(size: 15, weight: .bold))
                    Text(L10n.f(.tryFirstDictationSubtitleDynamic, hotkeyLabel, lang: lang))
                        .font(.system(size: 11.5))
                        .foregroundStyle(.secondary)
                }
                Spacer()
                Button {
                    scratchpadText = L10n.s(.guideCommandSampleText, lang: lang)
                    isScratchpadFocused = true
                } label: {
                    Label(L10n.s(.guidePreFillCommandSample, lang: lang), systemImage: "wand.and.stars")
                        .font(.system(size: 10.5, weight: .semibold))
                }
                .buttonStyle(SoftButtonStyle(tint: FlowTheme.commandAccent))
            }

            HStack(spacing: 10) {
                Circle().fill(look.color).frame(width: 8, height: 8)
                Text(look.label).font(.system(size: 11.5, weight: .semibold))
                Text("·").foregroundStyle(.tertiary)
                KeycapBadge(text: hotkeyLabel)
                if let promptKey = model.selectedPromptHotkey.hotkey {
                    KeycapBadge(text: "\(promptKey.localizedLabel(in: lang)) Prompt")
                }
                Spacer()
                Waveform(level: model.micLevel, active: model.state.isLive, bars: 18, tint: look.color, height: 22)
                    .frame(width: 110)
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 8)
            .background(cardSurface)

            Text(L10n.s(.guideCommandInstructionHint, lang: lang))
                .font(.system(size: 10.5))
                .foregroundStyle(.secondary)

            TextEditor(text: $scratchpadText)
                .font(.system(size: 13))
                .focused($isScratchpadFocused)
                .scrollContentBackground(.hidden)
                .padding(11)
                .frame(maxWidth: .infinity, maxHeight: .infinity)
                .background(
                    RoundedRectangle(cornerRadius: 12, style: .continuous)
                        .fill(FlowTheme.cardFill(for: scheme))
                )
                .overlay(
                    RoundedRectangle(cornerRadius: 12, style: .continuous)
                        .strokeBorder(FlowTheme.cardStroke(for: scheme), lineWidth: 1)
                )

            HStack(spacing: 10) {
                Text(L10n.f(.modelActive, model.asrDisplayName, lang: lang))
                    .font(.system(size: 10.5))
                    .foregroundStyle(.tertiary)
                Spacer()
                Button {
                    onFinish(internalMode)
                    model.openHub(tab: .meetings)
                } label: {
                    Label(L10n.s(.guideOpenMeetingsHub, lang: lang), systemImage: "person.2.wave.2")
                        .font(.system(size: 10.5, weight: .medium))
                }
                .buttonStyle(SoftButtonStyle(tint: .secondary))
            }
        }
    }

    // MARK: - Subviews

    private var hardwareAndHUDControls: some View {
        HStack(spacing: 16) {
            VStack(alignment: .leading, spacing: 5) {
                Text(L10n.s(.microphoneSection, lang: lang))
                    .font(.system(size: 11, weight: .semibold))
                    .foregroundStyle(.secondary)

                Menu {
                    Button {
                        model.setInputDevice(FlowAudioDevices.systemDefaultUID)
                    } label: {
                        Text(L10n.s(.systemDefaultMic, lang: lang))
                    }
                    if !model.inputDevices.isEmpty {
                        Divider()
                        ForEach(model.inputDevices) { device in
                            Button { model.setInputDevice(device.id) } label: {
                                Text(device.name)
                            }
                        }
                    }
                } label: {
                    HStack(spacing: 6) {
                        Image(systemName: "mic")
                            .font(.system(size: 10.5, weight: .semibold))
                            .foregroundStyle(FlowTheme.accent)
                        Text(selectedMicLabel)
                            .font(.system(size: 11, weight: .medium))
                            .lineLimit(1)
                        Spacer()
                        Image(systemName: "chevron.up.chevron.down")
                            .font(.system(size: 9))
                            .foregroundStyle(.secondary)
                    }
                    .padding(.horizontal, 10)
                    .padding(.vertical, 6.5)
                    .background(cardSurface)
                }
                .menuStyle(.borderlessButton)
            }
            .frame(maxWidth: .infinity, alignment: .leading)

            VStack(alignment: .leading, spacing: 5) {
                Text(L10n.s(.hudPositionSection, lang: lang))
                    .font(.system(size: 11, weight: .semibold))
                    .foregroundStyle(.secondary)
                HStack(spacing: 6) {
                    ForEach(FlowHUDPosition.allCases) { pos in
                        Chip(
                            label: pos.localizedLabel(in: lang),
                            selected: model.hudPosition == pos
                        ) { model.setHUDPosition(pos) }
                    }
                }
            }
        }
    }

    private var selectedMicLabel: String {
        if model.selectedInputDeviceUID == FlowAudioDevices.systemDefaultUID {
            return L10n.s(.systemDefaultMic, lang: lang)
        }
        return model.inputDevices.first(where: { $0.id == model.selectedInputDeviceUID })?.name
            ?? L10n.s(.systemDefaultMic, lang: lang)
    }

    private func permissionRow(
        icon: String,
        title: String,
        subtitle: String,
        granted: Bool,
        buttonTitle: String,
        action: @escaping () -> Void
    ) -> some View {
        HStack(spacing: 9) {
            ZStack {
                Circle()
                    .fill((granted ? FlowTheme.ready : FlowTheme.warn).opacity(0.16))
                    .frame(width: 28, height: 28)
                Image(systemName: icon)
                    .font(.system(size: 11, weight: .semibold))
                    .foregroundStyle(granted ? FlowTheme.ready : FlowTheme.warn)
            }

            VStack(alignment: .leading, spacing: 1) {
                Text(title).font(.system(size: 11.5, weight: .semibold))
                Text(subtitle).font(.system(size: 9.5)).foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }

            Spacer()

            if granted {
                HStack(spacing: 3) {
                    Image(systemName: "checkmark.circle.fill")
                    Text(L10n.s(.granted, lang: lang))
                }
                .font(.system(size: 10, weight: .semibold))
                .foregroundStyle(FlowTheme.ready)
            } else {
                Button(buttonTitle, action: action)
                    .buttonStyle(SoftButtonStyle(tint: FlowTheme.accent))
            }
        }
        .padding(8.5)
        .background(cardSurface)
    }

    private var cardSurface: some View {
        RoundedRectangle(cornerRadius: 11, style: .continuous)
            .fill(FlowTheme.cardFill(for: scheme))
            .overlay(
                RoundedRectangle(cornerRadius: 11, style: .continuous)
                    .strokeBorder(FlowTheme.cardStroke(for: scheme), lineWidth: 0.75)
            )
    }

    private func keycapSymbol(for hotkey: FlowHotkey) -> String {
        switch hotkey {
        case .fn: return "fn"
        case .rightOption: return "⌥"
        case .rightCommand: return "⌘"
        case .rightControl: return "⌃"
        }
    }

    // MARK: - Footer Navigation

    private var footerBar: some View {
        HStack {
            if step > 0 {
                Button(L10n.s(.back, lang: lang)) {
                    withAnimation(.snappy(duration: 0.18)) { step -= 1 }
                }
                .buttonStyle(SoftButtonStyle(tint: .secondary))
                .disabled(model.downloadingModelID != nil || model.isSwitchingEngine)
            } else {
                HStack(spacing: 12) {
                    Button(L10n.s(.skipForNow, lang: lang)) {
                        onFinish(internalMode)
                    }
                    .buttonStyle(.plain)
                    .font(.system(size: 11))
                    .foregroundStyle(.secondary)
                    .disabled(model.downloadingModelID != nil || model.isSwitchingEngine)

                    if internalMode == .whatsNew {
                        Button(L10n.s(.guideFullSetupTour, lang: lang)) {
                            withAnimation(.snappy(duration: 0.18)) {
                                internalMode = .firstRun
                                step = 1
                            }
                        }
                        .buttonStyle(.plain)
                        .font(.system(size: 11, weight: .medium))
                        .foregroundStyle(FlowTheme.accent)
                    }
                }
            }

            Spacer()

            if internalMode == .firstRun && step == 3 {
                let alreadyReady = model.activeModelID == selectedModel && model.state != .loading
                let alreadyDownloaded = model.downloadedModels.contains(selectedModel)
                Button {
                    Task {
                        if alreadyReady {
                            withAnimation(.snappy(duration: 0.18)) { step = 4 }
                        } else {
                            let ok = await model.selectModelAndWait(selectedModel)
                            if ok { withAnimation(.snappy(duration: 0.18)) { step = 4 } }
                        }
                    }
                } label: {
                    Text(
                        alreadyReady
                            ? L10n.s(.continueButton, lang: lang)
                            : (alreadyDownloaded
                                ? L10n.s(.activateAndContinue, lang: lang)
                                : L10n.s(.downloadAndContinue, lang: lang))
                    )
                    .font(.system(size: 12, weight: .semibold))
                }
                .buttonStyle(SoftButtonStyle(tint: FlowTheme.accent, prominent: true))
                .disabled(model.downloadingModelID != nil || model.isSwitchingEngine)
            } else if step < maxStep {
                Button(L10n.s(.continueButton, lang: lang)) {
                    withAnimation(.snappy(duration: 0.18)) { step += 1 }
                }
                .buttonStyle(SoftButtonStyle(tint: FlowTheme.accent, prominent: true))
            } else {
                Button(L10n.s(.startUsingFlow, lang: lang)) {
                    onFinish(internalMode)
                }
                .buttonStyle(SoftButtonStyle(tint: FlowTheme.ready, prominent: true))
            }
        }
    }

    // MARK: - Live Keyboard Shortcut Listener & Permission Polling

    private func startModifierMonitor() {
        stopModifierMonitor()
        keyMonitor = NSEvent.addLocalMonitorForEvents(matching: .flagsChanged) { event in
            let flagsRaw = UInt64(event.modifierFlags.rawValue)
            let code = Int64(event.keyCode)
            for candidate in FlowHotkey.allCases {
                if candidate.isPressed(flagsRaw: flagsRaw, keyCode: code, currentlyDown: false) {
                    model.setHotkey(candidate)
                    break
                }
            }
            return event
        }
    }

    private func stopModifierMonitor() {
        if let monitor = keyMonitor {
            NSEvent.removeMonitor(monitor)
            keyMonitor = nil
        }
    }

    private func refreshPermissions() {
        micGranted = AVCaptureDevice.authorizationStatus(for: .audio) == .authorized
        axGranted = AXIsProcessTrusted()
        screenAudioGranted = CGPreflightScreenCaptureAccess()
        model.refreshInputHookStatus()
    }
}
