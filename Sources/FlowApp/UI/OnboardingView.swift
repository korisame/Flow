import AVFoundation
import AppKit
import ApplicationServices
import SwiftUI
import FlowCore

/// Hosts the 3-step first-run onboarding window cleanly for an `.accessory` menubar app.
@MainActor
final class OnboardingWindowController: NSObject, NSWindowDelegate {
    private var window: NSWindow?
    private var onComplete: (() -> Void)?

    func show(model: FlowUIModel, onComplete: @escaping () -> Void) {
        self.onComplete = onComplete
        if let window {
            window.makeKeyAndOrderFront(nil)
            NSApp.activate(ignoringOtherApps: true)
            return
        }

        let content = OnboardingView(model: model) { [weak self] in
            self?.finish()
        }
        let hosting = NSHostingController(rootView: content)
        let win = NSWindow(contentViewController: hosting)
        win.title = L10n.s(.welcomeToFlow)
        win.titlebarAppearsTransparent = true
        win.styleMask = [.titled, .closable, .fullSizeContentView]
        win.isMovableByWindowBackground = true
        win.setContentSize(NSSize(width: 490, height: 560))
        win.center()
        win.isReleasedWhenClosed = false
        win.delegate = self
        self.window = win

        win.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
    }

    func updateWindowTitle() {
        window?.title = L10n.s(.welcomeToFlow)
    }

    private func finish() {
        onComplete?()
        onComplete = nil
        window?.close()
    }

    func windowWillClose(_ notification: Notification) {
        onComplete?()
        onComplete = nil
        window = nil
    }
}

struct OnboardingView: View {
    @Environment(\.colorScheme) private var scheme
    @Bindable var model: FlowUIModel
    let onFinish: () -> Void

    @State private var step = 0
    @State private var selectedModel: FlowModelID
    @State private var micGranted = AVCaptureDevice.authorizationStatus(for: .audio) == .authorized
    @State private var axGranted = AXIsProcessTrusted()
    @State private var scratchpadText = ""

    init(model: FlowUIModel, onFinish: @escaping () -> Void) {
        self.model = model
        self.onFinish = onFinish
        let initial = model.activeModelID ?? model.recommendedModelID
        self._selectedModel = State(initialValue: initial)
    }

    private var lang: FlowAppLanguage { model.activeLanguage }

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
        VStack(alignment: .leading, spacing: 16) {
            headerBar
            Divider().opacity(0.3)

            Group {
                switch step {
                case 0: modelStep
                case 1: permissionsStep
                default: testStep
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)

            Divider().opacity(0.3)
            footerBar
        }
        .padding(22)
        .frame(width: 490, height: 560)
        .background(FlowBackdrop().ignoresSafeArea())
        .onAppear {
            model.refreshModels()
            refreshPermissions()
        }
        .task(id: step) {
            guard step == 1 else { return }
            while !Task.isCancelled {
                refreshPermissions()
                do { try await Task.sleep(nanoseconds: 1_000_000_000) }
                catch { break }
            }
        }
    }

    // MARK: - Header

    private var headerBar: some View {
        HStack(spacing: 12) {
            FlowMark(tint: FlowTheme.accent, active: model.state.isLive)
                .frame(width: 34, height: 34)

            VStack(alignment: .leading, spacing: 2) {
                Text(L10n.s(.welcomeToFlow, lang: lang))
                    .font(.system(size: 16, weight: .bold))
                HStack(spacing: 8) {
                    Text(chipLabel)
                        .font(.system(size: 11))
                        .foregroundStyle(.secondary)
                    languageMenu
                }
            }

            Spacer()

            HStack(spacing: 6) {
                stepPill(0, label: L10n.s(.stepModel, lang: lang))
                stepPill(1, label: L10n.s(.stepAccess, lang: lang))
                stepPill(2, label: L10n.s(.stepTest, lang: lang))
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
            .padding(.horizontal, 6)
            .padding(.vertical, 2)
            .background(Capsule().fill(Color.primary.opacity(0.06)))
        }
        .menuStyle(.borderlessButton)
        .fixedSize()
    }

    private func stepPill(_ index: Int, label: String) -> some View {
        let active = step == index
        let done = step > index
        return HStack(spacing: 4) {
            Text("\(index + 1)")
                .font(.system(size: 9.5, weight: .bold, design: .rounded))
            Text(label)
                .font(.system(size: 10, weight: active ? .semibold : .regular))
        }
        .padding(.horizontal, 8)
        .padding(.vertical, 4)
        .background(
            Capsule().fill(
                done ? FlowTheme.ready.opacity(0.18)
                    : (active ? FlowTheme.accent.opacity(0.22) : Color.primary.opacity(0.06))
            )
        )
        .foregroundStyle(done ? FlowTheme.ready : (active ? FlowTheme.accent : .secondary))
    }

    // MARK: - Step 1: Model Selection

    private var modelStep: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text(L10n.s(.chooseOfflineModel, lang: lang))
                .font(.system(size: 14, weight: .semibold))
            Text(L10n.s(.onboardingModelSubtitle, lang: lang))
                .font(.system(size: 11.5))
                .foregroundStyle(.secondary)

            ScrollView {
                VStack(spacing: 7) {
                    ForEach(model.models) { desc in
                        let isSelected = selectedModel == desc.id
                        let isDownloaded = model.downloadedModels.contains(desc.id)
                        let isRecommended = model.recommendedModelID == desc.id

                        Button {
                            selectedModel = desc.id
                        } label: {
                            HStack(spacing: 10) {
                                Image(systemName: isSelected ? "largecircle.fill.circle" : "circle")
                                    .font(.system(size: 14))
                                    .foregroundStyle(isSelected ? FlowTheme.accent : .secondary)

                                VStack(alignment: .leading, spacing: 2) {
                                    HStack(spacing: 6) {
                                        Text(L10n.localizedModelName(for: desc, lang: lang))
                                            .font(.system(size: 12.5, weight: .semibold))
                                        if isRecommended {
                                            Text(L10n.s(.recommended, lang: lang))
                                                .font(.system(size: 9, weight: .semibold))
                                                .padding(.horizontal, 6)
                                                .padding(.vertical, 1.5)
                                                .background(Capsule().fill(FlowTheme.accent.opacity(0.20)))
                                                .foregroundStyle(FlowTheme.accent)
                                        }
                                    }
                                    Text("\(L10n.localizedBadge(for: desc.id, lang: lang)) · \(L10n.localizedLanguages(for: desc.id, lang: lang))")
                                        .font(.system(size: 10.5))
                                        .foregroundStyle(.secondary)
                                }

                                Spacer()

                                if isDownloaded {
                                    Text(L10n.s(.ready, lang: lang))
                                        .font(.system(size: 10, weight: .semibold))
                                        .foregroundStyle(FlowTheme.ready)
                                } else if desc.approxDownloadMB > 0 {
                                    Text("~\(desc.approxDownloadMB) MB")
                                        .font(.system(size: 10.5, weight: .medium, design: .rounded))
                                        .foregroundStyle(.secondary)
                                }
                            }
                            .padding(10)
                            .background(
                                RoundedRectangle(cornerRadius: 11, style: .continuous)
                                    .fill(isSelected ? FlowTheme.accent.opacity(scheme == .dark ? 0.13 : 0.10) : FlowTheme.cardFill(for: scheme))
                                    .overlay(
                                        RoundedRectangle(cornerRadius: 11, style: .continuous)
                                            .strokeBorder(isSelected ? FlowTheme.accent.opacity(0.45) : FlowTheme.cardStroke(for: scheme), lineWidth: 0.85)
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
                VStack(alignment: .leading, spacing: 4) {
                    HStack {
                        Text(L10n.formatDownloadPhase(model.downloadPhase, lang: lang))
                            .font(.system(size: 11, weight: .medium))
                        Spacer()
                        Text("\(Int((model.downloadProgress * 100).rounded()))%")
                            .font(.system(size: 11, weight: .semibold, design: .rounded))
                            .monospacedDigit()
                    }
                    ProgressView(value: min(max(model.downloadProgress, 0.02), 1.0))
                        .progressViewStyle(.linear)
                        .tint(FlowTheme.accent)
                    Text(L10n.f(.preparingForANE, downloading.rawValue, lang: lang))
                        .font(.system(size: 9.5))
                        .foregroundStyle(.tertiary)
                }
                .padding(.top, 4)
            } else if let err = model.downloadError {
                Text(err)
                    .font(.system(size: 10.5))
                    .foregroundStyle(FlowTheme.warn)
            }
        }
    }

    // MARK: - Step 2: Permissions

    private var permissionsStep: some View {
        let hotkeyLabel = model.selectedHotkey.localizedLabel(in: lang)
        return VStack(alignment: .leading, spacing: 11) {
            Text(L10n.s(.grantPermissionsTitle, lang: lang))
                .font(.system(size: 14, weight: .semibold))
            Text(L10n.f(.grantPermissionsSubtitleDynamic, hotkeyLabel, lang: lang))
                .font(.system(size: 11.5))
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

            if model.selectedHotkey == .fn {
                VStack(alignment: .leading, spacing: 5) {
                    Label(
                        L10n.s(.fnTipTitle, lang: lang),
                        systemImage: "globe"
                    )
                    .font(.system(size: 11, weight: .semibold))
                    Text(L10n.s(.fnTipBody, lang: lang))
                        .font(.system(size: 10.5))
                        .foregroundStyle(.secondary)
                    Button(L10n.s(.openKeyboardSettings, lang: lang)) {
                        model.openKeyboardSettings()
                    }
                    .buttonStyle(SoftButtonStyle(tint: FlowTheme.think))
                }
                .padding(11)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(
                    RoundedRectangle(cornerRadius: 11, style: .continuous)
                        .fill(FlowTheme.cardFill(for: scheme))
                        .overlay(
                            RoundedRectangle(cornerRadius: 11, style: .continuous)
                                .strokeBorder(FlowTheme.cardStroke(for: scheme), lineWidth: 0.75)
                        )
                )
            }
        }
    }

    private func permissionRow(
        icon: String,
        title: String,
        subtitle: String,
        granted: Bool,
        buttonTitle: String,
        action: @escaping () -> Void
    ) -> some View {
        HStack(spacing: 10) {
            ZStack {
                Circle()
                    .fill((granted ? FlowTheme.ready : FlowTheme.warn).opacity(0.16))
                    .frame(width: 30, height: 30)
                Image(systemName: icon)
                    .font(.system(size: 12, weight: .semibold))
                    .foregroundStyle(granted ? FlowTheme.ready : FlowTheme.warn)
            }

            VStack(alignment: .leading, spacing: 1) {
                Text(title).font(.system(size: 12, weight: .semibold))
                Text(subtitle).font(.system(size: 10)).foregroundStyle(.secondary)
            }

            Spacer()

            if granted {
                HStack(spacing: 4) {
                    Image(systemName: "checkmark.circle.fill")
                    Text(L10n.s(.granted, lang: lang))
                }
                .font(.system(size: 10.5, weight: .semibold))
                .foregroundStyle(FlowTheme.ready)
            } else {
                Button(buttonTitle, action: action)
                    .buttonStyle(SoftButtonStyle(tint: FlowTheme.accent))
            }
        }
        .padding(10)
        .background(
            RoundedRectangle(cornerRadius: 11, style: .continuous)
                .fill(FlowTheme.cardFill(for: scheme))
                .overlay(
                    RoundedRectangle(cornerRadius: 11, style: .continuous)
                        .strokeBorder(FlowTheme.cardStroke(for: scheme), lineWidth: 0.75)
                )
        )
    }

    // MARK: - Step 3: Live Dictation Test

    private var testStep: some View {
        let look = FlowTheme.look(for: model.state, language: lang)
        let hotkeyLabel = model.selectedHotkey.localizedLabel(in: lang)
        return VStack(alignment: .leading, spacing: 12) {
            Text(L10n.s(.tryFirstDictation, lang: lang))
                .font(.system(size: 14, weight: .semibold))
            Text(L10n.f(.tryFirstDictationSubtitleDynamic, hotkeyLabel, lang: lang))
                .font(.system(size: 11.5))
                .foregroundStyle(.secondary)

            HStack(spacing: 10) {
                Circle().fill(look.color).frame(width: 8, height: 8)
                Text(look.label).font(.system(size: 11.5, weight: .semibold))
                Spacer()
                Waveform(level: model.micLevel, active: model.state.isLive, bars: 18, tint: look.color, height: 22)
                    .frame(width: 110)
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 8)
            .background(
                RoundedRectangle(cornerRadius: 10, style: .continuous)
                    .fill(FlowTheme.cardFill(for: scheme))
                    .overlay(
                        RoundedRectangle(cornerRadius: 10, style: .continuous)
                            .strokeBorder(FlowTheme.cardStroke(for: scheme), lineWidth: 0.75)
                    )
            )

            TextEditor(text: $scratchpadText)
                .font(.system(size: 13))
                .scrollContentBackground(.hidden)
                .padding(10)
                .frame(maxWidth: .infinity, maxHeight: .infinity)
                .background(
                    RoundedRectangle(cornerRadius: 12, style: .continuous)
                        .fill(FlowTheme.cardFill(for: scheme))
                )
                .overlay(
                    RoundedRectangle(cornerRadius: 12, style: .continuous)
                        .strokeBorder(FlowTheme.cardStroke(for: scheme), lineWidth: 1)
                )

            Text(L10n.f(.modelActive, model.asrDisplayName, lang: lang))
                .font(.system(size: 10.5))
                .foregroundStyle(.tertiary)
        }
    }

    // MARK: - Footer Navigation

    private var footerBar: some View {
        HStack {
            if step > 0 {
                Button(L10n.s(.back, lang: lang)) {
                    step -= 1
                }
                .buttonStyle(SoftButtonStyle(tint: .secondary))
                .disabled(model.downloadingModelID != nil || model.isSwitchingEngine)
            } else {
                Button(L10n.s(.skipForNow, lang: lang)) {
                    onFinish()
                }
                .buttonStyle(.plain)
                .font(.system(size: 11))
                .foregroundStyle(.secondary)
                .disabled(model.downloadingModelID != nil || model.isSwitchingEngine)
            }

            Spacer()

            if step == 0 {
                let alreadyReady = model.activeModelID == selectedModel && model.state != .loading
                let alreadyDownloaded = model.downloadedModels.contains(selectedModel)
                Button {
                    Task {
                        if alreadyReady {
                            step = 1
                        } else {
                            let ok = await model.selectModelAndWait(selectedModel)
                            if ok { step = 1 }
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
            } else if step == 1 {
                Button(L10n.s(.continueButton, lang: lang)) {
                    step = 2
                }
                .buttonStyle(SoftButtonStyle(tint: FlowTheme.accent, prominent: true))
            } else {
                Button(L10n.s(.startUsingFlow, lang: lang)) {
                    onFinish()
                }
                .buttonStyle(SoftButtonStyle(tint: FlowTheme.ready, prominent: true))
            }
        }
    }

    // MARK: - Live Permission Polling

    private func refreshPermissions() {
        micGranted = AVCaptureDevice.authorizationStatus(for: .audio) == .authorized
        axGranted = AXIsProcessTrusted()
        model.refreshInputHookStatus()
    }
}
