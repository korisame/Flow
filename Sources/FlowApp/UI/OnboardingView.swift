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
        win.title = L10n.t("Welcome to Flow", it: "Benvenuto in Flow")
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
                Text(L10n.t("Welcome to Flow", it: "Benvenuto in Flow"))
                    .font(.system(size: 16, weight: .bold))
                Text(chipLabel)
                    .font(.system(size: 11))
                    .foregroundStyle(.secondary)
            }

            Spacer()

            HStack(spacing: 6) {
                stepPill(0, label: L10n.t("Model", it: "Modello"))
                stepPill(1, label: L10n.t("Access", it: "Permessi"))
                stepPill(2, label: L10n.t("Test", it: "Prova"))
            }
        }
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
            Text(L10n.t("Choose your offline speech model", it: "Scegli il modello di dettatura offline"))
                .font(.system(size: 14, weight: .semibold))
            Text(L10n.t(
                "Runs 100% locally on your Mac. Pick a lighter model for instant speed or Ultra for maximum accuracy — you can switch anytime.",
                it: "Funziona al 100% in locale sul tuo Mac. Scegli un modello leggero per la massima rapidità o Ultra per la precisione — puoi cambiare quando vuoi."
            ))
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
                                        Text(desc.name)
                                            .font(.system(size: 12.5, weight: .semibold))
                                        if isRecommended {
                                            Text(L10n.t("Recommended", it: "Consigliato"))
                                                .font(.system(size: 9, weight: .semibold))
                                                .padding(.horizontal, 6)
                                                .padding(.vertical, 1.5)
                                                .background(Capsule().fill(FlowTheme.accent.opacity(0.20)))
                                                .foregroundStyle(FlowTheme.accent)
                                        }
                                    }
                                    Text("\(L10n.localizedTagline(for: desc.id, fallback: desc.tagline)) · \(L10n.localizedLanguages(for: desc.id, fallback: desc.languages))")
                                        .font(.system(size: 10.5))
                                        .foregroundStyle(.secondary)
                                }

                                Spacer()

                                if isDownloaded {
                                    Text(L10n.t("Ready", it: "Pronto"))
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
                                    .fill(isSelected ? FlowTheme.accent.opacity(0.11) : Color.primary.opacity(0.05))
                                    .overlay(
                                        RoundedRectangle(cornerRadius: 11, style: .continuous)
                                            .strokeBorder(isSelected ? FlowTheme.accent.opacity(0.45) : .clear, lineWidth: 1)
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
                        Text(L10n.formatDownloadPhase(model.downloadPhase))
                            .font(.system(size: 11, weight: .medium))
                        Spacer()
                        Text("\(Int((model.downloadProgress * 100).rounded()))%")
                            .font(.system(size: 11, weight: .semibold, design: .rounded))
                            .monospacedDigit()
                    }
                    ProgressView(value: min(max(model.downloadProgress, 0.02), 1.0))
                        .progressViewStyle(.linear)
                        .tint(FlowTheme.accent)
                    Text(L10n.t("Preparing \(downloading.rawValue) for local Apple Neural Engine…",
                                it: "Preparazione di \(downloading.rawValue) per Apple Neural Engine…"))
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
        VStack(alignment: .leading, spacing: 11) {
            Text(L10n.t("Grant macOS permissions", it: "Concedi i permessi macOS"))
                .font(.system(size: 14, weight: .semibold))
            Text(L10n.t(
                "Flow only listens while you hold the Fn key and types locally into your active app.",
                it: "Flow ascolta solo mentre tieni premuto Fn e incolla localmente nell'app attiva."
            ))
            .font(.system(size: 11.5))
            .foregroundStyle(.secondary)

            permissionRow(
                icon: "mic.fill",
                title: L10n.t("Microphone", it: "Microfono"),
                subtitle: L10n.t("Required to capture voice dictation.", it: "Necessario per acquisire la voce."),
                granted: micGranted,
                buttonTitle: L10n.t("Allow", it: "Consenti")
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
                title: L10n.t("Accessibility", it: "Accessibilità"),
                subtitle: L10n.t("Needed to paste transcribed text into any app.", it: "Serve per incollare il testo in qualsiasi app."),
                granted: axGranted,
                buttonTitle: L10n.t("Open Settings", it: "Apri Impostazioni")
            ) {
                NSWorkspace.shared.open(URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility")!)
            }

            permissionRow(
                icon: "keyboard",
                title: L10n.t("Input Monitoring", it: "Monitoraggio Input"),
                subtitle: L10n.t("Detects the global Fn hold / double-tap shortcut.", it: "Rileva la scorciatoia globale del tasto Fn."),
                granted: model.isInputHookEnabled,
                buttonTitle: L10n.t("Open Settings", it: "Apri Impostazioni")
            ) {
                NSWorkspace.shared.open(URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_ListenEvent")!)
            }

            VStack(alignment: .leading, spacing: 5) {
                Label(
                    L10n.t("Recommended: disable the Emoji popup on Fn", it: "Consigliato: disattiva il popup Emoji su Fn"),
                    systemImage: "globe"
                )
                .font(.system(size: 11, weight: .semibold))
                Text(L10n.t(
                    "System Settings → Keyboard → \"Press 🌐 key to\" → Do Nothing",
                    it: "Impostazioni di Sistema → Tastiera → \"Premi il tasto 🌐 per\" → Non eseguire alcuna azione"
                ))
                .font(.system(size: 10.5))
                .foregroundStyle(.secondary)
                Button(L10n.t("Open Keyboard Settings…", it: "Apri Impostazioni Tastiera…")) {
                    model.openKeyboardSettings()
                }
                .buttonStyle(SoftButtonStyle(tint: FlowTheme.think))
            }
            .padding(11)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(RoundedRectangle(cornerRadius: 11, style: .continuous).fill(.quaternary.opacity(0.3)))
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
                    Text(L10n.t("Granted", it: "Attivo"))
                }
                .font(.system(size: 10.5, weight: .semibold))
                .foregroundStyle(FlowTheme.ready)
            } else {
                Button(buttonTitle, action: action)
                    .buttonStyle(SoftButtonStyle(tint: FlowTheme.accent))
            }
        }
        .padding(10)
        .background(RoundedRectangle(cornerRadius: 11, style: .continuous).fill(.quaternary.opacity(0.28)))
    }

    // MARK: - Step 3: Live Dictation Test

    private var testStep: some View {
        let look = FlowTheme.look(for: model.state)
        return VStack(alignment: .leading, spacing: 12) {
            Text(L10n.t("Try your first dictation", it: "Fai la tua prima dettatura"))
                .font(.system(size: 14, weight: .semibold))
            Text(L10n.t(
                "Click in the box below, hold Fn while speaking (or double-tap Fn for hands-free), then release.",
                it: "Clicca nel riquadro qui sotto, tieni premuto Fn mentre parli (o doppio Fn per mani libere), poi rilascia."
            ))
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
            .background(RoundedRectangle(cornerRadius: 10, style: .continuous).fill(.quaternary.opacity(0.32)))

            TextEditor(text: $scratchpadText)
                .font(.system(size: 13))
                .scrollContentBackground(.hidden)
                .padding(10)
                .frame(maxWidth: .infinity, maxHeight: .infinity)
                .background(RoundedRectangle(cornerRadius: 12, style: .continuous).fill(.quaternary.opacity(0.38)))
                .overlay(
                    RoundedRectangle(cornerRadius: 12, style: .continuous)
                        .strokeBorder(Color.primary.opacity(0.10), lineWidth: 1)
                )

            Text(L10n.t(
                "Model active: \(model.asrDisplayName)",
                it: "Modello attivo: \(model.asrDisplayName)"
            ))
            .font(.system(size: 10.5))
            .foregroundStyle(.tertiary)
        }
    }

    // MARK: - Footer Navigation

    private var footerBar: some View {
        HStack {
            if step > 0 {
                Button(L10n.t("Back", it: "Indietro")) {
                    step -= 1
                }
                .buttonStyle(SoftButtonStyle(tint: .secondary))
                .disabled(model.downloadingModelID != nil || model.isSwitchingEngine)
            } else {
                Button(L10n.t("Skip for now", it: "Salta per ora")) {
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
                            ? L10n.t("Continue", it: "Continua")
                            : (alreadyDownloaded
                                ? L10n.t("Activate & Continue", it: "Attiva e continua")
                                : L10n.t("Download & Continue", it: "Scarica e continua"))
                    )
                    .font(.system(size: 12, weight: .semibold))
                }
                .buttonStyle(SoftButtonStyle(tint: FlowTheme.accent, prominent: true))
                .disabled(model.downloadingModelID != nil || model.isSwitchingEngine)
            } else if step == 1 {
                Button(L10n.t("Continue", it: "Continua")) {
                    step = 2
                }
                .buttonStyle(SoftButtonStyle(tint: FlowTheme.accent, prominent: true))
            } else {
                Button(L10n.t("Start Using Flow", it: "Inizia a usare Flow")) {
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
