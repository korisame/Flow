import FlowCore
import SwiftUI

/// Main Flow popover panel opened from the menu bar item.
struct FlowPanelView: View {
    @Bindable var model: FlowUIModel

    @State private var showSettings = false
    @State private var showModels = false
    @State private var showHistory = false

    private var lang: FlowAppLanguage { model.activeLanguage }
    private var look: (color: Color, symbol: String, label: String) {
        FlowTheme.look(for: model.state, language: lang)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 13) {
            header
            if let update = model.availableUpdate { updateBanner(update) }
            if model.needsPermission { permissionBanner }
            stage
            tiles
            historySection
            modelsSection
            settingsSection
            footer
        }
        .padding(16)
        .frame(width: 380)
        .background(FlowBackdrop().ignoresSafeArea())
        .animation(.smooth(duration: 0.3), value: model.state)
    }

    // MARK: - Header

    private var header: some View {
        HStack(spacing: 10) {
            FlowMark(tint: look.color, active: model.state.isLive)
                .frame(width: 28, height: 28)

            VStack(alignment: .leading, spacing: 1) {
                HStack(spacing: 6) {
                    Text("Flow").font(.system(size: 14, weight: .semibold))
                    Text(APP_VERSION)
                        .font(.system(size: 9.5, weight: .semibold, design: .rounded))
                        .padding(.horizontal, 6).padding(.vertical, 2)
                        .background(Capsule().fill(FlowTheme.accent.opacity(0.18)))
                        .foregroundStyle(FlowTheme.accent)
                }
                HStack(spacing: 5) {
                    Circle().fill(look.color).frame(width: 5, height: 5)
                    Text(model.statusLine)
                        .font(.system(size: 10.5))
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                        .truncationMode(.tail)
                }
            }

            Spacer(minLength: 4)

            Button { model.openHub() } label: {
                Image(systemName: "chart.bar.doc.horizontal")
                    .font(.system(size: 12, weight: .semibold))
            }
            .buttonStyle(.plain)
            .foregroundStyle(.secondary)
            .help(L10n.s(.openFlowHub, lang: lang))
        }
    }

    private func updateBanner(_ update: FlowUpdateInfo) -> some View {
        HStack(spacing: 8) {
            Button { model.openUpdateRelease() } label: {
                HStack(spacing: 7) {
                    Image(systemName: "arrow.down.app.fill")
                    Text(L10n.f(.updateAvailableBanner, update.version, lang: lang))
                        .font(.system(size: 11, weight: .medium))
                        .lineLimit(1)
                    Spacer(minLength: 0)
                    Image(systemName: "arrow.up.right")
                        .font(.system(size: 9.5, weight: .semibold))
                }
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)

            Button { model.dismissUpdateBanner() } label: {
                Image(systemName: "xmark")
                    .font(.system(size: 9, weight: .semibold))
                    .foregroundStyle(FlowTheme.ready.opacity(0.8))
                    .padding(3)
            }
            .buttonStyle(.plain)
        }
        .foregroundStyle(FlowTheme.ready)
        .padding(.horizontal, 10)
        .padding(.vertical, 8)
        .background(
            RoundedRectangle(cornerRadius: 10, style: .continuous)
                .fill(FlowTheme.ready.opacity(0.14))
        )
    }

    private var permissionBanner: some View {
        Button { model.openPermissions() } label: {
            HStack(spacing: 8) {
                Image(systemName: "lock.trianglebadge.exclamationmark.fill")
                Text(L10n.s(.permissionBanner, lang: lang))
                    .font(.system(size: 11, weight: .medium))
                Spacer()
                Image(systemName: "arrow.up.forward.app").font(.system(size: 10))
            }
            .foregroundStyle(FlowTheme.warn)
            .padding(10)
            .background(RoundedRectangle(cornerRadius: 10, style: .continuous)
                .fill(FlowTheme.warn.opacity(0.14)))
        }
        .buttonStyle(.plain)
    }

    // MARK: - Palco

    private var stage: some View {
        VStack(spacing: 10) {
            HStack(spacing: 10) {
                ZStack {
                    Circle().fill(look.color.opacity(0.16))
                    Image(systemName: look.symbol)
                        .font(.system(size: 14, weight: .semibold))
                        .foregroundStyle(look.color)
                    if model.state.isBusy { BusyHalo(tint: look.color) }
                }
                .frame(width: 34, height: 34)

                VStack(alignment: .leading, spacing: 2) {
                    Text(look.label).font(.system(size: 13, weight: .semibold))
                    if model.state.isLive, let since = model.recordingSince {
                        TimelineView(.periodic(from: .now, by: 0.2)) { ctx in
                            Text(FlowTheme.compactDuration(ctx.date.timeIntervalSince(since)))
                                .font(.system(size: 11, weight: .medium, design: .rounded))
                                .monospacedDigit()
                                .foregroundStyle(.secondary)
                        }
                    } else {
                        Text(hint).font(.system(size: 10.5)).foregroundStyle(.tertiary)
                    }
                }
                Spacer(minLength: 0)

                Waveform(level: model.micLevel, active: model.state.isLive,
                         bars: 16, tint: look.color, height: 26)
                    .frame(width: 92)
                    .opacity(model.state.isLive ? 1 : 0.35)
            }

            if !model.preview.isEmpty, model.state.isLive {
                Text(model.preview)
                    .font(.system(size: 11))
                    .foregroundStyle(.secondary)
                    .lineLimit(2)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .transition(.opacity)
            }
        }
        .padding(12)
        .background {
            RoundedRectangle(cornerRadius: 14, style: .continuous)
                .fill(.quaternary.opacity(0.32))
                .overlay(RoundedRectangle(cornerRadius: 14, style: .continuous)
                    .strokeBorder(look.color.opacity(model.state.isLive ? 0.35 : 0.06), lineWidth: 1))
        }
    }

    private var hint: String {
        switch model.state {
        case .loading: L10n.s(.hintLoadingModel, lang: lang)
        case .recording, .handsFree, .transcribing: L10n.s(.hintPressEsc, lang: lang)
        default: L10n.f(.hintHotkeyShortcuts, model.selectedHotkey.localizedLabel(in: lang), lang: lang)
        }
    }

    // MARK: - Numeri

    private var tiles: some View {
        HStack(spacing: 10) {
            InfoTile(icon: "text.quote", label: L10n.s(.tileDictations, lang: lang),
                     value: "\(model.stats.count)", tint: FlowTheme.accent)
            InfoTile(icon: "textformat.abc", label: L10n.s(.tileWords, lang: lang),
                     value: model.stats.words > 999
                        ? String(format: "%.1fk", Double(model.stats.words) / 1000)
                        : "\(model.stats.words)",
                     tint: FlowTheme.think)
            InfoTile(icon: "timer", label: L10n.s(.tileAvg, lang: lang),
                     value: String(format: "%.1fs", model.stats.avg), tint: FlowTheme.ready)
        }
    }

    // MARK: - Cronologia

    private var historySection: some View {
        VStack(alignment: .leading, spacing: 7) {
            SectionHeader(title: L10n.s(.recentDictations, lang: lang),
                          expanded: showHistory,
                          trailing: model.history.isEmpty ? nil : "\(model.history.count)") {
                withAnimation(.snappy(duration: 0.26)) { showHistory.toggle() }
            }

            if let last = model.history.first {
                HStack(spacing: 6) {
                    Button { model.paste(last.text) } label: {
                        HStack(spacing: 8) {
                            Image(systemName: "arrow.down.doc")
                                .font(.system(size: 10, weight: .semibold))
                                .foregroundStyle(FlowTheme.accent)
                            Text(last.text)
                                .font(.system(size: 11))
                                .lineLimit(1)
                                .foregroundStyle(.primary)
                            Spacer(minLength: 0)
                            Text(L10n.s(.paste, lang: lang))
                                .font(.system(size: 9, weight: .semibold))
                                .foregroundStyle(.tertiary)
                        }
                        .padding(.horizontal, 10).padding(.vertical, 7)
                        .background(RoundedRectangle(cornerRadius: 10, style: .continuous)
                            .fill(.quaternary.opacity(0.3)))
                        .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)

                    Button { model.copy(last.text) } label: {
                        Image(systemName: "doc.on.clipboard")
                            .font(.system(size: 10, weight: .semibold))
                            .foregroundStyle(.secondary)
                            .padding(7)
                            .background(RoundedRectangle(cornerRadius: 9, style: .continuous)
                                .fill(.quaternary.opacity(0.3)))
                    }
                    .buttonStyle(.plain)
                    .help(L10n.s(.copyToClipboard, lang: lang))
                }
            } else {
                Text(L10n.s(.noDictationsYet, lang: lang))
                    .font(.system(size: 10.5)).foregroundStyle(.tertiary)
            }

            if model.hasRecoveryAudio {
                HStack(spacing: 12) {
                    Button { model.retranscribeLastAudio() } label: {
                        Label(L10n.s(.retranscribeLastAudio, lang: lang),
                              systemImage: "arrow.clockwise")
                    }
                    .disabled(model.state.isLive || model.state.isBusy)
                    Button { model.openRecoveryAudio() } label: {
                        Label(L10n.s(.recentAudio, lang: lang), systemImage: "waveform")
                    }
                }
                .buttonStyle(.plain)
                .font(.system(size: 10))
                .foregroundStyle(FlowTheme.accent)
                Text(L10n.s(.recoveryPrivacyNote, lang: lang))
                    .font(.system(size: 9)).foregroundStyle(.tertiary)
            }

            if showHistory {
                VStack(spacing: 5) {
                    HStack(spacing: 6) {
                        Image(systemName: "magnifyingglass")
                            .font(.system(size: 10))
                            .foregroundStyle(.tertiary)
                        TextField(L10n.s(.searchHistoryPlaceholder, lang: lang), text: $model.searchQuery)
                            .textFieldStyle(.plain)
                            .font(.system(size: 11))
                        if !model.searchQuery.isEmpty {
                            Button { model.searchQuery = "" } label: {
                                Image(systemName: "xmark.circle.fill")
                                    .font(.system(size: 10))
                                    .foregroundStyle(.tertiary)
                            }
                            .buttonStyle(.plain)
                        }
                    }
                    .padding(.horizontal, 8).padding(.vertical, 5)
                    .background(RoundedRectangle(cornerRadius: 8, style: .continuous)
                        .fill(.quaternary.opacity(0.35)))

                    ScrollView {
                        VStack(spacing: 3) {
                            ForEach(Array(model.displayedHistory.enumerated()), id: \.offset) { _, row in
                                HStack(spacing: 4) {
                                    Button { model.paste(row.text) } label: {
                                        HStack(spacing: 6) {
                                            Text(row.text)
                                                .font(.system(size: 10.5))
                                                .foregroundStyle(.secondary)
                                                .lineLimit(1)
                                            Spacer(minLength: 0)
                                        }
                                        .padding(.horizontal, 8).padding(.vertical, 4)
                                        .contentShape(Rectangle())
                                    }
                                    .buttonStyle(HoverRowStyle())

                                    Button { model.copy(row.text) } label: {
                                        Image(systemName: "doc.on.doc")
                                            .font(.system(size: 9.5))
                                            .foregroundStyle(.tertiary)
                                            .padding(4)
                                    }
                                    .buttonStyle(.plain)
                                    .help(L10n.s(.copy, lang: lang))
                                }
                            }
                        }
                    }
                    .frame(maxHeight: 150)

                    if model.history.count > 1 && !model.isSearching {
                        HStack {
                            Spacer()
                            Button(L10n.s(.clearHistory, lang: lang)) { model.clearHistory() }
                                .buttonStyle(.plain)
                                .font(.system(size: 10))
                                .foregroundStyle(.tertiary)
                        }
                        .padding(.top, 2)
                    }
                }
                .transition(.opacity.combined(with: .move(edge: .top)))
            }
        }
    }

    // MARK: - Modelli

    private var modelsSection: some View {
        VStack(alignment: .leading, spacing: 7) {
            SectionHeader(title: L10n.s(.modelsSection, lang: lang),
                          expanded: showModels,
                          trailing: model.asrDisplayName) {
                if !showModels { model.refreshModels() }
                withAnimation(.snappy(duration: 0.26)) { showModels.toggle() }
            }

            if showModels {
                ModelSelectorView(model: model)
                    .transition(.opacity.combined(with: .move(edge: .top)))
            }
        }
    }

    // MARK: - Impostazioni

    private var settingsSection: some View {
        VStack(alignment: .leading, spacing: 9) {
            SectionHeader(title: L10n.s(.settingsSection, lang: lang), expanded: showSettings, trailing: nil) {
                if !showSettings { model.refreshAudioDevices() }
                withAnimation(.snappy(duration: 0.26)) { showSettings.toggle() }
            }

            if showSettings {
                VStack(alignment: .leading, spacing: 11) {
                    labeled(L10n.s(.hotkeySection, lang: lang)) {
                        ForEach(FlowHotkey.allCases) { key in
                            Chip(
                                label: key.localizedLabel(in: lang),
                                selected: model.selectedHotkey == key
                            ) { model.setHotkey(key) }
                        }
                    }

                    microphoneRow

                    labeled(L10n.s(.languageSection, lang: lang)) {
                        Chip(
                            label: L10n.s(.languageAuto, lang: lang),
                            selected: model.uiLanguagePreference == FlowLocalization.systemPreference
                        ) { model.setUILanguage(FlowLocalization.systemPreference) }
                        ForEach(FlowAppLanguage.allCases) { option in
                            Chip(
                                label: option.nativeName,
                                selected: model.uiLanguagePreference == option.rawValue
                            ) { model.setUILanguage(option.rawValue) }
                        }
                    }

                    labeled(L10n.s(.punctuationCleanup, lang: lang)) {
                        Chip(
                            label: L10n.s(.punctuationNoneChip, lang: lang),
                            selected: model.aiBackend == "none"
                        ) { model.setBackend("none") }
                        Chip(
                            label: L10n.s(.punctuationLocalChip, lang: lang),
                            selected: model.aiBackend == "local"
                        ) { model.setBackend("local") }
                    }
                    Text(L10n.s(.punctuationDescription, lang: lang))
                        .font(.caption).foregroundStyle(.secondary)

                    VStack(spacing: 6) {
                        ForEach(FlowPanelView.switchDefinitions, id: \.key) { row in
                            SwitchRow(
                                title: L10n.s(row.titleKey, lang: lang),
                                subtitle: row.subtitleKey.map { L10n.s($0, lang: lang) },
                                isOn: row.key == "live_preview" && !model.supportsLivePreview ? false : model.flag(row.key)
                            ) { model.toggle(row.key) }
                                .disabled(row.key == "live_preview" && !model.supportsLivePreview)
                        }
                    }

                    FlowWrap(spacing: 6) {
                        Button { model.editDictionary() } label: {
                            Label(L10n.s(.dictionaryButton, lang: lang), systemImage: "character.book.closed")
                                .font(.system(size: 10.5, weight: .medium))
                        }
                        .buttonStyle(SoftButtonStyle(tint: FlowTheme.think))
                        Button { model.editAliases() } label: {
                            Label(L10n.s(.aliasesButton, lang: lang), systemImage: "arrow.left.arrow.right")
                                .font(.system(size: 10.5, weight: .medium))
                        }
                        .buttonStyle(SoftButtonStyle(tint: FlowTheme.think))
                        Button { model.editSnippets() } label: {
                            Label(L10n.s(.snippetsButton, lang: lang), systemImage: "text.badge.plus")
                                .font(.system(size: 10.5, weight: .medium))
                        }
                        .buttonStyle(SoftButtonStyle(tint: FlowTheme.think))
                        Button { model.suggestDictionary() } label: {
                            Label(L10n.s(.suggestButton, lang: lang), systemImage: "wand.and.stars")
                                .font(.system(size: 10.5, weight: .medium))
                        }
                        .buttonStyle(SoftButtonStyle(tint: FlowTheme.think))
                    }

                    VStack(alignment: .leading, spacing: 6) {
                        if model.selectedHotkey == .fn {
                            Button { model.openKeyboardSettings() } label: {
                                HStack(spacing: 5) {
                                    Image(systemName: "globe")
                                        .font(.system(size: 10))
                                    Text(L10n.s(.fnEmojiSettingsLink, lang: lang))
                                        .font(.system(size: 10))
                                }
                                .foregroundStyle(.secondary)
                            }
                            .buttonStyle(.plain)
                        }

                        HStack(spacing: 10) {
                            Button { model.checkForUpdates(manual: true) } label: {
                                HStack(spacing: 4) {
                                    Image(systemName: "arrow.triangle.2.circlepath")
                                        .font(.system(size: 9.5))
                                    Text(L10n.s(.checkUpdatesButton, lang: lang))
                                        .font(.system(size: 10))
                                }
                                .foregroundStyle(.secondary)
                            }
                            .buttonStyle(.plain)
                            .disabled(model.isCheckingUpdates)

                            Spacer(minLength: 0)

                            Button { model.openOnboarding() } label: {
                                Text(L10n.s(.setupGuideLink, lang: lang))
                                    .font(.system(size: 10, weight: .medium))
                                    .foregroundStyle(FlowTheme.accent)
                            }
                            .buttonStyle(.plain)
                        }
                    }
                }
                .transition(.opacity.combined(with: .move(edge: .top)))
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

    private var microphoneRow: some View {
        VStack(alignment: .leading, spacing: 5) {
            Text(L10n.s(.microphoneSection, lang: lang).uppercased())
                .font(.system(size: 8.5, weight: .semibold))
                .foregroundStyle(.tertiary)

            Menu {
                Button {
                    model.setInputDevice(FlowAudioDevices.systemDefaultUID)
                } label: {
                    if model.selectedInputDeviceUID == FlowAudioDevices.systemDefaultUID {
                        Label(L10n.s(.systemDefaultMic, lang: lang), systemImage: "checkmark")
                    } else {
                        Text(L10n.s(.systemDefaultMic, lang: lang))
                    }
                }
                if !model.inputDevices.isEmpty {
                    Divider()
                    ForEach(model.inputDevices) { device in
                        Button {
                            model.setInputDevice(device.id)
                        } label: {
                            if model.selectedInputDeviceUID == device.id {
                                Label(device.name, systemImage: "checkmark")
                            } else {
                                Text(device.name)
                            }
                        }
                    }
                }
            } label: {
                HStack(spacing: 6) {
                    Image(systemName: "mic")
                        .font(.system(size: 10, weight: .semibold))
                        .foregroundStyle(FlowTheme.accent)
                    Text(selectedMicLabel)
                        .font(.system(size: 10.5, weight: .medium))
                        .lineLimit(1)
                    Spacer(minLength: 4)
                    Image(systemName: "chevron.up.chevron.down")
                        .font(.system(size: 8.5, weight: .semibold))
                        .foregroundStyle(.tertiary)
                }
                .padding(.horizontal, 9)
                .padding(.vertical, 5)
                .background(RoundedRectangle(cornerRadius: 8, style: .continuous).fill(Color.primary.opacity(0.06)))
            }
            .menuStyle(.borderlessButton)
        }
    }

    static let switchDefinitions: [(key: String, titleKey: FlowL10nKey, subtitleKey: FlowL10nKey?)] = [
        ("incremental_long_dictation", .switchIncrementalTitle, .switchIncrementalSubtitle),
        ("instant_paste", .switchInstantPasteTitle, .switchInstantPasteSubtitle),
        ("merge_bursts", .switchMergeBurstsTitle, .switchMergeBurstsSubtitle),
        ("live_preview", .switchLivePreviewTitle, nil),
        ("duck_audio_while_recording", .switchDuckAudioTitle, .switchDuckAudioSubtitle),
        ("remove_fillers", .switchRemoveFillersTitle, nil),
        ("verbal_commands", .switchVerbalCommandsTitle, nil),
        ("snippet_expansion", .switchSnippetsTitle, nil),
        ("sound_feedback", .switchSoundsTitle, nil),
        ("show_hud", .switchShowHUDTitle, nil),
        ("verify_paste", .switchVerifyPasteTitle, nil),
        ("keep_cleanup_warm", .switchKeepCleanupWarmTitle, .switchKeepCleanupWarmSubtitle),
        ("free_model_idle", .switchFreeModelIdleTitle, .switchFreeModelIdleSubtitle),
        ("launch_at_login", .switchLaunchAtLoginTitle, nil),
    ]

    private func labeled<C: View>(_ title: String, @ViewBuilder content: () -> C) -> some View {
        VStack(alignment: .leading, spacing: 5) {
            Text(title.uppercased())
                .font(.system(size: 8.5, weight: .semibold))
                .foregroundStyle(.tertiary)
            FlowWrap(spacing: 5) { content() }
        }
    }

    // MARK: - Footer

    private var footer: some View {
        HStack(spacing: 7) {
            Button { model.pasteLast() } label: {
                Label(L10n.s(.pasteLast, lang: lang), systemImage: "arrow.down.doc")
                    .font(.system(size: 11, weight: .medium))
            }
            .buttonStyle(SoftButtonStyle(tint: FlowTheme.accent, prominent: true))
            .disabled(model.history.isEmpty)

            Button { model.freeMemory() } label: {
                Image(systemName: "memorychip").font(.system(size: 11, weight: .semibold))
            }
            .buttonStyle(SoftButtonStyle(tint: .secondary))
            .help(L10n.s(.freeMemoryHelp, lang: lang))

            Button { model.reset() } label: {
                Image(systemName: "stop.circle").font(.system(size: 11, weight: .semibold))
            }
            .buttonStyle(SoftButtonStyle(tint: .secondary))
            .help(L10n.s(.stopResetHelp, lang: lang))

            Spacer(minLength: 0)

            Button { model.kofi() } label: {
                Image(systemName: "cup.and.saucer").font(.system(size: 11, weight: .semibold))
            }
            .buttonStyle(SoftButtonStyle(tint: .secondary))
            .help(L10n.s(.kofiHelp, lang: lang))

            Button { model.restart() } label: {
                Image(systemName: "arrow.clockwise").font(.system(size: 11, weight: .semibold))
            }
            .buttonStyle(SoftButtonStyle(tint: .secondary))
            .help(L10n.s(.restartFlow, lang: lang))

            Button { model.quit() } label: {
                Image(systemName: "power").font(.system(size: 11, weight: .semibold))
            }
            .buttonStyle(SoftButtonStyle(tint: .secondary))
            .help(L10n.s(.quit, lang: lang))
        }
    }
}

// MARK: - Pezzi di supporto

struct SectionHeader: View {
    let title: String
    let expanded: Bool
    let trailing: String?
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            HStack(spacing: 5) {
                Text(title.uppercased())
                    .font(.system(size: 9, weight: .semibold))
                    .foregroundStyle(.tertiary)
                if let trailing {
                    Text(trailing)
                        .font(.system(size: 8.5, weight: .semibold, design: .rounded))
                        .padding(.horizontal, 4).padding(.vertical, 1)
                        .background(Capsule().fill(Color.primary.opacity(0.08)))
                        .foregroundStyle(.tertiary)
                }
                Image(systemName: "chevron.down")
                    .font(.system(size: 7, weight: .bold))
                    .foregroundStyle(.quaternary)
                    .rotationEffect(.degrees(expanded ? 180 : 0))
                Spacer(minLength: 0)
            }
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
    }
}

struct HoverRowStyle: ButtonStyle {
    @State private var hovering = false

    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .background(RoundedRectangle(cornerRadius: 7, style: .continuous)
                .fill(hovering ? Color.primary.opacity(0.07) : .clear))
            .onHover { hovering = $0 }
            .opacity(configuration.isPressed ? 0.6 : 1)
    }
}

struct FlowMark: View {
    var tint: Color
    var active: Bool
    @State private var pulse = false

    var body: some View {
        ZStack {
            Circle()
                .fill(LinearGradient(colors: [tint.opacity(0.30), tint.opacity(0.12)],
                                     startPoint: .topLeading, endPoint: .bottomTrailing))
            Image(systemName: "waveform")
                .font(.system(size: 13, weight: .semibold))
                .foregroundStyle(tint)
                .scaleEffect(active && pulse ? 1.12 : 1)
        }
        .animation(active
                   ? .easeInOut(duration: 0.7).repeatForever(autoreverses: true)
                   : .easeOut(duration: 0.2), value: pulse)
        .onAppear { pulse = active }
        .onChange(of: active) { _, newValue in pulse = newValue }
    }
}
