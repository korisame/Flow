import FlowCore
import SwiftUI

/// Main Flow popover panel opened from the menu bar item.
/// Uses a predictable 3-tab layout (Home | Models | Settings) to stay compact on any Mac screen.
struct FlowPanelView: View {
    @Environment(\.colorScheme) private var scheme
    @Bindable var model: FlowUIModel

    private var lang: FlowAppLanguage { model.activeLanguage }
    private var look: (color: Color, symbol: String, label: String) {
        FlowTheme.look(for: model.state, mode: model.activeDictationMode, language: lang)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 11) {
            header
            if let update = model.availableUpdate { updateBanner(update) }
            if model.needsPermission { permissionBanner }

            FlowSegmentedTabs(tabs: FlowPanelTab.allCases, selection: $model.selectedTab) { tab in
                tab.title(in: lang)
            }
            .onChange(of: model.selectedTab) { _, tab in
                if tab == .models { model.refreshModels() }
                if tab == .settings { model.refreshAudioDevices() }
            }

            Group {
                switch model.selectedTab {
                case .home: homeTab
                case .models: modelsTab
                case .settings: settingsTab
                }
            }
            .frame(height: 392, alignment: .top)

            footer
        }
        .padding(15)
        .frame(width: 392)
        .background(FlowBackdrop().ignoresSafeArea())
        .animation(.smooth(duration: 0.25), value: model.state)
    }

    // MARK: - Header

    private var header: some View {
        let dotColor: Color = model.needsPermission
            ? FlowTheme.warn
            : (model.state == .idle ? FlowTheme.ready : look.color)
        let statusText: String = (model.state == .idle && !model.needsPermission)
            ? model.asrDisplayName
            : model.statusLine

        return HStack(spacing: 10) {
            FlowMark(
                tint: model.state.isLive ? FlowTheme.live : (model.needsPermission ? FlowTheme.warn : FlowTheme.accent),
                active: model.state.isLive
            )
            .frame(width: 28, height: 28)

            VStack(alignment: .leading, spacing: 1) {
                HStack(spacing: 6) {
                    Text("Flow").font(.system(size: 14, weight: .semibold))
                    Button { model.openWhatsNew() } label: {
                        Text(APP_VERSION)
                            .font(.system(size: 9.5, weight: .semibold, design: .rounded))
                            .padding(.horizontal, 6).padding(.vertical, 1.5)
                            .background(Capsule().fill(FlowTheme.accent.opacity(scheme == .dark ? 0.18 : 0.14)))
                            .foregroundStyle(FlowTheme.accent)
                    }
                    .buttonStyle(.plain)
                    .help(L10n.f(.whatsNewWindowTitle, APP_VERSION, lang: lang))
                }
                HStack(spacing: 5) {
                    Circle().fill(dotColor).frame(width: 5.5, height: 5.5)
                    Text(statusText)
                        .font(.system(size: 10.5))
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                        .truncationMode(.tail)
                }
            }

            Spacer(minLength: 4)

            HStack(spacing: 6) {
                Button { model.openHub(tab: .meetings) } label: {
                    Image(systemName: "person.2.wave.2")
                        .font(.system(size: 12, weight: .semibold))
                        .foregroundStyle(.secondary)
                        .padding(6)
                        .background(
                            RoundedRectangle(cornerRadius: 8, style: .continuous)
                                .fill(FlowTheme.controlFill(for: scheme))
                                .overlay(
                                    RoundedRectangle(cornerRadius: 8, style: .continuous)
                                        .strokeBorder(FlowTheme.controlStroke(for: scheme), lineWidth: 0.75)
                                )
                        )
                }
                .buttonStyle(.plain)
                .help(L10n.s(.guideOpenMeetingsHub, lang: lang))

                Button { model.openHub() } label: {
                    Image(systemName: "chart.bar.doc.horizontal")
                        .font(.system(size: 12, weight: .semibold))
                        .foregroundStyle(.secondary)
                        .padding(6)
                        .background(
                            RoundedRectangle(cornerRadius: 8, style: .continuous)
                                .fill(FlowTheme.controlFill(for: scheme))
                                .overlay(
                                    RoundedRectangle(cornerRadius: 8, style: .continuous)
                                        .strokeBorder(FlowTheme.controlStroke(for: scheme), lineWidth: 0.75)
                                )
                        )
                }
                .buttonStyle(.plain)
                .help(L10n.s(.openFlowHub, lang: lang))
            }
        }
    }

    private func updateBanner(_ update: FlowUpdateInfo) -> some View {
        HStack(spacing: 8) {
            Button { model.openUpdateRelease() } label: {
                HStack(spacing: 7) {
                    Image(systemName: "arrow.down.app.fill")
                    Text(model.isDownloadingUpdate
                         ? (model.updateStatusMessage ?? L10n.s(.downloadingUpdateStatus, lang: lang))
                         : L10n.f(.updateAvailableBanner, update.version, lang: lang))
                        .font(.system(size: 11, weight: .medium))
                        .lineLimit(1)
                    Spacer(minLength: 0)
                }
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)

            if update.dmgDownloadURL != nil && !model.isDownloadingUpdate {
                Button { model.installAvailableUpdate() } label: {
                    Text(L10n.s(.installUpdateButton, lang: lang))
                        .font(.system(size: 10, weight: .semibold))
                        .padding(.horizontal, 7.5)
                        .padding(.vertical, 2.5)
                        .background(Capsule().fill(FlowTheme.ready.opacity(0.20)))
                        .foregroundStyle(FlowTheme.ready)
                }
                .buttonStyle(.plain)
            } else if model.isDownloadingUpdate {
                ProgressView().controlSize(.mini)
            }

            Button { model.dismissUpdateBanner() } label: {
                Image(systemName: "xmark")
                    .font(.system(size: 9, weight: .semibold))
                    .foregroundStyle(FlowTheme.ready.opacity(0.85))
                    .padding(3)
            }
            .buttonStyle(.plain)
        }
        .foregroundStyle(FlowTheme.ready)
        .padding(.horizontal, 10)
        .padding(.vertical, 7.5)
        .background(
            RoundedRectangle(cornerRadius: 10, style: .continuous)
                .fill(FlowTheme.ready.opacity(scheme == .dark ? 0.14 : 0.11))
                .overlay(
                    RoundedRectangle(cornerRadius: 10, style: .continuous)
                        .strokeBorder(FlowTheme.ready.opacity(0.28), lineWidth: 0.75)
                )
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
            .padding(9)
            .background(
                RoundedRectangle(cornerRadius: 10, style: .continuous)
                    .fill(FlowTheme.warn.opacity(scheme == .dark ? 0.14 : 0.11))
                    .overlay(
                        RoundedRectangle(cornerRadius: 10, style: .continuous)
                            .strokeBorder(FlowTheme.warn.opacity(0.30), lineWidth: 0.75)
                    )
            )
        }
        .buttonStyle(.plain)
    }

    // MARK: - Home Tab

    private var homeTab: some View {
        VStack(alignment: .leading, spacing: 10) {
            interactiveStage
            StatsStrip(
                count: model.stats.count,
                words: model.stats.words,
                avgSeconds: model.stats.avg,
                lang: lang
            )
            historyBlock
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
    }

    private var interactiveStage: some View {
        let isLive = model.state.isLive
        let isBusy = model.state.isBusy
        let controlTint: Color = isLive ? FlowTheme.live : (isBusy ? FlowTheme.warn : FlowTheme.accent)
        let waveTint: Color = isLive ? FlowTheme.live : FlowTheme.accent
        let hotkeyLabel = model.selectedHotkey.localizedLabel(in: lang)
        let micDisabled = isBusy || model.isSwitchingEngine || model.downloadingModelID != nil

        return VStack(alignment: .leading, spacing: 9) {
            HStack(spacing: 11) {
                Button {
                    model.toggleHandsFreeRecording()
                } label: {
                    ZStack {
                        Circle()
                            .fill(controlTint.opacity(scheme == .dark ? 0.19 : 0.14))
                            .overlay(
                                Circle().strokeBorder(controlTint.opacity(0.35), lineWidth: 1)
                            )
                        Image(systemName: isLive ? "stop.fill" : (isBusy ? look.symbol : "mic.fill"))
                            .font(.system(size: 13.5, weight: .semibold))
                            .foregroundStyle(controlTint)
                        if isBusy { BusyHalo(tint: controlTint) }
                    }
                    .frame(width: 38, height: 38)
                    .contentShape(Circle())
                }
                .buttonStyle(.plain)
                .disabled(micDisabled)
                .help(L10n.s(isLive ? .stageClickToStop : .stageClickToDictate, lang: lang))

                VStack(alignment: .leading, spacing: 4) {
                    if isLive {
                        HStack(spacing: 6) {
                            Text(look.label)
                                .font(.system(size: 13, weight: .semibold))
                            if let since = model.recordingSince {
                                TimelineView(.periodic(from: .now, by: 0.2)) { ctx in
                                    Text(FlowTheme.compactDuration(ctx.date.timeIntervalSince(since)))
                                        .font(.system(size: 11, weight: .semibold, design: .rounded))
                                        .monospacedDigit()
                                        .foregroundStyle(FlowTheme.live)
                                }
                            }
                        }
                        HStack(spacing: 5) {
                            KeycapBadge(text: "Esc")
                            Text(L10n.s(.keycapCancel, lang: lang))
                                .font(.system(size: 10))
                                .foregroundStyle(.secondary)
                        }
                    } else if isBusy {
                        Text(look.label)
                            .font(.system(size: 13, weight: .semibold))
                        Text(hint)
                            .font(.system(size: 10))
                            .foregroundStyle(.secondary)
                    } else {
                        Text(L10n.s(.stageClickToDictate, lang: lang))
                            .font(.system(size: 12, weight: .semibold))
                            .lineLimit(1)
                        HStack(spacing: 6) {
                            HStack(spacing: 3.5) {
                                KeycapBadge(text: hotkeyLabel)
                                Text(L10n.s(.keycapHold, lang: lang))
                                    .font(.system(size: 9.5))
                                    .foregroundStyle(.secondary)
                            }
                            Text("·")
                                .font(.system(size: 9.5))
                                .foregroundStyle(.tertiary)
                            HStack(spacing: 3.5) {
                                KeycapBadge(text: "\(hotkeyLabel) ×2")
                                Text(L10n.s(.keycapHandsFree, lang: lang))
                                    .font(.system(size: 9.5))
                                    .foregroundStyle(.secondary)
                            }
                        }
                        if let promptHotkey = model.selectedPromptHotkey.hotkey {
                            HStack(spacing: 4) {
                                KeycapBadge(text: promptHotkey.localizedLabel(in: lang))
                                Text(L10n.s(.guideShowMeModePrompt, lang: lang))
                                    .font(.system(size: 9.5, weight: .medium))
                                    .foregroundStyle(FlowTheme.promptAccent)
                            }
                        }
                    }
                }

                Spacer(minLength: 4)

                Waveform(
                    level: model.micLevel,
                    active: isLive,
                    bars: 16,
                    tint: waveTint,
                    height: 28
                )
                .frame(width: 74)
            }

            if !model.preview.isEmpty, isLive {
                Text(model.preview)
                    .font(.system(size: 11))
                    .foregroundStyle(.secondary)
                    .lineLimit(2)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .transition(.opacity)
            }
        }
        .padding(11)
        .background(
            RoundedRectangle(cornerRadius: 13, style: .continuous)
                .fill(FlowTheme.cardFill(for: scheme))
                .overlay(
                    RoundedRectangle(cornerRadius: 13, style: .continuous)
                        .strokeBorder(
                            isLive ? FlowTheme.live.opacity(0.45) : FlowTheme.cardStroke(for: scheme),
                            lineWidth: isLive ? 1 : 0.75
                        )
                )
        )
    }

    private var hint: String {
        switch model.state {
        case .loading: return L10n.s(.hintLoadingModel, lang: lang)
        case .recording, .handsFree, .transcribing: return L10n.s(.hintPressEsc, lang: lang)
        default: return L10n.f(.hintHotkeyShortcuts, model.selectedHotkey.localizedLabel(in: lang), lang: lang)
        }
    }

    private var historyBlock: some View {
        VStack(alignment: .leading, spacing: 7) {
            HStack(spacing: 6) {
                Text(L10n.s(.recentDictations, lang: lang).uppercased())
                    .font(.system(size: 9, weight: .semibold))
                    .foregroundStyle(.secondary)
                if !model.history.isEmpty {
                    Text("\(model.history.count)")
                        .font(.system(size: 8.5, weight: .semibold, design: .rounded))
                        .padding(.horizontal, 5)
                        .padding(.vertical, 1)
                        .background(Capsule().fill(FlowTheme.controlFill(for: scheme)))
                        .foregroundStyle(.secondary)
                }
                Spacer(minLength: 4)
                if model.history.count > 1 && !model.isSearching {
                    Button(L10n.s(.clearHistory, lang: lang)) { model.clearHistory() }
                        .buttonStyle(.plain)
                        .font(.system(size: 9.5, weight: .medium))
                        .foregroundStyle(.secondary)
                }
            }

            if model.history.count > 1 {
                HStack(spacing: 6) {
                    Image(systemName: "magnifyingglass")
                        .font(.system(size: 10))
                        .foregroundStyle(.secondary)
                    TextField(L10n.s(.searchHistoryPlaceholder, lang: lang), text: $model.searchQuery)
                        .textFieldStyle(.plain)
                        .font(.system(size: 11))
                    if !model.searchQuery.isEmpty {
                        Button { model.searchQuery = "" } label: {
                            Image(systemName: "xmark.circle.fill")
                                .font(.system(size: 10))
                                .foregroundStyle(.secondary)
                        }
                        .buttonStyle(.plain)
                    }
                }
                .padding(.horizontal, 9)
                .padding(.vertical, 5.5)
                .background(
                    RoundedRectangle(cornerRadius: 8.5, style: .continuous)
                        .fill(FlowTheme.controlFill(for: scheme))
                        .overlay(
                            RoundedRectangle(cornerRadius: 8.5, style: .continuous)
                                .strokeBorder(FlowTheme.controlStroke(for: scheme), lineWidth: 0.75)
                        )
                )
            }

            if let last = model.history.first, !model.isSearching {
                HStack(spacing: 6) {
                    Button { model.paste(last.text) } label: {
                        HStack(spacing: 8) {
                            Image(systemName: "arrow.down.doc")
                                .font(.system(size: 10.5, weight: .semibold))
                                .foregroundStyle(FlowTheme.accent)
                            Text(last.text)
                                .font(.system(size: 11, weight: .medium))
                                .lineLimit(2)
                                .multilineTextAlignment(.leading)
                                .foregroundStyle(.primary)
                            Spacer(minLength: 4)
                            Text(L10n.s(.paste, lang: lang))
                                .font(.system(size: 9.5, weight: .semibold))
                                .padding(.horizontal, 6.5)
                                .padding(.vertical, 2.5)
                                .background(Capsule().fill(FlowTheme.accent.opacity(scheme == .dark ? 0.18 : 0.13)))
                                .foregroundStyle(FlowTheme.accent)
                        }
                        .padding(.horizontal, 10)
                        .padding(.vertical, 8)
                        .background(
                            RoundedRectangle(cornerRadius: 10.5, style: .continuous)
                                .fill(FlowTheme.cardFill(for: scheme))
                                .overlay(
                                    RoundedRectangle(cornerRadius: 10.5, style: .continuous)
                                        .strokeBorder(FlowTheme.cardStroke(for: scheme), lineWidth: 0.75)
                                )
                        )
                        .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)

                    CopyIconButton(
                        icon: "doc.on.clipboard",
                        fontSize: 10.5,
                        padding: 8.5,
                        withSurface: true,
                        help: L10n.s(.copyToClipboard, lang: lang)
                    ) {
                        model.copy(last.text)
                    }
                }
            } else if model.history.isEmpty {
                Text(L10n.s(.noDictationsYet, lang: lang))
                    .font(.system(size: 11))
                    .foregroundStyle(.secondary)
                    .padding(.vertical, 8)
            }

            ScrollView(.vertical, showsIndicators: true) {
                VStack(spacing: 2.5) {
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
                                .padding(.horizontal, 8)
                                .padding(.vertical, 4.5)
                                .contentShape(Rectangle())
                            }
                            .buttonStyle(HoverRowStyle())

                            CopyIconButton(
                                icon: "doc.on.doc",
                                fontSize: 9.5,
                                padding: 4.5,
                                withSurface: false,
                                help: L10n.s(.copy, lang: lang)
                            ) {
                                model.copy(row.text)
                            }
                        }
                    }
                }
            }
            .frame(maxHeight: .infinity)

            if model.hasRecoveryAudio {
                HStack(spacing: 12) {
                    Button { model.retranscribeLastAudio() } label: {
                        Label(L10n.s(.retranscribeLastAudio, lang: lang), systemImage: "arrow.clockwise")
                    }
                    .disabled(model.state.isLive || model.state.isBusy)

                    Button { model.openRecoveryAudio() } label: {
                        Label(L10n.s(.recentAudio, lang: lang), systemImage: "waveform")
                    }
                    Spacer()
                }
                .buttonStyle(.plain)
                .font(.system(size: 10, weight: .medium))
                .foregroundStyle(FlowTheme.accent)
                .padding(.top, 2)
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
    }

    // MARK: - Models Tab

    private var modelsTab: some View {
        ScrollView(.vertical, showsIndicators: true) {
            ModelSelectorView(model: model)
                .padding(.trailing, 2)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
    }

    // MARK: - Settings Tab (3 thematic cards)

    private var settingsTab: some View {
        ScrollView(.vertical, showsIndicators: true) {
            VStack(alignment: .leading, spacing: 10) {
                SettingsCard(title: L10n.s(.settingsCardDictation, lang: lang), icon: "mic.fill") {
                    VStack(alignment: .leading, spacing: 9) {
                        labeled(L10n.s(.hotkeySection, lang: lang)) {
                            ForEach(FlowHotkey.allCases) { key in
                                Chip(
                                    label: key.localizedLabel(in: lang),
                                    selected: model.selectedHotkey == key
                                ) { model.setHotkey(key) }
                            }
                        }

                        labeled(L10n.s(.promptHotkeySection, lang: lang)) {
                            ForEach(FlowOptionalHotkey.allCases) { opt in
                                let conflicts = opt.hotkey == model.selectedHotkey
                                Chip(
                                    label: opt.localizedLabel(in: lang),
                                    selected: model.selectedPromptHotkey == opt,
                                    tint: FlowTheme.promptAccent,
                                    disabled: conflicts
                                ) {
                                    model.setPromptHotkey(opt)
                                }
                            }
                        }

                        if model.selectedHotkey == .fn {
                            Button { model.openKeyboardSettings() } label: {
                                HStack(spacing: 5) {
                                    Image(systemName: "globe").font(.system(size: 10))
                                    Text(L10n.s(.fnEmojiSettingsLink, lang: lang)).font(.system(size: 10))
                                }
                                .foregroundStyle(.secondary)
                            }
                            .buttonStyle(.plain)
                        }

                        microphoneRow

                        labeled(L10n.s(.hudPositionSection, lang: lang)) {
                            ForEach(FlowHUDPosition.allCases) { pos in
                                Chip(
                                    label: pos.localizedLabel(in: lang),
                                    selected: model.hudPosition == pos
                                ) { model.setHUDPosition(pos) }
                            }
                        }

                        Divider().opacity(0.35)

                        switchList(for: [
                            "show_hud",
                            "duck_audio_while_recording",
                            "live_preview",
                            "incremental_long_dictation",
                            "sound_feedback",
                        ])
                    }
                }

                SettingsCard(title: L10n.s(.settingsCardTextCommands, lang: lang), icon: "textformat.abc") {
                    VStack(alignment: .leading, spacing: 9) {
                        labeled(L10n.s(.punctuationCleanup, lang: lang)) {
                            Chip(
                                label: L10n.s(.punctuationNoneChip, lang: lang),
                                selected: model.aiBackend == "none"
                            ) { model.setBackend("none") }
                            Chip(
                                label: L10n.s(.punctuationLocalChip, lang: lang),
                                selected: model.aiBackend == "local"
                            ) { model.setBackend("local") }
                            Chip(
                                label: model.appleIntelligenceAvailable
                                    ? L10n.s(.aiBackendAppleChip, lang: lang)
                                    : L10n.s(.aiBackendAppleUnavailableChip, lang: lang),
                                selected: model.aiBackend == "apple",
                                tint: FlowTheme.ready,
                                disabled: !model.appleIntelligenceAvailable
                            ) {
                                model.setBackend("apple")
                            }
                        }
                        Text(L10n.s(model.aiBackend == "apple" ? .aiBackendAppleDescription : .punctuationDescription, lang: lang))
                            .font(.system(size: 9.5))
                            .foregroundStyle(.secondary)

                        switchList(for: [
                            "voice_command_mode",
                            "smart_app_modes",
                            "prompt_voice_send",
                            "screen_context_grounding",
                            "auto_learn_dictionary",
                            "auto_learn_autopromote",
                            "smart_itn",
                            "noise_suppression",
                            "acoustic_vocab_boost",
                            "instant_paste",
                            "verify_paste",
                            "merge_bursts",
                            "remove_fillers",
                            "verbal_commands",
                            "snippet_expansion",
                        ])

                        Divider().opacity(0.35)

                        FlowWrap(spacing: 6) {
                            Button { model.editDictionary() } label: {
                                Label(L10n.s(.dictionaryButton, lang: lang), systemImage: "character.book.closed")
                                    .font(.system(size: 10.5, weight: .medium))
                            }
                            .buttonStyle(SoftButtonStyle(tint: FlowTheme.accent))
                            Button { model.editAliases() } label: {
                                Label(L10n.s(.aliasesButton, lang: lang), systemImage: "arrow.left.arrow.right")
                                    .font(.system(size: 10.5, weight: .medium))
                            }
                            .buttonStyle(SoftButtonStyle(tint: FlowTheme.accent))
                            Button { model.editSnippets() } label: {
                                Label(L10n.s(.snippetsButton, lang: lang), systemImage: "text.badge.plus")
                                    .font(.system(size: 10.5, weight: .medium))
                            }
                            .buttonStyle(SoftButtonStyle(tint: FlowTheme.accent))
                            Button { model.suggestDictionary() } label: {
                                Label(L10n.s(.suggestButton, lang: lang), systemImage: "wand.and.stars")
                                    .font(.system(size: 10.5, weight: .medium))
                            }
                            .buttonStyle(SoftButtonStyle(tint: FlowTheme.accent))
                        }
                    }
                }

                SettingsCard(title: L10n.s(.settingsCardSystem, lang: lang), icon: "gearshape.2") {
                    VStack(alignment: .leading, spacing: 9) {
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

                        switchList(for: [
                            "keep_cleanup_warm",
                            "free_model_idle",
                            "launch_at_login",
                        ])

                        Divider().opacity(0.35)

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

                            Button { model.openWhatsNew() } label: {
                                Text(L10n.s(.whatsNewLink, lang: lang))
                                    .font(.system(size: 10, weight: .medium))
                                    .foregroundStyle(FlowTheme.accent)
                            }
                            .buttonStyle(.plain)

                            Button { model.openOnboarding() } label: {
                                Text(L10n.s(.setupGuideLink, lang: lang))
                                    .font(.system(size: 10, weight: .medium))
                                    .foregroundStyle(FlowTheme.accent)
                            }
                            .buttonStyle(.plain)
                        }
                    }
                }
            }
            .padding(.trailing, 2)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
    }

    private func switchList(for keys: [String]) -> some View {
        let rows = keys.compactMap { key in Self.switchDefinitions.first(where: { $0.key == key }) }
        return VStack(spacing: 7) {
            ForEach(rows, id: \.key) { row in
                SwitchRow(
                    title: L10n.s(row.titleKey, lang: lang),
                    subtitle: row.subtitleKey.map { L10n.s($0, lang: lang) },
                    isOn: row.key == "live_preview" && !model.supportsLivePreview ? false : model.flag(row.key, default: row.defaultValue)
                ) { model.toggle(row.key) }
                    .disabled(row.key == "live_preview" && !model.supportsLivePreview)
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
                .foregroundStyle(.secondary)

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
                }
            }
            .menuStyle(.borderlessButton)
            .menuIndicator(.hidden)
            .padding(.leading, 9)
            .padding(.trailing, 24)
            .padding(.vertical, 5.5)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(
                RoundedRectangle(cornerRadius: 8, style: .continuous)
                    .fill(FlowTheme.controlFill(for: scheme))
                    .overlay(
                        RoundedRectangle(cornerRadius: 8, style: .continuous)
                            .strokeBorder(FlowTheme.controlStroke(for: scheme), lineWidth: 0.75)
                    )
            )
            .overlay(alignment: .trailing) {
                Image(systemName: "chevron.up.chevron.down")
                    .font(.system(size: 8.5, weight: .semibold))
                    .foregroundStyle(.secondary)
                    .padding(.trailing, 9)
                    .allowsHitTesting(false)
            }
        }
    }

    static let switchDefinitions: [(key: String, titleKey: FlowL10nKey, subtitleKey: FlowL10nKey?, defaultValue: Bool)] = [
        ("incremental_long_dictation", .switchIncrementalTitle, .switchIncrementalSubtitle, true),
        ("instant_paste", .switchInstantPasteTitle, .switchInstantPasteSubtitle, true),
        ("merge_bursts", .switchMergeBurstsTitle, .switchMergeBurstsSubtitle, true),
        ("live_preview", .switchLivePreviewTitle, nil, true),
        ("duck_audio_while_recording", .switchDuckAudioTitle, .switchDuckAudioSubtitle, true),
        ("voice_command_mode", .switchVoiceCommandTitle, .switchVoiceCommandSubtitle, true),
        ("smart_app_modes", .switchSmartAppModesTitle, .switchSmartAppModesSubtitle, true),
        ("prompt_voice_send", .switchPromptVoiceSendTitle, .switchPromptVoiceSendSubtitle, false),
        ("screen_context_grounding", .switchScreenContextTitle, .switchScreenContextSubtitle, true),
        ("auto_learn_dictionary", .switchAutoLearnTitle, .switchAutoLearnSubtitle, true),
        ("auto_learn_autopromote", .switchAutoPromoteTitle, .switchAutoPromoteSubtitle, false),
        ("smart_itn", .switchSmartITNTitle, .switchSmartITNSubtitle, true),
        ("noise_suppression", .switchNoiseSuppressionTitle, .switchNoiseSuppressionSubtitle, false),
        ("acoustic_vocab_boost", .switchAcousticBoostTitle, .switchAcousticBoostSubtitle, false),
        ("remove_fillers", .switchRemoveFillersTitle, nil, true),
        ("verbal_commands", .switchVerbalCommandsTitle, nil, true),
        ("snippet_expansion", .switchSnippetsTitle, nil, true),
        ("sound_feedback", .switchSoundsTitle, nil, true),
        ("show_hud", .switchShowHUDTitle, nil, true),
        ("verify_paste", .switchVerifyPasteTitle, nil, true),
        ("keep_cleanup_warm", .switchKeepCleanupWarmTitle, .switchKeepCleanupWarmSubtitle, true),
        ("free_model_idle", .switchFreeModelIdleTitle, .switchFreeModelIdleSubtitle, true),
        ("launch_at_login", .switchLaunchAtLoginTitle, nil, false),
    ]

    private func labeled<C: View>(_ title: String, @ViewBuilder content: () -> C) -> some View {
        VStack(alignment: .leading, spacing: 5) {
            Text(title.uppercased())
                .font(.system(size: 8.5, weight: .semibold))
                .foregroundStyle(.secondary)
            FlowWrap(spacing: 5) { content() }
        }
    }

    // MARK: - Footer

    private var footer: some View {
        HStack(spacing: 6) {
            Button { model.openHub() } label: {
                Label(L10n.s(.hubWindowTitle, lang: lang), systemImage: "chart.bar.doc.horizontal")
                    .font(.system(size: 10.5, weight: .medium))
            }
            .buttonStyle(SoftButtonStyle(tint: FlowTheme.accent))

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

// MARK: - Support Views

struct HoverRowStyle: ButtonStyle {
    @Environment(\.colorScheme) private var scheme
    @State private var hovering = false

    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .background(
                RoundedRectangle(cornerRadius: 7, style: .continuous)
                    .fill(hovering ? FlowTheme.controlFill(for: scheme) : .clear)
            )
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
                .fill(LinearGradient(colors: [tint.opacity(0.28), tint.opacity(0.12)],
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
