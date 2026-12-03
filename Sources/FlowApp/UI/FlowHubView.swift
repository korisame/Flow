import AVFoundation
import AppKit
import FlowCore
import Observation
import SwiftUI

/// Lightweight audio player for reviewing the 5 retained local recovery WAV files.
@MainActor
@Observable
final class RecoveryAudioPlayer: NSObject, AVAudioPlayerDelegate {
    var playingURL: URL?
    var isPlaying: Bool = false
    var currentTime: TimeInterval = 0
    var duration: TimeInterval = 0

    private var player: AVAudioPlayer?
    private var progressTimer: Timer?

    func togglePlay(_ url: URL) {
        if playingURL == url, let player {
            if player.isPlaying {
                player.pause()
                isPlaying = false
                stopTimer()
            } else {
                player.play()
                isPlaying = true
                startTimer()
            }
            return
        }

        stop()
        do {
            let next = try AVAudioPlayer(contentsOf: url)
            next.delegate = self
            next.prepareToPlay()
            guard next.play() else { return }
            player = next
            playingURL = url
            duration = max(0.01, next.duration)
            currentTime = 0
            isPlaying = true
            startTimer()
        } catch {
            flowLog("[hub-audio] playback failed: \(error.localizedDescription)")
        }
    }

    func stop() {
        stopTimer()
        player?.stop()
        player = nil
        playingURL = nil
        isPlaying = false
        currentTime = 0
        duration = 0
    }

    private func startTimer() {
        stopTimer()
        progressTimer = Timer.scheduledTimer(withTimeInterval: 1.0 / 15.0, repeats: true) { [weak self] _ in
            Task { @MainActor [weak self] in
                guard let self, let player = self.player else { return }
                self.currentTime = player.currentTime
                if !player.isPlaying && self.isPlaying {
                    self.stop()
                }
            }
        }
    }

    private func stopTimer() {
        progressTimer?.invalidate()
        progressTimer = nil
    }

    nonisolated func audioPlayerDidFinishPlaying(_ player: AVAudioPlayer, successfully flag: Bool) {
        Task { @MainActor [weak self] in
            self?.stop()
        }
    }
}

/// Hosts the native Flow Hub window (analytics, searchable history, top apps, and recent audio player).
@MainActor
final class FlowHubWindowController: NSObject, NSWindowDelegate {
    private var window: NSWindow?
    private let player = RecoveryAudioPlayer()

    func show(model: FlowUIModel, tab: FlowHubTab) {
        model.selectedHubTab = tab
        model.reloadHistory()
        model.reloadVocabulary()

        if let window {
            window.title = L10n.s(.hubWindowTitle, lang: model.activeLanguage)
            window.makeKeyAndOrderFront(nil)
            NSApp.activate(ignoringOtherApps: true)
            return
        }

        let hosting = NSHostingController(rootView: FlowHubView(model: model, player: player))
        let win = NSWindow(contentViewController: hosting)
        win.title = L10n.s(.hubWindowTitle, lang: model.activeLanguage)
        win.titlebarAppearsTransparent = true
        win.styleMask = [.titled, .closable, .resizable, .miniaturizable, .fullSizeContentView]
        win.isMovableByWindowBackground = true
        win.setContentSize(NSSize(width: 680, height: 540))
        win.minSize = NSSize(width: 560, height: 440)
        win.center()
        win.isReleasedWhenClosed = false
        win.delegate = self
        self.window = win

        win.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
    }

    func updateWindowTitle(language: FlowAppLanguage) {
        window?.title = L10n.s(.hubWindowTitle, lang: language)
    }

    func windowWillClose(_ notification: Notification) {
        player.stop()
        window = nil
    }
}

struct FlowHubView: View {
    @Environment(\.colorScheme) private var scheme
    @Bindable var model: FlowUIModel
    @Bindable var player: RecoveryAudioPlayer

    @State private var confirmClearHistory = false

    private var lang: FlowAppLanguage { model.activeLanguage }

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            headerBar
            summaryRow
            if !model.topApps.isEmpty { topAppsBar }

            FlowSegmentedTabs(tabs: FlowHubTab.allCases, selection: $model.selectedHubTab) { tab in
                tab.title(in: lang)
            }

            Group {
                switch model.selectedHubTab {
                case .history: historyTab
                case .audio: audioTab
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        }
        .padding(.top, 34)
        .padding(.horizontal, 20)
        .padding(.bottom, 18)
        .frame(minWidth: 560, minHeight: 440)
        .background(FlowBackdrop().ignoresSafeArea())
        .onAppear {
            model.reloadHistory()
            model.reloadVocabulary()
        }
    }

    // MARK: - Header & Summary

    private var headerBar: some View {
        HStack(spacing: 10) {
            FlowMark(tint: FlowTheme.accent, active: model.state.isLive)
                .frame(width: 30, height: 30)

            VStack(alignment: .leading, spacing: 1) {
                Text(L10n.s(.hubWindowTitle, lang: lang))
                    .font(.system(size: 15, weight: .bold))
                Text(model.asrDisplayName)
                    .font(.system(size: 11))
                    .foregroundStyle(.secondary)
            }

            Spacer()

            Button {
                model.reloadHistory()
                model.reloadVocabulary()
            } label: {
                Label(L10n.s(.hubRefresh, lang: lang), systemImage: "arrow.clockwise")
                    .font(.system(size: 11, weight: .medium))
            }
            .buttonStyle(SoftButtonStyle(tint: .secondary))
        }
    }

    private var summaryRow: some View {
        HStack(spacing: 10) {
            StatsStrip(
                count: model.stats.count,
                words: model.stats.words,
                avgSeconds: model.stats.avg,
                lang: lang
            )

            HStack(spacing: 6) {
                Image(systemName: "text.badge.plus")
                    .font(.system(size: 11, weight: .medium))
                    .foregroundStyle(.secondary)
                VStack(alignment: .leading, spacing: 0) {
                    Text("\(model.activeSnippetCount)")
                        .font(.system(size: 12, weight: .semibold, design: .rounded))
                        .monospacedDigit()
                    Text(L10n.s(.hubActiveSnippets, lang: lang))
                        .font(.system(size: 9))
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                }
            }
            .padding(.horizontal, 14)
            .padding(.vertical, 7.5)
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

    private var topAppsBar: some View {
        VStack(alignment: .leading, spacing: 5) {
            Text(L10n.s(.hubTopApps, lang: lang).uppercased())
                .font(.system(size: 9, weight: .semibold))
                .foregroundStyle(.secondary)

            FlowWrap(spacing: 6) {
                ForEach(Array(model.topApps.enumerated()), id: \.offset) { _, app in
                    HStack(spacing: 5) {
                        Text(app.name)
                            .font(.system(size: 10.5, weight: .medium))
                        Text("\(app.count)")
                            .font(.system(size: 9.5, weight: .semibold, design: .rounded))
                            .monospacedDigit()
                            .foregroundStyle(.secondary)
                    }
                    .padding(.horizontal, 8.5)
                    .padding(.vertical, 4)
                    .background(
                        Capsule().fill(FlowTheme.cardFill(for: scheme))
                    )
                    .overlay(
                        Capsule().strokeBorder(FlowTheme.cardStroke(for: scheme), lineWidth: 0.75)
                    )
                }
            }
        }
    }

    // MARK: - History Tab

    private var historyTab: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 8) {
                HStack(spacing: 6) {
                    Image(systemName: "magnifyingglass")
                        .font(.system(size: 10.5))
                        .foregroundStyle(.secondary)
                    TextField(L10n.s(.searchHistoryPlaceholder, lang: lang), text: $model.hubSearchQuery)
                        .textFieldStyle(.plain)
                        .font(.system(size: 11.5))
                    if !model.hubSearchQuery.isEmpty {
                        Button { model.hubSearchQuery = "" } label: {
                            Image(systemName: "xmark.circle.fill")
                                .font(.system(size: 10.5))
                                .foregroundStyle(.secondary)
                        }
                        .buttonStyle(.plain)
                    }
                }
                .padding(.horizontal, 9)
                .padding(.vertical, 6)
                .background(
                    RoundedRectangle(cornerRadius: 8.5, style: .continuous)
                        .fill(FlowTheme.controlFill(for: scheme))
                        .overlay(
                            RoundedRectangle(cornerRadius: 8.5, style: .continuous)
                                .strokeBorder(FlowTheme.controlStroke(for: scheme), lineWidth: 0.75)
                        )
                )

                if !model.hubHistory.isEmpty {
                    Button(L10n.s(.clearHistory, lang: lang)) {
                        confirmClearHistory = true
                    }
                    .buttonStyle(SoftButtonStyle(tint: .secondary))
                    .confirmationDialog(
                        L10n.s(.hubClearHistoryConfirm, lang: lang),
                        isPresented: $confirmClearHistory,
                        titleVisibility: .visible
                    ) {
                        Button(L10n.s(.clearHistory, lang: lang), role: .destructive) {
                            model.clearHistory()
                        }
                        Button(L10n.s(.cancel, lang: lang), role: .cancel) {}
                    }
                }
            }

            if model.displayedHubHistory.isEmpty {
                emptyBox(
                    L10n.s(model.isHubSearching ? .hubNoMatchingHistory : .noDictationsYet, lang: lang),
                    icon: "text.quote"
                )
            } else {
                ScrollView {
                    LazyVStack(spacing: 6) {
                        ForEach(Array(model.displayedHubHistory.enumerated()), id: \.offset) { _, row in
                            HStack(alignment: .top, spacing: 10) {
                                Text(Self.formatStamp(row.stamp))
                                    .font(.system(size: 10, weight: .medium, design: .rounded))
                                    .monospacedDigit()
                                    .foregroundStyle(.secondary)
                                    .frame(width: 92, alignment: .leading)
                                    .padding(.top, 2)

                                Text(row.text)
                                    .font(.system(size: 12))
                                    .textSelection(.enabled)
                                    .fixedSize(horizontal: false, vertical: true)
                                    .frame(maxWidth: .infinity, alignment: .leading)

                                HStack(spacing: 6) {
                                    Button {
                                        model.paste(row.text)
                                    } label: {
                                        Text(L10n.s(.paste, lang: lang))
                                            .font(.system(size: 10, weight: .semibold))
                                    }
                                    .buttonStyle(SoftButtonStyle(tint: FlowTheme.accent))

                                    CopyIconButton(
                                        icon: "doc.on.clipboard",
                                        fontSize: 10,
                                        padding: 6.5,
                                        withSurface: true,
                                        help: L10n.s(.copy, lang: lang)
                                    ) {
                                        model.copy(row.text)
                                    }
                                }
                            }
                            .padding(.horizontal, 12)
                            .padding(.vertical, 9)
                            .background(cardBackground)
                        }
                    }
                }
            }
        }
    }

    // MARK: - Recent Audio Tab

    private var audioTab: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text(L10n.s(.recoveryPrivacyNote, lang: lang))
                .font(.system(size: 11))
                .foregroundStyle(.secondary)

            if model.recoveryRecordings.isEmpty {
                emptyBox(L10n.s(.hubNoAudioYet, lang: lang), icon: "waveform")
            } else {
                ScrollView {
                    VStack(spacing: 8) {
                        ForEach(model.recoveryRecordings) { entry in
                            let isThisPlaying = player.playingURL == entry.url && player.isPlaying
                            let isCurrent = player.playingURL == entry.url

                            VStack(alignment: .leading, spacing: 8) {
                                HStack(spacing: 10) {
                                    Button {
                                        player.togglePlay(entry.url)
                                    } label: {
                                        ZStack {
                                            Circle()
                                                .fill(FlowTheme.accent.opacity(scheme == .dark ? 0.22 : 0.15))
                                            Image(systemName: isThisPlaying ? "pause.fill" : "play.fill")
                                                .font(.system(size: 11, weight: .semibold))
                                                .foregroundStyle(FlowTheme.accent)
                                        }
                                        .frame(width: 30, height: 30)
                                    }
                                    .buttonStyle(.plain)
                                    .help(L10n.s(isThisPlaying ? .hubPause : .hubPlay, lang: lang))

                                    VStack(alignment: .leading, spacing: 2) {
                                        HStack(spacing: 6) {
                                            Text(entry.createdAt.formatted(date: .abbreviated, time: .shortened))
                                                .font(.system(size: 11.5, weight: .semibold))
                                            Text("·")
                                                .foregroundStyle(.secondary)
                                            Text(
                                                isCurrent
                                                    ? "\(FlowTheme.clockDuration(player.currentTime)) / \(FlowTheme.clockDuration(player.duration))"
                                                    : FlowTheme.clockDuration(entry.durationSeconds)
                                            )
                                            .font(.system(size: 10.5, weight: .medium, design: .rounded))
                                            .monospacedDigit()
                                            .foregroundStyle(.secondary)
                                        }

                                        if let transcript = entry.transcript {
                                            Text(transcript)
                                                .font(.system(size: 11))
                                                .foregroundStyle(.secondary)
                                                .lineLimit(2)
                                        }
                                    }

                                    Spacer(minLength: 6)

                                    HStack(spacing: 6) {
                                        Button {
                                            model.retranscribeAudio(entry.url)
                                        } label: {
                                            Label(L10n.s(.hubRetranscribe, lang: lang), systemImage: "arrow.clockwise")
                                                .font(.system(size: 10.5, weight: .semibold))
                                        }
                                        .buttonStyle(SoftButtonStyle(tint: FlowTheme.accent))
                                        .disabled(model.state.isLive || model.state.isBusy)

                                        Button {
                                            model.revealAudioFile(entry.url)
                                        } label: {
                                            Image(systemName: "folder")
                                                .font(.system(size: 10.5, weight: .semibold))
                                        }
                                        .buttonStyle(SoftButtonStyle(tint: .secondary))
                                        .help(L10n.s(.hubRevealInFinder, lang: lang))
                                    }
                                }

                                if isCurrent {
                                    ProgressView(value: min(max(player.currentTime / max(player.duration, 0.01), 0), 1))
                                        .progressViewStyle(.linear)
                                        .tint(FlowTheme.accent)
                                }
                            }
                            .padding(.horizontal, 12)
                            .padding(.vertical, 10)
                            .background(cardBackground)
                        }
                    }
                }
            }
        }
    }

    private func emptyBox(_ text: String, icon: String) -> some View {
        VStack(spacing: 8) {
            Image(systemName: icon)
                .font(.system(size: 20))
                .foregroundStyle(.secondary)
            Text(text)
                .font(.system(size: 11.5))
                .foregroundStyle(.secondary)
                .multilineTextAlignment(.center)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .padding(24)
        .background(cardBackground)
    }

    private var cardBackground: some View {
        RoundedRectangle(cornerRadius: 10.5, style: .continuous)
            .fill(FlowTheme.cardFill(for: scheme))
            .overlay(
                RoundedRectangle(cornerRadius: 10.5, style: .continuous)
                    .strokeBorder(FlowTheme.cardStroke(for: scheme), lineWidth: 0.75)
            )
    }

    private static func formatStamp(_ raw: String) -> String {
        // Expects "yyyy-MM-dd'T'HH:mm:ss" stored by DictationPipeline.
        let parts = raw.split(separator: "T")
        guard parts.count == 2 else { return raw }
        let datePart = parts[0].split(separator: "-")
        let timePart = parts[1].prefix(5)
        if datePart.count == 3 {
            return "\(datePart[1])-\(datePart[2]) \(timePart)"
        }
        return raw
    }
}
