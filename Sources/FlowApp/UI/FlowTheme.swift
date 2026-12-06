import FlowCore
import SwiftUI

/// Tabs for the main menu bar popover.
enum FlowPanelTab: String, CaseIterable, Identifiable {
    case home, models, settings
    var id: String { rawValue }

    func title(in lang: FlowAppLanguage) -> String {
        switch self {
        case .home: return L10n.s(.tabHome, lang: lang)
        case .models: return L10n.s(.tabModels, lang: lang)
        case .settings: return L10n.s(.tabSettings, lang: lang)
        }
    }
}

/// Tabs for the native SwiftUI Vocabulary Editor window.
enum VocabularyTab: String, CaseIterable, Identifiable {
    case dictionary, aliases, snippets, suggestions
    var id: String { rawValue }

    func title(in lang: FlowAppLanguage) -> String {
        switch self {
        case .dictionary: return L10n.s(.tabDictionary, lang: lang)
        case .aliases: return L10n.s(.tabAliases, lang: lang)
        case .snippets: return L10n.s(.tabSnippets, lang: lang)
        case .suggestions: return L10n.s(.tabSuggestions, lang: lang)
        }
    }
}

/// Tabs for the native Flow Hub window.
enum FlowHubTab: String, CaseIterable, Identifiable {
    case history, meetings, audio
    var id: String { rawValue }

    func title(in lang: FlowAppLanguage) -> String {
        switch self {
        case .history: return L10n.s(.hubTabHistory, lang: lang)
        case .meetings: return L10n.s(.hubTabMeetings, lang: lang)
        case .audio: return L10n.s(.hubTabAudio, lang: lang)
        }
    }
}

/// Interactive confirmation payload attached to the HUD confirmation pill.
struct LastDeliveryInfo: Equatable, Sendable {
    let finalText: String
    let rawText: String
    let aiModified: Bool
    let pasted: Bool
    let targetPid: pid_t
}

/// Micro-confirmation badge shown briefly in the HUD on completed delivery.
enum FlowHUDFeedback: String, Sendable, Equatable {
    case pasted, copied
}

/// Unified Flow visual tokens: single warm coral brand accent plus pure semantic states,
/// adaptive Light & Dark contrast surfaces, rounded typography, and physical keycaps.
enum FlowTheme {
    static let accent  = Color(red: 0.87, green: 0.44, blue: 0.32)   // Flow coral
    static let live    = Color(red: 0.94, green: 0.29, blue: 0.32)   // recording red
    static let ready   = Color(red: 0.18, green: 0.74, blue: 0.48)   // Apple green
    static let promptAccent = Color(red: 0.48, green: 0.52, blue: 0.96)   // slate-indigo
    static let commandAccent = Color(red: 0.94, green: 0.62, blue: 0.24)  // warm amber
    static let think   = accent                                      // keep processing in brand coral
    static let warn    = Color(red: 0.95, green: 0.67, blue: 0.22)   // warning amber

    static func cardFill(for scheme: ColorScheme) -> Color {
        scheme == .dark ? Color.white.opacity(0.055) : Color.white.opacity(0.82)
    }

    static func cardStroke(for scheme: ColorScheme) -> Color {
        scheme == .dark ? Color.white.opacity(0.10) : Color.black.opacity(0.10)
    }

    static func controlFill(for scheme: ColorScheme) -> Color {
        scheme == .dark ? Color.white.opacity(0.085) : Color.black.opacity(0.065)
    }

    static func controlStroke(for scheme: ColorScheme) -> Color {
        scheme == .dark ? Color.white.opacity(0.14) : Color.black.opacity(0.11)
    }

    static func keycapFill(for scheme: ColorScheme) -> Color {
        scheme == .dark ? Color.white.opacity(0.11) : Color.white.opacity(0.96)
    }

    static func keycapStroke(for scheme: ColorScheme) -> Color {
        scheme == .dark ? Color.white.opacity(0.22) : Color.black.opacity(0.20)
    }

    /// Semantic state color, SF Symbol, and localized label for pipeline stages.
    static func look(
        for state: FlowState,
        mode: FlowDictationMode = .normal,
        language: FlowAppLanguage = FlowLocalization.current
    ) -> (color: Color, symbol: String, label: String) {
        switch state {
        case .loading:      (warn, "circle.dotted", L10n.s(.stateLoadingModel, lang: language))
        case .idle:         (ready, "mic.fill", L10n.s(.stateReady, lang: language))
        case .recording:
            switch mode {
            case .normal:  (live, "mic.fill", L10n.s(.stateListening, lang: language))
            case .prompt:  (promptAccent, "terminal.fill", L10n.s(.hudPromptMode, lang: language))
            case .command: (commandAccent, "wand.and.stars", L10n.s(.hudCommandMode, lang: language))
            }
        case .handsFree:
            switch mode {
            case .prompt:  (promptAccent, "terminal.fill", L10n.s(.hudPromptMode, lang: language))
            case .command: (commandAccent, "wand.and.stars", L10n.s(.hudCommandMode, lang: language))
            case .normal:  (live, "infinity", L10n.s(.stateHandsFree, lang: language))
            }
        case .transcribing: (accent, "waveform", L10n.s(.stateTranscribing, lang: language))
        case .cleaning:     (accent, "sparkles", L10n.s(.statePolishing, lang: language))
        }
    }

    static func compactDuration(_ seconds: TimeInterval) -> String {
        let s = max(0, Int(seconds))
        let h = s / 3600, m = (s % 3600) / 60, sec = s % 60
        if h > 0 { return "\(h)h \(m)m" }
        if m > 0 { return "\(m)m \(sec)s" }
        return "\(sec)s"
    }

    static func clockDuration(_ seconds: TimeInterval) -> String {
        let s = max(0, Int(seconds.rounded()))
        return String(format: "%d:%02d", s / 60, s % 60)
    }
}

/// Pipeline state mapped cleanly from legacy state tokens.
enum FlowState: String, Sendable, Equatable {
    case loading, idle, recording, handsFree, transcribing, cleaning

    init(legacy: String) {
        switch legacy {
        case "rec": self = .recording
        case "rec_hf": self = .handsFree
        case "proc": self = .transcribing
        case "ai": self = .cleaning
        case "load", "loading": self = .loading
        default: self = .idle
        }
    }

    var isLive: Bool { self == .recording || self == .handsFree }
    var isBusy: Bool { self == .transcribing || self == .cleaning || self == .loading }
}

// MARK: - Shared Controls

struct SoftButtonStyle: ButtonStyle {
    var tint: Color
    var prominent: Bool = false

    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .padding(.horizontal, 10)
            .padding(.vertical, 5.5)
            .background(
                RoundedRectangle(cornerRadius: 8.5, style: .continuous)
                    .fill(tint.opacity(configuration.isPressed ? 0.30 : (prominent ? 0.20 : 0.12)))
            )
            .overlay(
                RoundedRectangle(cornerRadius: 8.5, style: .continuous)
                    .strokeBorder(tint.opacity(prominent ? 0.28 : 0.14), lineWidth: 0.75)
            )
            .foregroundStyle(tint)
            .scaleEffect(configuration.isPressed ? 0.97 : 1)
            .animation(.snappy(duration: 0.15), value: configuration.isPressed)
    }
}

struct Chip: View {
    @Environment(\.colorScheme) private var scheme
    let label: String
    let selected: Bool
    var tint: Color = FlowTheme.accent
    var disabled: Bool = false
    let action: () -> Void

    var body: some View {
        Button {
            if !disabled { action() }
        } label: {
            Text(label)
                .font(.system(size: 10.5, weight: selected ? .semibold : .regular))
                .padding(.horizontal, 8.5)
                .padding(.vertical, 4)
                .background(
                    Capsule().fill(selected ? tint.opacity(scheme == .dark ? 0.22 : 0.16) : FlowTheme.controlFill(for: scheme))
                )
                .overlay(
                    Capsule().strokeBorder(selected ? tint.opacity(0.55) : FlowTheme.controlStroke(for: scheme), lineWidth: 0.75)
                )
                .foregroundStyle(selected ? tint : (disabled ? Color.secondary : .primary.opacity(0.78)))
        }
        .buttonStyle(.plain)
        .opacity(disabled ? 0.58 : 1)
        .allowsHitTesting(!disabled)
        .animation(.snappy(duration: 0.2), value: selected)
    }
}

/// Segmented control shared across the Popover, Vocabulary Editor, and Flow Hub.
struct FlowSegmentedTabs<Tab: Identifiable & Hashable>: View {
    @Environment(\.colorScheme) private var scheme
    let tabs: [Tab]
    @Binding var selection: Tab
    let label: (Tab) -> String

    var body: some View {
        HStack(spacing: 3) {
            ForEach(tabs) { tab in
                let isSelected = selection == tab
                Button {
                    withAnimation(.snappy(duration: 0.22)) {
                        selection = tab
                    }
                } label: {
                    Text(label(tab))
                        .font(.system(size: 11, weight: isSelected ? .semibold : .medium))
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 5.5)
                        .padding(.horizontal, 8)
                        .background {
                            if isSelected {
                                RoundedRectangle(cornerRadius: 7.5, style: .continuous)
                                    .fill(scheme == .dark ? Color.white.opacity(0.14) : Color.white)
                                    .overlay(
                                        RoundedRectangle(cornerRadius: 7.5, style: .continuous)
                                            .strokeBorder(FlowTheme.controlStroke(for: scheme), lineWidth: 0.75)
                                    )
                                    .shadow(color: .black.opacity(scheme == .dark ? 0.25 : 0.08), radius: 2, y: 1)
                            }
                        }
                        .foregroundStyle(isSelected ? .primary : .secondary)
                        .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
            }
        }
        .padding(3)
        .background(
            RoundedRectangle(cornerRadius: 10, style: .continuous)
                .fill(FlowTheme.controlFill(for: scheme))
                .overlay(
                    RoundedRectangle(cornerRadius: 10, style: .continuous)
                        .strokeBorder(FlowTheme.controlStroke(for: scheme), lineWidth: 0.75)
                )
        )
    }
}

/// Physical macOS keycap pill for keyboard shortcuts in the Home stage.
struct KeycapBadge: View {
    @Environment(\.colorScheme) private var scheme
    let text: String

    var body: some View {
        Text(text)
            .font(.system(size: 9.5, weight: .semibold, design: .rounded))
            .padding(.horizontal, 5.5)
            .padding(.vertical, 2)
            .background(
                RoundedRectangle(cornerRadius: 5, style: .continuous)
                    .fill(FlowTheme.keycapFill(for: scheme))
            )
            .overlay(
                RoundedRectangle(cornerRadius: 5, style: .continuous)
                    .strokeBorder(FlowTheme.keycapStroke(for: scheme), lineWidth: 0.85)
            )
            .shadow(color: .black.opacity(scheme == .dark ? 0.35 : 0.10), radius: 0.5, y: 1)
            .foregroundStyle(.primary.opacity(0.88))
    }
}

/// Copy icon button that confirms locally with a 1.2s green checkmark instead of spawning a system banner.
struct CopyIconButton: View {
    @Environment(\.colorScheme) private var scheme
    var icon: String = "doc.on.clipboard"
    var fontSize: CGFloat = 10
    var padding: CGFloat = 7
    var withSurface: Bool = true
    let help: String
    let action: () -> Void

    @State private var copied = false
    @State private var resetTask: Task<Void, Never>?

    var body: some View {
        Button {
            action()
            copied = true
            resetTask?.cancel()
            resetTask = Task {
                try? await Task.sleep(nanoseconds: 1_200_000_000)
                guard !Task.isCancelled else { return }
                copied = false
            }
        } label: {
            Image(systemName: copied ? "checkmark" : icon)
                .font(.system(size: fontSize, weight: .semibold))
                .foregroundStyle(copied ? FlowTheme.ready : .secondary)
                .frame(width: fontSize + 4, height: fontSize + 4)
                .padding(padding)
                .background {
                    if withSurface {
                        RoundedRectangle(cornerRadius: 8.5, style: .continuous)
                            .fill(copied ? FlowTheme.ready.opacity(0.14) : FlowTheme.cardFill(for: scheme))
                            .overlay(
                                RoundedRectangle(cornerRadius: 8.5, style: .continuous)
                                    .strokeBorder(
                                        copied ? FlowTheme.ready.opacity(0.38) : FlowTheme.cardStroke(for: scheme),
                                        lineWidth: 0.75
                                    )
                            )
                    }
                }
                .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .animation(.snappy(duration: 0.2), value: copied)
        .help(help)
    }
}

/// Compact horizontal metrics strip replacing heavy stat boxes.
struct StatsStrip: View {
    @Environment(\.colorScheme) private var scheme
    let count: Int
    let words: Int
    let avgSeconds: Double
    let lang: FlowAppLanguage

    private var formattedWords: String {
        words > 999 ? String(format: "%.1fk", Double(words) / 1000.0) : "\(words)"
    }

    var body: some View {
        HStack(spacing: 0) {
            metric(
                icon: "text.quote",
                value: "\(count)",
                label: L10n.s(.tileDictations, lang: lang)
            )
            divider
            metric(
                icon: "character.textbox",
                value: formattedWords,
                label: L10n.s(.tileWords, lang: lang)
            )
            divider
            metric(
                icon: "bolt",
                value: String(format: "%.1fs", avgSeconds),
                label: L10n.s(.tileAvg, lang: lang)
            )
        }
        .padding(.vertical, 7.5)
        .padding(.horizontal, 6)
        .background(
            RoundedRectangle(cornerRadius: 11, style: .continuous)
                .fill(FlowTheme.cardFill(for: scheme))
                .overlay(
                    RoundedRectangle(cornerRadius: 11, style: .continuous)
                        .strokeBorder(FlowTheme.cardStroke(for: scheme), lineWidth: 0.75)
                )
        )
    }

    private func metric(icon: String, value: String, label: String) -> some View {
        HStack(spacing: 5.5) {
            Image(systemName: icon)
                .font(.system(size: 10.5, weight: .medium))
                .foregroundStyle(.secondary)
            VStack(alignment: .leading, spacing: 0) {
                Text(value)
                    .font(.system(size: 12, weight: .semibold, design: .rounded))
                    .monospacedDigit()
                    .lineLimit(1)
                Text(label)
                    .font(.system(size: 9))
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
            }
        }
        .frame(maxWidth: .infinity)
    }

    private var divider: some View {
        Rectangle()
            .fill(FlowTheme.cardStroke(for: scheme))
            .frame(width: 1, height: 22)
    }
}

/// Thematic card container used to group controls in Settings.
struct SettingsCard<Content: View>: View {
    @Environment(\.colorScheme) private var scheme
    let title: String
    let icon: String
    @ViewBuilder let content: () -> Content

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 6) {
                Image(systemName: icon)
                    .font(.system(size: 10.5, weight: .semibold))
                    .foregroundStyle(FlowTheme.accent)
                Text(title)
                    .font(.system(size: 11.5, weight: .semibold))
                    .foregroundStyle(.primary)
            }
            content()
        }
        .padding(11)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(
            RoundedRectangle(cornerRadius: 12, style: .continuous)
                .fill(FlowTheme.cardFill(for: scheme))
                .overlay(
                    RoundedRectangle(cornerRadius: 12, style: .continuous)
                        .strokeBorder(FlowTheme.cardStroke(for: scheme), lineWidth: 0.75)
                )
        )
    }
}

/// Compact clickable toggle row with adaptive Light/Dark contrast.
struct SwitchRow: View {
    @Environment(\.colorScheme) private var scheme
    let title: String
    let subtitle: String?
    let isOn: Bool
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            HStack(spacing: 8) {
                VStack(alignment: .leading, spacing: 1) {
                    Text(title).font(.system(size: 11.5, weight: .medium))
                    if let subtitle {
                        Text(subtitle).font(.system(size: 9.5)).foregroundStyle(.secondary)
                    }
                }
                Spacer(minLength: 6)
                ZStack(alignment: isOn ? .trailing : .leading) {
                    Capsule()
                        .fill(isOn ? FlowTheme.accent : (scheme == .dark ? Color.white.opacity(0.16) : Color.black.opacity(0.16)))
                        .frame(width: 28, height: 16)
                    Circle()
                        .fill(.white)
                        .frame(width: 12, height: 12)
                        .shadow(color: .black.opacity(0.20), radius: 1, y: 0.5)
                        .padding(.horizontal, 2)
                }
                .frame(width: 28, height: 16)
            }
            .contentShape(Rectangle())
            .foregroundStyle(.primary)
        }
        .buttonStyle(.plain)
        .animation(.snappy(duration: 0.22), value: isOn)
    }
}

/// Panel & window background: native material with subtle warm coral glow.
struct FlowBackdrop: View {
    @Environment(\.colorScheme) private var scheme

    var body: some View {
        ZStack {
            Rectangle().fill(scheme == .dark ? .ultraThinMaterial : .regularMaterial)
            LinearGradient(
                colors: [FlowTheme.accent.opacity(scheme == .dark ? 0.09 : 0.05), .clear],
                startPoint: .topLeading,
                endPoint: .bottomTrailing
            )
        }
    }
}

/// Automatic wrapping horizontal layout for filter/setting chips.
struct FlowWrap: Layout {
    var spacing: CGFloat = 5

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        let maxWidth = proposal.width ?? 320
        var x: CGFloat = 0, y: CGFloat = 0, rowHeight: CGFloat = 0
        for view in subviews {
            let size = view.sizeThatFits(.unspecified)
            if x + size.width > maxWidth, x > 0 {
                x = 0; y += rowHeight + spacing; rowHeight = 0
            }
            x += size.width + spacing
            rowHeight = max(rowHeight, size.height)
        }
        return CGSize(width: maxWidth, height: y + rowHeight)
    }

    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        var x = bounds.minX, y = bounds.minY, rowHeight: CGFloat = 0
        for view in subviews {
            let size = view.sizeThatFits(.unspecified)
            if x + size.width > bounds.maxX, x > bounds.minX {
                x = bounds.minX; y += rowHeight + spacing; rowHeight = 0
            }
            view.place(at: CGPoint(x: x, y: y), proposal: ProposedViewSize(size))
            x += size.width + spacing
            rowHeight = max(rowHeight, size.height)
        }
    }
}

/// Interactive sculpted macOS keycap selector used in the Setup & Shortcuts tour.
struct LargeKeycapSelectorButton: View {
    @Environment(\.colorScheme) private var scheme
    let symbolText: String
    let labelText: String
    var selected: Bool
    var disabled: Bool = false
    var accent: Color = FlowTheme.accent
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            VStack(spacing: 4) {
                Text(symbolText)
                    .font(.system(size: 15, weight: .semibold, design: .rounded))
                    .foregroundStyle(selected ? accent : (disabled ? Color.secondary : Color.primary))
                Text(labelText)
                    .font(.system(size: 10, weight: selected ? .semibold : .medium))
                    .foregroundStyle(selected ? accent : Color.secondary)
                    .lineLimit(1)
            }
            .frame(maxWidth: .infinity)
            .padding(.vertical, 10)
            .padding(.horizontal, 8)
            .background(
                RoundedRectangle(cornerRadius: 11, style: .continuous)
                    .fill(
                        selected
                            ? accent.opacity(scheme == .dark ? 0.18 : 0.12)
                            : FlowTheme.keycapFill(for: scheme)
                    )
            )
            .overlay(
                RoundedRectangle(cornerRadius: 11, style: .continuous)
                    .strokeBorder(
                        selected ? accent.opacity(0.65) : FlowTheme.keycapStroke(for: scheme),
                        lineWidth: selected ? 1.25 : 0.9
                    )
            )
            .opacity(disabled ? 0.62 : 1)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .disabled(disabled)
        .animation(.snappy(duration: 0.18), value: selected)
    }
}

extension View {
    @ViewBuilder
    func flowGlassPlate(cornerRadius: CGFloat, tint: Color? = nil) -> some View {
        #if compiler(>=6.2)
        if #available(macOS 26.0, *) {
            if let tint {
                self.glassEffect(
                    .regular.tint(tint.opacity(0.14)),
                    in: RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
                )
            } else {
                self.glassEffect(
                    .regular,
                    in: RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
                )
            }
        } else {
            self
        }
        #else
        self
        #endif
    }
}
