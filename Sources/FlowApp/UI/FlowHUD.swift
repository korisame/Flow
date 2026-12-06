import AppKit
import SwiftUI
import FlowCore

/// Dynamic Island style floating pill shown while dictating, processing, or confirming paste/copy.
/// Keeps a high-contrast dark obsidian translucent surface so text and action pills stay legible over any window.
struct FlowHUDView: View {
    var state: FlowState
    var mode: FlowDictationMode = .normal
    var selectedChars: Int = 0
    var feedback: FlowHUDFeedback?
    var delivery: LastDeliveryInfo? = nil
    var level: Double
    var preview: String
    var since: Date?
    var language: FlowAppLanguage = FlowLocalization.current

    var onUndo: () -> Void = {}
    var onUseRaw: () -> Void = {}
    var onPolish: () -> Void = {}
    var onCopy: () -> Void = {}
    var onHoverChanged: (Bool) -> Void = { _ in }

    private var look: (color: Color, symbol: String, label: String) {
        FlowTheme.look(for: state, mode: mode, language: language)
    }

    var body: some View {
        let pillTint: Color = feedback != nil ? FlowTheme.ready : look.color
        let cornerRadius: CGFloat = (!preview.isEmpty && feedback == nil) ? 18 : 24

        VStack(alignment: .leading, spacing: 7) {
            if let feedback {
                confirmationRow(feedback: feedback)
            } else {
                liveOrBusyRow(pillTint: pillTint)

                if !preview.isEmpty {
                    Text(preview)
                        .font(.system(size: 11.5))
                        .foregroundStyle(.white.opacity(0.86))
                        .lineLimit(2)
                        .truncationMode(.head)
                        .multilineTextAlignment(.leading)
                        .frame(width: 348, alignment: .leading)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
        }
        .padding(.horizontal, 14)
        .padding(.vertical, feedback != nil ? 7.5 : 9.5)
        .background {
            ZStack {
                RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
                    .fill(Color(red: 0.082, green: 0.088, blue: 0.104).opacity(0.93))
                RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
                    .fill(
                        LinearGradient(
                            colors: [pillTint.opacity(0.20), .clear],
                            startPoint: .topLeading,
                            endPoint: .bottomTrailing
                        )
                    )
                RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
                    .strokeBorder(
                        LinearGradient(
                            colors: [pillTint.opacity(0.54), Color.white.opacity(0.15)],
                            startPoint: .topLeading,
                            endPoint: .bottomTrailing
                        ),
                        lineWidth: 1
                    )
            }
            .flowGlassPlate(cornerRadius: cornerRadius, tint: pillTint)
        }
        .clipShape(RoundedRectangle(cornerRadius: cornerRadius, style: .continuous))
        .shadow(color: .black.opacity(0.36), radius: 16, y: 7)
        .environment(\.colorScheme, .dark)
        .onHover(perform: onHoverChanged)
        .animation(.snappy(duration: 0.24), value: state)
        .animation(.snappy(duration: 0.20), value: feedback)
    }

    @ViewBuilder
    private func confirmationRow(feedback: FlowHUDFeedback) -> some View {
        HStack(spacing: 8) {
            ZStack {
                Circle().fill(FlowTheme.ready.opacity(0.22))
                Image(systemName: "checkmark")
                    .font(.system(size: 10.5, weight: .bold))
                    .foregroundStyle(FlowTheme.ready)
            }
            .frame(width: 22, height: 22)

            Text(L10n.s(feedback == .pasted ? .hudPasted : .hudCopied, lang: language))
                .font(.system(size: 12.5, weight: .semibold))
                .foregroundStyle(.white)
                .fixedSize()

            if delivery != nil {
                Rectangle()
                    .fill(Color.white.opacity(0.18))
                    .frame(width: 1, height: 14)

                HStack(spacing: 4) {
                    if feedback == .pasted {
                        hudActionPill(
                            icon: "arrow.uturn.backward",
                            title: L10n.s(.hudActionUndo, lang: language),
                            action: onUndo
                        )
                    }
                    if let delivery, delivery.aiModified, delivery.rawText != delivery.finalText {
                        hudActionPill(
                            icon: "doc.plaintext",
                            title: L10n.s(.hudActionRaw, lang: language),
                            action: onUseRaw
                        )
                    } else if let delivery, !delivery.aiModified, FlowAppleIntelligence.isAvailable {
                        hudActionPill(
                            icon: "sparkles",
                            title: L10n.s(.hudActionPolish, lang: language),
                            action: onPolish
                        )
                    }
                    hudActionPill(
                        icon: "doc.on.doc",
                        title: L10n.s(.hudActionCopy, lang: language),
                        action: onCopy
                    )
                }
            }
        }
    }

    @ViewBuilder
    private func liveOrBusyRow(pillTint: Color) -> some View {
        HStack(spacing: 9) {
            ZStack {
                Circle().fill(pillTint.opacity(0.22))
                Image(systemName: look.symbol)
                    .font(.system(size: 10.5, weight: .semibold))
                    .foregroundStyle(pillTint)
                if state.isBusy { BusyHalo(tint: pillTint) }
            }
            .frame(width: 24, height: 24)

            Text(look.label)
                .font(.system(size: 12.5, weight: .semibold))
                .foregroundStyle(.white)
                .fixedSize()

            if state.isLive && mode == .command && selectedChars > 0 {
                Text("\(selectedChars) ch")
                    .font(.system(size: 10, weight: .semibold, design: .rounded))
                    .monospacedDigit()
                    .foregroundStyle(FlowTheme.commandAccent)
                    .padding(.horizontal, 6)
                    .padding(.vertical, 2)
                    .background(Capsule().fill(FlowTheme.commandAccent.opacity(0.18)))
            }

            if state.isLive {
                Waveform(level: level, active: true, bars: 14, tint: pillTint, height: 18)
                    .frame(width: 64)
                if let since {
                    TimelineView(.periodic(from: .now, by: 0.25)) { ctx in
                        Text(FlowTheme.compactDuration(ctx.date.timeIntervalSince(since)))
                            .font(.system(size: 11, weight: .medium, design: .rounded))
                            .monospacedDigit()
                            .foregroundStyle(.white.opacity(0.78))
                    }
                }
            }
        }
    }

    private func hudActionPill(icon: String, title: String, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            HStack(spacing: 3.5) {
                Image(systemName: icon)
                    .font(.system(size: 9.5, weight: .semibold))
                Text(title)
                    .font(.system(size: 10.5, weight: .medium))
            }
            .foregroundStyle(.white.opacity(0.92))
            .padding(.horizontal, 7.5)
            .padding(.vertical, 3.5)
            .background(
                Capsule()
                    .fill(Color.white.opacity(0.11))
                    .overlay(Capsule().strokeBorder(Color.white.opacity(0.16), lineWidth: 0.7))
            )
            .contentShape(Capsule())
        }
        .buttonStyle(.plain)
    }
}

/// Root wrapper directly observing `FlowUIModel` to tear down timers and animations cleanly when hidden.
private struct FlowHUDRootView: View {
    @Bindable var model: FlowUIModel
    var onHoverChanged: (Bool) -> Void
    var onSizeChange: (CGSize) -> Void

    var body: some View {
        Group {
            if model.hudVisible && (model.hudFeedback != nil || model.state != .idle) {
                FlowHUDView(
                    state: model.state,
                    mode: model.activeDictationMode,
                    selectedChars: model.selectedTextCharCount,
                    feedback: model.hudFeedback,
                    delivery: model.lastDelivery,
                    level: model.micLevel,
                    preview: (model.state.isLive && model.hudFeedback == nil) ? model.preview : "",
                    since: model.recordingSince,
                    language: model.activeLanguage,
                    onUndo: { model.undoLastPaste() },
                    onUseRaw: { model.replaceLastWithRaw() },
                    onPolish: { model.polishLastDelivery() },
                    onCopy: { model.copyLastDelivery() },
                    onHoverChanged: onHoverChanged
                )
            } else {
                Color.clear.frame(width: 1, height: 1)
            }
        }
        .fixedSize()
        .onGeometryChange(for: CGSize.self, of: { $0.size }, action: onSizeChange)
    }
}

/// Borderless Dynamic Island HUD container positioned at bottom-center or near cursor.
/// Mouse events stay disabled during capture/processing and unlock only during confirmation
/// inside this `.nonactivatingPanel` so quick action buttons never steal app focus.
@MainActor
final class HudPanel {
    private var panel: NSPanel?
    private let model: FlowUIModel
    private var showingConfirmation = false
    private var confirmationHovered = false
    private var confirmationToken: UInt64 = 0

    init(model: FlowUIModel) {
        self.model = model
    }

    func show() {
        guard model.flag("show_hud", default: true) else { return }
        confirmationToken &+= 1
        showingConfirmation = false
        confirmationHovered = false
        model.hudFeedback = nil

        let p = ensurePanel()
        p.ignoresMouseEvents = true
        p.alphaValue = 1
        if !model.hudVisible {
            model.hudVisible = true
            let size = p.contentView?.fittingSize ?? NSSize(width: 210, height: 46)
            positionPanel(p, size: size)
        } else {
            repositionIfNeeded(p)
        }
        p.orderFrontRegardless()
    }

    func hide() {
        guard !showingConfirmation else { return }
        hideImmediately()
    }

    func hideImmediately() {
        confirmationToken &+= 1
        showingConfirmation = false
        confirmationHovered = false
        var transaction = Transaction()
        transaction.disablesAnimations = true
        withTransaction(transaction) {
            model.hudFeedback = nil
            model.hudVisible = false
        }
        panel?.ignoresMouseEvents = true
        panel?.alphaValue = 1
        panel?.orderOut(nil)
    }

    func showConfirmation(_ feedback: FlowHUDFeedback) {
        guard model.flag("show_hud", default: true), !model.state.isLive else { return }
        confirmationToken &+= 1
        let token = confirmationToken
        showingConfirmation = true
        confirmationHovered = false

        let p = ensurePanel()
        p.ignoresMouseEvents = false
        p.alphaValue = 1
        model.hudFeedback = feedback
        model.hudVisible = true
        let size = p.contentView?.fittingSize ?? NSSize(width: 240, height: 42)
        positionPanel(p, size: size)
        p.orderFrontRegardless()

        scheduleConfirmationDismiss(token: token, delaySeconds: 2.4)
    }

    private func handleHoverChanged(_ hovered: Bool) {
        confirmationHovered = hovered
        guard showingConfirmation else { return }
        confirmationToken &+= 1
        let token = confirmationToken
        if hovered {
            if let panel {
                NSAnimationContext.runAnimationGroup { ctx in
                    ctx.duration = 0.1
                    panel.animator().alphaValue = 1
                }
            }
        } else {
            scheduleConfirmationDismiss(token: token, delaySeconds: 0.9)
        }
    }

    private func scheduleConfirmationDismiss(token: UInt64, delaySeconds: Double) {
        Task { @MainActor [weak self] in
            let ns = UInt64(max(0.2, delaySeconds) * 1_000_000_000)
            try? await Task.sleep(nanoseconds: ns)
            guard let self, self.confirmationToken == token, !self.confirmationHovered else { return }
            if let panel = self.panel {
                self.fadeOut(panel)
            }
            try? await Task.sleep(nanoseconds: 200_000_000)
            guard self.confirmationToken == token, !self.confirmationHovered else { return }
            self.hideImmediately()
        }
    }

    private func fadeOut(_ panel: NSPanel) {
        NSAnimationContext.runAnimationGroup({ ctx in
            ctx.duration = 0.18
            panel.animator().alphaValue = 0
        }, completionHandler: nil)
    }

    private func ensurePanel() -> NSPanel {
        if let panel { return panel }
        let p = NSPanel(
            contentRect: NSRect(x: 0, y: 0, width: 210, height: 46),
            styleMask: [.borderless, .nonactivatingPanel],
            backing: .buffered,
            defer: true
        )
        p.level = .screenSaver
        p.isOpaque = false
        p.backgroundColor = .clear
        p.hasShadow = false
        p.ignoresMouseEvents = true
        p.collectionBehavior = [.canJoinAllSpaces, .transient, .fullScreenAuxiliary]
        let view = NSHostingView(
            rootView: FlowHUDRootView(
                model: model,
                onHoverChanged: { [weak self] hovered in self?.handleHoverChanged(hovered) },
                onSizeChange: { [weak self] size in self?.handleSizeChange(size) }
            )
        )
        p.contentView = view
        panel = p
        return p
    }

    private func handleSizeChange(_ size: CGSize) {
        guard model.hudVisible, let panel, size.width > 10, size.height > 10 else { return }
        let target = NSSize(width: ceil(size.width), height: ceil(size.height))
        if abs(panel.frame.width - target.width) > 1 || abs(panel.frame.height - target.height) > 1 {
            panel.setContentSize(target)
            if model.hudPosition == .bottomCenter {
                positionBottomCenter(panel, size: target)
            } else {
                clampToCurrentScreen(panel, size: target)
            }
        }
    }

    private func repositionIfNeeded(_ p: NSPanel) {
        let size = p.frame.size.width > 10 ? p.frame.size : (p.contentView?.fittingSize ?? NSSize(width: 210, height: 46))
        if model.hudPosition == .bottomCenter {
            positionBottomCenter(p, size: size)
        }
    }

    private func positionPanel(_ p: NSPanel, size: NSSize) {
        p.setContentSize(size)
        switch model.hudPosition {
        case .bottomCenter:
            positionBottomCenter(p, size: size)
        case .nearCursor:
            let mouse = NSEvent.mouseLocation
            var x = mouse.x + 18
            var y = mouse.y - size.height - 12
            if let screen = NSScreen.screens.first(where: { $0.frame.contains(mouse) }) ?? NSScreen.main {
                x = min(max(screen.frame.minX + 8, x), screen.frame.maxX - size.width - 8)
                y = min(max(screen.frame.minY + 8, y), screen.frame.maxY - size.height - 8)
            }
            p.setFrameOrigin(NSPoint(x: x, y: y))
        }
    }

    private func positionBottomCenter(_ p: NSPanel, size: NSSize) {
        let mouse = NSEvent.mouseLocation
        let screen = NSScreen.screens.first(where: { $0.frame.contains(mouse) }) ?? NSScreen.main
        guard let screen else { return }
        let visible = screen.visibleFrame
        let x = visible.midX - size.width / 2
        let y = max(screen.frame.minY + 14, visible.minY + 26)
        p.setFrameOrigin(NSPoint(x: round(x), y: round(y)))
    }

    private func clampToCurrentScreen(_ p: NSPanel, size: NSSize) {
        var frame = p.frame
        if let screen = NSScreen.screens.first(where: { $0.frame.intersects(frame) }) ?? NSScreen.main {
            frame.origin.x = min(max(screen.frame.minX + 8, frame.origin.x), screen.frame.maxX - size.width - 8)
            frame.origin.y = min(max(screen.frame.minY + 8, frame.origin.y), screen.frame.maxY - size.height - 8)
            p.setFrameOrigin(frame.origin)
        }
    }
}
