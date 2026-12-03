import AppKit
import SwiftUI
import FlowCore

/// Dynamic Island style floating pill shown while dictating, processing, or confirming paste/copy.
/// Uses a high-contrast dark obsidian translucent plate so it reads cleanly over both white pages and dark IDEs.
struct FlowHUDView: View {
    var state: FlowState
    var feedback: FlowHUDFeedback?
    var level: Double
    var preview: String
    var since: Date?
    var language: FlowAppLanguage = FlowLocalization.current

    private var look: (color: Color, symbol: String, label: String) {
        FlowTheme.look(for: state, language: language)
    }

    var body: some View {
        let pillTint = feedback != nil ? FlowTheme.ready : look.color
        let cornerRadius: CGFloat = (!preview.isEmpty && feedback == nil) ? 18 : 24

        VStack(alignment: .leading, spacing: 7) {
            if let feedback {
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
                }
            } else {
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

                    if state.isLive {
                        Waveform(level: level, active: true, bars: 14, tint: pillTint, height: 18)
                            .frame(width: 64)
                        if let since {
                            TimelineView(.periodic(from: .now, by: 0.25)) { ctx in
                                Text(FlowTheme.compactDuration(ctx.date.timeIntervalSince(since)))
                                    .font(.system(size: 11, weight: .medium, design: .rounded))
                                    .monospacedDigit()
                                    .foregroundStyle(.white.opacity(0.75))
                            }
                        }
                    }
                }

                if !preview.isEmpty {
                    Text(preview)
                        .font(.system(size: 11.5))
                        .foregroundStyle(.white.opacity(0.84))
                        .lineLimit(2)
                        .truncationMode(.head)
                        .multilineTextAlignment(.leading)
                        .frame(width: 348, alignment: .leading)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
        }
        .padding(.horizontal, 14)
        .padding(.vertical, feedback != nil ? 8 : 9.5)
        .background {
            ZStack {
                RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
                    .fill(Color(red: 0.085, green: 0.090, blue: 0.105).opacity(0.92))
                RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
                    .fill(
                        LinearGradient(
                            colors: [pillTint.opacity(0.18), .clear],
                            startPoint: .topLeading,
                            endPoint: .bottomTrailing
                        )
                    )
                RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
                    .strokeBorder(
                        LinearGradient(
                            colors: [pillTint.opacity(0.50), Color.white.opacity(0.14)],
                            startPoint: .topLeading,
                            endPoint: .bottomTrailing
                        ),
                        lineWidth: 1
                    )
            }
        }
        .clipShape(RoundedRectangle(cornerRadius: cornerRadius, style: .continuous))
        .shadow(color: .black.opacity(0.35), radius: 16, y: 7)
        .environment(\.colorScheme, .dark)
        .animation(.snappy(duration: 0.24), value: state)
        .animation(.snappy(duration: 0.20), value: feedback)
    }
}

/// Root wrapper directly observing `FlowUIModel` to tear down timers and animations cleanly when hidden.
private struct FlowHUDRootView: View {
    @Bindable var model: FlowUIModel
    var onSizeChange: (CGSize) -> Void

    var body: some View {
        Group {
            if model.hudVisible && (model.hudFeedback != nil || model.state != .idle) {
                FlowHUDView(
                    state: model.state,
                    feedback: model.hudFeedback,
                    level: model.micLevel,
                    preview: (model.state.isLive && model.hudFeedback == nil) ? model.preview : "",
                    since: model.recordingSince,
                    language: model.activeLanguage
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
@MainActor
final class HudPanel {
    private var panel: NSPanel?
    private let model: FlowUIModel
    private var showingConfirmation = false
    private var confirmationToken: UInt64 = 0

    init(model: FlowUIModel) {
        self.model = model
    }

    func show() {
        guard model.flag("show_hud", default: true) else { return }
        confirmationToken &+= 1
        showingConfirmation = false
        model.hudFeedback = nil

        let p = ensurePanel()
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
        var transaction = Transaction()
        transaction.disablesAnimations = true
        withTransaction(transaction) {
            model.hudFeedback = nil
            model.hudVisible = false
        }
        panel?.alphaValue = 1
        panel?.orderOut(nil)
    }

    func showConfirmation(_ feedback: FlowHUDFeedback) {
        guard model.flag("show_hud", default: true), !model.state.isLive else { return }
        confirmationToken &+= 1
        let token = confirmationToken
        showingConfirmation = true

        let p = ensurePanel()
        p.alphaValue = 1
        model.hudFeedback = feedback
        model.hudVisible = true
        let size = p.contentView?.fittingSize ?? NSSize(width: 136, height: 40)
        positionPanel(p, size: size)
        p.orderFrontRegardless()

        Task { @MainActor [weak self] in
            try? await Task.sleep(nanoseconds: 800_000_000)
            guard let self, self.confirmationToken == token else { return }
            if let panel = self.panel {
                self.fadeOut(panel)
            }
            try? await Task.sleep(nanoseconds: 200_000_000)
            guard self.confirmationToken == token else { return }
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
        let view = NSHostingView(rootView: FlowHUDRootView(model: model) { [weak self] size in
            self?.handleSizeChange(size)
        })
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
