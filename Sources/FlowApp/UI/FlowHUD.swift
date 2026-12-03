import AppKit
import SwiftUI
import FlowCore

/// Pillola che compare vicino al cursore mentre Flow ascolta o elabora.
struct FlowHUDView: View {
    var state: FlowState
    var level: Double
    var preview: String
    var since: Date?
    var language: FlowAppLanguage = FlowLocalization.current

    private var look: (color: Color, symbol: String, label: String) {
        FlowTheme.look(for: state, language: language)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 7) {
            HStack(spacing: 9) {
                ZStack {
                    Circle().fill(look.color.opacity(0.18))
                    Image(systemName: look.symbol)
                        .font(.system(size: 11, weight: .semibold))
                        .foregroundStyle(look.color)
                    if state.isBusy { BusyHalo(tint: look.color) }
                }
                .frame(width: 24, height: 24)

                Text(look.label)
                    .font(.system(size: 12.5, weight: .semibold))
                    .fixedSize()

                if state.isLive {
                    Waveform(level: level, active: true, bars: 14, tint: look.color, height: 18)
                        .frame(width: 62)
                    if let since {
                        TimelineView(.periodic(from: .now, by: 0.25)) { ctx in
                            Text(FlowTheme.compactDuration(ctx.date.timeIntervalSince(since)))
                                .font(.system(size: 11, weight: .medium, design: .rounded))
                                .monospacedDigit()
                                .foregroundStyle(.secondary)
                        }
                    }
                }
                Spacer(minLength: 0)
            }

            if !preview.isEmpty {
                Text(preview)
                    .font(.system(size: 11.5))
                    .foregroundStyle(.secondary)
                    .lineLimit(2)
                    .truncationMode(.head)
                    .multilineTextAlignment(.leading)
                    .frame(width: 360, alignment: .leading)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
        .padding(.horizontal, 13)
        .padding(.vertical, 10)
        .background {
            ZStack {
                RoundedRectangle(cornerRadius: 18, style: .continuous).fill(.ultraThinMaterial)
                RoundedRectangle(cornerRadius: 18, style: .continuous)
                    .fill(LinearGradient(colors: [look.color.opacity(0.16), .clear],
                                         startPoint: .topLeading, endPoint: .bottomTrailing))
                RoundedRectangle(cornerRadius: 18, style: .continuous)
                    .strokeBorder(look.color.opacity(0.30), lineWidth: 1)
            }
        }
        .clipShape(RoundedRectangle(cornerRadius: 18, style: .continuous))
        .shadow(color: .black.opacity(0.28), radius: 14, y: 6)
        .animation(.snappy(duration: 0.28), value: state)
    }
}

/// Root wrapper that directly observes `FlowUIModel`, eliminating duplicate timers
/// and tearing down animations cleanly when hidden.
private struct FlowHUDRootView: View {
    @Bindable var model: FlowUIModel
    var onSizeChange: (CGSize) -> Void

    var body: some View {
        Group {
            if model.hudVisible && model.state != .idle {
                FlowHUDView(
                    state: model.state,
                    level: model.micLevel,
                    preview: model.state.isLive ? model.preview : "",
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

/// Contenitore AppKit dell'HUD: pannello borderless vicino al cursore.
@MainActor
final class HudPanel {
    private var panel: NSPanel?
    private let model: FlowUIModel

    init(model: FlowUIModel) {
        self.model = model
    }

    func show() {
        guard model.flag("show_hud", default: true) else { return }
        let p = ensurePanel()
        if !model.hudVisible {
            model.hudVisible = true
            positionPanel(p, size: p.contentView?.fittingSize ?? NSSize(width: 200, height: 48))
        }
        p.orderFrontRegardless()
    }

    func hide() {
        var transaction = Transaction()
        transaction.disablesAnimations = true
        withTransaction(transaction) {
            model.hudVisible = false
        }
        panel?.orderOut(nil)
    }

    private func ensurePanel() -> NSPanel {
        if let panel { return panel }
        let p = NSPanel(
            contentRect: NSRect(x: 0, y: 0, width: 200, height: 48),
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
            clampToCurrentScreen(panel, size: target)
        }
    }

    private func positionPanel(_ p: NSPanel, size: NSSize) {
        p.setContentSize(size)
        let mouse = NSEvent.mouseLocation
        var x = mouse.x + 18
        var y = mouse.y - size.height - 12
        if let screen = NSScreen.screens.first(where: { $0.frame.contains(mouse) }) ?? NSScreen.main {
            x = min(max(screen.frame.minX + 8, x), screen.frame.maxX - size.width - 8)
            y = min(max(screen.frame.minY + 8, y), screen.frame.maxY - size.height - 8)
        }
        p.setFrameOrigin(NSPoint(x: x, y: y))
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
