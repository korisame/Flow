import AppKit
import SwiftUI
import FlowCore

/// Owns the menu bar status item, the primary SwiftUI popover, and a minimal
/// right-click fallback menu (single source of truth stays in the popover).
@MainActor
final class MenuBarController: NSObject {
    struct Actions {
        var onPasteLast: () -> Void
        var onFreeMemory: () -> Void
        var onReset: () -> Void
        var onOpenHub: () -> Void
        var onRestart: () -> Void
        var onQuit: () -> Void
    }

    private let ui: FlowUIModel
    private let actions: Actions
    private var statusItem: NSStatusItem!
    private var statusHost: FlowPassthroughHost<FlowStatusLabel>?
    private let popover = NSPopover()
    private var contextMenu: NSMenu?
    private var dismissMonitor: Any?

    init(ui: FlowUIModel, actions: Actions) {
        self.ui = ui
        self.actions = actions
        super.init()
    }

    var isPopoverShown: Bool { popover.isShown }

    func setup() {
        statusItem = NSStatusBar.system.statusItem(withLength: NSStatusItem.variableLength)
        contextMenu = buildMinimalContextMenu()

        guard let button = statusItem.button else { return }
        let host = FlowPassthroughHost(rootView: FlowStatusLabel(model: ui) { [weak self] width in
            self?.updateStatusWidth(width)
        })
        host.translatesAutoresizingMaskIntoConstraints = false
        button.addSubview(host)
        NSLayoutConstraint.activate([
            host.leadingAnchor.constraint(equalTo: button.leadingAnchor),
            host.trailingAnchor.constraint(equalTo: button.trailingAnchor),
            host.topAnchor.constraint(equalTo: button.topAnchor),
            host.bottomAnchor.constraint(equalTo: button.bottomAnchor),
        ])
        statusHost = host
        button.target = self
        button.action = #selector(statusItemClicked)
        button.sendAction(on: [.leftMouseUp, .rightMouseUp])

        popover.behavior = .transient
        popover.animates = true
        let controller = NSHostingController(rootView: FlowPanelView(model: ui))
        controller.sizingOptions = [.preferredContentSize]
        popover.contentViewController = controller

        statusItem.length = 24
    }

    private func updateStatusWidth(_ contentWidth: CGFloat) {
        let width = max(24, ceil(contentWidth))
        if abs(statusItem.length - width) > 0.5 { statusItem.length = width }
    }

    @objc func statusItemClicked() {
        guard let button = statusItem.button else { return }
        if NSApp.currentEvent?.type == .rightMouseUp {
            statusItem.menu = contextMenu
            button.performClick(nil)
            statusItem.menu = nil
            return
        }
        if popover.isShown {
            closePanel()
        } else {
            ui.reloadHistory()
            popover.show(relativeTo: button.bounds, of: button, preferredEdge: .minY)
            NSApp.activate(ignoringOtherApps: true)
            popover.contentViewController?.view.window?.makeKey()
            startDismissWatch()
        }
    }

    func togglePopover() {
        if popover.isShown { closePanel() }
        else { statusItemClicked() }
    }

    func closePanel() {
        stopDismissWatch()
        popover.performClose(nil)
    }

    private func startDismissWatch() {
        stopDismissWatch()
        dismissMonitor = NSEvent.addGlobalMonitorForEvents(
            matching: [.leftMouseDown, .rightMouseDown, .otherMouseDown]
        ) { [weak self] _ in
            guard let self else { return }
            if let frame = self.popover.contentViewController?.view.window?.frame,
               frame.contains(NSEvent.mouseLocation) { return }
            self.closePanel()
        }
        NotificationCenter.default.addObserver(
            self,
            selector: #selector(appResigned),
            name: NSApplication.didResignActiveNotification,
            object: nil
        )
    }

    private func stopDismissWatch() {
        if let dismissMonitor { NSEvent.removeMonitor(dismissMonitor) }
        dismissMonitor = nil
        NotificationCenter.default.removeObserver(self, name: NSApplication.didResignActiveNotification, object: nil)
    }

    @objc private func appResigned() {
        if popover.isShown { closePanel() }
    }

    private func buildMinimalContextMenu() -> NSMenu {
        let menu = NSMenu()
        menu.autoenablesItems = false

        let header = NSMenuItem(title: "\(APP_NAME) \(APP_VERSION)", action: nil, keyEquivalent: "")
        header.isEnabled = false
        menu.addItem(header)
        menu.addItem(.separator())

        let pasteLast = NSMenuItem(title: L10n.t("Paste Last", it: "Incolla ultimo"), action: #selector(cbPasteLast), keyEquivalent: "")
        pasteLast.target = self
        menu.addItem(pasteLast)

        let freeMem = NSMenuItem(title: L10n.t("Free Memory (Unload Models)", it: "Libera memoria (scarica modelli)"), action: #selector(cbFreeMemory), keyEquivalent: "")
        freeMem.target = self
        menu.addItem(freeMem)

        let reset = NSMenuItem(title: L10n.t("Stop / Reset", it: "Stop / Reset"), action: #selector(cbReset), keyEquivalent: "")
        reset.target = self
        menu.addItem(reset)

        menu.addItem(.separator())

        let hub = NSMenuItem(title: L10n.t("Open Flow Hub…", it: "Apri Flow Hub…"), action: #selector(cbOpenHub), keyEquivalent: "")
        hub.target = self
        menu.addItem(hub)

        let restart = NSMenuItem(title: L10n.t("Restart Flow", it: "Riavvia Flow"), action: #selector(cbRestart), keyEquivalent: "")
        restart.target = self
        menu.addItem(restart)

        let quit = NSMenuItem(title: L10n.t("Quit", it: "Esci"), action: #selector(cbQuit), keyEquivalent: "")
        quit.target = self
        menu.addItem(quit)

        return menu
    }

    @objc private func cbPasteLast() { actions.onPasteLast() }
    @objc private func cbFreeMemory() { actions.onFreeMemory() }
    @objc private func cbReset() { actions.onReset() }
    @objc private func cbOpenHub() { actions.onOpenHub() }
    @objc private func cbRestart() { actions.onRestart() }
    @objc private func cbQuit() { actions.onQuit() }
}
