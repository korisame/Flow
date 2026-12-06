import AppKit
import SwiftUI
import FlowCore

/// Drop overlay inside `NSStatusBarButton` that handles left/right clicks normally while
/// letting users drag `.m4a`/`.wav`/`.mp3` audio files directly onto the Flow menu bar icon.
@MainActor
private final class StatusItemDropOverlay: NSView {
    var onLeftClick: (() -> Void)?
    var onRightClick: (() -> Void)?
    var onDropAudioFiles: (([URL]) -> Void)?
    var onDragHoverChanged: ((Bool) -> Void)?

    override init(frame frameRect: NSRect) {
        super.init(frame: frameRect)
        registerForDraggedTypes([.fileURL])
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) { fatalError("init(coder:) has not been implemented") }

    override func mouseDown(with event: NSEvent) {}

    override func mouseUp(with event: NSEvent) {
        onLeftClick?()
    }

    override func rightMouseDown(with event: NSEvent) {}

    override func rightMouseUp(with event: NSEvent) {
        onRightClick?()
    }

    override func draggingEntered(_ sender: NSDraggingInfo) -> NSDragOperation {
        let urls = extractAudioURLs(from: sender.draggingPasteboard)
        guard !urls.isEmpty else { return [] }
        onDragHoverChanged?(true)
        return .copy
    }

    override func draggingExited(_ sender: NSDraggingInfo?) {
        onDragHoverChanged?(false)
    }

    override func draggingEnded(_ sender: NSDraggingInfo) {
        onDragHoverChanged?(false)
    }

    override func performDragOperation(_ sender: NSDraggingInfo) -> Bool {
        onDragHoverChanged?(false)
        let urls = extractAudioURLs(from: sender.draggingPasteboard)
        guard !urls.isEmpty else { return false }
        onDropAudioFiles?(urls)
        return true
    }

    private func extractAudioURLs(from pb: NSPasteboard) -> [URL] {
        let opts: [NSPasteboard.ReadingOptionKey: Any] = [.urlReadingFileURLsOnly: true]
        guard let urls = pb.readObjects(forClasses: [NSURL.self], options: opts) as? [URL] else {
            return []
        }
        return urls.filter { AudioFileTranscriber.isSupportedAudioFile($0) }
    }
}

/// Owns the menu bar status item, audio file drop target, primary SwiftUI popover,
/// and minimal right-click menu.
@MainActor
final class MenuBarController: NSObject {
    struct Actions {
        var onPasteLast: () -> Void
        var onFreeMemory: () -> Void
        var onReset: () -> Void
        var onOpenHub: () -> Void
        var onOpenWhatsNew: () -> Void = {}
        var onOpenSetupGuide: () -> Void = {}
        var onDropAudioFiles: ([URL]) -> Void = { _ in }
        var onRestart: () -> Void
        var onQuit: () -> Void
    }

    private let ui: FlowUIModel
    private let actions: Actions
    private var statusItem: NSStatusItem!
    private var statusHost: FlowPassthroughHost<FlowStatusLabel>?
    private var dropOverlay: StatusItemDropOverlay?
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

        let overlay = StatusItemDropOverlay(frame: button.bounds)
        overlay.translatesAutoresizingMaskIntoConstraints = false
        overlay.onLeftClick = { [weak self] in self?.handleLeftClick() }
        overlay.onRightClick = { [weak self] in self?.handleRightClick() }
        overlay.onDropAudioFiles = { [weak self] urls in self?.actions.onDropAudioFiles(urls) }
        button.addSubview(overlay)
        NSLayoutConstraint.activate([
            overlay.leadingAnchor.constraint(equalTo: button.leadingAnchor),
            overlay.trailingAnchor.constraint(equalTo: button.trailingAnchor),
            overlay.topAnchor.constraint(equalTo: button.topAnchor),
            overlay.bottomAnchor.constraint(equalTo: button.bottomAnchor),
        ])
        dropOverlay = overlay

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
        if NSApp.currentEvent?.type == .rightMouseUp {
            handleRightClick()
        } else {
            handleLeftClick()
        }
    }

    private func handleLeftClick() {
        guard let button = statusItem.button else { return }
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

    private func handleRightClick() {
        guard let button = statusItem.button else { return }
        statusItem.menu = contextMenu
        button.performClick(nil)
        statusItem.menu = nil
    }

    func togglePopover() {
        if popover.isShown { closePanel() }
        else { handleLeftClick() }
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

        let pasteLast = NSMenuItem(title: L10n.s(.pasteLast), action: #selector(cbPasteLast), keyEquivalent: "")
        pasteLast.target = self
        menu.addItem(pasteLast)

        let freeMem = NSMenuItem(title: L10n.s(.menuFreeMemory), action: #selector(cbFreeMemory), keyEquivalent: "")
        freeMem.target = self
        menu.addItem(freeMem)

        let reset = NSMenuItem(title: L10n.s(.menuStopReset), action: #selector(cbReset), keyEquivalent: "")
        reset.target = self
        menu.addItem(reset)

        menu.addItem(.separator())

        let hub = NSMenuItem(title: L10n.s(.menuOpenHub), action: #selector(cbOpenHub), keyEquivalent: "")
        hub.target = self
        menu.addItem(hub)

        let whatsNew = NSMenuItem(title: L10n.f(.menuWhatsNew, APP_VERSION), action: #selector(cbOpenWhatsNew), keyEquivalent: "")
        whatsNew.target = self
        menu.addItem(whatsNew)

        let guide = NSMenuItem(title: L10n.s(.menuSetupGuide), action: #selector(cbOpenSetupGuide), keyEquivalent: "")
        guide.target = self
        menu.addItem(guide)

        menu.addItem(.separator())

        let restart = NSMenuItem(title: L10n.s(.restartFlow), action: #selector(cbRestart), keyEquivalent: "")
        restart.target = self
        menu.addItem(restart)

        let quit = NSMenuItem(title: L10n.s(.quit), action: #selector(cbQuit), keyEquivalent: "")
        quit.target = self
        menu.addItem(quit)

        return menu
    }

    func rebuildContextMenu() {
        contextMenu = buildMinimalContextMenu()
    }

    @objc private func cbPasteLast() { actions.onPasteLast() }
    @objc private func cbFreeMemory() { actions.onFreeMemory() }
    @objc private func cbReset() { actions.onReset() }
    @objc private func cbOpenHub() { actions.onOpenHub() }
    @objc private func cbOpenWhatsNew() { actions.onOpenWhatsNew() }
    @objc private func cbOpenSetupGuide() { actions.onOpenSetupGuide() }
    @objc private func cbRestart() { actions.onRestart() }
    @objc private func cbQuit() { actions.onQuit() }
}
