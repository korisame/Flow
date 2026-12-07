import Foundation
import AppKit
import ApplicationServices

public struct AppContext: Sendable {
    public var bundleId: String?
    public var appName: String?
    public var url: String?
    public var focusedRole: String?
    public var focusedText: String?
    public var windowTitle: String?
    public init() {}
}

public struct SelectedTextSnapshot: Sendable, Equatable {
    public let text: String
    public let pid: pid_t
    public let role: String?

    public init(text: String, pid: pid_t, role: String?) {
        self.text = text
        self.pid = pid
        self.role = role
    }
}

public struct PasteResult: Sendable {
    public var ok: Bool?      // nil = unverified
    public var method: String
    public var error: String?
    public var pasteS: Double = 0
    /// PID that owned the focused element when the text was pasted.
    public var targetPid: pid_t = 0
    public var dispatchedAt: Double?
    public var confirmedAt: Double?

    public init(ok: Bool? = nil, method: String, error: String? = nil,
                pasteS: Double = 0, targetPid: pid_t = 0) {
        self.ok = ok
        self.method = method
        self.error = error
        self.pasteS = pasteS
        self.targetPid = targetPid
    }
}

struct FocusedSnapshot: Sendable {
    let pid: pid_t
    let role: String?
    let text: String?
    let charCount: Int?
    let selectedRange: CFRange?

    init(
        pid: pid_t = 0,
        role: String? = nil,
        text: String? = nil,
        charCount: Int? = nil,
        selectedRange: CFRange? = nil
    ) {
        self.pid = pid
        self.role = role
        self.text = text
        self.charCount = charCount
        self.selectedRange = selectedRange
    }
}

/// Injectable target/clock for deterministic insertion tests without keystrokes
/// or accessibility reads against the user's foreground application.
struct PasteAccess {
    var focusedSnapshot: () -> FocusedSnapshot
    var sendPaste: () -> Void
    var now: () -> TimeInterval = { ProcessInfo.processInfo.systemUptime }
    var sleep: (TimeInterval) -> Void = { Thread.sleep(forTimeInterval: $0) }

    init(
        focusedSnapshot: @escaping () -> FocusedSnapshot,
        sendPaste: @escaping () -> Void,
        now: @escaping () -> TimeInterval = { ProcessInfo.processInfo.systemUptime },
        sleep: @escaping (TimeInterval) -> Void = { Thread.sleep(forTimeInterval: $0) }
    ) {
        self.focusedSnapshot = focusedSnapshot
        self.sendPaste = sendPaste
        self.now = now
        self.sleep = sleep
    }

    init(
        focusedInfo: @escaping () -> (String?, String?),
        focusedPid: @escaping () -> pid_t,
        sendPaste: @escaping () -> Void,
        now: @escaping () -> TimeInterval = { ProcessInfo.processInfo.systemUptime },
        sleep: @escaping (TimeInterval) -> Void = { Thread.sleep(forTimeInterval: $0) }
    ) {
        self.focusedSnapshot = {
            let (role, text) = focusedInfo()
            return FocusedSnapshot(pid: focusedPid(), role: role, text: text)
        }
        self.sendPaste = sendPaste
        self.now = now
        self.sleep = sleep
    }
}

/// Paster: pasteboard + synthetic Cmd+V, with clipboard save/restore and
/// bounded-timeout AX verification.
public final class Paster: @unchecked Sendable {
    private static let axTimeoutSeconds: Float = 0.25

    private var clipboardSaved: ClipboardSnapshot? = nil
    private var clipboardWrittenChangeCount: Int? = nil
    private let pasteboard: NSPasteboard
    private let access: PasteAccess?
    private var restoreWorkItem: DispatchWorkItem? = nil
    private let restoreQueue = DispatchQueue(label: "flow.paster.restore")
    private let lock = NSLock()
    private let verifyFlagLock = NSLock()
    private var _verifyPaste = true

    public var verifyPaste: Bool {
        get { verifyFlagLock.withLock { _verifyPaste } }
        set { verifyFlagLock.withLock { _verifyPaste = newValue } }
    }

    public init(pasteboard: NSPasteboard = .general) {
        self.pasteboard = pasteboard
        self.access = nil
    }

    init(pasteboard: NSPasteboard, access: PasteAccess) {
        self.pasteboard = pasteboard
        self.access = access
    }

    private var now: TimeInterval { access?.now() ?? ProcessInfo.processInfo.systemUptime }
    private func wait(_ seconds: TimeInterval) {
        if let access { access.sleep(seconds) }
        else { Thread.sleep(forTimeInterval: seconds) }
    }
    private func isInProcessTarget(_ targetPid: pid_t) -> Bool {
        let selfPid = ProcessInfo.processInfo.processIdentifier
        if targetPid != 0 { return targetPid == selfPid }
        if NSWorkspace.shared.frontmostApplication?.processIdentifier == selfPid { return true }
        return NSRunningApplication.current.isActive
    }

    private func sendPaste(targetPid: pid_t = 0) {
        if let access { access.sendPaste(); return }
        if isInProcessTarget(targetPid) {
            DispatchQueue.main.async {
                MainActor.assumeIsolated {
                    if !NSApp.sendAction(#selector(NSText.paste(_:)), to: nil, from: nil) {
                        self.postKey(9, flags: .maskCommand)
                    }
                }
            }
            return
        }
        postKey(9, flags: .maskCommand)
    }

    // MARK: - Context capture

    /// Captures frontmost app context quickly; browser URL is excluded from the
    /// critical path by default and can be resolved post-paste via `captureBrowserURL`.
    public func captureContext(includeText: Bool, includeURL: Bool = false) -> AppContext {
        var ctx = AppContext()
        if let app = NSWorkspace.shared.frontmostApplication {
            ctx.bundleId = app.bundleIdentifier
            ctx.appName = app.localizedName
            ctx.windowTitle = readFocusedWindowTitle(pid: app.processIdentifier)
        }
        if includeText {
            let snap = readSnapshot(includeText: true)
            ctx.focusedRole = snap.role
            ctx.focusedText = snap.text
        }
        if includeURL {
            ctx.url = captureBrowserURL(bundleId: ctx.bundleId)
        }
        return ctx
    }

    public func readFocusedWindowTitle(pid targetPid: pid_t? = nil) -> String? {
        guard access == nil else { return nil }
        let pid = targetPid ?? NSWorkspace.shared.frontmostApplication?.processIdentifier ?? 0
        guard pid != 0 else { return nil }
        let appEl = AXUIElementCreateApplication(pid)
        AXUIElementSetMessagingTimeout(appEl, 0.15)
        var winRef: CFTypeRef?
        guard AXUIElementCopyAttributeValue(appEl, kAXFocusedWindowAttribute as CFString, &winRef) == .success,
              let win = winRef else { return nil }
        let winEl = (win as! AXUIElement)
        AXUIElementSetMessagingTimeout(winEl, 0.15)
        var titleRef: CFTypeRef?
        guard AXUIElementCopyAttributeValue(winEl, kAXTitleAttribute as CFString, &titleRef) == .success,
              let title = titleRef as? String else { return nil }
        let trimmed = title.trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.isEmpty ? nil : trimmed
    }

    public func readSelectedText(maxLength: Int = 8_000) -> SelectedTextSnapshot? {
        guard access == nil, let element = focusedElement() else { return nil }
        var pid: pid_t = 0
        let pidValue = AXUIElementGetPid(element, &pid) == .success ? pid : 0

        var roleRef: CFTypeRef?
        let role = AXUIElementCopyAttributeValue(element, kAXRoleAttribute as CFString, &roleRef) == .success
            ? (roleRef as? String) : nil
        if role == "AXSecureTextField" { return nil }

        var selectedRef: CFTypeRef?
        if AXUIElementCopyAttributeValue(element, kAXSelectedTextAttribute as CFString, &selectedRef) == .success,
           let direct = selectedRef as? String {
            let trimmed = direct.trimmingCharacters(in: .whitespacesAndNewlines)
            if !trimmed.isEmpty, direct.count <= maxLength {
                return SelectedTextSnapshot(text: direct, pid: pidValue, role: role)
            }
        }

        guard let range = selectedRange(of: element), range.length > 0, range.length <= maxLength else {
            return nil
        }
        var valueRef: CFTypeRef?
        guard AXUIElementCopyAttributeValue(element, kAXValueAttribute as CFString, &valueRef) == .success,
              let full = valueRef as? String else { return nil }
        let ns = full as NSString
        guard range.location >= 0, range.location + range.length <= ns.length else { return nil }
        let sliced = ns.substring(with: NSRange(location: range.location, length: range.length))
        guard !sliced.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return nil }
        return SelectedTextSnapshot(text: sliced, pid: pidValue, role: role)
    }

    public func readFocusedFieldText(expectedPid: pid_t, maxChars: Int = 4_000) -> String? {
        if let access {
            let snap = access.focusedSnapshot()
            guard expectedPid == 0 || snap.pid == expectedPid else { return nil }
            return snap.text.map { String($0.suffix(maxChars)) }
        }
        guard let element = focusedElement() else { return nil }
        if expectedPid != 0 {
            var pid: pid_t = 0
            guard AXUIElementGetPid(element, &pid) == .success, pid == expectedPid else { return nil }
        }
        var roleRef: CFTypeRef?
        let role = AXUIElementCopyAttributeValue(element, kAXRoleAttribute as CFString, &roleRef) == .success
            ? (roleRef as? String) : nil
        if role == "AXSecureTextField" { return nil }

        var valueRef: CFTypeRef?
        guard AXUIElementCopyAttributeValue(element, kAXValueAttribute as CFString, &valueRef) == .success,
              let text = valueRef as? String else { return nil }
        return String(text.suffix(maxChars))
    }

    public func captureBrowserURL(bundleId: String?) -> String? {
        guard let bundleId, ["com.apple.Safari", "com.google.Chrome"].contains(bundleId) else {
            return nil
        }
        let script = bundleId == "com.apple.Safari"
            ? "tell application \"Safari\" to get URL of current tab of front window"
            : "tell application \"Google Chrome\" to get URL of active tab of front window"
        let p = Process()
        p.executableURL = URL(fileURLWithPath: "/usr/bin/osascript")
        p.arguments = ["-e", script]
        let pipe = Pipe()
        p.standardOutput = pipe
        p.standardError = Pipe()
        do { try p.run() } catch { return nil }
        let deadline = Date().addingTimeInterval(0.35)
        while p.isRunning && Date() < deadline { usleep(15_000) }
        if p.isRunning { p.terminate(); return nil }
        let data = pipe.fileHandleForReading.readDataToEndOfFile()
        let s = String(data: data, encoding: .utf8)?.trimmingCharacters(in: .whitespacesAndNewlines)
        return (s?.isEmpty ?? true) ? nil : s
    }

    private func focusedElement() -> AXUIElement? {
        let system = AXUIElementCreateSystemWide()
        AXUIElementSetMessagingTimeout(system, Self.axTimeoutSeconds)
        var focused: CFTypeRef?
        guard AXUIElementCopyAttributeValue(system, kAXFocusedUIElementAttribute as CFString, &focused) == .success,
              let el = focused else { return nil }
        let element = (el as! AXUIElement)
        AXUIElementSetMessagingTimeout(element, Self.axTimeoutSeconds)
        return element
    }

    private func readSnapshot(includeText: Bool) -> FocusedSnapshot {
        if let access { return access.focusedSnapshot() }
        guard let element = focusedElement() else { return FocusedSnapshot() }

        var pid: pid_t = 0
        let pidValue = AXUIElementGetPid(element, &pid) == .success ? pid : 0

        var roleRef: CFTypeRef?
        let role = AXUIElementCopyAttributeValue(element, kAXRoleAttribute as CFString, &roleRef) == .success
            ? (roleRef as? String) : nil

        guard includeText else {
            return FocusedSnapshot(pid: pidValue, role: role)
        }

        var valueRef: CFTypeRef?
        var text: String? = nil
        if AXUIElementCopyAttributeValue(element, kAXValueAttribute as CFString, &valueRef) == .success,
           let s = valueRef as? String {
            text = String(s.suffix(2000))
        }

        var countRef: CFTypeRef?
        let charCount = AXUIElementCopyAttributeValue(element, kAXNumberOfCharactersAttribute as CFString, &countRef) == .success
            ? (countRef as? NSNumber)?.intValue : nil

        let range = selectedRange(of: element)
        return FocusedSnapshot(pid: pidValue, role: role, text: text, charCount: charCount, selectedRange: range)
    }

    // MARK: - Clipboard

    func writeClipboard(_ s: String) {
        pasteboard.clearContents()
        pasteboard.setString(s, forType: .string)
        lock.lock()
        clipboardWrittenChangeCount = pasteboard.changeCount
        lock.unlock()
    }

    func saveClipboard() {
        lock.lock()
        restoreWorkItem?.cancel()
        restoreWorkItem = nil
        if clipboardSaved == nil || clipboardWrittenChangeCount != pasteboard.changeCount {
            clipboardSaved = ClipboardSnapshot(pasteboard)
        }
        lock.unlock()
    }

    func restoreClipboardIfUnchanged() {
        lock.lock()
        let saved = clipboardSaved
        let expectedChangeCount = clipboardWrittenChangeCount
        clipboardSaved = nil
        clipboardWrittenChangeCount = nil
        restoreWorkItem = nil
        lock.unlock()
        guard let saved, pasteboard.changeCount == expectedChangeCount else { return }
        saved.restore(to: pasteboard)
    }

    private func scheduleRestore() {
        lock.lock()
        restoreWorkItem?.cancel()
        let item = DispatchWorkItem { [weak self] in
            self?.restoreClipboardIfUnchanged()
        }
        restoreWorkItem = item
        lock.unlock()
        restoreQueue.asyncAfter(deadline: .now() + 1.2, execute: item)
    }

    public func focusedTargetPid() -> pid_t {
        readSnapshot(includeText: false).pid
    }

    private func selectedRange(of element: AXUIElement) -> CFRange? {
        var rangeRef: CFTypeRef?
        guard AXUIElementCopyAttributeValue(element, kAXSelectedTextRangeAttribute as CFString,
                                            &rangeRef) == .success,
              let axValue = rangeRef, CFGetTypeID(axValue) == AXValueGetTypeID() else { return nil }
        var range = CFRange()
        guard AXValueGetValue(axValue as! AXValue, .cfRange, &range) else { return nil }
        return range
    }

    private func restoreCaret(in element: AXUIElement, wasAtEnd: Bool, newLength: Int) {
        guard wasAtEnd else { return }
        var range = CFRange(location: newLength, length: 0)
        guard let axValue = AXValueCreate(.cfRange, &range) else { return }
        let status = AXUIElementSetAttributeValue(
            element, kAXSelectedTextRangeAttribute as CFString, axValue)
        if status != .success {
            flowLog("[paste] could not restore caret after rewrite (AX \(status.rawValue))")
        }
    }

    public func describeCaret() -> String {
        guard let element = focusedElement() else { return "caret: no focused element" }
        var valueRef: CFTypeRef?
        let value = AXUIElementCopyAttributeValue(element, kAXValueAttribute as CFString, &valueRef) == .success
            ? (valueRef as? String) : nil
        var roleRef: CFTypeRef?
        let role = AXUIElementCopyAttributeValue(element, kAXRoleAttribute as CFString, &roleRef) == .success
            ? (roleRef as? String) : nil
        var caret = "n/a"
        if let range = selectedRange(of: element) {
            caret = "loc=\(range.location) len=\(range.length)"
        }
        return "caret: role=\(role ?? "?") textLen=\(value?.count ?? -1) \(caret)"
    }

    public func focusedTextEndsWith(_ text: String) -> Bool {
        guard !text.isEmpty, let element = focusedElement() else { return false }
        var valueRef: CFTypeRef?
        guard AXUIElementCopyAttributeValue(element, kAXValueAttribute as CFString, &valueRef) == .success,
              let current = valueRef as? String else { return false }
        return current.hasSuffix(text)
    }

    public func stageOnClipboard(_ text: String) {
        writeClipboard(text)
        keepTextOnClipboard()
    }

    private func keepTextOnClipboard() {
        lock.lock()
        clipboardSaved = nil
        clipboardWrittenChangeCount = nil
        restoreWorkItem?.cancel()
        restoreWorkItem = nil
        lock.unlock()
    }

    // MARK: - Key synthesis

    private func postKey(_ keyCode: CGKeyCode, flags: CGEventFlags) {
        guard let src = CGEventSource(stateID: .hidSystemState) else { return }
        if let down = CGEvent(keyboardEventSource: src, virtualKey: keyCode, keyDown: true) {
            down.flags = flags
            down.post(tap: .cghidEventTap)
        }
        if let up = CGEvent(keyboardEventSource: src, virtualKey: keyCode, keyDown: false) {
            up.flags = flags
            up.post(tap: .cghidEventTap)
        }
    }

    public func undo() {
        if access == nil && isInProcessTarget(focusedTargetPid()) {
            DispatchQueue.main.async {
                MainActor.assumeIsolated {
                    if !NSApp.sendAction(Selector(("undo:")), to: nil, from: nil) {
                        self.postKey(6, flags: .maskCommand)
                    }
                }
            }
            return
        }
        postKey(6, flags: .maskCommand)  // Cmd+Z
    }

    public func sendBackspaces(_ n: Int) {
        guard n > 0 else { return }
        for _ in 0..<n {
            postKey(51, flags: [])  // kVK_Delete
            usleep(1_000)
        }
    }

    // MARK: - Paste

    private static let nonEditableRoles: Set<String> = [
        "AXMenuItem", "AXMenu", "AXMenuBar", "AXMenuBarItem",
    ]

    public func paste(_ text: String, contextBefore: AppContext? = nil) -> PasteResult {
        let t0 = now
        let shouldVerify = verifyPaste
        let snapNow = readSnapshot(includeText: shouldVerify)

        var before = contextBefore ?? AppContext()
        if shouldVerify {
            before.focusedText = snapNow.text
            if before.focusedRole == nil { before.focusedRole = snapNow.role }
        }

        saveClipboard()
        writeClipboard(text)

        if let role = snapNow.role, Self.nonEditableRoles.contains(role) {
            keepTextOnClipboard()
            var r = PasteResult(ok: false, method: "target-not-editable",
                                error: "focused element is \(role), text left on the clipboard")
            r.pasteS = now - t0
            return r
        }

        let pid = snapNow.pid
        let dispatchedAt = now
        sendPaste(targetPid: pid)

        var result = verifyResult(text: text, before: before, beforeSnapshot: snapNow)
        result.dispatchedAt = dispatchedAt
        if result.ok == true { result.confirmedAt = now }
        result.targetPid = pid
        if result.ok == false {
            keepTextOnClipboard()
        } else {
            scheduleRestore()
        }
        result.pasteS = now - t0
        return result
    }

    // MARK: - Two-phase paste

    public enum ReplaceOutcome: String, Sendable {
        case replaced
        case identical
        case focusChanged
        case textChanged
        case caretMoved
        case tooLongToRetype
        case unavailable
    }

    public func replaceDraft(_ draft: String, with final: String,
                             expectedPid: pid_t) -> ReplaceOutcome {
        if draft == final { return .identical }
        guard let element = focusedElement() else { return .unavailable }
        if expectedPid != 0 {
            var pid: pid_t = 0
            guard AXUIElementGetPid(element, &pid) == .success, pid == expectedPid else {
                return .focusChanged
            }
        }

        var valueRef: CFTypeRef?
        guard AXUIElementCopyAttributeValue(element, kAXValueAttribute as CFString, &valueRef) == .success,
              let current = valueRef as? String else { return .unavailable }

        switch FlowTextSelection.matchTrailingDraft(draft, in: current, caret: selectedRange(of: element)) {
        case .unavailable:
            return .unavailable
        case .textChanged:
            let tailScalarHex = current.unicodeScalars.last
                .map { String(format: "U+%04X", $0.value) } ?? "none"
            flowLog("[paste] polish mismatch: curLen=\(current.count) draftLen=\(draft.count) tail=\(tailScalarHex)")
            return .textChanged
        case .caretMoved:
            return .caretMoved
        case .matched(let prefix, let logicalEndUTF16, let trailingSuffix, let caretBeforeTrailingSuffix):
            var settable = DarwinBoolean(false)
            if AXUIElementIsAttributeSettable(element, kAXValueAttribute as CFString, &settable) == .success,
               settable.boolValue {
                let rewritten = prefix + final + trailingSuffix
                if AXUIElementSetAttributeValue(element, kAXValueAttribute as CFString,
                                                rewritten as CFTypeRef) == .success {
                    restoreCaret(in: element, wasAtEnd: true,
                                 newLength: (prefix + final).utf16.count)
                    return .replaced
                }
            }

            guard caretBeforeTrailingSuffix else { return .caretMoved }
            guard draft.count <= 300 else { return .tooLongToRetype }
            guard let caretNow = selectedRange(of: element),
                  caretNow.length == 0,
                  caretNow.location == logicalEndUTF16 else {
                return .caretMoved
            }

            saveClipboard()
            sendBackspaces(draft.count)
            Thread.sleep(forTimeInterval: 0.05)
            writeClipboard(final)
            Thread.sleep(forTimeInterval: 0.06)
            sendPaste(targetPid: expectedPid)
            Thread.sleep(forTimeInterval: 0.12)
            scheduleRestore()
            return .replaced
        }
    }

    private func verifyResult(text: String, before: AppContext, beforeSnapshot: FocusedSnapshot) -> PasteResult {
        if !verifyPaste { return PasteResult(ok: nil, method: "unverified", error: nil) }
        if text.isEmpty { return PasteResult(ok: true, method: "empty", error: nil) }

        func normalize(_ s: String) -> String {
            s.split(whereSeparator: { $0.isWhitespace || $0.isNewline }).joined(separator: " ").lowercased()
        }
        let needle = normalize(String(text.suffix(180)))
        let beforeLen = before.focusedText?.count ?? 0
        let minDelta = max(1, min(text.count / 2, 20))

        let started = now
        let deadline = started + 1.32
        var sawAX = false
        repeat {
            let snap = readSnapshot(includeText: true)
            if let after = snap.text {
                sawAX = true
                let haystack = normalize(after)
                let mayConfirm = after != before.focusedText || now - started >= 0.12
                if mayConfirm && !needle.isEmpty && haystack.contains(needle) {
                    let atEnd = haystack.hasSuffix(needle)
                    return PasteResult(ok: true,
                                       method: atEnd ? "ax-text-match" : "ax-text-match-midfield",
                                       error: nil)
                }
                if mayConfirm && after.count > beforeLen + max(1, min(text.count, 20)) {
                    return PasteResult(ok: true, method: "ax-length-delta", error: nil)
                }
            }
            if let afterChars = snap.charCount, let beforeChars = beforeSnapshot.charCount {
                sawAX = true
                let changed = afterChars != beforeChars || now - started >= 0.12
                if changed && afterChars >= beforeChars + minDelta {
                    return PasteResult(ok: true, method: "ax-char-count-delta", error: nil)
                }
            }
            if let afterRange = snap.selectedRange, let beforeRange = beforeSnapshot.selectedRange {
                sawAX = true
                let changed = afterRange.location != beforeRange.location || now - started >= 0.12
                if changed && afterRange.length == 0 && afterRange.location >= beforeRange.location + minDelta {
                    return PasteResult(ok: true, method: "ax-char-count-delta", error: nil)
                }
            }
            let remaining = deadline - now
            if remaining <= 0 { break }
            wait(min(remaining, now - started < 0.2 ? 0.02 : 0.08))
        } while true

        guard sawAX else {
            return PasteResult(ok: nil, method: "ax-unavailable", error: nil)
        }
        return PasteResult(ok: false, method: "ax-text-missing",
                           error: "pasted text not found in focused field")
    }
}
