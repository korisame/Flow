import AppKit
import Foundation
import os
import FlowCore

/// Lightweight cached sound player avoiding `/usr/bin/afplay` subprocess forks.
final class SoundPlayer: @unchecked Sendable {
    static let shared = SoundPlayer()
    private let lock = NSLock()
    private var cache: [String: NSSound] = [:]

    func play(_ path: String, enabled: Bool) {
        guard enabled else { return }
        DispatchQueue.main.async { [self] in
            let sound: NSSound? = lock.withLock {
                if let cached = cache[path] {
                    return cached.copy() as? NSSound ?? cached
                }
                guard let loaded = NSSound(contentsOfFile: path, byReference: true) else { return nil }
                cache[path] = loaded
                return loaded.copy() as? NSSound ?? loaded
            }
            sound?.play()
        }
    }
}

/// Owns the global `CGEventTap` (Fn hotkey + Escape cancel) and serializes ALL
/// recording start/stop/cancel edges across keyboard and IPC on `hotkeyQueue`.
final class HotkeyController: @unchecked Sendable {
    struct Callbacks: Sendable {
        var onStartRecording: @Sendable (_ mode: FlowDictationMode, _ isIPC: Bool) throws -> Void
        var onPromoteHandsFree: @Sendable () -> Void
        var onPreloadRequested: @Sendable () -> Void
        var onStopRecording: @Sendable (_ requestedAt: Double, _ trigger: String, _ skipTail: Bool) -> Bool
        var onDiscardShortTap: @Sendable (_ isIPC: Bool) -> Void
        var onCancelActive: @Sendable (_ trigger: String) -> Void
        var onStateChange: @Sendable (_ legacyState: String) -> Void
        var onPermissionStatusRequired: @Sendable () -> Void
        var onTapRestored: @Sendable () -> Void
        var onNotify: @Sendable (_ title: String, _ message: String) -> Void
        var currentModelReady: @Sendable () -> Bool
        var currentDisplayName: @Sendable () -> String
        var isSoundEnabled: @Sendable () -> Bool
        var isPipelineBusy: @Sendable () -> Bool
        var isTranscriberLoaded: @Sendable () -> Bool
        var isDebugLoggingEnabled: @Sendable () -> Bool
        var onTapStatusChanged: @Sendable (_ enabled: Bool) -> Void = { _ in }
    }

    private static let escapeKeyCode: Int64 = 53
    private static let coldPreloadDelayS: Double = 0.20

    let hotkeyQueue = DispatchQueue(label: "flow.hotkey")
    private let callbacks: Callbacks
    private var machine = HotkeyStateMachine(doublePressWindow: 0.45)
    private var deferredStopTimer: DispatchWorkItem?
    private var delayedPreloadTimer: DispatchWorkItem?

    private let tapLock = NSLock()
    private var eventTap: CFMachPort?
    private var activeHotkey: FlowHotkey = .fn
    private var promptHotkey: FlowOptionalHotkey = .none
    private var tapPrimaryDown = false
    private var tapPromptDown = false
    private var activeKeyIsPrompt = false
    private var tapPermissionNotified = false
    private let activeForEscapeLock = OSAllocatedUnfairLock(initialState: false)
    private var startedTapThread = false

    init(callbacks: Callbacks) {
        self.callbacks = callbacks
    }

    var isTapEnabled: Bool {
        tapLock.withLock {
            guard let tap = eventTap else { return false }
            return CGEvent.tapIsEnabled(tap: tap)
        }
    }

    func setHotkey(_ hotkey: FlowHotkey) {
        let wasDown = tapLock.withLock { () -> Bool in
            let prev = tapPrimaryDown
            activeHotkey = hotkey
            tapPrimaryDown = false
            if promptHotkey.hotkey == hotkey {
                promptHotkey = .none
                tapPromptDown = false
            }
            return prev
        }
        if wasDown {
            let now = DictationTiming.now
            hotkeyQueue.async { [weak self] in
                self?.handleFnUpLocked(at: now, trigger: "hotkey_changed")
            }
        }
    }

    func setPromptHotkey(_ opt: FlowOptionalHotkey) {
        let wasDown = tapLock.withLock { () -> Bool in
            let normalized = FlowOptionalHotkey.normalized(opt.rawValue, avoiding: activeHotkey)
            let prev = tapPromptDown
            promptHotkey = normalized
            tapPromptDown = false
            return prev
        }
        if wasDown {
            let now = DictationTiming.now
            hotkeyQueue.async { [weak self] in
                self?.handleFnUpLocked(at: now, trigger: "prompt_hotkey_changed")
            }
        }
    }

    func refreshEscapeEligibility(recording: Bool? = nil, busy: Bool? = nil) {
        let rec = recording ?? false
        let bus = busy ?? callbacks.isPipelineBusy()
        activeForEscapeLock.withLock { $0 = rec || bus }
    }

    func updateEscapeEligibility(isActive: Bool) {
        activeForEscapeLock.withLock { $0 = isActive }
    }

    func startEventTap() {
        let shouldStart = tapLock.withLock { () -> Bool in
            if startedTapThread { return false }
            startedTapThread = true
            return true
        }
        guard shouldStart else { return }

        Thread.detachNewThread { [weak self] in
            while let self {
                let ok = self.runEventTapOnce()
                Thread.sleep(forTimeInterval: ok ? 2.0 : 3.0)
                if ok { flowLog("[tap] event tap loop exited, reinstalling") }
            }
        }
    }

    private func runEventTapOnce() -> Bool {
        let mask = CGEventMask((1 << CGEventType.flagsChanged.rawValue) | (1 << CGEventType.keyDown.rawValue))
        let userInfo = Unmanaged.passUnretained(self).toOpaque()
        let callback: CGEventTapCallBack = { _, type, event, refcon in
            guard let refcon else { return Unmanaged.passUnretained(event) }
            let controller = Unmanaged<HotkeyController>.fromOpaque(refcon).takeUnretainedValue()
            return controller.handleTapEvent(type: type, event: event)
        }
        var tapLevel = "hid"
        var candidate = CGEvent.tapCreate(
            tap: .cghidEventTap, place: .headInsertEventTap, options: .defaultTap,
            eventsOfInterest: mask, callback: callback, userInfo: userInfo
        )
        if candidate == nil {
            tapLevel = "session"
            candidate = CGEvent.tapCreate(
                tap: .cgSessionEventTap, place: .headInsertEventTap, options: .defaultTap,
                eventsOfInterest: mask, callback: callback, userInfo: userInfo
            )
        }
        guard let tap = candidate else {
            callbacks.onTapStatusChanged(false)
            let notifyNeeded = tapLock.withLock { () -> Bool in
                guard !tapPermissionNotified else { return false }
                tapPermissionNotified = true
                return true
            }
            if notifyNeeded {
                flowLog("[tap] CGEventTap creation FAILED (permissions?)")
                callbacks.onPermissionStatusRequired()
                callbacks.onNotify(
                    L10n.s(.actionRequiredTitle),
                    L10n.s(.actionRequiredPermissionsBody)
                )
            }
            return false
        }

        let clearNotice = tapLock.withLock { () -> Bool in
            eventTap = tap
            if tapPermissionNotified {
                tapPermissionNotified = false
                return true
            }
            return false
        }
        if clearNotice {
            callbacks.onTapRestored()
        }

        let source = CFMachPortCreateRunLoopSource(kCFAllocatorDefault, tap, 0)
        CFRunLoopAddSource(CFRunLoopGetCurrent(), source, .commonModes)
        CGEvent.tapEnable(tap: tap, enable: true)
        callbacks.onTapStatusChanged(true)
        flowLog("[tap] event tap installed (\(tapLevel) level)")
        CFRunLoopRun()
        callbacks.onTapStatusChanged(false)
        return true
    }

    private func handleTapEvent(type: CGEventType, event: CGEvent) -> Unmanaged<CGEvent>? {
        if type == .tapDisabledByTimeout || type == .tapDisabledByUserInput {
            let wasDown = tapLock.withLock { () -> Bool in
                if let tap = eventTap { CGEvent.tapEnable(tap: tap, enable: true) }
                let old = tapPrimaryDown || tapPromptDown
                tapPrimaryDown = false
                tapPromptDown = false
                return old
            }
            flowLog("[tap] tap disabled (type=\(type.rawValue)); re-enabling, fnDown=\(wasDown)")
            if wasDown {
                let releasedAt = DictationTiming.now
                hotkeyQueue.async { [weak self] in
                    self?.handleFnUpLocked(at: releasedAt, trigger: "tap_recovery")
                }
            }
            return Unmanaged.passUnretained(event)
        }

        if type == .keyDown {
            if event.getIntegerValueField(.keyboardEventKeycode) == Self.escapeKeyCode,
               activeForEscapeLock.withLock({ $0 }) {
                hotkeyQueue.async { [weak self] in
                    self?.handleEscapeLocked()
                }
                return nil
            }
            return Unmanaged.passUnretained(event)
        }

        guard type == .flagsChanged else { return Unmanaged.passUnretained(event) }
        let flagsRaw = event.flags.rawValue
        let keyCode = event.getIntegerValueField(.keyboardEventKeycode)

        enum TapEdge {
            case none
            case down(mode: FlowDictationMode)
            case up(trigger: String)
        }

        let edge: TapEdge = tapLock.withLock {
            let prevPrimary = tapPrimaryDown
            let pressedPrimary = activeHotkey.isPressed(
                flagsRaw: flagsRaw,
                keyCode: keyCode,
                currentlyDown: prevPrimary
            )
            if pressedPrimary != prevPrimary { tapPrimaryDown = pressedPrimary }

            var prevPrompt = tapPromptDown
            var pressedPrompt = false
            if let secondary = promptHotkey.hotkey, secondary != activeHotkey {
                pressedPrompt = secondary.isPressed(
                    flagsRaw: flagsRaw,
                    keyCode: keyCode,
                    currentlyDown: prevPrompt
                )
                if pressedPrompt != prevPrompt { tapPromptDown = pressedPrompt }
            } else if prevPrompt {
                tapPromptDown = false
                prevPrompt = false
            }

            if pressedPrimary && !prevPrimary {
                return .down(mode: .normal)
            }
            if pressedPrompt && !prevPrompt {
                return .down(mode: .prompt)
            }
            if !pressedPrimary && prevPrimary && !activeKeyIsPrompt {
                return .up(trigger: "fn_release")
            }
            if !pressedPrompt && prevPrompt && activeKeyIsPrompt {
                return .up(trigger: "prompt_hotkey_release")
            }
            return .none
        }

        switch edge {
        case .none:
            return Unmanaged.passUnretained(event)
        case .down(let triggerMode):
            let now = DictationTiming.now
            hotkeyQueue.async { [weak self] in
                self?.handleFnDownLocked(at: now, mode: triggerMode)
            }
            return nil
        case .up(let trigger):
            let now = DictationTiming.now
            hotkeyQueue.async { [weak self] in
                self?.handleFnUpLocked(at: now, trigger: trigger)
            }
            return nil
        }
    }

    // MARK: - Public entry points (serialized via hotkeyQueue)

    func triggerDebugStart() {
        let now = DictationTiming.now
        hotkeyQueue.async { [weak self] in
            self?.handleFnDownLocked(at: now, mode: .normal)
        }
    }

    func triggerDebugStop() {
        let now = DictationTiming.now
        hotkeyQueue.async { [weak self] in
            guard let self else { return }
            if self.machine.isHandsFree {
                self.handleFnDownLocked(at: now, mode: .normal)
            } else {
                self.handleFnUpLocked(at: now, trigger: "debug_release")
            }
        }
    }

    func startExternalIPC(
        beforeStart: @Sendable () -> Void = {},
        onFailure: @Sendable () -> Void = {}
    ) throws {
        try hotkeyQueue.sync {
            guard callbacks.currentModelReady() else {
                throw IPCError.modelNotReady
            }
            guard !machine.isRecording, !callbacks.isPipelineBusy() else {
                throw IPCError.busy
            }
            guard machine.externalStart() else {
                throw IPCError.busy
            }
            beforeStart()
            callbacks.onPreloadRequested()
            do {
                try callbacks.onStartRecording(.normal, true)
                updateEscapeEligibility(isActive: true)
                SoundPlayer.shared.play("/System/Library/Sounds/Pop.aiff", enabled: callbacks.isSoundEnabled())
                callbacks.onStateChange("rec")
            } catch {
                _ = machine.externalCancel()
                onFailure()
                updateEscapeEligibility(isActive: callbacks.isPipelineBusy())
                throw error
            }
        }
    }

    func stopExternalIPC() -> Bool? {
        hotkeyQueue.sync {
            guard machine.externalStop() else { return nil }
            cancelPendingTimersLocked()
            updateEscapeEligibility(isActive: true)
            SoundPlayer.shared.play("/System/Library/Sounds/Tink.aiff", enabled: callbacks.isSoundEnabled())
            return callbacks.onStopRecording(DictationTiming.now, "ipc_stop", false)
        }
    }

    func cancelExternalIPC() {
        hotkeyQueue.sync {
            cancelPendingTimersLocked()
            _ = machine.externalCancel()
            tapLock.withLock {
                tapPrimaryDown = false
                tapPromptDown = false
                activeKeyIsPrompt = false
            }
            callbacks.onCancelActive("ipc_cancel")
            updateEscapeEligibility(isActive: false)
        }
    }

    func emergencyReset() {
        hotkeyQueue.async { [weak self] in
            guard let self else { return }
            self.cancelPendingTimersLocked()
            self.machine.reset()
            self.tapLock.withLock {
                self.tapPrimaryDown = false
                self.tapPromptDown = false
                self.activeKeyIsPrompt = false
            }
            self.callbacks.onCancelActive("emergency_reset")
            self.updateEscapeEligibility(isActive: false)
            self.callbacks.onNotify(
                L10n.s(.resetCompleteTitle),
                L10n.s(.readySentence)
            )
        }
    }

    func toggleHandsFreeFromUI() {
        let now = DictationTiming.now
        hotkeyQueue.async { [weak self] in
            guard let self else { return }
            if self.machine.mode == .idle {
                guard self.callbacks.currentModelReady() else {
                    self.callbacks.onNotify(
                        L10n.s(.modelLoadingTitle),
                        L10n.s(.modelLoadingBody)
                    )
                    return
                }
            }
            let action = self.machine.toggleHandsFree(at: now)
            switch action {
            case .startHandsFree:
                self.tapLock.withLock { self.activeKeyIsPrompt = false }
                self.cancelPendingTimersLocked()
                self.callbacks.onPreloadRequested()
                do {
                    try self.callbacks.onStartRecording(.normal, false)
                    self.callbacks.onPromoteHandsFree()
                    self.updateEscapeEligibility(isActive: true)
                    SoundPlayer.shared.play("/System/Library/Sounds/Pop.aiff", enabled: self.callbacks.isSoundEnabled())
                    self.callbacks.onStateChange("rec_hf")
                    flowLog("[rec] hands-free started from UI")
                } catch {
                    self.machine.reset()
                    self.cancelPendingTimersLocked()
                    self.updateEscapeEligibility(isActive: self.callbacks.isPipelineBusy())
                    flowLog("[rec] UI start failed: \(error)")
                    self.callbacks.onNotify(L10n.s(.transcriptionErrorTitle), error.localizedDescription)
                    self.callbacks.onStateChange("idle")
                }
            case .stopHandsFree(let requestedAt, let trigger):
                self.cancelPendingTimersLocked()
                self.tapLock.withLock {
                    self.tapPrimaryDown = false
                    self.tapPromptDown = false
                    self.activeKeyIsPrompt = false
                }
                SoundPlayer.shared.play("/System/Library/Sounds/Tink.aiff", enabled: self.callbacks.isSoundEnabled())
                _ = self.callbacks.onStopRecording(requestedAt, trigger, false)
                flowLog("[rec] hands-free stopped from UI")
            default:
                break
            }
        }
    }

    // MARK: - State machine handlers (must run on hotkeyQueue)

    private func handleFnDownLocked(at now: Double, mode triggerMode: FlowDictationMode) {
        if machine.mode == .idle {
            guard callbacks.currentModelReady() else {
                callbacks.onNotify(
                    L10n.s(.modelLoadingTitle),
                    L10n.s(.modelLoadingBody)
                )
                return
            }
            tapLock.withLock { activeKeyIsPrompt = (triggerMode == .prompt) }
        }

        let action = machine.fnDown(at: now)
        switch action {
        case .none:
            return
        case .startRecording:
            schedulePreloadLocked()
            do {
                try callbacks.onStartRecording(triggerMode, false)
                updateEscapeEligibility(isActive: true)
                SoundPlayer.shared.play("/System/Library/Sounds/Pop.aiff", enabled: callbacks.isSoundEnabled())
                callbacks.onStateChange("rec")
                flowLog("[rec] recording started (mode=\(triggerMode.rawValue))")
            } catch {
                machine.reset()
                tapLock.withLock { activeKeyIsPrompt = false }
                cancelPendingTimersLocked()
                updateEscapeEligibility(isActive: callbacks.isPipelineBusy())
                flowLog("[rec] start failed: \(error)")
                callbacks.onNotify(L10n.s(.transcriptionErrorTitle), error.localizedDescription)
                callbacks.onStateChange("idle")
            }
        case .promoteToHandsFree:
            deferredStopTimer?.cancel()
            deferredStopTimer = nil
            delayedPreloadTimer?.cancel()
            delayedPreloadTimer = nil
            callbacks.onPromoteHandsFree()
            callbacks.onPreloadRequested()
            callbacks.onStateChange("rec_hf")
            flowLog("[rec] hands-free (double press, batch transcribe on stop)")
        case .stopHandsFree(let requestedAt, let trigger):
            cancelPendingTimersLocked()
            tapLock.withLock { activeKeyIsPrompt = false }
            SoundPlayer.shared.play("/System/Library/Sounds/Tink.aiff", enabled: callbacks.isSoundEnabled())
            _ = callbacks.onStopRecording(requestedAt, trigger, false)
        case .scheduleDeferredStop, .stopRecording, .discardShortTap, .cancelActive, .startHandsFree:
            break
        }
    }

    private func handleFnUpLocked(at now: Double, trigger: String) {
        let pressDuration = max(0, now - machine.pressStartedAt)
        if pressDuration < Self.coldPreloadDelayS {
            delayedPreloadTimer?.cancel()
            delayedPreloadTimer = nil
        }

        switch machine.fnUp(at: now, trigger: trigger) {
        case .none:
            return
        case .scheduleDeferredStop(let delay):
            deferredStopTimer?.cancel()
            let item = DispatchWorkItem { [weak self] in
                guard let self else { return }
                self.deferredStopTimer = nil
                if self.machine.deferredStopFired() == .discardShortTap {
                    self.tapLock.withLock { self.activeKeyIsPrompt = false }
                    self.delayedPreloadTimer?.cancel()
                    self.delayedPreloadTimer = nil
                    self.callbacks.onDiscardShortTap(false)
                    self.updateEscapeEligibility(isActive: self.callbacks.isPipelineBusy())
                }
            }
            deferredStopTimer = item
            hotkeyQueue.asyncAfter(deadline: .now() + delay, execute: item)
        case .stopRecording(let requestedAt, let stopTrigger):
            cancelPendingTimersLocked()
            tapLock.withLock { activeKeyIsPrompt = false }
            SoundPlayer.shared.play("/System/Library/Sounds/Tink.aiff", enabled: callbacks.isSoundEnabled())
            _ = callbacks.onStopRecording(requestedAt, stopTrigger, false)
        case .startRecording, .startHandsFree, .promoteToHandsFree, .stopHandsFree, .discardShortTap, .cancelActive:
            break
        }
    }

    private func handleEscapeLocked() {
        cancelPendingTimersLocked()
        let action = machine.escapePressed()
        if case .cancelActive = action {
            tapLock.withLock {
                tapPrimaryDown = false
                tapPromptDown = false
                activeKeyIsPrompt = false
            }
            callbacks.onCancelActive("escape")
            updateEscapeEligibility(isActive: false)
            flowLog("[hotkey] cancelled recording via Escape")
            return
        }
        if callbacks.isPipelineBusy() {
            callbacks.onCancelActive("escape")
            updateEscapeEligibility(isActive: false)
            flowLog("[hotkey] cancelled processing via Escape")
        }
    }

    private func schedulePreloadLocked() {
        delayedPreloadTimer?.cancel()
        delayedPreloadTimer = nil
        if callbacks.isTranscriberLoaded() {
            callbacks.onPreloadRequested()
            return
        }
        let work = DispatchWorkItem { [weak self] in
            guard let self else { return }
            self.delayedPreloadTimer = nil
            guard self.machine.isRecording else { return }
            self.callbacks.onPreloadRequested()
        }
        delayedPreloadTimer = work
        hotkeyQueue.asyncAfter(deadline: .now() + Self.coldPreloadDelayS, execute: work)
    }

    private func cancelPendingTimersLocked() {
        deferredStopTimer?.cancel()
        deferredStopTimer = nil
        delayedPreloadTimer?.cancel()
        delayedPreloadTimer = nil
    }

    enum IPCError: LocalizedError {
        case modelNotReady
        case busy

        var errorDescription: String? {
            switch self {
            case .modelNotReady: return "model_not_ready"
            case .busy: return "busy"
            }
        }
    }
}
