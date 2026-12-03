import Foundation

/// Pure state machine governing Fn push-to-talk, double-press hands-free,
/// accidental short-tap skip, Escape cancellation, and external IPC triggers.
public struct HotkeyStateMachine: Sendable, Equatable {
    public enum Mode: String, Sendable, Equatable {
        case idle
        case pushToTalk
        case deferredStop
        case handsFree
        case externalRecording
    }

    public enum Action: Sendable, Equatable {
        case none
        case startRecording
        case scheduleDeferredStop(delay: Double)
        case promoteToHandsFree
        case stopRecording(requestedAt: Double, trigger: String)
        case stopHandsFree(requestedAt: Double, trigger: String)
        case discardShortTap
        case cancelActive(trigger: String)
    }

    public let doublePressWindow: Double
    public private(set) var mode: Mode = .idle
    public private(set) var fnHeld: Bool = false
    public private(set) var pressStartedAt: Double = 0
    public private(set) var deferredReleaseAt: Double = 0

    public init(doublePressWindow: Double = 0.45) {
        self.doublePressWindow = doublePressWindow
    }

    public var isRecording: Bool { mode != .idle }
    public var isHandsFree: Bool { mode == .handsFree }

    public mutating func fnDown(at now: Double) -> Action {
        guard !fnHeld else { return .none }
        fnHeld = true
        switch mode {
        case .idle:
            mode = .pushToTalk
            pressStartedAt = now
            return .startRecording
        case .deferredStop:
            mode = .handsFree
            return .promoteToHandsFree
        case .handsFree:
            mode = .idle
            return .stopHandsFree(requestedAt: now, trigger: "fn_press_hands_free")
        case .pushToTalk, .externalRecording:
            return .none
        }
    }

    public mutating func fnUp(at now: Double, trigger: String = "fn_release") -> Action {
        guard fnHeld else { return .none }
        fnHeld = false
        guard mode == .pushToTalk else { return .none }
        let pressDuration = max(0, now - pressStartedAt)
        if pressDuration < doublePressWindow {
            mode = .deferredStop
            deferredReleaseAt = now
            let delay = (doublePressWindow - pressDuration) + 0.05
            return .scheduleDeferredStop(delay: delay)
        }
        mode = .idle
        return .stopRecording(requestedAt: now, trigger: trigger)
    }

    public mutating func deferredStopFired() -> Action {
        guard mode == .deferredStop else { return .none }
        mode = .idle
        return .discardShortTap
    }

    public mutating func escapePressed() -> Action {
        guard mode != .idle else { return .none }
        mode = .idle
        return .cancelActive(trigger: "escape")
    }

    public mutating func externalStart() -> Bool {
        guard mode == .idle else { return false }
        mode = .externalRecording
        return true
    }

    public mutating func externalStop() -> Bool {
        guard mode != .idle else { return false }
        mode = .idle
        return true
    }

    public mutating func externalCancel() -> Bool {
        guard mode != .idle else { return false }
        mode = .idle
        return true
    }

    public mutating func reset() {
        mode = .idle
        fnHeld = false
        pressStartedAt = 0
        deferredReleaseAt = 0
    }
}
