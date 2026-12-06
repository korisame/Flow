import Foundation

/// Selectable dictation trigger modifier supported by `HotkeyController`.
public enum FlowHotkey: String, CaseIterable, Codable, Sendable, Identifiable {
    case fn = "fn"
    case rightOption = "right_option"
    case rightCommand = "right_command"
    case rightControl = "right_control"

    public var id: String { rawValue }

    public var keyCode: Int64? {
        switch self {
        case .fn: return nil
        case .rightOption: return 61
        case .rightCommand: return 54
        case .rightControl: return 62
        }
    }

    public var deviceMask: UInt64 {
        switch self {
        case .fn: return 0x800000
        case .rightOption: return 0x00000040
        case .rightCommand: return 0x00000010
        case .rightControl: return 0x00002000
        }
    }

    public var generalMask: UInt64 {
        switch self {
        case .fn: return 0x800000
        case .rightOption: return 0x00080000
        case .rightCommand: return 0x00100000
        case .rightControl: return 0x00040000
        }
    }

    public static func normalized(_ raw: String?) -> FlowHotkey {
        guard let clean = raw?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
              let matched = FlowHotkey(rawValue: clean) else {
            return .fn
        }
        return matched
    }

    /// Resolve pressed state from `CGEvent.flagsChanged`, preferring the
    /// hardware right-modifier flag and falling back to right keyCode.
    public func isPressed(flagsRaw: UInt64, keyCode: Int64, currentlyDown: Bool) -> Bool {
        if self == .fn {
            return (flagsRaw & deviceMask) != 0
        }
        if (flagsRaw & deviceMask) != 0 {
            return true
        }
        if (flagsRaw & generalMask) == 0 {
            return false
        }
        if keyCode == self.keyCode {
            return !currentlyDown
        }
        return currentlyDown
    }
}

/// Optional secondary trigger modifier (for Prompt Mode), or `.none` when disabled.
public enum FlowOptionalHotkey: String, CaseIterable, Codable, Sendable, Identifiable {
    case none = "none"
    case fn = "fn"
    case rightOption = "right_option"
    case rightCommand = "right_command"
    case rightControl = "right_control"

    public var id: String { rawValue }

    public var hotkey: FlowHotkey? {
        switch self {
        case .none: return nil
        case .fn: return .fn
        case .rightOption: return .rightOption
        case .rightCommand: return .rightCommand
        case .rightControl: return .rightControl
        }
    }

    public static func normalized(_ raw: String?, avoiding primary: FlowHotkey? = nil) -> FlowOptionalHotkey {
        guard let clean = raw?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
              let matched = FlowOptionalHotkey(rawValue: clean) else {
            return .none
        }
        if let primary, matched.hotkey == primary {
            return .none
        }
        return matched
    }
}

/// Pure state machine governing push-to-talk, double-press hands-free,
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
        case startHandsFree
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

    public mutating func toggleHandsFree(at now: Double) -> Action {
        switch mode {
        case .idle:
            mode = .handsFree
            fnHeld = false
            pressStartedAt = now
            return .startHandsFree
        case .handsFree, .pushToTalk, .deferredStop:
            mode = .idle
            fnHeld = false
            return .stopHandsFree(requestedAt: now, trigger: "ui_toggle")
        case .externalRecording:
            return .none
        }
    }

    public mutating func reset() {
        mode = .idle
        fnHeld = false
        pressStartedAt = 0
        deferredReleaseAt = 0
    }
}
