import XCTest
@testable import FlowCore

final class HotkeyStateMachineTests: XCTestCase {
    func testPushToTalkNormalPressAndRelease() {
        var machine = HotkeyStateMachine(doublePressWindow: 0.45)

        XCTAssertEqual(machine.fnDown(at: 10.0), .startRecording)
        XCTAssertEqual(machine.mode, .pushToTalk)
        XCTAssertTrue(machine.isRecording)
        XCTAssertFalse(machine.isHandsFree)

        // Key-repeat / duplicate fnDown while held is ignored.
        XCTAssertEqual(machine.fnDown(at: 10.2), .none)

        let action = machine.fnUp(at: 10.6, trigger: "fn_release")
        XCTAssertEqual(action, .stopRecording(requestedAt: 10.6, trigger: "fn_release"))
        XCTAssertEqual(machine.mode, .idle)
        XCTAssertFalse(machine.fnHeld)

        // Duplicate release while idle is ignored.
        XCTAssertEqual(machine.fnUp(at: 10.7), .none)
    }

    func testShortTapSchedulesDeferredDiscard() {
        var machine = HotkeyStateMachine(doublePressWindow: 0.45)

        XCTAssertEqual(machine.fnDown(at: 1.0), .startRecording)
        let up = machine.fnUp(at: 1.1)
        guard case .scheduleDeferredStop(let delay) = up else {
            return XCTFail("Expected deferred stop for short tap, got \(up)")
        }
        XCTAssertEqual(delay, 0.40, accuracy: 0.0001)
        XCTAssertEqual(machine.mode, .deferredStop)

        XCTAssertEqual(machine.deferredStopFired(), .discardShortTap)
        XCTAssertEqual(machine.mode, .idle)
        XCTAssertFalse(machine.isRecording)
    }

    func testDoublePressPromotesToHandsFreeAndStopsOnNextPress() {
        var machine = HotkeyStateMachine(doublePressWindow: 0.45)

        XCTAssertEqual(machine.fnDown(at: 2.0), .startRecording)
        XCTAssertNotEqual(machine.fnUp(at: 2.1), .none)
        XCTAssertEqual(machine.mode, .deferredStop)

        // Second press within double-press window promotes to hands-free.
        XCTAssertEqual(machine.fnDown(at: 2.25), .promoteToHandsFree)
        XCTAssertEqual(machine.mode, .handsFree)
        XCTAssertTrue(machine.isHandsFree)

        // Releasing Fn after entering hands-free keeps recording active.
        XCTAssertEqual(machine.fnUp(at: 2.35), .none)
        XCTAssertEqual(machine.deferredStopFired(), .none)
        XCTAssertEqual(machine.mode, .handsFree)

        // Next press stops hands-free recording.
        XCTAssertEqual(
            machine.fnDown(at: 8.0),
            .stopHandsFree(requestedAt: 8.0, trigger: "fn_press_hands_free")
        )
        XCTAssertEqual(machine.mode, .idle)
        XCTAssertEqual(machine.fnUp(at: 8.1), .none)
        XCTAssertFalse(machine.fnHeld)
    }

    func testEscapeCancelsEveryActiveModeAndIgnoresIdle() {
        var machine = HotkeyStateMachine(doublePressWindow: 0.45)
        XCTAssertEqual(machine.escapePressed(), .none)

        // Push-to-talk (while Fn still held)
        XCTAssertEqual(machine.fnDown(at: 1.0), .startRecording)
        XCTAssertEqual(machine.escapePressed(), .cancelActive(trigger: "escape"))
        XCTAssertEqual(machine.mode, .idle)
        XCTAssertEqual(machine.fnUp(at: 1.5), .none)
        XCTAssertFalse(machine.fnHeld)

        // Deferred stop window
        XCTAssertEqual(machine.fnDown(at: 2.0), .startRecording)
        _ = machine.fnUp(at: 2.1)
        XCTAssertEqual(machine.mode, .deferredStop)
        XCTAssertEqual(machine.escapePressed(), .cancelActive(trigger: "escape"))
        XCTAssertEqual(machine.mode, .idle)

        // Hands-free mode
        XCTAssertEqual(machine.fnDown(at: 3.0), .startRecording)
        _ = machine.fnUp(at: 3.1)
        XCTAssertEqual(machine.fnDown(at: 3.2), .promoteToHandsFree)
        _ = machine.fnUp(at: 3.3)
        XCTAssertEqual(machine.escapePressed(), .cancelActive(trigger: "escape"))
        XCTAssertEqual(machine.mode, .idle)
    }

    func testExternalIPCLifecycleRejectsConcurrentStartsAndResetsCleanly() {
        var machine = HotkeyStateMachine(doublePressWindow: 0.45)

        XCTAssertTrue(machine.externalStart())
        XCTAssertEqual(machine.mode, .externalRecording)
        XCTAssertFalse(machine.externalStart())
        XCTAssertEqual(machine.fnDown(at: 1.0), .none)
        XCTAssertEqual(machine.fnUp(at: 1.1), .none)

        XCTAssertTrue(machine.externalStop())
        XCTAssertEqual(machine.mode, .idle)
        XCTAssertFalse(machine.externalStop())
        XCTAssertFalse(machine.externalCancel())

        // Busy push-to-talk rejects external start, reset restores idle cleanly.
        XCTAssertEqual(machine.fnDown(at: 5.0), .startRecording)
        XCTAssertFalse(machine.externalStart())
        machine.reset()
        XCTAssertEqual(machine.mode, .idle)
        XCTAssertFalse(machine.fnHeld)
        XCTAssertEqual(machine.pressStartedAt, 0)
        XCTAssertEqual(machine.deferredReleaseAt, 0)
        XCTAssertTrue(machine.externalStart())
        XCTAssertTrue(machine.externalCancel())
        XCTAssertEqual(machine.mode, .idle)
    }

    func testCustomHotkeysMatchOnlyConfiguredRightModifiersAndIgnoreLeftModifiers() {
        XCTAssertEqual(FlowHotkey.normalized("right_option"), .rightOption)
        XCTAssertEqual(FlowHotkey.normalized("RIGHT_COMMAND"), .rightCommand)
        XCTAssertEqual(FlowHotkey.normalized("right_control"), .rightControl)
        XCTAssertEqual(FlowHotkey.normalized("unknown_key"), .fn)

        // Fn uses kCGEventFlagMaskSecondaryFn (0x800000)
        XCTAssertTrue(FlowHotkey.fn.isPressed(flagsRaw: 0x800000, keyCode: 63, currentlyDown: false))
        XCTAssertFalse(FlowHotkey.fn.isPressed(flagsRaw: 0x0, keyCode: 63, currentlyDown: true))

        // Right Option (0x00080000 | 0x00000040, keyCode 61) vs Left Option (0x00080000 | 0x00000020, keyCode 58)
        XCTAssertTrue(FlowHotkey.rightOption.isPressed(flagsRaw: 0x00080000 | 0x00000040, keyCode: 61, currentlyDown: false))
        XCTAssertFalse(FlowHotkey.rightOption.isPressed(flagsRaw: 0x00080000 | 0x00000020, keyCode: 58, currentlyDown: false))
        XCTAssertFalse(FlowHotkey.rightOption.isPressed(flagsRaw: 0x0, keyCode: 61, currentlyDown: true))
        // Fallback when virtual keyboard emits only generalMask + keyCode 61
        XCTAssertTrue(FlowHotkey.rightOption.isPressed(flagsRaw: 0x00080000, keyCode: 61, currentlyDown: false))

        // Right Command (0x00100000 | 0x00000010, keyCode 54) vs Left Command (keyCode 55, 0x00000008)
        XCTAssertTrue(FlowHotkey.rightCommand.isPressed(flagsRaw: 0x00100000 | 0x00000010, keyCode: 54, currentlyDown: false))
        XCTAssertFalse(FlowHotkey.rightCommand.isPressed(flagsRaw: 0x00100000 | 0x00000008, keyCode: 55, currentlyDown: false))

        // Right Control (0x00040000 | 0x00002000, keyCode 62) vs Left Control (keyCode 59, 0x00000001)
        XCTAssertTrue(FlowHotkey.rightControl.isPressed(flagsRaw: 0x00040000 | 0x00002000, keyCode: 62, currentlyDown: false))
        XCTAssertFalse(FlowHotkey.rightControl.isPressed(flagsRaw: 0x00040000 | 0x00000001, keyCode: 59, currentlyDown: false))
    }

    func testToggleHandsFreeStartsFromIdleStopsActiveAndIgnoresExternalIPC() {
        var machine = HotkeyStateMachine(doublePressWindow: 0.45)

        XCTAssertEqual(machine.toggleHandsFree(at: 1.0), .startHandsFree)
        XCTAssertEqual(machine.mode, .handsFree)
        XCTAssertTrue(machine.isHandsFree)

        XCTAssertEqual(
            machine.toggleHandsFree(at: 4.5),
            .stopHandsFree(requestedAt: 4.5, trigger: "ui_toggle")
        )
        XCTAssertEqual(machine.mode, .idle)
        XCTAssertFalse(machine.isRecording)

        // Toggle while push-to-talk stops gracefully as well.
        XCTAssertEqual(machine.fnDown(at: 6.0), .startRecording)
        XCTAssertEqual(
            machine.toggleHandsFree(at: 6.8),
            .stopHandsFree(requestedAt: 6.8, trigger: "ui_toggle")
        )
        XCTAssertEqual(machine.mode, .idle)

        // External IPC session cannot be hijacked by UI toggle.
        XCTAssertTrue(machine.externalStart())
        XCTAssertEqual(machine.toggleHandsFree(at: 9.0), .none)
        XCTAssertEqual(machine.mode, .externalRecording)
    }
}
