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
}
