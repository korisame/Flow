import ApplicationServices
import Foundation
import os
import FlowCore

/// Bridges the v1 local Unix-domain IPC protocol without ever blocking on the macOS main thread.
final class IPCController: @unchecked Sendable {
    struct Context: Sendable {
        let correlationID: String
        let pasteOutput: Bool
    }

    struct StatusProvider: Sendable {
        var state: @Sendable () -> String
        var modelReady: @Sendable () -> Bool
        var transcriber: @Sendable () -> Transcriber
        var recorder: @Sendable () -> Recorder
        var pendingItems: @Sendable () -> Int
        var aiBackend: @Sendable () -> String
        var inputHookEnabled: @Sendable () -> Bool
        var lastTranscript: @Sendable () -> (stamp: String, text: String)? = { nil }
    }

    private struct CorrelationState: Sendable {
        var recordingContext: Context? = nil
        var cancelledCorrelations: Set<String> = []
        var latestCorrelationID: String? = nil
    }

    private let lock = OSAllocatedUnfairLock(initialState: CorrelationState())
    private let statusProvider: StatusProvider
    private let hotkeyController: HotkeyController
    private var server: FlowIPCServer?

    init(statusProvider: StatusProvider, hotkeyController: HotkeyController) {
        self.statusProvider = statusProvider
        self.hotkeyController = hotkeyController
    }

    func startServer() {
        let srv = FlowIPCServer { [weak self] request in
            guard let self else { return .failure(id: request.id, "app_unavailable") }
            return self.handle(request)
        }
        do {
            try srv.start()
            server = srv
            flowLog("[ipc-v1] listening at \(srv.socketURL.path)")
        } catch {
            flowLog("[ipc-v1] start failed: \(error.localizedDescription)")
        }
    }

    func stopServer() {
        clearRecordingContext()
        server?.stop()
        server = nil
    }

    func emit(_ event: FlowIPCEvent) {
        server?.emit(event)
    }

    func emitStatus(_ correlationID: String, _ state: String) {
        emit(.init(type: .status, correlationId: correlationID, state: state))
    }

    func takeRecordingContext() -> Context? {
        lock.withLock { state in
            let current = state.recordingContext
            state.recordingContext = nil
            return current
        }
    }

    func clearRecordingContext() {
        lock.withLock { $0.recordingContext = nil }
    }

    func isCancelled(_ correlationID: String) -> Bool {
        lock.withLock { $0.cancelledCorrelations.contains(correlationID) }
    }

    func finishCorrelation(_ correlationID: String) {
        lock.withLock { state in
            state.cancelledCorrelations.remove(correlationID)
            if state.latestCorrelationID == correlationID {
                state.latestCorrelationID = nil
            }
        }
    }

    private func handle(_ request: FlowIPCRequest) -> FlowIPCResponse {
        switch request.method {
        case .health:
            return .success(id: request.id, statusPayload(includeHealth: true))
        case .status:
            return .success(id: request.id, statusPayload(includeHealth: false))
        case .start:
            let supplied = request.params["correlationId"]?.stringValue?.trimmingCharacters(in: .whitespacesAndNewlines)
            let correlationID = (supplied?.isEmpty == false) ? supplied! : request.id
            let pasteOutput = request.params["paste"]?.boolValue ?? false

            do {
                try hotkeyController.startExternalIPC(
                    beforeStart: { [lock] in
                        lock.withLock { state in
                            state.cancelledCorrelations.remove(correlationID)
                            state.latestCorrelationID = correlationID
                            state.recordingContext = Context(correlationID: correlationID, pasteOutput: pasteOutput)
                        }
                    },
                    onFailure: { [lock] in
                        lock.withLock { state in
                            if state.recordingContext?.correlationID == correlationID {
                                state.recordingContext = nil
                            }
                            if state.latestCorrelationID == correlationID {
                                state.latestCorrelationID = nil
                            }
                        }
                    }
                )
                emitStatus(correlationID, "recording")
                return .success(id: request.id, [
                    "correlationId": .string(correlationID),
                    "state": .string("recording"),
                ])
            } catch {
                return .failure(id: request.id, error.localizedDescription)
            }

        case .stop:
            let requestedID = request.params["correlationId"]?.stringValue
            let existing = lock.withLock { $0.recordingContext }
            guard statusProvider.recorder().isRecording else {
                return .failure(id: request.id, "not_recording")
            }
            if let requestedID, requestedID != existing?.correlationID {
                return .failure(id: request.id, "correlation_mismatch")
            }
            guard let processing = hotkeyController.stopExternalIPC() else {
                return .failure(id: request.id, "not_recording")
            }
            let correlationID = existing?.correlationID
            return .success(id: request.id, [
                "correlationId": correlationID.map(FlowIPCValue.string) ?? .null,
                "state": .string(processing ? "processing" : "idle"),
            ])

        case .cancel:
            let requestedID = request.params["correlationId"]?.stringValue
            let targetID: String? = lock.withLock { state in
                let recID = state.recordingContext?.correlationID
                let candidate = requestedID ?? recID ?? state.latestCorrelationID
                guard let candidate, state.latestCorrelationID == candidate else { return nil }
                state.cancelledCorrelations.insert(candidate)
                return candidate
            }
            guard let targetID else {
                return .failure(id: request.id, "nothing_to_cancel")
            }
            hotkeyController.cancelExternalIPC()
            lock.withLock { state in
                if state.recordingContext?.correlationID == targetID {
                    state.recordingContext = nil
                }
            }
            emitStatus(targetID, "cancelled")
            return .success(id: request.id, [
                "correlationId": .string(targetID),
                "state": .string("cancelled"),
            ])

        case .last:
            if let latest = statusProvider.lastTranscript() {
                return .success(id: request.id, [
                    "createdAt": .string(latest.stamp),
                    "text": .string(latest.text),
                ])
            }
            return .success(id: request.id, [
                "createdAt": .null,
                "text": .null,
            ])
        }
    }

    private func statusPayload(includeHealth: Bool) -> [String: FlowIPCValue] {
        let transcriber = statusProvider.transcriber()
        var payload: [String: FlowIPCValue] = [
            "protocolVersion": .int(FlowIPCProtocol.version),
            "bundleIdentifier": .string(FlowIPCProtocol.bundleIdentifier),
            "socketPath": .string(FlowIPCProtocol.socketURL.path),
            "state": .string(statusProvider.state()),
            "modelReady": .bool(statusProvider.modelReady()),
            "asrLoaded": .bool(transcriber.isLoaded),
            "recording": .bool(statusProvider.recorder().isRecording),
            "pendingItems": .int(statusProvider.pendingItems()),
            "asrSelection": .string(transcriber.selectionID),
            "asrModel": .string(transcriber.modelLabel),
            "cleanupBackend": .string(statusProvider.aiBackend()),
        ]
        if includeHealth {
            if let pid = transcriber.workerPID { payload["asrWorkerPID"] = .int(pid) }
            payload["inputHookEnabled"] = .bool(statusProvider.inputHookEnabled())
            payload["accessibilityTrusted"] = .bool(AXIsProcessTrusted())
            payload["available"] = .bool(true)
            payload["pid"] = .int(Int(getpid()))
            payload["asrModel"] = .string(transcriber.modelLabel)
        }
        return payload
    }
}
