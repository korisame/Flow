import Foundation

/// Monotonic milestones, in seconds since boot. Never infer screen visibility
/// from a key dispatch: AX confirmation and dispatch remain separate evidence.
public struct DictationTiming: Codable, Sendable {
    public var stopRequested: Double?
    public var stopTrigger: String?
    public var recordingComplete: Double?
    public var enqueued: Double?
    public var processingStarted: Double?
    public var modelWaitStarted: Double?
    public var recognitionStarted: Double?
    public var recognitionComplete: Double?
    public var pasteDispatched: Double?
    public var pasteConfirmed: Double?
    public var modelWaitS: Double?
    public var modelWasLoadedAtStop: Bool?
    public var workerStartup: [String: Double]?
    public var workerRecognition: [String: Double]?

    public init(stopRequested: Double? = nil) { self.stopRequested = stopRequested }
    public static var now: Double { ProcessInfo.processInfo.systemUptime }
    public var captureFinishS: Double? { interval(stopRequested, recordingComplete) }
    public var queueWaitS: Double? { interval(enqueued, processingStarted) }
    public var releaseToDispatchS: Double? { interval(stopRequested, pasteDispatched) }
    public var releaseToConfirmedS: Double? { interval(stopRequested, pasteConfirmed) }

    private func interval(_ start: Double?, _ end: Double?) -> Double? {
        guard let start, let end, start.isFinite, end.isFinite, end >= start else { return nil }
        return end - start
    }
    public var json: String? {
        guard let data = try? JSONEncoder().encode(self) else { return nil }
        return String(data: data, encoding: .utf8)
    }
}
