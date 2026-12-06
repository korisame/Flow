import Foundation
import FlowCore

/// Serializes idle-eviction scheduling for both the ASR model and the punctuation worker.
final class MemoryLifecycleManager: @unchecked Sendable {
    private let queue = DispatchQueue(label: "flow.memory-lifecycle")
    private var asrIdleWork: DispatchWorkItem?
    private var cleanupIdleWork: DispatchWorkItem?

    private let cfg: FlowConfig
    private let cleanupModel: LocalCleanupModel
    private let currentTranscriber: @Sendable () -> Transcriber
    private let isBusy: @Sendable () -> Bool
    private let onUnloadExtras: @Sendable () -> Void

    init(
        cfg: FlowConfig,
        cleanupModel: LocalCleanupModel,
        currentTranscriber: @escaping @Sendable () -> Transcriber,
        isBusy: @escaping @Sendable () -> Bool,
        onUnloadExtras: @escaping @Sendable () -> Void = {}
    ) {
        self.cfg = cfg
        self.cleanupModel = cleanupModel
        self.currentTranscriber = currentTranscriber
        self.isBusy = isBusy
        self.onUnloadExtras = onUnloadExtras
    }

    var asrIdleUnloadSeconds: Double {
        if let envVal = ProcessInfo.processInfo.environment["FLOW_ASR_IDLE"],
           let parsed = Double(envVal), parsed > 0 {
            return parsed
        }
        return currentTranscriber().idleUnloadSeconds
    }

    func scheduleAsrIdleUnload() {
        queue.async { [self] in
            asrIdleWork?.cancel()
            asrIdleWork = nil
            guard cfg.bool("free_model_idle", default: true) else { return }
            let transcriber = currentTranscriber()
            let generation = transcriber.activityGeneration
            let delay = asrIdleUnloadSeconds
            let work = DispatchWorkItem { [weak self] in
                guard let self, !self.isBusy() else { return }
                Task.detached {
                    if await transcriber.unload(ifUnusedSince: generation) {
                        flowLog("[asr-unload] idle unload of ASR model (RAM freed)")
                    }
                }
            }
            asrIdleWork = work
            queue.asyncAfter(deadline: .now() + delay, execute: work)
        }
    }

    func cancelAsrIdleUnload() {
        queue.sync {
            asrIdleWork?.cancel()
            asrIdleWork = nil
        }
    }

    func scheduleCleanupIdleUnload() {
        queue.async { [self] in
            cleanupIdleWork?.cancel()
            cleanupIdleWork = nil
            let work = DispatchWorkItem { [weak self] in
                guard let self, !self.isBusy() else { return }
                self.cleanupModel.unload()
                flowLog("[ai-unload] idle unload of cleanup LLM (kept warm)")
            }
            cleanupIdleWork = work
            queue.asyncAfter(deadline: .now() + 120, execute: work)
        }
    }

    func cancelCleanupIdleUnload() {
        queue.sync {
            cleanupIdleWork?.cancel()
            cleanupIdleWork = nil
        }
    }

    func unloadCleanupImmediately() {
        queue.async { [self] in
            cleanupIdleWork?.cancel()
            cleanupIdleWork = nil
            cleanupModel.unload()
        }
    }

    func unloadAllNow() {
        let transcriber = currentTranscriber()
        queue.sync {
            asrIdleWork?.cancel()
            asrIdleWork = nil
            cleanupIdleWork?.cancel()
            cleanupIdleWork = nil
        }
        cleanupModel.unload()
        onUnloadExtras()
        Task.detached {
            await transcriber.unload()
        }
    }

    func cancelAll() {
        queue.sync {
            asrIdleWork?.cancel()
            asrIdleWork = nil
            cleanupIdleWork?.cancel()
            cleanupIdleWork = nil
        }
    }
}
