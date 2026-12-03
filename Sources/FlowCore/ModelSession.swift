import Foundation

/// Serializes load, inference and disposal without blocking an executor thread.
/// Actor isolation alone is insufficient: actors reenter while CoreML awaits.
private actor ModelOperationGate {
    private var busy = false
    private var waiting: [CheckedContinuation<Void, Never>] = []

    func acquire() async {
        if !busy { busy = true; return }
        await withCheckedContinuation { waiting.append($0) }
    }

    func release() {
        if waiting.isEmpty { busy = false }
        else { waiting.removeFirst().resume() }
    }
}

/// Holds only the resident resource. No second model or hidden cache.
final class ModelSession<Resource>: @unchecked Sendable {
    private let gate = ModelOperationGate()
    private let lock = NSLock()
    private var resident: Resource?
    private var generation: UInt64 = 0
    private let loader: @Sendable () async throws -> Resource
    private let disposer: @Sendable (Resource) async -> Void

    init(load: @escaping @Sendable () async throws -> Resource,
         dispose: @escaping @Sendable (Resource) async -> Void) {
        loader = load
        disposer = dispose
    }

    var isLoaded: Bool { lock.lock(); defer { lock.unlock() }; return resident != nil }
    var activityGeneration: UInt64 { lock.lock(); defer { lock.unlock() }; return generation }

    /// Invalidate pending idle work before scheduling a preload Task.
    func markUsed() {
        lock.lock(); generation &+= 1; lock.unlock()
    }

    private func current() -> Resource? {
        lock.lock(); defer { lock.unlock() }; return resident
    }

    private func setResident(_ resource: Resource?) {
        lock.lock(); resident = resource; lock.unlock()
    }

    func withResource<T: Sendable>(_ operation: @Sendable (Resource) async throws -> T) async throws -> T {
        markUsed()
        await gate.acquire()
        do {
            try Task.checkCancellation()
            let resource: Resource
            if let existing = current() { resource = existing }
            else {
                resource = try await loader()
                setResident(resource)
            }
            // A stopped live preview must not run another decode after its
            // cold load completes, holding the final dictation behind it.
            try Task.checkCancellation()
            let result = try await operation(resource)
            await gate.release()
            return result
        } catch {
            await gate.release()
            throw error
        }
    }

    /// A new recording invalidates idle work even if cancel() lost the race.
    @discardableResult
    func unload(ifUnusedSince expected: UInt64? = nil) async -> Bool {
        await gate.acquire()
        if let expected, expected != activityGeneration {
            await gate.release()
            return false
        }
        if let resource = current() {
            setResident(nil)
            await disposer(resource)
        }
        await gate.release()
        return true
    }

    /// A failed worker must not evict a newer, healthy resource that another
    /// request may already have loaded after the original operation failed.
    func discardResource(if matches: @Sendable (Resource) -> Bool) async {
        await gate.acquire()
        if let resource = current(), matches(resource) {
            setResident(nil)
            await disposer(resource)
        }
        await gate.release()
    }
}
