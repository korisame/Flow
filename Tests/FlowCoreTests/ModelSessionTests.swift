import XCTest
@testable import FlowCore

private actor TestLatch {
    private var opened = false
    private var waiters: [CheckedContinuation<Void, Never>] = []
    func wait() async {
        if opened { return }
        await withCheckedContinuation { waiters.append($0) }
    }
    func open() {
        opened = true
        for waiter in waiters { waiter.resume() }
        waiters.removeAll()
    }
}

private actor LoadCounter {
    var count = 0
    func increment() -> Int { count += 1; return count }
}

final class ModelSessionTests: XCTestCase {
    func testConcurrentWarmupsShareOneLoad() async throws {
        let counter = LoadCounter(), finishLoad = TestLatch()
        let loading = expectation(description: "loading")
        let session = ModelSession<Int>(load: {
            let id = await counter.increment()
            loading.fulfill()
            await finishLoad.wait()
            return id
        }, dispose: { _ in })
        let tasks = (0..<12).map { _ in Task { try await session.withResource { $0 } } }
        await fulfillment(of: [loading], timeout: 2)
        await finishLoad.open()
        for task in tasks { let id = try await task.value; XCTAssertEqual(id, 1) }
        let loads = await counter.count
        XCTAssertEqual(loads, 1)
        XCTAssertTrue(session.isLoaded)
    }

    func testReloadWaitsForPreviousCleanup() async throws {
        let counter = LoadCounter(), finishCleanup = TestLatch()
        let cleaning = expectation(description: "cleaning")
        let session = ModelSession<Int>(load: { await counter.increment() }, dispose: { _ in
            cleaning.fulfill()
            await finishCleanup.wait()
        })
        _ = try await session.withResource { $0 }
        let unload = Task { await session.unload() }
        await fulfillment(of: [cleaning], timeout: 2)
        XCTAssertFalse(session.isLoaded)
        let reload = Task { try await session.withResource { $0 } }
        let loadsWhileCleaning = await counter.count
        XCTAssertEqual(loadsWhileCleaning, 1)
        await finishCleanup.open()
        let unloaded = await unload.value
        XCTAssertTrue(unloaded)
        let reloadedID = try await reload.value
        XCTAssertEqual(reloadedID, 2)
    }

    func testIdleEvictionCannotDiscardNewRecording() async throws {
        let counter = LoadCounter()
        let session = ModelSession<Int>(load: { await counter.increment() }, dispose: { _ in
            XCTFail("stale idle work must not clean up the live model")
        })
        _ = try await session.withResource { $0 }
        let idleGeneration = session.activityGeneration
        session.markUsed() // Recording begins before its preload Task runs.
        let unloaded = await session.unload(ifUnusedSince: idleGeneration)
        XCTAssertFalse(unloaded)
        let id = try await session.withResource { $0 }
        XCTAssertEqual(id, 1)
    }

    func testUnloadDoesNotCleanUpDuringInference() async throws {
        let inInference = expectation(description: "inference active")
        let finished = TestLatch()
        let session = ModelSession<Int>(load: { 1 }, dispose: { _ in
            // Fulfilled only after the inference's body has completed.
            await finished.wait()
        })
        let inference = Task { try await session.withResource { value in
            inInference.fulfill()
            await finished.wait()
            XCTAssertTrue(session.isLoaded)
            return value
        } }
        await fulfillment(of: [inInference], timeout: 2)
        let unload = Task { await session.unload() }
        await finished.open()
        let value = try await inference.value
        XCTAssertEqual(value, 1)
        let unloaded = await unload.value
        XCTAssertTrue(unloaded)
        XCTAssertFalse(session.isLoaded)
    }

    func testLoadFailureReleasesGateAndCanRetry() async throws {
        struct Failed: Error {}
        let counter = LoadCounter()
        let session = ModelSession<Int>(load: {
            let attempt = await counter.increment()
            if attempt == 1 { throw Failed() }
            return attempt
        }, dispose: { _ in })
        do { _ = try await session.withResource { $0 }; XCTFail("expected failure") }
        catch is Failed {}
        XCTAssertFalse(session.isLoaded)
        let value = try await session.withResource { $0 }
        XCTAssertEqual(value, 2)
    }

    func testInferenceFailureDoesNotDiscardResidentModel() async throws {
        struct Failed: Error {}
        let counter = LoadCounter()
        let session = ModelSession<Int>(load: { await counter.increment() }, dispose: { _ in })
        do {
            try await session.withResource { _ -> Void in throw Failed() }
            XCTFail("expected failure")
        } catch is Failed {}
        let id = try await session.withResource { $0 }
        XCTAssertEqual(id, 1)
    }

    func testCancelledPreviewSkipsDecodeAfterLoadAndKeepsModelWarm() async throws {
        let started = expectation(description: "load started")
        let finishLoad = TestLatch(), counter = LoadCounter()
        let session = ModelSession<Int>(load: {
            let id = await counter.increment()
            started.fulfill()
            await finishLoad.wait()
            return id
        }, dispose: { _ in })
        let preview = Task { try await session.withResource { _ in
            XCTFail("stopped preview must not decode after loading")
        } }
        await fulfillment(of: [started], timeout: 2)
        preview.cancel()
        await finishLoad.open()
        do { try await preview.value; XCTFail("expected cancellation") }
        catch is CancellationError {}
        let id = try await session.withResource { $0 }
        XCTAssertEqual(id, 1)
        XCTAssertTrue(session.isLoaded)
    }
}
