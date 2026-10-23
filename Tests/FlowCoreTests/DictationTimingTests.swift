import XCTest
import SQLite3
@testable import FlowCore

final class DictationTimingTests: XCTestCase {
    func testReleaseLatencyIncludesCaptureQueueAndConfirmation() throws {
        var timing = DictationTiming(stopRequested: 100)
        timing.recordingComplete = 100.25
        timing.enqueued = 100.30
        timing.processingStarted = 101
        timing.pasteDispatched = 102
        timing.pasteConfirmed = 102.04
        XCTAssertEqual(try XCTUnwrap(timing.captureFinishS), 0.25, accuracy: 0.0001)
        XCTAssertEqual(try XCTUnwrap(timing.queueWaitS), 0.70, accuracy: 0.0001)
        XCTAssertEqual(try XCTUnwrap(timing.releaseToDispatchS), 2, accuracy: 0.0001)
        XCTAssertEqual(try XCTUnwrap(timing.releaseToConfirmedS), 2.04, accuracy: 0.0001)
        let restored = try JSONDecoder().decode(DictationTiming.self, from: Data(try XCTUnwrap(timing.json).utf8))
        XCTAssertEqual(restored.pasteConfirmed, timing.pasteConfirmed)
    }

    func testMissingOrInvalidMilestonesDoNotInventVisibility() {
        var timing = DictationTiming()
        timing.pasteDispatched = 50
        XCTAssertNil(timing.releaseToDispatchS)
        XCTAssertNil(timing.releaseToConfirmedS)
        timing.stopRequested = 51
        XCTAssertNil(timing.releaseToDispatchS)
        timing.pasteDispatched = .infinity
        XCTAssertNil(timing.releaseToDispatchS)
    }

    func testExistingHistoryMigratesOnceWithoutChangingOldRows() throws {
        let path = FileManager.default.temporaryDirectory.appendingPathComponent("FlowHistory-\(UUID().uuidString).sqlite")
        defer { try? FileManager.default.removeItem(at: path) }
        var store = try XCTUnwrap(HistoryDB(path: path.path)) as HistoryDB?
        store?.insert(HistoryRecord(createdAt: "fixture", text: "original"))
        store = nil
        var db: OpaquePointer?
        XCTAssertEqual(sqlite3_open(path.path, &db), SQLITE_OK)
        XCTAssertEqual(sqlite3_exec(db, "ALTER TABLE history DROP COLUMN latency_json", nil, nil, nil), SQLITE_OK)
        sqlite3_close(db)
        for _ in 0..<2 {
            store = try XCTUnwrap(HistoryDB(path: path.path))
            XCTAssertEqual(store?.recent().first?.1, "original")
            store = nil
        }
        store = try XCTUnwrap(HistoryDB(path: path.path))
        var record = HistoryRecord(createdAt: "new", text: "new")
        record.latency = DictationTiming(stopRequested: 12)
        store?.insert(record)
        store = nil
        XCTAssertEqual(sqlite3_open_v2(path.path, &db, SQLITE_OPEN_READONLY, nil), SQLITE_OK)
        defer { sqlite3_close(db) }
        var stmt: OpaquePointer?
        XCTAssertEqual(sqlite3_prepare_v2(db, "SELECT latency_json FROM history ORDER BY id", -1, &stmt, nil), SQLITE_OK)
        defer { sqlite3_finalize(stmt) }
        XCTAssertEqual(sqlite3_step(stmt), SQLITE_ROW)
        XCTAssertEqual(sqlite3_column_type(stmt, 0), SQLITE_NULL)
        XCTAssertEqual(sqlite3_step(stmt), SQLITE_ROW)
        let json = try XCTUnwrap(sqlite3_column_text(stmt, 0)).withMemoryRebound(to: CChar.self, capacity: 1) { String(cString: $0) }
        let timing = try JSONDecoder().decode(DictationTiming.self, from: Data(json.utf8))
        XCTAssertEqual(timing.stopRequested, 12)
    }
}
