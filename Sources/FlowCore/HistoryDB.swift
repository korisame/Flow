import Foundation
import SQLite3

private let SQLITE_TRANSIENT = unsafeBitCast(-1, to: sqlite3_destructor_type.self)

public struct HistoryRecord: Sendable {
    public var createdAt: String
    public var text: String
    public var rawText: String?
    public var language: String?
    public var appBundle: String?
    public var appName: String?
    public var url: String?
    public var focusedRole: String?
    public var focusedText: String?
    public var audioS: Double?
    public var transcribeS: Double?
    public var cleanupS: Double?
    public var pasteS: Double?
    public var totalS: Double?
    public var charsIn: Int?
    public var charsOut: Int?
    public var backend: String?
    public var model: String?
    public var aiBackend: String?
    public var aiUsed: Int?
    public var aiKept: Int?
    public var snippetCount: Int
    public var pasteOk: Int?
    public var pasteMethod: String?
    public var pasteError: String?
    public var latency: DictationTiming?

    public init(createdAt: String, text: String) {
        self.createdAt = createdAt
        self.text = text
        self.snippetCount = 0
    }
}

public final class HistoryDB: @unchecked Sendable {
    public static var dbPath: String {
        FlowConfig.flowDir.appendingPathComponent("flow.sqlite").path
    }
    private var db: OpaquePointer?
    private let queue = DispatchQueue(label: "flow.history")
    private var cachedSnippets: [Snippet]? = nil
    private var insertsSinceCheckpoint = 0
    private let dbPathString: String

    public init?(path: String = HistoryDB.dbPath) {
        self.dbPathString = path
        guard sqlite3_open(path, &db) == SQLITE_OK else {
            sqlite3_close(db); db = nil
            return nil
        }
        Self.restrictPermissions(path: path)
        sqlite3_busy_timeout(db, 2000)
        sqlite3_exec(db, "PRAGMA journal_mode=WAL; PRAGMA wal_autocheckpoint=200;", nil, nil, nil)
        let schema = """
        CREATE TABLE IF NOT EXISTS history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            text TEXT NOT NULL,
            raw_text TEXT,
            language TEXT,
            app_bundle TEXT,
            app_name TEXT,
            url TEXT,
            focused_role TEXT,
            focused_text TEXT,
            audio_s REAL,
            transcribe_s REAL,
            cleanup_s REAL,
            paste_s REAL,
            total_s REAL,
            chars_in INTEGER,
            chars_out INTEGER,
            backend TEXT,
            model TEXT,
            ai_backend TEXT,
            ai_used INTEGER,
            ai_kept INTEGER,
            snippet_count INTEGER DEFAULT 0,
            paste_ok INTEGER,
            paste_method TEXT,
            paste_error TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_history_created ON history(created_at DESC);
        CREATE INDEX IF NOT EXISTS idx_history_app ON history(app_bundle, created_at DESC);
        CREATE TABLE IF NOT EXISTS snippets (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            phrase TEXT NOT NULL UNIQUE,
            replacement TEXT NOT NULL,
            enabled INTEGER NOT NULL DEFAULT 1,
            use_count INTEGER NOT NULL DEFAULT 0
        );
        CREATE TABLE IF NOT EXISTS learned_corrections (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            wrong TEXT NOT NULL,
            right TEXT NOT NULL,
            count INTEGER NOT NULL DEFAULT 1,
            last_seen TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'pending',
            UNIQUE(wrong, right)
        );
        CREATE INDEX IF NOT EXISTS idx_learned_status ON learned_corrections(status, count DESC);
        CREATE TABLE IF NOT EXISTS meetings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            title TEXT NOT NULL,
            duration_s REAL NOT NULL DEFAULT 0,
            source_kind TEXT NOT NULL DEFAULT 'file',
            audio_path TEXT,
            transcript TEXT NOT NULL,
            segments_json TEXT,
            summary_md TEXT,
            model TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_meetings_created ON meetings(created_at DESC);
        """
        sqlite3_exec(db, schema, nil, nil, nil)

        var columns: OpaquePointer?
        var hasLatency = false
        if sqlite3_prepare_v2(db, "PRAGMA table_info(history)", -1, &columns, nil) == SQLITE_OK {
            while sqlite3_step(columns) == SQLITE_ROW {
                if let name = sqlite3_column_text(columns, 1), String(cString: name) == "latency_json" {
                    hasLatency = true
                }
            }
        }
        sqlite3_finalize(columns)
        if !hasLatency && sqlite3_exec(db, "ALTER TABLE history ADD COLUMN latency_json TEXT", nil, nil, nil) != SQLITE_OK {
            sqlite3_close(db); db = nil
            return nil
        }
        sqlite3_exec(db, "PRAGMA wal_checkpoint(TRUNCATE);", nil, nil, nil)
        Self.restrictPermissions(path: path)
    }

    private static func restrictPermissions(path: String) {
        let fm = FileManager.default
        for candidate in [path, path + "-wal", path + "-shm"] where fm.fileExists(atPath: candidate) {
            try? fm.setAttributes([.posixPermissions: 0o600], ofItemAtPath: candidate)
        }
    }

    public func checkpoint(truncate: Bool = false) {
        queue.sync {
            guard let db else { return }
            let mode = truncate ? SQLITE_CHECKPOINT_TRUNCATE : SQLITE_CHECKPOINT_PASSIVE
            sqlite3_wal_checkpoint_v2(db, nil, mode, nil, nil)
            Self.restrictPermissions(path: dbPathString)
        }
    }

    deinit {
        if let db {
            sqlite3_wal_checkpoint_v2(db, nil, SQLITE_CHECKPOINT_TRUNCATE, nil, nil)
            sqlite3_close(db)
        }
    }

    public func insert(_ r: HistoryRecord) {
        queue.sync {
            let sql = """
            INSERT INTO history (created_at, text, raw_text, language, app_bundle, app_name,
                url, focused_role, focused_text, audio_s, transcribe_s, cleanup_s, paste_s,
                total_s, chars_in, chars_out, backend, model, ai_backend, ai_used, ai_kept,
                snippet_count, paste_ok, paste_method, paste_error, latency_json)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """
            var stmt: OpaquePointer?
            guard sqlite3_prepare_v2(db, sql, -1, &stmt, nil) == SQLITE_OK else { return }
            defer { sqlite3_finalize(stmt) }

            func bindText(_ i: Int32, _ s: String?) {
                if let s { sqlite3_bind_text(stmt, i, s, -1, SQLITE_TRANSIENT) }
                else { sqlite3_bind_null(stmt, i) }
            }
            func bindReal(_ i: Int32, _ d: Double?) {
                if let d { sqlite3_bind_double(stmt, i, d) } else { sqlite3_bind_null(stmt, i) }
            }
            func bindInt(_ i: Int32, _ n: Int?) {
                if let n { sqlite3_bind_int64(stmt, i, Int64(n)) } else { sqlite3_bind_null(stmt, i) }
            }

            bindText(1, r.createdAt)
            bindText(2, r.text)
            bindText(3, r.rawText)
            bindText(4, r.language)
            bindText(5, r.appBundle)
            bindText(6, r.appName)
            bindText(7, r.url)
            bindText(8, r.focusedRole)
            bindText(9, r.focusedText)
            bindReal(10, r.audioS)
            bindReal(11, r.transcribeS)
            bindReal(12, r.cleanupS)
            bindReal(13, r.pasteS)
            bindReal(14, r.totalS)
            bindInt(15, r.charsIn)
            bindInt(16, r.charsOut)
            bindText(17, r.backend)
            bindText(18, r.model)
            bindText(19, r.aiBackend)
            bindInt(20, r.aiUsed)
            bindInt(21, r.aiKept)
            bindInt(22, r.snippetCount)
            bindInt(23, r.pasteOk)
            bindText(24, r.pasteMethod)
            bindText(25, r.pasteError)
            bindText(26, r.latency?.json)
            sqlite3_step(stmt)
            insertsSinceCheckpoint += 1
            if insertsSinceCheckpoint >= 25 {
                insertsSinceCheckpoint = 0
                sqlite3_wal_checkpoint_v2(db, nil, SQLITE_CHECKPOINT_PASSIVE, nil, nil)
                Self.restrictPermissions(path: dbPathString)
            }
        }
    }

    // MARK: - Snippets

    public struct Snippet: Sendable, Equatable {
        public let phrase: String
        public let replacement: String
        public let useCount: Int

        public init(phrase: String, replacement: String, useCount: Int = 0) {
            self.phrase = phrase
            self.replacement = replacement
            self.useCount = useCount
        }
    }

    public func listSnippets() -> [Snippet] {
        queue.sync {
            if let cached = cachedSnippets { return cached }
            var out: [Snippet] = []
            var stmt: OpaquePointer?
            let sql = """
            SELECT phrase, replacement, use_count FROM snippets
            WHERE enabled = 1 ORDER BY use_count DESC, phrase ASC
            """
            guard sqlite3_prepare_v2(db, sql, -1, &stmt, nil) == SQLITE_OK else { return out }
            defer { sqlite3_finalize(stmt) }
            while sqlite3_step(stmt) == SQLITE_ROW {
                let p = sqlite3_column_text(stmt, 0).map { String(cString: $0) } ?? ""
                let r = sqlite3_column_text(stmt, 1).map { String(cString: $0) } ?? ""
                let c = Int(sqlite3_column_int64(stmt, 2))
                out.append(Snippet(phrase: p, replacement: r, useCount: c))
            }
            cachedSnippets = out
            return out
        }
    }

    public func upsertSnippet(phrase: String, replacement: String) {
        let p = phrase.trimmingCharacters(in: .whitespacesAndNewlines)
        let r = replacement.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !p.isEmpty, !r.isEmpty else { return }
        queue.sync {
            var stmt: OpaquePointer?
            let sql = """
            INSERT INTO snippets (phrase, replacement, enabled)
            VALUES (?, ?, 1)
            ON CONFLICT(phrase) DO UPDATE SET replacement = excluded.replacement, enabled = 1
            """
            guard sqlite3_prepare_v2(db, sql, -1, &stmt, nil) == SQLITE_OK else { return }
            defer { sqlite3_finalize(stmt) }
            sqlite3_bind_text(stmt, 1, p, -1, SQLITE_TRANSIENT)
            sqlite3_bind_text(stmt, 2, r, -1, SQLITE_TRANSIENT)
            sqlite3_step(stmt)
            cachedSnippets = nil
        }
    }

    public func deleteSnippet(phrase: String) {
        let p = phrase.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !p.isEmpty else { return }
        queue.sync {
            var stmt: OpaquePointer?
            guard sqlite3_prepare_v2(db, "DELETE FROM snippets WHERE phrase = ?", -1, &stmt, nil) == SQLITE_OK else { return }
            defer { sqlite3_finalize(stmt) }
            sqlite3_bind_text(stmt, 1, p, -1, SQLITE_TRANSIENT)
            sqlite3_step(stmt)
            cachedSnippets = nil
        }
    }

    public func markSnippetUsed(_ phrase: String) {
        queue.sync {
            var stmt: OpaquePointer?
            guard sqlite3_prepare_v2(db, "UPDATE snippets SET use_count = use_count + 1 WHERE phrase = ?", -1, &stmt, nil) == SQLITE_OK else { return }
            defer { sqlite3_finalize(stmt) }
            sqlite3_bind_text(stmt, 1, phrase, -1, SQLITE_TRANSIENT)
            sqlite3_step(stmt)
            cachedSnippets = nil
        }
    }

    public func recentTranscripts(limit: Int = 1500) -> [String] {
        queue.sync {
            var result: [String] = []
            var stmt: OpaquePointer?
            guard sqlite3_prepare_v2(db, "SELECT text FROM history WHERE text IS NOT NULL AND text != '' ORDER BY id DESC LIMIT ?", -1, &stmt, nil) == SQLITE_OK else { return result }
            defer { sqlite3_finalize(stmt) }
            sqlite3_bind_int(stmt, 1, Int32(clamping: max(0, limit)))
            while sqlite3_step(stmt) == SQLITE_ROW {
                if let value = sqlite3_column_text(stmt, 0) { result.append(String(cString: value)) }
            }
            return result
        }
    }

    public func search(query: String, limit: Int = 25) -> [(String, String)] {
        let trimmed = query.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return recent(limit: limit) }
        let escaped = trimmed
            .replacingOccurrences(of: "\\", with: "\\\\")
            .replacingOccurrences(of: "%", with: "\\%")
            .replacingOccurrences(of: "_", with: "\\_")
        let pattern = "%\(escaped)%"
        return queue.sync {
            var out: [(String, String)] = []
            var stmt: OpaquePointer?
            let sql = "SELECT created_at, text FROM history WHERE text LIKE ? ESCAPE '\\' ORDER BY id DESC LIMIT ?"
            guard sqlite3_prepare_v2(db, sql, -1, &stmt, nil) == SQLITE_OK else { return out }
            defer { sqlite3_finalize(stmt) }
            sqlite3_bind_text(stmt, 1, pattern, -1, SQLITE_TRANSIENT)
            sqlite3_bind_int64(stmt, 2, Int64(max(1, limit)))
            while sqlite3_step(stmt) == SQLITE_ROW {
                let ts = sqlite3_column_text(stmt, 0).map { String(cString: $0) } ?? ""
                let tx = sqlite3_column_text(stmt, 1).map { String(cString: $0) } ?? ""
                out.append((ts, tx))
            }
            return out
        }
    }

    public func clearHistory() {
        queue.sync { _ = sqlite3_exec(db, "DELETE FROM history", nil, nil, nil) }
    }

    public struct Stats: Sendable {
        public var count = 0
        public var sumChars = 0
        public var avgTotal = 0.0
        public var topApps: [(String, Int)] = []
        public var snippetCount = 0
    }

    public func stats() -> Stats {
        queue.sync {
            var s = Stats()
            var stmt: OpaquePointer?
            if sqlite3_prepare_v2(db, "SELECT COUNT(*), COALESCE(SUM(chars_out),0), COALESCE(AVG(total_s),0) FROM history", -1, &stmt, nil) == SQLITE_OK {
                if sqlite3_step(stmt) == SQLITE_ROW {
                    s.count = Int(sqlite3_column_int64(stmt, 0))
                    s.sumChars = Int(sqlite3_column_int64(stmt, 1))
                    s.avgTotal = sqlite3_column_double(stmt, 2)
                }
                sqlite3_finalize(stmt)
            }
            if sqlite3_prepare_v2(db, "SELECT COALESCE(app_name, app_bundle, '?'), COUNT(*) c FROM history GROUP BY 1 ORDER BY c DESC LIMIT 5", -1, &stmt, nil) == SQLITE_OK {
                while sqlite3_step(stmt) == SQLITE_ROW {
                    let name = sqlite3_column_text(stmt, 0).map { String(cString: $0) } ?? "?"
                    s.topApps.append((name, Int(sqlite3_column_int64(stmt, 1))))
                }
                sqlite3_finalize(stmt)
            }
            if sqlite3_prepare_v2(db, "SELECT COUNT(*) FROM snippets WHERE enabled = 1", -1, &stmt, nil) == SQLITE_OK {
                if sqlite3_step(stmt) == SQLITE_ROW {
                    s.snippetCount = Int(sqlite3_column_int64(stmt, 0))
                }
                sqlite3_finalize(stmt)
            }
            return s
        }
    }

    public func recent(limit: Int = 10) -> [(String, String)] {
        queue.sync {
            var out: [(String, String)] = []
            var stmt: OpaquePointer?
            let sql = "SELECT created_at, text FROM history ORDER BY id DESC LIMIT ?"
            guard sqlite3_prepare_v2(db, sql, -1, &stmt, nil) == SQLITE_OK else { return out }
            defer { sqlite3_finalize(stmt) }
            sqlite3_bind_int64(stmt, 1, Int64(limit))
            while sqlite3_step(stmt) == SQLITE_ROW {
                let ts = sqlite3_column_text(stmt, 0).map { String(cString: $0) } ?? ""
                let tx = sqlite3_column_text(stmt, 1).map { String(cString: $0) } ?? ""
                out.append((ts, tx))
            }
            return out
        }
    }

    // MARK: - Self-Learned Corrections

    @discardableResult
    public func recordLearnedCorrection(
        wrong: String,
        right: String,
        at timestamp: String
    ) -> LearnedCorrectionRecord? {
        let w = wrong.trimmingCharacters(in: .whitespacesAndNewlines)
        let r = right.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !w.isEmpty, !r.isEmpty, w != r else { return nil }
        return queue.sync {
            let upsertSQL = """
            INSERT INTO learned_corrections (wrong, right, count, last_seen, status)
            VALUES (?, ?, 1, ?, 'pending')
            ON CONFLICT(wrong, right) DO UPDATE SET
                count = count + 1,
                last_seen = excluded.last_seen
            """
            var stmt: OpaquePointer?
            guard sqlite3_prepare_v2(db, upsertSQL, -1, &stmt, nil) == SQLITE_OK else { return nil }
            sqlite3_bind_text(stmt, 1, w, -1, SQLITE_TRANSIENT)
            sqlite3_bind_text(stmt, 2, r, -1, SQLITE_TRANSIENT)
            sqlite3_bind_text(stmt, 3, timestamp, -1, SQLITE_TRANSIENT)
            sqlite3_step(stmt)
            sqlite3_finalize(stmt)

            var sel: OpaquePointer?
            let fetchSQL = "SELECT id, wrong, right, count, last_seen, status FROM learned_corrections WHERE wrong = ? AND right = ?"
            guard sqlite3_prepare_v2(db, fetchSQL, -1, &sel, nil) == SQLITE_OK else { return nil }
            defer { sqlite3_finalize(sel) }
            sqlite3_bind_text(sel, 1, w, -1, SQLITE_TRANSIENT)
            sqlite3_bind_text(sel, 2, r, -1, SQLITE_TRANSIENT)
            guard sqlite3_step(sel) == SQLITE_ROW else { return nil }
            return LearnedCorrectionRecord(
                id: sqlite3_column_int64(sel, 0),
                wrong: sqlite3_column_text(sel, 1).map { String(cString: $0) } ?? w,
                right: sqlite3_column_text(sel, 2).map { String(cString: $0) } ?? r,
                count: Int(sqlite3_column_int64(sel, 3)),
                lastSeen: sqlite3_column_text(sel, 4).map { String(cString: $0) } ?? timestamp,
                status: sqlite3_column_text(sel, 5).map { String(cString: $0) } ?? "pending"
            )
        }
    }

    public func listLearnedCorrections(status: String = "pending", limit: Int = 50) -> [LearnedCorrectionRecord] {
        queue.sync {
            var out: [LearnedCorrectionRecord] = []
            var stmt: OpaquePointer?
            let sql = """
            SELECT id, wrong, right, count, last_seen, status
            FROM learned_corrections
            WHERE status = ?
            ORDER BY count DESC, last_seen DESC
            LIMIT ?
            """
            guard sqlite3_prepare_v2(db, sql, -1, &stmt, nil) == SQLITE_OK else { return out }
            defer { sqlite3_finalize(stmt) }
            sqlite3_bind_text(stmt, 1, status, -1, SQLITE_TRANSIENT)
            sqlite3_bind_int64(stmt, 2, Int64(max(1, limit)))
            while sqlite3_step(stmt) == SQLITE_ROW {
                out.append(LearnedCorrectionRecord(
                    id: sqlite3_column_int64(stmt, 0),
                    wrong: sqlite3_column_text(stmt, 1).map { String(cString: $0) } ?? "",
                    right: sqlite3_column_text(stmt, 2).map { String(cString: $0) } ?? "",
                    count: Int(sqlite3_column_int64(stmt, 3)),
                    lastSeen: sqlite3_column_text(stmt, 4).map { String(cString: $0) } ?? "",
                    status: sqlite3_column_text(stmt, 5).map { String(cString: $0) } ?? "pending"
                ))
            }
            return out
        }
    }

    public func setLearnedCorrectionStatus(id: Int64, status: String) {
        queue.sync {
            var stmt: OpaquePointer?
            guard sqlite3_prepare_v2(db, "UPDATE learned_corrections SET status = ? WHERE id = ?", -1, &stmt, nil) == SQLITE_OK else { return }
            defer { sqlite3_finalize(stmt) }
            sqlite3_bind_text(stmt, 1, status, -1, SQLITE_TRANSIENT)
            sqlite3_bind_int64(stmt, 2, id)
            sqlite3_step(stmt)
        }
    }

    public func deleteLearnedCorrection(id: Int64) {
        queue.sync {
            var stmt: OpaquePointer?
            guard sqlite3_prepare_v2(db, "DELETE FROM learned_corrections WHERE id = ?", -1, &stmt, nil) == SQLITE_OK else { return }
            defer { sqlite3_finalize(stmt) }
            sqlite3_bind_int64(stmt, 1, id)
            sqlite3_step(stmt)
        }
    }

    // MARK: - Meetings & Audio Files

    public struct MeetingSegment: Codable, Equatable, Sendable {
        public let speaker: String
        public let startS: Double
        public let endS: Double
        public let text: String

        public init(speaker: String, startS: Double, endS: Double, text: String) {
            self.speaker = speaker
            self.startS = startS
            self.endS = endS
            self.text = text
        }
    }

    public struct MeetingRecord: Equatable, Sendable, Identifiable {
        public let id: Int64
        public var createdAt: String
        public var title: String
        public var durationS: Double
        public var sourceKind: String
        public var audioPath: String?
        public var transcript: String
        public var segments: [MeetingSegment]
        public var summaryMarkdown: String?
        public var model: String?

        public init(
            id: Int64 = 0,
            createdAt: String,
            title: String,
            durationS: Double,
            sourceKind: String = "file",
            audioPath: String? = nil,
            transcript: String,
            segments: [MeetingSegment] = [],
            summaryMarkdown: String? = nil,
            model: String? = nil
        ) {
            self.id = id
            self.createdAt = createdAt
            self.title = title
            self.durationS = durationS
            self.sourceKind = sourceKind
            self.audioPath = audioPath
            self.transcript = transcript
            self.segments = segments
            self.summaryMarkdown = summaryMarkdown
            self.model = model
        }
    }

    @discardableResult
    public func insertMeeting(_ record: MeetingRecord) -> Int64? {
        queue.sync {
            let sql = """
            INSERT INTO meetings (created_at, title, duration_s, source_kind, audio_path, transcript, segments_json, summary_md, model)
            VALUES (?,?,?,?,?,?,?,?,?)
            """
            var stmt: OpaquePointer?
            guard sqlite3_prepare_v2(db, sql, -1, &stmt, nil) == SQLITE_OK else { return nil }
            defer { sqlite3_finalize(stmt) }

            let segmentsJSON: String?
            if !record.segments.isEmpty,
               let encoded = try? JSONEncoder().encode(record.segments) {
                segmentsJSON = String(data: encoded, encoding: .utf8)
            } else {
                segmentsJSON = nil
            }

            sqlite3_bind_text(stmt, 1, record.createdAt, -1, SQLITE_TRANSIENT)
            sqlite3_bind_text(stmt, 2, record.title, -1, SQLITE_TRANSIENT)
            sqlite3_bind_double(stmt, 3, record.durationS)
            sqlite3_bind_text(stmt, 4, record.sourceKind, -1, SQLITE_TRANSIENT)
            if let path = record.audioPath { sqlite3_bind_text(stmt, 5, path, -1, SQLITE_TRANSIENT) }
            else { sqlite3_bind_null(stmt, 5) }
            sqlite3_bind_text(stmt, 6, record.transcript, -1, SQLITE_TRANSIENT)
            if let segs = segmentsJSON { sqlite3_bind_text(stmt, 7, segs, -1, SQLITE_TRANSIENT) }
            else { sqlite3_bind_null(stmt, 7) }
            if let summary = record.summaryMarkdown { sqlite3_bind_text(stmt, 8, summary, -1, SQLITE_TRANSIENT) }
            else { sqlite3_bind_null(stmt, 8) }
            if let model = record.model { sqlite3_bind_text(stmt, 9, model, -1, SQLITE_TRANSIENT) }
            else { sqlite3_bind_null(stmt, 9) }

            guard sqlite3_step(stmt) == SQLITE_DONE else { return nil }
            return sqlite3_last_insert_rowid(db)
        }
    }

    public func listMeetings(limit: Int = 100) -> [MeetingRecord] {
        queue.sync {
            var out: [MeetingRecord] = []
            var stmt: OpaquePointer?
            let sql = """
            SELECT id, created_at, title, duration_s, source_kind, audio_path, transcript, segments_json, summary_md, model
            FROM meetings
            ORDER BY id DESC
            LIMIT ?
            """
            guard sqlite3_prepare_v2(db, sql, -1, &stmt, nil) == SQLITE_OK else { return out }
            defer { sqlite3_finalize(stmt) }
            sqlite3_bind_int64(stmt, 1, Int64(max(1, limit)))
            while sqlite3_step(stmt) == SQLITE_ROW {
                let segJSON = sqlite3_column_text(stmt, 7).map { String(cString: $0) }
                let segs: [MeetingSegment] = segJSON
                    .flatMap { $0.data(using: .utf8) }
                    .flatMap { try? JSONDecoder().decode([MeetingSegment].self, from: $0) } ?? []
                out.append(MeetingRecord(
                    id: sqlite3_column_int64(stmt, 0),
                    createdAt: sqlite3_column_text(stmt, 1).map { String(cString: $0) } ?? "",
                    title: sqlite3_column_text(stmt, 2).map { String(cString: $0) } ?? "Meeting",
                    durationS: sqlite3_column_double(stmt, 3),
                    sourceKind: sqlite3_column_text(stmt, 4).map { String(cString: $0) } ?? "file",
                    audioPath: sqlite3_column_text(stmt, 5).map { String(cString: $0) },
                    transcript: sqlite3_column_text(stmt, 6).map { String(cString: $0) } ?? "",
                    segments: segs,
                    summaryMarkdown: sqlite3_column_text(stmt, 8).map { String(cString: $0) },
                    model: sqlite3_column_text(stmt, 9).map { String(cString: $0) }
                ))
            }
            return out
        }
    }

    public func updateMeetingSummary(id: Int64, title: String?, summaryMarkdown: String) {
        queue.sync {
            let sql = title != nil
                ? "UPDATE meetings SET title = ?, summary_md = ? WHERE id = ?"
                : "UPDATE meetings SET summary_md = ? WHERE id = ?"
            var stmt: OpaquePointer?
            guard sqlite3_prepare_v2(db, sql, -1, &stmt, nil) == SQLITE_OK else { return }
            defer { sqlite3_finalize(stmt) }
            if let title {
                sqlite3_bind_text(stmt, 1, title, -1, SQLITE_TRANSIENT)
                sqlite3_bind_text(stmt, 2, summaryMarkdown, -1, SQLITE_TRANSIENT)
                sqlite3_bind_int64(stmt, 3, id)
            } else {
                sqlite3_bind_text(stmt, 1, summaryMarkdown, -1, SQLITE_TRANSIENT)
                sqlite3_bind_int64(stmt, 2, id)
            }
            sqlite3_step(stmt)
        }
    }

    public func deleteMeeting(id: Int64) {
        queue.sync {
            var stmt: OpaquePointer?
            guard sqlite3_prepare_v2(db, "DELETE FROM meetings WHERE id = ?", -1, &stmt, nil) == SQLITE_OK else { return }
            defer { sqlite3_finalize(stmt) }
            sqlite3_bind_int64(stmt, 1, id)
            sqlite3_step(stmt)
        }
    }
}
