import Foundation
import SQLite3

private let sqliteTransient = unsafeBitCast(-1, to: sqlite3_destructor_type.self)

final class RecordingDatabase {
    private let dbURL: URL
    private var db: OpaquePointer?
    private let queue = DispatchQueue(label: "com.micahamd.openplaud.sqlite")

    private static let splitTitleRegex = try! NSRegularExpression(
        pattern: #"^split_(\d+)\s*:\s*(.+)$"#,
        options: [.caseInsensitive]
    )
    private static let tokenRegex = try! NSRegularExpression(
        pattern: #"[\w']+"#,
        options: []
    )
    private static let punctuationRegex = try! NSRegularExpression(
        pattern: #"[^\w\s]"#,
        options: []
    )

    init(dbURL: URL) throws {
        self.dbURL = dbURL
        let parent = dbURL.deletingLastPathComponent()
        do {
            try FileManager.default.createDirectory(at: parent, withIntermediateDirectories: true)
        } catch {
            throw OpenPlaudError.databaseError("Failed to create database directory: \(error.localizedDescription)")
        }

        var handle: OpaquePointer?
        let flags = SQLITE_OPEN_CREATE | SQLITE_OPEN_READWRITE | SQLITE_OPEN_FULLMUTEX
        let rc = sqlite3_open_v2(dbURL.path, &handle, flags, nil)
        guard rc == SQLITE_OK, let openedDB = handle else {
            let message = handle.flatMap { String(cString: sqlite3_errmsg($0)) } ?? "sqlite3_open_v2 failed (\(rc))"
            if let handle = handle {
                sqlite3_close(handle)
            }
            throw OpenPlaudError.databaseError("Failed to open SQLite database: \(message)")
        }
        self.db = openedDB

        do {
            try queue.sync {
                try self.initSchemaUnsafe()
            }
        } catch {
            sqlite3_close(openedDB)
            self.db = nil
            throw error
        }
    }

    deinit {
        if let db = db {
            sqlite3_close(db)
            self.db = nil
        }
    }

    // MARK: - Schema

    private func initSchemaUnsafe() throws {
        try execUnsafe("PRAGMA foreign_keys = ON;")
        try execUnsafe("PRAGMA journal_mode = WAL;")
        try execUnsafe("PRAGMA busy_timeout = 5000;")

        let schemaSQL = """
        CREATE TABLE IF NOT EXISTS audio_assets (
            id TEXT PRIMARY KEY,
            file_path TEXT NOT NULL,
            sample_rate INTEGER NOT NULL DEFAULT 16000,
            channels INTEGER NOT NULL DEFAULT 1,
            duration_ms INTEGER NOT NULL,
            sha256 TEXT NOT NULL,
            audio_discarded INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS recordings (
            id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            status TEXT NOT NULL CHECK(status IN ('recording','transcribing','ready','error')),
            transcription_engine TEXT NOT NULL CHECK(transcription_engine IN ('earlybird','google_agy','apple_speech','apple_dictation')),
            active_audio_asset_id TEXT REFERENCES audio_assets(id),
            spectrogram_path TEXT,
            active_revision_id TEXT,
            total_duration_ms INTEGER NOT NULL DEFAULT 0,
            is_stitched INTEGER NOT NULL DEFAULT 0,
            error_message TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            archived INTEGER NOT NULL DEFAULT 0
        );

        CREATE TABLE IF NOT EXISTS recording_clips (
            id TEXT PRIMARY KEY,
            recording_id TEXT NOT NULL REFERENCES recordings(id) ON DELETE CASCADE,
            order_index INTEGER NOT NULL,
            source_asset_id TEXT NOT NULL REFERENCES audio_assets(id),
            source_start_ms INTEGER NOT NULL,
            source_end_ms INTEGER NOT NULL,
            timeline_start_ms INTEGER NOT NULL,
            timeline_end_ms INTEGER NOT NULL,
            source_recording_id TEXT
        );

        CREATE TABLE IF NOT EXISTS transcript_segments (
            id TEXT PRIMARY KEY,
            recording_id TEXT NOT NULL REFERENCES recordings(id) ON DELETE CASCADE,
            clip_id TEXT NOT NULL REFERENCES recording_clips(id) ON DELETE CASCADE,
            order_index INTEGER NOT NULL,
            start_ms INTEGER NOT NULL,
            end_ms INTEGER NOT NULL,
            raw_text TEXT NOT NULL,
            pause_before_ms INTEGER NOT NULL DEFAULT 0
        );

        CREATE TABLE IF NOT EXISTS transcript_words (
            id TEXT PRIMARY KEY,
            segment_id TEXT NOT NULL REFERENCES transcript_segments(id) ON DELETE CASCADE,
            recording_id TEXT NOT NULL REFERENCES recordings(id) ON DELETE CASCADE,
            order_index INTEGER NOT NULL,
            word TEXT NOT NULL,
            start_ms INTEGER NOT NULL,
            end_ms INTEGER NOT NULL,
            confidence REAL NOT NULL DEFAULT 1.0,
            timing_source TEXT NOT NULL CHECK(timing_source IN ('earlybird_stream','vad_interpolated'))
        );

        CREATE TABLE IF NOT EXISTS refinement_revisions (
            id TEXT PRIMARY KEY,
            recording_id TEXT NOT NULL REFERENCES recordings(id) ON DELETE CASCADE,
            provider TEXT NOT NULL CHECK(provider IN ('stub','google_agy','local_llm','apple_foundation','manual')),
            model_name TEXT NOT NULL,
            prompt_version TEXT NOT NULL,
            parent_revision_id TEXT,
            segment_map_json TEXT NOT NULL,
            full_refined_text TEXT NOT NULL,
            retention_score REAL NOT NULL DEFAULT 1.0,
            flagged_segment_ids_json TEXT NOT NULL DEFAULT '[]',
            created_at TEXT NOT NULL
        );

        CREATE VIRTUAL TABLE IF NOT EXISTS recordings_fts USING fts5(
            recording_id UNINDEXED,
            title,
            raw_text,
            active_text
        );

        CREATE INDEX IF NOT EXISTS idx_recording_clips_rec ON recording_clips(recording_id, order_index);
        CREATE INDEX IF NOT EXISTS idx_transcript_segments_rec ON transcript_segments(recording_id, order_index);
        CREATE INDEX IF NOT EXISTS idx_transcript_words_seg ON transcript_words(segment_id, order_index);
        CREATE INDEX IF NOT EXISTS idx_transcript_words_rec_time ON transcript_words(recording_id, start_ms);
        CREATE INDEX IF NOT EXISTS idx_refinement_revisions_rec ON refinement_revisions(recording_id, created_at);
        """
        try execUnsafe(schemaSQL)

        let assetCols = try tableColumnsUnsafe("audio_assets")
        if !assetCols.contains("audio_discarded") {
            try execUnsafe("ALTER TABLE audio_assets ADD COLUMN audio_discarded INTEGER NOT NULL DEFAULT 0;")
        }
        let recCols = try tableColumnsUnsafe("recordings")
        if !recCols.contains("spectrogram_path") {
            try execUnsafe("ALTER TABLE recordings ADD COLUMN spectrogram_path TEXT;")
        }
        try migrateRecordingsEngineCheckIfNeededUnsafe()
    }

    private func migrateRecordingsEngineCheckIfNeededUnsafe() throws {
        let tableSQL: String? = try {
            let stmt = try prepareUnsafe("SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'recordings';")
            defer { sqlite3_finalize(stmt) }
            guard sqlite3_step(stmt) == SQLITE_ROW else {
                return nil
            }
            return columnOptionalText(stmt, 0)
        }()

        guard let sql = tableSQL, !sql.contains("'apple_dictation'") else {
            return
        }

        try execUnsafe("PRAGMA foreign_keys = OFF;")
        defer { try? execUnsafe("PRAGMA foreign_keys = ON;") }

        try withTransactionUnsafe {
            try execUnsafe(
                """
                CREATE TABLE recordings_new (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    status TEXT NOT NULL CHECK(status IN ('recording','transcribing','ready','error')),
                    transcription_engine TEXT NOT NULL CHECK(transcription_engine IN ('earlybird','google_agy','apple_speech','apple_dictation')),
                    active_audio_asset_id TEXT REFERENCES audio_assets(id),
                    spectrogram_path TEXT,
                    active_revision_id TEXT,
                    total_duration_ms INTEGER NOT NULL DEFAULT 0,
                    is_stitched INTEGER NOT NULL DEFAULT 0,
                    error_message TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    archived INTEGER NOT NULL DEFAULT 0
                );

                INSERT INTO recordings_new (
                    id, title, status, transcription_engine, active_audio_asset_id,
                    spectrogram_path, active_revision_id, total_duration_ms, is_stitched,
                    error_message, created_at, updated_at, archived
                )
                SELECT
                    id, title, status, transcription_engine, active_audio_asset_id,
                    spectrogram_path, active_revision_id, total_duration_ms, is_stitched,
                    error_message, created_at, updated_at, archived
                FROM recordings;

                DROP TABLE recordings;
                ALTER TABLE recordings_new RENAME TO recordings;
                """
            )
        }
    }

    // MARK: - Low-level SQLite Helpers

    private func requireDB() throws -> OpaquePointer {
        guard let db = db else {
            throw OpenPlaudError.databaseError("Database connection is closed.")
        }
        return db
    }

    private func lastErrorMessageUnsafe() -> String {
        guard let db = db else { return "Database closed" }
        return String(cString: sqlite3_errmsg(db))
    }

    private func execUnsafe(_ sql: String) throws {
        let handle = try requireDB()
        var errMsg: UnsafeMutablePointer<CChar>?
        let rc = sqlite3_exec(handle, sql, nil, nil, &errMsg)
        if rc != SQLITE_OK {
            let msg: String
            if let errMsg = errMsg {
                msg = String(cString: errMsg)
                sqlite3_free(errMsg)
            } else {
                msg = lastErrorMessageUnsafe()
            }
            throw OpenPlaudError.databaseError("SQLite exec failed (\(rc)): \(msg)")
        }
    }

    private func withTransactionUnsafe<T>(_ block: () throws -> T) throws -> T {
        try execUnsafe("BEGIN IMMEDIATE;")
        do {
            let value = try block()
            try execUnsafe("COMMIT;")
            return value
        } catch {
            try? execUnsafe("ROLLBACK;")
            throw error
        }
    }

    private func prepareUnsafe(_ sql: String) throws -> OpaquePointer {
        let handle = try requireDB()
        var stmt: OpaquePointer?
        let rc = sqlite3_prepare_v2(handle, sql, -1, &stmt, nil)
        guard rc == SQLITE_OK, let prepared = stmt else {
            throw OpenPlaudError.databaseError("SQLite prepare failed (\(rc)): \(lastErrorMessageUnsafe())")
        }
        return prepared
    }

    private func stepDoneUnsafe(_ stmt: OpaquePointer) throws {
        let rc = sqlite3_step(stmt)
        guard rc == SQLITE_DONE else {
            throw OpenPlaudError.databaseError("SQLite step failed (\(rc)): \(lastErrorMessageUnsafe())")
        }
    }

    private func tableColumnsUnsafe(_ tableName: String) throws -> Set<String> {
        let stmt = try prepareUnsafe("PRAGMA table_info(\(tableName));")
        defer { sqlite3_finalize(stmt) }
        var columns = Set<String>()
        while sqlite3_step(stmt) == SQLITE_ROW {
            columns.insert(columnText(stmt, 1))
        }
        return columns
    }

    private func bindText(_ stmt: OpaquePointer, _ index: Int32, _ value: String) {
        sqlite3_bind_text(stmt, index, value, -1, sqliteTransient)
    }

    private func bindOptionalText(_ stmt: OpaquePointer, _ index: Int32, _ value: String?) {
        if let value = value {
            sqlite3_bind_text(stmt, index, value, -1, sqliteTransient)
        } else {
            sqlite3_bind_null(stmt, index)
        }
    }

    private func bindInt(_ stmt: OpaquePointer, _ index: Int32, _ value: Int) {
        sqlite3_bind_int64(stmt, index, Int64(value))
    }

    private func bindDouble(_ stmt: OpaquePointer, _ index: Int32, _ value: Double) {
        sqlite3_bind_double(stmt, index, value)
    }

    private func columnText(_ stmt: OpaquePointer, _ index: Int32) -> String {
        guard let cStr = sqlite3_column_text(stmt, index) else {
            return ""
        }
        return String(cString: cStr)
    }

    private func columnOptionalText(_ stmt: OpaquePointer, _ index: Int32) -> String? {
        guard sqlite3_column_type(stmt, index) != SQLITE_NULL,
              let cStr = sqlite3_column_text(stmt, index) else {
            return nil
        }
        return String(cString: cStr)
    }

    private func columnInt(_ stmt: OpaquePointer, _ index: Int32) -> Int {
        Int(sqlite3_column_int64(stmt, index))
    }

    private func columnOptionalInt(_ stmt: OpaquePointer, _ index: Int32) -> Int? {
        guard sqlite3_column_type(stmt, index) != SQLITE_NULL else {
            return nil
        }
        return Int(sqlite3_column_int64(stmt, index))
    }

    private func columnDouble(_ stmt: OpaquePointer, _ index: Int32) -> Double {
        sqlite3_column_double(stmt, index)
    }

    private func scalarIntUnsafe(_ sql: String, bind: ((OpaquePointer) -> Void)? = nil) throws -> Int {
        let stmt = try prepareUnsafe(sql)
        defer { sqlite3_finalize(stmt) }
        bind?(stmt)
        let rc = sqlite3_step(stmt)
        guard rc == SQLITE_ROW else {
            throw OpenPlaudError.databaseError("SQLite scalar query failed (\(rc)): \(lastErrorMessageUnsafe())")
        }
        return columnInt(stmt, 0)
    }

    // MARK: - Media Flags & Helpers

    private static func computeMediaFlags(
        activeAudioAssetId: String?,
        audioDiscarded: Bool?,
        audioFilePath: String?,
        spectrogramPath: String?
    ) -> (hasAudio: Bool, hasSpectrogram: Bool) {
        let fm = FileManager.default
        let hasAudio: Bool
        if let assetId = activeAudioAssetId?.trimmingCharacters(in: .whitespacesAndNewlines),
           !assetId.isEmpty,
           audioDiscarded == false,
           let path = audioFilePath?.trimmingCharacters(in: .whitespacesAndNewlines),
           !path.isEmpty,
           fm.fileExists(atPath: path) {
            hasAudio = true
        } else {
            hasAudio = false
        }

        let hasSpectrogram: Bool
        if let specPath = spectrogramPath?.trimmingCharacters(in: .whitespacesAndNewlines),
           !specPath.isEmpty,
           fm.fileExists(atPath: specPath) {
            hasSpectrogram = true
        } else {
            hasSpectrogram = false
        }

        return (hasAudio, hasSpectrogram)
    }

    private static func escapeFTSQuery(_ query: String) -> String {
        let nsRange = NSRange(query.startIndex..<query.endIndex, in: query)
        let matches = tokenRegex.matches(in: query, options: [], range: nsRange)
        var tokens: [String] = []
        for match in matches {
            guard let range = Range(match.range, in: query) else { continue }
            let trimmed = String(query[range]).trimmingCharacters(in: CharacterSet(charactersIn: "'"))
            if !trimmed.isEmpty {
                tokens.append("\"\(trimmed)\"*")
            }
        }
        return tokens.joined(separator: " ")
    }

    private static func containsPunctuation(_ query: String) -> Bool {
        let nsRange = NSRange(query.startIndex..<query.endIndex, in: query)
        return punctuationRegex.firstMatch(in: query, options: [], range: nsRange) != nil
    }

    private func refreshFTSUnsafe(recordingId: String) throws {
        do {
            let delStmt = try prepareUnsafe("DELETE FROM recordings_fts WHERE recording_id = ?;")
            defer { sqlite3_finalize(delStmt) }
            bindText(delStmt, 1, recordingId)
            try stepDoneUnsafe(delStmt)
        }

        var title = ""
        var activeRevisionId: String?
        do {
            let recStmt = try prepareUnsafe("SELECT title, active_revision_id FROM recordings WHERE id = ?;")
            defer { sqlite3_finalize(recStmt) }
            bindText(recStmt, 1, recordingId)
            let rc = sqlite3_step(recStmt)
            if rc != SQLITE_ROW {
                return
            }
            title = columnText(recStmt, 0)
            activeRevisionId = columnOptionalText(recStmt, 1)
        }

        var rawParts: [String] = []
        do {
            let segStmt = try prepareUnsafe(
                """
                SELECT raw_text
                FROM transcript_segments
                WHERE recording_id = ?
                ORDER BY order_index ASC;
                """
            )
            defer { sqlite3_finalize(segStmt) }
            bindText(segStmt, 1, recordingId)
            while sqlite3_step(segStmt) == SQLITE_ROW {
                let text = columnText(segStmt, 0)
                if !text.isEmpty {
                    rawParts.append(text)
                }
            }
        }
        let rawText = rawParts.joined(separator: "\n\n")

        var activeText = rawText
        if let revId = activeRevisionId {
            let revStmt = try prepareUnsafe(
                """
                SELECT full_refined_text
                FROM refinement_revisions
                WHERE id = ? AND recording_id = ?;
                """
            )
            defer { sqlite3_finalize(revStmt) }
            bindText(revStmt, 1, revId)
            bindText(revStmt, 2, recordingId)
            if sqlite3_step(revStmt) == SQLITE_ROW {
                activeText = columnText(revStmt, 0)
            }
        }

        let insStmt = try prepareUnsafe(
            """
            INSERT INTO recordings_fts (recording_id, title, raw_text, active_text)
            VALUES (?, ?, ?, ?);
            """
        )
        defer { sqlite3_finalize(insStmt) }
        bindText(insStmt, 1, recordingId)
        bindText(insStmt, 2, title)
        bindText(insStmt, 3, rawText)
        bindText(insStmt, 4, activeText)
        try stepDoneUnsafe(insStmt)
    }

    private func ensureAudioAssetRowUnsafe(_ asset: AudioAssetRecord) throws -> String {
        let existingStmt = try prepareUnsafe("SELECT id FROM audio_assets WHERE id = ?;")
        defer { sqlite3_finalize(existingStmt) }
        bindText(existingStmt, 1, asset.id)
        if sqlite3_step(existingStmt) == SQLITE_ROW {
            return columnText(existingStmt, 0)
        }

        let createdAt = asset.createdAt.isEmpty ? isoNowString() : asset.createdAt
        let insStmt = try prepareUnsafe(
            """
            INSERT INTO audio_assets (
                id, file_path, sample_rate, channels, duration_ms, sha256,
                audio_discarded, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?);
            """
        )
        defer { sqlite3_finalize(insStmt) }
        bindText(insStmt, 1, asset.id)
        bindText(insStmt, 2, asset.filePath)
        bindInt(insStmt, 3, asset.sampleRate)
        bindInt(insStmt, 4, asset.channels)
        bindInt(insStmt, 5, asset.durationMs)
        bindText(insStmt, 6, asset.sha256)
        bindInt(insStmt, 7, asset.audioDiscarded ? 1 : 0)
        bindText(insStmt, 8, createdAt)
        try stepDoneUnsafe(insStmt)
        return asset.id
    }

    private func readAudioAssetUnsafe(id: String) throws -> AudioAssetRecord? {
        let stmt = try prepareUnsafe(
            """
            SELECT id, file_path, sample_rate, channels, duration_ms, sha256, audio_discarded, created_at
            FROM audio_assets
            WHERE id = ?;
            """
        )
        defer { sqlite3_finalize(stmt) }
        bindText(stmt, 1, id)
        guard sqlite3_step(stmt) == SQLITE_ROW else {
            return nil
        }
        return AudioAssetRecord(
            id: columnText(stmt, 0),
            filePath: columnText(stmt, 1),
            sampleRate: columnInt(stmt, 2),
            channels: columnInt(stmt, 3),
            durationMs: columnInt(stmt, 4),
            sha256: columnText(stmt, 5),
            audioDiscarded: columnInt(stmt, 6) != 0,
            createdAt: columnText(stmt, 7)
        )
    }

    private func readRevisionRow(_ stmt: OpaquePointer) -> RefinementRevisionRecord {
        let segMapJson = columnText(stmt, 6)
        let flaggedJson = columnText(stmt, 9)
        return RefinementRevisionRecord(
            id: columnText(stmt, 0),
            recordingId: columnText(stmt, 1),
            provider: columnText(stmt, 2),
            modelName: columnText(stmt, 3),
            promptVersion: columnText(stmt, 4),
            parentRevisionId: columnOptionalText(stmt, 5),
            segmentMap: decodeStringMap(from: segMapJson),
            segmentMapJson: segMapJson,
            fullRefinedText: columnText(stmt, 7),
            retentionScore: columnDouble(stmt, 8),
            flaggedSegmentIds: decodeStringArray(from: flaggedJson),
            flaggedSegmentIdsJson: flaggedJson,
            createdAt: columnText(stmt, 10)
        )
    }

    private func getRecordingSummaryUnsafe(id: String) throws -> RecordingSummaryRecord? {
        let stmt = try prepareUnsafe(
            """
            SELECT
                r.id,
                r.title,
                r.status,
                r.transcription_engine,
                r.active_audio_asset_id,
                r.spectrogram_path,
                r.active_revision_id,
                r.total_duration_ms,
                r.is_stitched,
                r.error_message,
                r.archived,
                r.created_at,
                r.updated_at,
                aa.file_path AS audio_file_path,
                aa.audio_discarded AS audio_discarded,
                (
                    SELECT COUNT(*)
                    FROM refinement_revisions rv
                    WHERE rv.recording_id = r.id
                ) AS revision_count,
                (
                    SELECT rv.provider
                    FROM refinement_revisions rv
                    WHERE rv.id = r.active_revision_id AND rv.recording_id = r.id
                ) AS active_provider,
                (
                    SELECT COALESCE(NULLIF(rv.full_refined_text, ''), '')
                    FROM refinement_revisions rv
                    WHERE rv.id = r.active_revision_id AND rv.recording_id = r.id
                ) AS active_refined_text,
                (
                    SELECT GROUP_CONCAT(sub.raw_text, ' ')
                    FROM (
                        SELECT s.raw_text
                        FROM transcript_segments s
                        WHERE s.recording_id = r.id
                        ORDER BY s.order_index ASC
                    ) sub
                ) AS joined_raw_text
            FROM recordings r
            LEFT JOIN audio_assets aa ON aa.id = r.active_audio_asset_id
            WHERE r.id = ?;
            """
        )
        defer { sqlite3_finalize(stmt) }
        bindText(stmt, 1, id)
        guard sqlite3_step(stmt) == SQLITE_ROW else {
            return nil
        }
        return readSummaryRow(stmt)
    }

    private func readSummaryRow(_ stmt: OpaquePointer) -> RecordingSummaryRecord {
        let activeAudioAssetId = columnOptionalText(stmt, 4)
        let spectrogramPath = columnOptionalText(stmt, 5)
        let activeRevisionId = columnOptionalText(stmt, 6)
        let audioFilePath = columnOptionalText(stmt, 13)
        let audioDiscardedOpt = columnOptionalInt(stmt, 14).map { $0 != 0 }
        let activeRefinedText = columnOptionalText(stmt, 17) ?? ""
        let joinedRawText = columnOptionalText(stmt, 18) ?? ""
        let sourceText = (activeRevisionId != nil && !activeRefinedText.isEmpty)
            ? activeRefinedText
            : joinedRawText
        let preview = String(sourceText.prefix(OpenPlaudConstants.previewLength))
        let flags = Self.computeMediaFlags(
            activeAudioAssetId: activeAudioAssetId,
            audioDiscarded: audioDiscardedOpt,
            audioFilePath: audioFilePath,
            spectrogramPath: spectrogramPath
        )

        return RecordingSummaryRecord(
            id: columnText(stmt, 0),
            title: columnText(stmt, 1),
            status: columnText(stmt, 2),
            transcriptionEngine: columnText(stmt, 3),
            activeAudioAssetId: activeAudioAssetId,
            activeRevisionId: activeRevisionId,
            spectrogramPath: spectrogramPath,
            hasAudio: flags.hasAudio,
            hasSpectrogram: flags.hasSpectrogram,
            totalDurationMs: columnInt(stmt, 7),
            isStitched: columnInt(stmt, 8) != 0,
            errorMessage: columnOptionalText(stmt, 9),
            archived: columnInt(stmt, 10) != 0,
            createdAt: columnText(stmt, 11),
            updatedAt: columnText(stmt, 12),
            revisionCount: columnInt(stmt, 15),
            activeProvider: columnOptionalText(stmt, 16),
            previewText: preview
        )
    }

    private func getRecordingDetailUnsafe(id: String) throws -> RecordingDetailRecord? {
        var recId = ""
        var title = ""
        var status = ""
        var engine = ""
        var activeAudioAssetId: String?
        var spectrogramPath: String?
        var activeRevisionId: String?
        var totalDurationMs = 0
        var isStitched = false
        var errorMessage: String?
        var createdAt = ""
        var updatedAt = ""
        var archived = false

        do {
            let stmt = try prepareUnsafe(
                """
                SELECT id, title, status, transcription_engine, active_audio_asset_id,
                       spectrogram_path, active_revision_id, total_duration_ms, is_stitched,
                       error_message, created_at, updated_at, archived
                FROM recordings
                WHERE id = ?;
                """
            )
            defer { sqlite3_finalize(stmt) }
            bindText(stmt, 1, id)
            guard sqlite3_step(stmt) == SQLITE_ROW else {
                return nil
            }
            recId = columnText(stmt, 0)
            title = columnText(stmt, 1)
            status = columnText(stmt, 2)
            engine = columnText(stmt, 3)
            activeAudioAssetId = columnOptionalText(stmt, 4)
            spectrogramPath = columnOptionalText(stmt, 5)
            activeRevisionId = columnOptionalText(stmt, 6)
            totalDurationMs = columnInt(stmt, 7)
            isStitched = columnInt(stmt, 8) != 0
            errorMessage = columnOptionalText(stmt, 9)
            createdAt = columnText(stmt, 10)
            updatedAt = columnText(stmt, 11)
            archived = columnInt(stmt, 12) != 0
        }

        let audioAsset: AudioAssetRecord?
        if let assetId = activeAudioAssetId {
            audioAsset = try readAudioAssetUnsafe(id: assetId)
        } else {
            audioAsset = nil
        }

        var clips: [RecordingClipRecord] = []
        do {
            let stmt = try prepareUnsafe(
                """
                SELECT id, recording_id, order_index, source_asset_id, source_start_ms,
                       source_end_ms, timeline_start_ms, timeline_end_ms, source_recording_id
                FROM recording_clips
                WHERE recording_id = ?
                ORDER BY order_index ASC;
                """
            )
            defer { sqlite3_finalize(stmt) }
            bindText(stmt, 1, recId)
            while sqlite3_step(stmt) == SQLITE_ROW {
                clips.append(
                    RecordingClipRecord(
                        id: columnText(stmt, 0),
                        recordingId: columnText(stmt, 1),
                        orderIndex: columnInt(stmt, 2),
                        sourceAssetId: columnText(stmt, 3),
                        sourceStartMs: columnInt(stmt, 4),
                        sourceEndMs: columnInt(stmt, 5),
                        timelineStartMs: columnInt(stmt, 6),
                        timelineEndMs: columnInt(stmt, 7),
                        sourceRecordingId: columnOptionalText(stmt, 8)
                    )
                )
            }
        }

        var wordsBySegment: [String: [TranscriptWordRecord]] = [:]
        do {
            let stmt = try prepareUnsafe(
                """
                SELECT id, segment_id, recording_id, order_index, word, start_ms, end_ms,
                       confidence, timing_source
                FROM transcript_words
                WHERE recording_id = ?
                ORDER BY segment_id ASC, order_index ASC;
                """
            )
            defer { sqlite3_finalize(stmt) }
            bindText(stmt, 1, recId)
            while sqlite3_step(stmt) == SQLITE_ROW {
                let word = TranscriptWordRecord(
                    id: columnText(stmt, 0),
                    segmentId: columnText(stmt, 1),
                    recordingId: columnText(stmt, 2),
                    orderIndex: columnInt(stmt, 3),
                    word: columnText(stmt, 4),
                    startMs: columnInt(stmt, 5),
                    endMs: columnInt(stmt, 6),
                    confidence: columnDouble(stmt, 7),
                    timingSource: columnText(stmt, 8)
                )
                wordsBySegment[word.segmentId, default: []].append(word)
            }
        }

        var segments: [TranscriptSegmentRecord] = []
        do {
            let stmt = try prepareUnsafe(
                """
                SELECT id, recording_id, clip_id, order_index, start_ms, end_ms, raw_text, pause_before_ms
                FROM transcript_segments
                WHERE recording_id = ?
                ORDER BY order_index ASC;
                """
            )
            defer { sqlite3_finalize(stmt) }
            bindText(stmt, 1, recId)
            while sqlite3_step(stmt) == SQLITE_ROW {
                let segId = columnText(stmt, 0)
                segments.append(
                    TranscriptSegmentRecord(
                        id: segId,
                        recordingId: columnText(stmt, 1),
                        clipId: columnText(stmt, 2),
                        orderIndex: columnInt(stmt, 3),
                        startMs: columnInt(stmt, 4),
                        endMs: columnInt(stmt, 5),
                        rawText: columnText(stmt, 6),
                        pauseBeforeMs: columnInt(stmt, 7),
                        words: wordsBySegment[segId] ?? []
                    )
                )
            }
        }

        var revisions: [RefinementRevisionRecord] = []
        do {
            let stmt = try prepareUnsafe(
                """
                SELECT id, recording_id, provider, model_name, prompt_version, parent_revision_id,
                       segment_map_json, full_refined_text, retention_score, flagged_segment_ids_json, created_at
                FROM refinement_revisions
                WHERE recording_id = ?
                ORDER BY created_at ASC, rowid ASC;
                """
            )
            defer { sqlite3_finalize(stmt) }
            bindText(stmt, 1, recId)
            while sqlite3_step(stmt) == SQLITE_ROW {
                revisions.append(readRevisionRow(stmt))
            }
        }

        let activeRevision: RefinementRevisionRecord?
        if let activeRevId = activeRevisionId {
            activeRevision = revisions.first { $0.id == activeRevId }
        } else {
            activeRevision = nil
        }

        let rawText = segments.compactMap { $0.rawText.isEmpty ? nil : $0.rawText }.joined(separator: "\n\n")
        let activeText = activeRevision?.fullRefinedText ?? rawText

        let flags = Self.computeMediaFlags(
            activeAudioAssetId: activeAudioAssetId,
            audioDiscarded: audioAsset?.audioDiscarded,
            audioFilePath: audioAsset?.filePath,
            spectrogramPath: spectrogramPath
        )

        return RecordingDetailRecord(
            id: recId,
            title: title,
            status: status,
            transcriptionEngine: engine,
            activeAudioAssetId: activeAudioAssetId,
            activeRevisionId: activeRevisionId,
            spectrogramPath: spectrogramPath,
            hasAudio: flags.hasAudio,
            hasSpectrogram: flags.hasSpectrogram,
            totalDurationMs: totalDurationMs,
            isStitched: isStitched,
            errorMessage: errorMessage,
            createdAt: createdAt,
            updatedAt: updatedAt,
            archived: archived,
            audioAsset: audioAsset,
            clips: clips,
            segments: segments,
            revisions: revisions,
            activeRevision: activeRevision,
            rawText: rawText,
            activeText: activeText
        )
    }

    private func insertRecordingBundleUnsafe(_ bundle: SplitBundle, forceStitched: Bool = false) throws -> String {
        let rec = bundle.recording
        let recordingId = rec.id.isEmpty ? newOpenPlaudID() : rec.id
        let now = isoNowString()
        let createdAt = rec.createdAt.isEmpty ? now : rec.createdAt
        let updatedAt = rec.updatedAt.isEmpty ? createdAt : rec.updatedAt

        var provenanceAssetId: String?
        if let asset = bundle.audioAsset {
            provenanceAssetId = try ensureAudioAssetRowUnsafe(asset)
        }

        let activeAssetId: String?
        if rec.useExplicitActiveAudioAssetId {
            activeAssetId = rec.activeAudioAssetId
        } else {
            activeAssetId = rec.activeAudioAssetId ?? provenanceAssetId
        }

        let spectrogramPath = bundle.spectrogramPath ?? rec.spectrogramPath
        let isStitched = forceStitched || rec.isStitched

        do {
            let stmt = try prepareUnsafe(
                """
                INSERT INTO recordings (
                    id, title, status, transcription_engine, active_audio_asset_id,
                    spectrogram_path, active_revision_id, total_duration_ms, is_stitched,
                    error_message, created_at, updated_at, archived
                )
                VALUES (?, ?, ?, ?, ?, ?, NULL, ?, ?, ?, ?, ?, ?);
                """
            )
            defer { sqlite3_finalize(stmt) }
            bindText(stmt, 1, recordingId)
            bindText(stmt, 2, rec.title)
            bindText(stmt, 3, rec.status)
            bindText(stmt, 4, rec.transcriptionEngine)
            bindOptionalText(stmt, 5, activeAssetId)
            bindOptionalText(stmt, 6, spectrogramPath)
            bindInt(stmt, 7, rec.totalDurationMs)
            bindInt(stmt, 8, isStitched ? 1 : 0)
            bindOptionalText(stmt, 9, rec.errorMessage)
            bindText(stmt, 10, createdAt)
            bindText(stmt, 11, updatedAt)
            bindInt(stmt, 12, rec.archived ? 1 : 0)
            try stepDoneUnsafe(stmt)
        }

        var clipIds: [String] = []
        for (idx, clip) in bundle.clips.enumerated() {
            let clipId = clip.id.isEmpty ? newOpenPlaudID() : clip.id
            clipIds.append(clipId)
            let resolvedSourceAssetId = clip.sourceAssetId.isEmpty
                ? (activeAssetId ?? provenanceAssetId)
                : clip.sourceAssetId
            guard let sourceAssetId = resolvedSourceAssetId, !sourceAssetId.isEmpty else {
                throw OpenPlaudError.databaseError("Bundle clip requires sourceAssetId or audioAsset.")
            }

            let stmt = try prepareUnsafe(
                """
                INSERT INTO recording_clips (
                    id, recording_id, order_index, source_asset_id,
                    source_start_ms, source_end_ms, timeline_start_ms,
                    timeline_end_ms, source_recording_id
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                """
            )
            defer { sqlite3_finalize(stmt) }
            bindText(stmt, 1, clipId)
            bindText(stmt, 2, recordingId)
            bindInt(stmt, 3, clip.orderIndex >= 0 ? clip.orderIndex : idx)
            bindText(stmt, 4, sourceAssetId)
            bindInt(stmt, 5, clip.sourceStartMs)
            bindInt(stmt, 6, clip.sourceEndMs)
            bindInt(stmt, 7, clip.timelineStartMs)
            bindInt(stmt, 8, clip.timelineEndMs)
            bindOptionalText(stmt, 9, clip.sourceRecordingId)
            try stepDoneUnsafe(stmt)
        }

        for (segIdx, seg) in bundle.segments.enumerated() {
            let segId = seg.id.isEmpty ? newOpenPlaudID() : seg.id
            let clipId: String
            if !seg.clipId.isEmpty {
                clipId = seg.clipId
            } else if let firstClip = clipIds.first {
                clipId = firstClip
            } else {
                throw OpenPlaudError.databaseError("Bundle segment requires clipId or at least one clip.")
            }

            do {
                let stmt = try prepareUnsafe(
                    """
                    INSERT INTO transcript_segments (
                        id, recording_id, clip_id, order_index,
                        start_ms, end_ms, raw_text, pause_before_ms
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                    """
                )
                defer { sqlite3_finalize(stmt) }
                bindText(stmt, 1, segId)
                bindText(stmt, 2, recordingId)
                bindText(stmt, 3, clipId)
                bindInt(stmt, 4, seg.orderIndex >= 0 ? seg.orderIndex : segIdx)
                bindInt(stmt, 5, seg.startMs)
                bindInt(stmt, 6, seg.endMs)
                bindText(stmt, 7, seg.rawText)
                bindInt(stmt, 8, seg.pauseBeforeMs)
                try stepDoneUnsafe(stmt)
            }

            for (wordIdx, word) in seg.words.enumerated() {
                let wordId = word.id.isEmpty ? newOpenPlaudID() : word.id
                let stmt = try prepareUnsafe(
                    """
                    INSERT INTO transcript_words (
                        id, segment_id, recording_id, order_index,
                        word, start_ms, end_ms, confidence, timing_source
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """
                )
                defer { sqlite3_finalize(stmt) }
                bindText(stmt, 1, wordId)
                bindText(stmt, 2, segId)
                bindText(stmt, 3, recordingId)
                bindInt(stmt, 4, word.orderIndex >= 0 ? word.orderIndex : wordIdx)
                bindText(stmt, 5, word.word)
                bindInt(stmt, 6, word.startMs)
                bindInt(stmt, 7, word.endMs)
                bindDouble(stmt, 8, word.confidence)
                bindText(stmt, 9, word.timingSource)
                try stepDoneUnsafe(stmt)
            }
        }

        for rev in bundle.revisions {
            let revId = rev.id.isEmpty ? newOpenPlaudID() : rev.id
            let segMapJson = rev.segmentMapJson.isEmpty
                ? encodeJSONString(rev.segmentMap, fallback: "{}")
                : rev.segmentMapJson
            let flaggedJson = rev.flaggedSegmentIdsJson.isEmpty
                ? encodeJSONString(rev.flaggedSegmentIds, fallback: "[]")
                : rev.flaggedSegmentIdsJson
            let revCreatedAt = rev.createdAt.isEmpty ? now : rev.createdAt

            let stmt = try prepareUnsafe(
                """
                INSERT INTO refinement_revisions (
                    id, recording_id, provider, model_name, prompt_version,
                    parent_revision_id, segment_map_json, full_refined_text,
                    retention_score, flagged_segment_ids_json, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """
            )
            defer { sqlite3_finalize(stmt) }
            bindText(stmt, 1, revId)
            bindText(stmt, 2, recordingId)
            bindText(stmt, 3, rev.provider)
            bindText(stmt, 4, rev.modelName)
            bindText(stmt, 5, rev.promptVersion)
            bindOptionalText(stmt, 6, rev.parentRevisionId)
            bindText(stmt, 7, segMapJson)
            bindText(stmt, 8, rev.fullRefinedText)
            bindDouble(stmt, 9, rev.retentionScore)
            bindText(stmt, 10, flaggedJson)
            bindText(stmt, 11, revCreatedAt)
            try stepDoneUnsafe(stmt)
        }

        if let activeRevId = bundle.activeRevisionId ?? rec.activeRevisionId {
            let stmt = try prepareUnsafe("UPDATE recordings SET active_revision_id = ? WHERE id = ?;")
            defer { sqlite3_finalize(stmt) }
            bindText(stmt, 1, activeRevId)
            bindText(stmt, 2, recordingId)
            try stepDoneUnsafe(stmt)
        }

        try refreshFTSUnsafe(recordingId: recordingId)
        return recordingId
    }

    // MARK: - Public Repository API

    func createRecording(
        id: String = newOpenPlaudID(),
        title: String,
        transcriptionEngine: String,
        status: String
    ) throws -> RecordingSummaryRecord {
        try queue.sync {
            let resolvedId = id.isEmpty ? newOpenPlaudID() : id
            let now = isoNowString()
            return try withTransactionUnsafe {
                let stmt = try prepareUnsafe(
                    """
                    INSERT INTO recordings (
                        id, title, status, transcription_engine, active_audio_asset_id,
                        spectrogram_path, active_revision_id, total_duration_ms, is_stitched,
                        error_message, created_at, updated_at, archived
                    )
                    VALUES (?, ?, ?, ?, NULL, NULL, NULL, 0, 0, NULL, ?, ?, 0);
                    """
                )
                defer { sqlite3_finalize(stmt) }
                bindText(stmt, 1, resolvedId)
                bindText(stmt, 2, title)
                bindText(stmt, 3, status)
                bindText(stmt, 4, transcriptionEngine)
                bindText(stmt, 5, now)
                bindText(stmt, 6, now)
                try stepDoneUnsafe(stmt)
                try refreshFTSUnsafe(recordingId: resolvedId)
                guard let summary = try getRecordingSummaryUnsafe(id: resolvedId) else {
                    throw OpenPlaudError.databaseError("Failed to read newly created recording \(resolvedId).")
                }
                return summary
            }
        }
    }

    func updateRecordingStatus(
        id: String,
        status: String,
        errorMessage: String? = nil,
        totalDurationMs: Int? = nil,
        activeAudioAssetId: String?? = nil
    ) throws {
        try queue.sync {
            let now = isoNowString()
            try withTransactionUnsafe {
                var sets = ["status = ?", "error_message = ?", "updated_at = ?"]
                if totalDurationMs != nil {
                    sets.append("total_duration_ms = ?")
                }
                if activeAudioAssetId != nil {
                    sets.append("active_audio_asset_id = ?")
                }
                let sql = "UPDATE recordings SET \(sets.joined(separator: ", ")) WHERE id = ?;"
                let stmt = try prepareUnsafe(sql)
                defer { sqlite3_finalize(stmt) }
                var bindIndex: Int32 = 1
                bindText(stmt, bindIndex, status); bindIndex += 1
                bindOptionalText(stmt, bindIndex, errorMessage); bindIndex += 1
                bindText(stmt, bindIndex, now); bindIndex += 1
                if let totalDurationMs = totalDurationMs {
                    bindInt(stmt, bindIndex, totalDurationMs); bindIndex += 1
                }
                if let activeAssetOpt = activeAudioAssetId {
                    bindOptionalText(stmt, bindIndex, activeAssetOpt); bindIndex += 1
                }
                bindText(stmt, bindIndex, id)
                try stepDoneUnsafe(stmt)
            }
        }
    }

    func setRecordingSpectrogramPath(recordingId: String, specPath: String?) throws {
        try queue.sync {
            let now = isoNowString()
            try withTransactionUnsafe {
                let stmt = try prepareUnsafe(
                    "UPDATE recordings SET spectrogram_path = ?, updated_at = ? WHERE id = ?;"
                )
                defer { sqlite3_finalize(stmt) }
                bindOptionalText(stmt, 1, specPath)
                bindText(stmt, 2, now)
                bindText(stmt, 3, recordingId)
                try stepDoneUnsafe(stmt)
            }
        }
    }

    func createAudioAsset(
        id: String = newOpenPlaudID(),
        filePath: String,
        durationMs: Int,
        sha256: String,
        sampleRate: Int = OpenPlaudConstants.sampleRate,
        channels: Int = OpenPlaudConstants.channels,
        audioDiscarded: Bool = false
    ) throws -> AudioAssetRecord {
        try queue.sync {
            let record = AudioAssetRecord(
                id: id.isEmpty ? newOpenPlaudID() : id,
                filePath: filePath,
                sampleRate: sampleRate,
                channels: channels,
                durationMs: durationMs,
                sha256: sha256,
                audioDiscarded: audioDiscarded,
                createdAt: isoNowString()
            )
            return try withTransactionUnsafe {
                _ = try ensureAudioAssetRowUnsafe(record)
                guard let stored = try readAudioAssetUnsafe(id: record.id) else {
                    throw OpenPlaudError.databaseError("Failed to read created audio asset \(record.id).")
                }
                return stored
            }
        }
    }

    func saveTranscriptionAtomic(
        recordingId: String,
        audioAsset: AudioAssetRecord,
        clips: [RecordingClipRecord],
        segments: [TranscriptSegmentRecord],
        engine: String,
        spectrogramPath: String?
    ) throws {
        try queue.sync {
            let now = isoNowString()
            try withTransactionUnsafe {
                let exists = try scalarIntUnsafe(
                    "SELECT COUNT(*) FROM recordings WHERE id = ?;"
                ) { self.bindText($0, 1, recordingId) }
                guard exists > 0 else {
                    throw OpenPlaudError.notFound("Recording not found: \(recordingId)")
                }

                let activeAssetId = try ensureAudioAssetRowUnsafe(audioAsset)

                for table in ["transcript_words", "transcript_segments", "recording_clips"] {
                    let delStmt = try prepareUnsafe("DELETE FROM \(table) WHERE recording_id = ?;")
                    defer { sqlite3_finalize(delStmt) }
                    bindText(delStmt, 1, recordingId)
                    try stepDoneUnsafe(delStmt)
                }

                var clipIds: [String] = []
                var maxClipEnd = 0
                for (idx, clip) in clips.enumerated() {
                    let clipId = clip.id.isEmpty ? newOpenPlaudID() : clip.id
                    clipIds.append(clipId)
                    let sourceAssetId = clip.sourceAssetId.isEmpty ? activeAssetId : clip.sourceAssetId
                    if clip.timelineEndMs > maxClipEnd {
                        maxClipEnd = clip.timelineEndMs
                    }
                    let stmt = try prepareUnsafe(
                        """
                        INSERT INTO recording_clips (
                            id, recording_id, order_index, source_asset_id,
                            source_start_ms, source_end_ms, timeline_start_ms,
                            timeline_end_ms, source_recording_id
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                        """
                    )
                    defer { sqlite3_finalize(stmt) }
                    bindText(stmt, 1, clipId)
                    bindText(stmt, 2, recordingId)
                    bindInt(stmt, 3, clip.orderIndex >= 0 ? clip.orderIndex : idx)
                    bindText(stmt, 4, sourceAssetId)
                    bindInt(stmt, 5, clip.sourceStartMs)
                    bindInt(stmt, 6, clip.sourceEndMs)
                    bindInt(stmt, 7, clip.timelineStartMs)
                    bindInt(stmt, 8, clip.timelineEndMs)
                    bindOptionalText(stmt, 9, clip.sourceRecordingId)
                    try stepDoneUnsafe(stmt)
                }

                var maxSegEnd = 0
                for (segIdx, seg) in segments.enumerated() {
                    let segId = seg.id.isEmpty ? newOpenPlaudID() : seg.id
                    let clipId: String
                    if !seg.clipId.isEmpty {
                        clipId = seg.clipId
                    } else if let first = clipIds.first {
                        clipId = first
                    } else {
                        throw OpenPlaudError.databaseError("Segments require at least one clip.")
                    }
                    if seg.endMs > maxSegEnd {
                        maxSegEnd = seg.endMs
                    }
                    do {
                        let stmt = try prepareUnsafe(
                            """
                            INSERT INTO transcript_segments (
                                id, recording_id, clip_id, order_index,
                                start_ms, end_ms, raw_text, pause_before_ms
                            )
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                            """
                        )
                        defer { sqlite3_finalize(stmt) }
                        bindText(stmt, 1, segId)
                        bindText(stmt, 2, recordingId)
                        bindText(stmt, 3, clipId)
                        bindInt(stmt, 4, seg.orderIndex >= 0 ? seg.orderIndex : segIdx)
                        bindInt(stmt, 5, seg.startMs)
                        bindInt(stmt, 6, seg.endMs)
                        bindText(stmt, 7, seg.rawText)
                        bindInt(stmt, 8, seg.pauseBeforeMs)
                        try stepDoneUnsafe(stmt)
                    }

                    for (wordIdx, word) in seg.words.enumerated() {
                        let wordId = word.id.isEmpty ? newOpenPlaudID() : word.id
                        let stmt = try prepareUnsafe(
                            """
                            INSERT INTO transcript_words (
                                id, segment_id, recording_id, order_index,
                                word, start_ms, end_ms, confidence, timing_source
                            )
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                            """
                        )
                        defer { sqlite3_finalize(stmt) }
                        bindText(stmt, 1, wordId)
                        bindText(stmt, 2, segId)
                        bindText(stmt, 3, recordingId)
                        bindInt(stmt, 4, word.orderIndex >= 0 ? word.orderIndex : wordIdx)
                        bindText(stmt, 5, word.word)
                        bindInt(stmt, 6, word.startMs)
                        bindInt(stmt, 7, word.endMs)
                        bindDouble(stmt, 8, word.confidence)
                        bindText(stmt, 9, word.timingSource)
                        try stepDoneUnsafe(stmt)
                    }
                }

                let totalDurationMs = audioAsset.durationMs > 0
                    ? audioAsset.durationMs
                    : max(maxClipEnd, maxSegEnd)

                let updStmt = try prepareUnsafe(
                    """
                    UPDATE recordings
                    SET status = 'ready',
                        transcription_engine = ?,
                        active_audio_asset_id = ?,
                        spectrogram_path = ?,
                        active_revision_id = NULL,
                        total_duration_ms = ?,
                        error_message = NULL,
                        updated_at = ?
                    WHERE id = ?;
                    """
                )
                defer { sqlite3_finalize(updStmt) }
                bindText(updStmt, 1, engine)
                bindText(updStmt, 2, activeAssetId)
                bindOptionalText(updStmt, 3, spectrogramPath)
                bindInt(updStmt, 4, totalDurationMs)
                bindText(updStmt, 5, now)
                bindText(updStmt, 6, recordingId)
                try stepDoneUnsafe(updStmt)

                try refreshFTSUnsafe(recordingId: recordingId)
            }
        }
    }

    func createRevisionAtomic(
        recordingId: String,
        provider: String,
        modelName: String,
        promptVersion: String,
        segmentMap: [String: String],
        fullRefinedText: String,
        retentionScore: Double,
        flaggedSegmentIds: [String],
        parentRevisionId: String?,
        activate: Bool
    ) throws -> RefinementRevisionRecord {
        try queue.sync {
            let revisionId = newOpenPlaudID()
            let now = isoNowString()
            let segMapJson = encodeJSONString(segmentMap, fallback: "{}")
            let flaggedJson = encodeJSONString(flaggedSegmentIds, fallback: "[]")

            return try withTransactionUnsafe {
                let recExists = try scalarIntUnsafe(
                    "SELECT COUNT(*) FROM recordings WHERE id = ?;"
                ) { self.bindText($0, 1, recordingId) }
                guard recExists > 0 else {
                    throw OpenPlaudError.notFound("Recording not found: \(recordingId)")
                }

                if let parentId = parentRevisionId {
                    let parentExists = try scalarIntUnsafe(
                        "SELECT COUNT(*) FROM refinement_revisions WHERE id = ? AND recording_id = ?;"
                    ) {
                        self.bindText($0, 1, parentId)
                        self.bindText($0, 2, recordingId)
                    }
                    guard parentExists > 0 else {
                        throw OpenPlaudError.invalidArgument(
                            "Parent revision \(parentId) does not belong to recording \(recordingId)."
                        )
                    }
                }

                do {
                    let stmt = try prepareUnsafe(
                        """
                        INSERT INTO refinement_revisions (
                            id, recording_id, provider, model_name, prompt_version,
                            parent_revision_id, segment_map_json, full_refined_text,
                            retention_score, flagged_segment_ids_json, created_at
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                        """
                    )
                    defer { sqlite3_finalize(stmt) }
                    bindText(stmt, 1, revisionId)
                    bindText(stmt, 2, recordingId)
                    bindText(stmt, 3, provider)
                    bindText(stmt, 4, modelName)
                    bindText(stmt, 5, promptVersion)
                    bindOptionalText(stmt, 6, parentRevisionId)
                    bindText(stmt, 7, segMapJson)
                    bindText(stmt, 8, fullRefinedText)
                    bindDouble(stmt, 9, retentionScore)
                    bindText(stmt, 10, flaggedJson)
                    bindText(stmt, 11, now)
                    try stepDoneUnsafe(stmt)
                }

                if activate {
                    let updStmt = try prepareUnsafe(
                        "UPDATE recordings SET active_revision_id = ?, updated_at = ? WHERE id = ?;"
                    )
                    defer { sqlite3_finalize(updStmt) }
                    bindText(updStmt, 1, revisionId)
                    bindText(updStmt, 2, now)
                    bindText(updStmt, 3, recordingId)
                    try stepDoneUnsafe(updStmt)
                }

                try refreshFTSUnsafe(recordingId: recordingId)

                let selStmt = try prepareUnsafe(
                    """
                    SELECT id, recording_id, provider, model_name, prompt_version, parent_revision_id,
                           segment_map_json, full_refined_text, retention_score, flagged_segment_ids_json, created_at
                    FROM refinement_revisions
                    WHERE id = ?;
                    """
                )
                defer { sqlite3_finalize(selStmt) }
                bindText(selStmt, 1, revisionId)
                guard sqlite3_step(selStmt) == SQLITE_ROW else {
                    throw OpenPlaudError.databaseError("Failed to read created revision \(revisionId).")
                }
                return readRevisionRow(selStmt)
            }
        }
    }

    func updateRecordingMetadata(
        id: String,
        title: String? = nil,
        archived: Bool? = nil,
        updateActiveRevision: Bool = false,
        activeRevisionId: String? = nil
    ) throws -> RecordingDetailRecord {
        try queue.sync {
            let now = isoNowString()
            return try withTransactionUnsafe {
                let exists = try scalarIntUnsafe(
                    "SELECT COUNT(*) FROM recordings WHERE id = ?;"
                ) { self.bindText($0, 1, id) }
                guard exists > 0 else {
                    throw OpenPlaudError.notFound("Recording not found: \(id)")
                }

                if updateActiveRevision, let revId = activeRevisionId {
                    let revExists = try scalarIntUnsafe(
                        "SELECT COUNT(*) FROM refinement_revisions WHERE id = ? AND recording_id = ?;"
                    ) {
                        self.bindText($0, 1, revId)
                        self.bindText($0, 2, id)
                    }
                    guard revExists > 0 else {
                        throw OpenPlaudError.invalidArgument(
                            "Revision \(revId) does not belong to recording \(id)."
                        )
                    }
                }

                var sets = ["updated_at = ?"]
                if title != nil { sets.append("title = ?") }
                if archived != nil { sets.append("archived = ?") }
                if updateActiveRevision { sets.append("active_revision_id = ?") }

                let stmt = try prepareUnsafe(
                    "UPDATE recordings SET \(sets.joined(separator: ", ")) WHERE id = ?;"
                )
                defer { sqlite3_finalize(stmt) }
                var idx: Int32 = 1
                bindText(stmt, idx, now); idx += 1
                if let title = title { bindText(stmt, idx, title); idx += 1 }
                if let archived = archived { bindInt(stmt, idx, archived ? 1 : 0); idx += 1 }
                if updateActiveRevision { bindOptionalText(stmt, idx, activeRevisionId); idx += 1 }
                bindText(stmt, idx, id)
                try stepDoneUnsafe(stmt)

                try refreshFTSUnsafe(recordingId: id)

                guard let detail = try getRecordingDetailUnsafe(id: id) else {
                    throw OpenPlaudError.notFound("Recording not found after update: \(id)")
                }
                return detail
            }
        }
    }

    func deleteRecordingAndPruneOrphanAssets(
        id: String
    ) throws -> (deleted: Bool, orphanedAssets: [AudioAssetRecord], orphanSpecPaths: [String]) {
        try queue.sync {
            return try withTransactionUnsafe {
                var activeAudioAssetId: String?
                var capturedSpecPath: String?
                do {
                    let stmt = try prepareUnsafe(
                        "SELECT active_audio_asset_id, spectrogram_path FROM recordings WHERE id = ?;"
                    )
                    defer { sqlite3_finalize(stmt) }
                    bindText(stmt, 1, id)
                    guard sqlite3_step(stmt) == SQLITE_ROW else {
                        return (false, [], [])
                    }
                    activeAudioAssetId = columnOptionalText(stmt, 0)
                    let rawSpec = columnOptionalText(stmt, 1)?.trimmingCharacters(in: .whitespacesAndNewlines)
                    capturedSpecPath = (rawSpec?.isEmpty == false) ? rawSpec : nil
                }

                var candidateIds = Set<String>()
                if let activeId = activeAudioAssetId, !activeId.isEmpty {
                    candidateIds.insert(activeId)
                }
                do {
                    let stmt = try prepareUnsafe(
                        "SELECT source_asset_id FROM recording_clips WHERE recording_id = ?;"
                    )
                    defer { sqlite3_finalize(stmt) }
                    bindText(stmt, 1, id)
                    while sqlite3_step(stmt) == SQLITE_ROW {
                        let sourceId = columnText(stmt, 0)
                        if !sourceId.isEmpty {
                            candidateIds.insert(sourceId)
                        }
                    }
                }

                do {
                    let delFts = try prepareUnsafe("DELETE FROM recordings_fts WHERE recording_id = ?;")
                    defer { sqlite3_finalize(delFts) }
                    bindText(delFts, 1, id)
                    try stepDoneUnsafe(delFts)
                }
                do {
                    let delRec = try prepareUnsafe("DELETE FROM recordings WHERE id = ?;")
                    defer { sqlite3_finalize(delRec) }
                    bindText(delRec, 1, id)
                    try stepDoneUnsafe(delRec)
                }

                var orphanedAssets: [AudioAssetRecord] = []
                for assetId in candidateIds.sorted() {
                    let recRefs = try scalarIntUnsafe(
                        "SELECT COUNT(*) FROM recordings WHERE active_audio_asset_id = ?;"
                    ) { self.bindText($0, 1, assetId) }
                    let clipRefs = try scalarIntUnsafe(
                        "SELECT COUNT(*) FROM recording_clips WHERE source_asset_id = ?;"
                    ) { self.bindText($0, 1, assetId) }
                    if recRefs == 0 && clipRefs == 0 {
                        if let asset = try readAudioAssetUnsafe(id: assetId) {
                            orphanedAssets.append(asset)
                            let delAsset = try prepareUnsafe("DELETE FROM audio_assets WHERE id = ?;")
                            defer { sqlite3_finalize(delAsset) }
                            bindText(delAsset, 1, assetId)
                            try stepDoneUnsafe(delAsset)
                        }
                    }
                }

                var orphanSpecPaths: [String] = []
                if let specPath = capturedSpecPath {
                    let specRefs = try scalarIntUnsafe(
                        "SELECT COUNT(*) FROM recordings WHERE spectrogram_path = ?;"
                    ) { self.bindText($0, 1, specPath) }
                    if specRefs == 0 {
                        orphanSpecPaths.append(specPath)
                    }
                }

                return (true, orphanedAssets, orphanSpecPaths)
            }
        }
    }

    func discardRecordingAudioAtomic(
        recordingId: String
    ) throws -> (discarded: Bool, unlinkedPaths: [String]) {
        try queue.sync {
            let now = isoNowString()
            return try withTransactionUnsafe {
                var assetId: String?
                do {
                    let stmt = try prepareUnsafe(
                        "SELECT active_audio_asset_id FROM recordings WHERE id = ?;"
                    )
                    defer { sqlite3_finalize(stmt) }
                    bindText(stmt, 1, recordingId)
                    guard sqlite3_step(stmt) == SQLITE_ROW else {
                        return (false, [])
                    }
                    assetId = columnOptionalText(stmt, 0)
                }
                guard let resolvedAssetId = assetId, !resolvedAssetId.isEmpty else {
                    return (false, [])
                }

                let assetPath: String?
                do {
                    let stmt = try prepareUnsafe("SELECT file_path FROM audio_assets WHERE id = ?;")
                    defer { sqlite3_finalize(stmt) }
                    bindText(stmt, 1, resolvedAssetId)
                    assetPath = sqlite3_step(stmt) == SQLITE_ROW ? columnOptionalText(stmt, 0) : nil
                }

                do {
                    let updRec = try prepareUnsafe(
                        "UPDATE recordings SET active_audio_asset_id = NULL, updated_at = ? WHERE id = ?;"
                    )
                    defer { sqlite3_finalize(updRec) }
                    bindText(updRec, 1, now)
                    bindText(updRec, 2, recordingId)
                    try stepDoneUnsafe(updRec)
                }

                let remaining = try scalarIntUnsafe(
                    "SELECT COUNT(*) FROM recordings WHERE active_audio_asset_id = ?;"
                ) { self.bindText($0, 1, resolvedAssetId) }
                if remaining == 0 {
                    let updAsset = try prepareUnsafe(
                        "UPDATE audio_assets SET audio_discarded = 1 WHERE id = ?;"
                    )
                    defer { sqlite3_finalize(updAsset) }
                    bindText(updAsset, 1, resolvedAssetId)
                    try stepDoneUnsafe(updAsset)

                    let trimmed = assetPath?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
                    return (true, trimmed.isEmpty ? [] : [trimmed])
                }
                return (true, [])
            }
        }
    }

    func listReadyRecordingIdsWithAudio() throws -> [String] {
        try queue.sync {
            let stmt = try prepareUnsafe(
                """
                SELECT r.id
                FROM recordings r
                INNER JOIN audio_assets aa ON aa.id = r.active_audio_asset_id
                WHERE r.status = 'ready'
                  AND r.active_audio_asset_id IS NOT NULL
                  AND aa.audio_discarded = 0
                ORDER BY r.created_at DESC, r.rowid DESC;
                """
            )
            defer { sqlite3_finalize(stmt) }
            var ids: [String] = []
            while sqlite3_step(stmt) == SQLITE_ROW {
                ids.append(columnText(stmt, 0))
            }
            return ids
        }
    }

    func getNextSplitIndex(baseTitle: String) throws -> Int {
        try queue.sync {
            let target = baseTitle.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            var maxIndex = 0
            let stmt = try prepareUnsafe("SELECT title FROM recordings;")
            defer { sqlite3_finalize(stmt) }
            while sqlite3_step(stmt) == SQLITE_ROW {
                let title = columnText(stmt, 0).trimmingCharacters(in: .whitespacesAndNewlines)
                let range = NSRange(title.startIndex..<title.endIndex, in: title)
                guard let match = Self.splitTitleRegex.firstMatch(in: title, options: [], range: range),
                      match.numberOfRanges >= 3,
                      let indexRange = Range(match.range(at: 1), in: title),
                      let baseRange = Range(match.range(at: 2), in: title) else {
                    continue
                }
                let matchedBase = String(title[baseRange]).trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
                if matchedBase == target, let idx = Int(title[indexRange]), idx > maxIndex {
                    maxIndex = idx
                }
            }
            return maxIndex + 1
        }
    }

    func commitSplitAtomic(
        originalRecordingId: String,
        part1: SplitBundle,
        part2: SplitBundle,
        keepOriginal: Bool
    ) throws -> (part1: RecordingDetailRecord, part2: RecordingDetailRecord) {
        try queue.sync {
            let now = isoNowString()
            return try withTransactionUnsafe {
                let exists = try scalarIntUnsafe(
                    "SELECT COUNT(*) FROM recordings WHERE id = ?;"
                ) { self.bindText($0, 1, originalRecordingId) }
                guard exists > 0 else {
                    throw OpenPlaudError.notFound("Original recording not found: \(originalRecordingId)")
                }

                let part1Id = try insertRecordingBundleUnsafe(part1)
                let part2Id = try insertRecordingBundleUnsafe(part2)

                if !keepOriginal {
                    let upd = try prepareUnsafe(
                        "UPDATE recordings SET archived = 1, updated_at = ? WHERE id = ?;"
                    )
                    defer { sqlite3_finalize(upd) }
                    bindText(upd, 1, now)
                    bindText(upd, 2, originalRecordingId)
                    try stepDoneUnsafe(upd)
                }

                guard let detail1 = try getRecordingDetailUnsafe(id: part1Id),
                      let detail2 = try getRecordingDetailUnsafe(id: part2Id) else {
                    throw OpenPlaudError.databaseError("Failed to reload split recordings.")
                }
                return (detail1, detail2)
            }
        }
    }

    func commitStitchAtomic(bundle: StitchBundle) throws -> RecordingDetailRecord {
        try queue.sync {
            return try withTransactionUnsafe {
                let stitchedId = try insertRecordingBundleUnsafe(bundle, forceStitched: true)
                guard let detail = try getRecordingDetailUnsafe(id: stitchedId) else {
                    throw OpenPlaudError.databaseError("Failed to reload stitched recording \(stitchedId).")
                }
                return detail
            }
        }
    }

    func listRecordings(
        query: String? = nil,
        includeArchived: Bool = false
    ) throws -> [RecordingSummaryRecord] {
        try queue.sync {
            let trimmedQuery = query?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
            if trimmedQuery.isEmpty {
                return try querySummariesUnsafe(
                    ftsQuery: nil,
                    likeQuery: nil,
                    includeArchived: includeArchived
                )
            }

            let ftsQuery = Self.escapeFTSQuery(trimmedQuery)
            let hasPunctuation = Self.containsPunctuation(trimmedQuery)

            var results: [RecordingSummaryRecord] = []
            if !ftsQuery.isEmpty {
                do {
                    results = try querySummariesUnsafe(
                        ftsQuery: ftsQuery,
                        likeQuery: nil,
                        includeArchived: includeArchived
                    )
                } catch {
                    results = []
                }
            }

            if results.isEmpty || hasPunctuation {
                let likeResults = try querySummariesUnsafe(
                    ftsQuery: nil,
                    likeQuery: trimmedQuery,
                    includeArchived: includeArchived
                )
                if results.isEmpty {
                    return likeResults
                }
                let existingIds = Set(results.map { $0.id })
                for item in likeResults where !existingIds.contains(item.id) {
                    results.append(item)
                }
            }
            return results
        }
    }

    private func querySummariesUnsafe(
        ftsQuery: String?,
        likeQuery: String?,
        includeArchived: Bool
    ) throws -> [RecordingSummaryRecord] {
        var joinClause = ""
        var whereClauses: [String] = []
        var bindings: [String] = []

        if let fts = ftsQuery {
            joinClause = "INNER JOIN recordings_fts ON recordings_fts.recording_id = r.id"
            whereClauses.append("recordings_fts MATCH ?")
            bindings.append(fts)
        } else if let like = likeQuery {
            let pattern = "%\(like.lowercased())%"
            whereClauses.append(
                """
                (
                    LOWER(r.title) LIKE ?
                    OR LOWER(COALESCE((
                        SELECT rv.full_refined_text
                        FROM refinement_revisions rv
                        WHERE rv.id = r.active_revision_id AND rv.recording_id = r.id
                    ), '')) LIKE ?
                    OR LOWER(COALESCE((
                        SELECT GROUP_CONCAT(sub.raw_text, ' ')
                        FROM (
                            SELECT s.raw_text
                            FROM transcript_segments s
                            WHERE s.recording_id = r.id
                            ORDER BY s.order_index ASC
                        ) sub
                    ), '')) LIKE ?
                )
                """
            )
            bindings.append(pattern)
            bindings.append(pattern)
            bindings.append(pattern)
        }

        if !includeArchived {
            whereClauses.append("r.archived = 0")
        }

        let whereSQL = whereClauses.isEmpty ? "" : "WHERE \(whereClauses.joined(separator: " AND "))"
        let sql = """
            SELECT
                r.id,
                r.title,
                r.status,
                r.transcription_engine,
                r.active_audio_asset_id,
                r.spectrogram_path,
                r.active_revision_id,
                r.total_duration_ms,
                r.is_stitched,
                r.error_message,
                r.archived,
                r.created_at,
                r.updated_at,
                aa.file_path AS audio_file_path,
                aa.audio_discarded AS audio_discarded,
                (
                    SELECT COUNT(*)
                    FROM refinement_revisions rv
                    WHERE rv.recording_id = r.id
                ) AS revision_count,
                (
                    SELECT rv.provider
                    FROM refinement_revisions rv
                    WHERE rv.id = r.active_revision_id AND rv.recording_id = r.id
                ) AS active_provider,
                (
                    SELECT COALESCE(NULLIF(rv.full_refined_text, ''), '')
                    FROM refinement_revisions rv
                    WHERE rv.id = r.active_revision_id AND rv.recording_id = r.id
                ) AS active_refined_text,
                (
                    SELECT GROUP_CONCAT(sub.raw_text, ' ')
                    FROM (
                        SELECT s.raw_text
                        FROM transcript_segments s
                        WHERE s.recording_id = r.id
                        ORDER BY s.order_index ASC
                    ) sub
                ) AS joined_raw_text
            FROM recordings r
            LEFT JOIN audio_assets aa ON aa.id = r.active_audio_asset_id
            \(joinClause)
            \(whereSQL)
            ORDER BY r.created_at DESC, r.rowid DESC;
            """

        let stmt = try prepareUnsafe(sql)
        defer { sqlite3_finalize(stmt) }
        for (idx, value) in bindings.enumerated() {
            bindText(stmt, Int32(idx + 1), value)
        }

        var rows: [RecordingSummaryRecord] = []
        while sqlite3_step(stmt) == SQLITE_ROW {
            rows.append(readSummaryRow(stmt))
        }
        return rows
    }

    func getRecordingDetail(id: String) throws -> RecordingDetailRecord? {
        try queue.sync {
            try getRecordingDetailUnsafe(id: id)
        }
    }
}
