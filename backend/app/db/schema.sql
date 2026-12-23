PRAGMA foreign_keys = ON;
PRAGMA journal_mode = WAL;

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
    transcription_engine TEXT NOT NULL CHECK(transcription_engine IN ('earlybird','google_agy')),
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
    provider TEXT NOT NULL CHECK(provider IN ('stub','google_agy','local_llm','manual')),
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
