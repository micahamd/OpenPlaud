"""Tests for SQLite WAL schema, FTS5 search, revisions, split, and stitch repository operations."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from backend.app.db.repository import RecordingRepository


def _make_sample_asset(repo: RecordingRepository, name: str = "sample.wav", duration_ms: int = 10000) -> dict:
    return repo.create_audio_asset(
        file_path=f"/tmp/{name}",
        duration_ms=duration_ms,
        sha256=f"sha-{name}",
        sample_rate=16000,
        channels=1,
    )


def _seed_recording(
    repo: RecordingRepository,
    title: str = "Demo Note",
    engine: str = "earlybird",
    duration_ms: int = 10000,
    asset_name: str = "demo.wav",
) -> dict:
    asset = _make_sample_asset(repo, name=asset_name, duration_ms=duration_ms)
    rec = repo.create_recording(title=title, transcription_engine=engine, status="transcribing")
    clips = [
        {
            "order_index": 0,
            "source_asset_id": asset["id"],
            "source_start_ms": 0,
            "source_end_ms": duration_ms,
            "timeline_start_ms": 0,
            "timeline_end_ms": duration_ms,
        }
    ]
    segments = [
        {
            "id": f"{rec['id']}-s1",
            "clip_index": 0,
            "order_index": 0,
            "start_ms": 500,
            "end_ms": 3000,
            "raw_text": "hello world spectrogram test",
            "pause_before_ms": 500,
            "words": [
                {"word": "hello", "start_ms": 500, "end_ms": 1000, "confidence": 0.9, "timing_source": "earlybird_stream"},
                {"word": "world", "start_ms": 1000, "end_ms": 1500, "confidence": 0.95, "timing_source": "earlybird_stream"},
                {"word": "spectrogram", "start_ms": 1500, "end_ms": 2300, "confidence": 0.92, "timing_source": "earlybird_stream"},
                {"word": "test", "start_ms": 2300, "end_ms": 3000, "confidence": 0.99, "timing_source": "earlybird_stream"},
            ],
        },
        {
            "id": f"{rec['id']}-s2",
            "clip_index": 0,
            "order_index": 1,
            "start_ms": 5000,
            "end_ms": 8000,
            "raw_text": "neural speech editing note",
            "pause_before_ms": 2000,
            "words": [
                {"word": "neural", "start_ms": 5000, "end_ms": 5700, "confidence": 0.91, "timing_source": "earlybird_stream"},
                {"word": "speech", "start_ms": 5700, "end_ms": 6400, "confidence": 0.94, "timing_source": "earlybird_stream"},
                {"word": "editing", "start_ms": 6400, "end_ms": 7200, "confidence": 0.96, "timing_source": "earlybird_stream"},
                {"word": "note", "start_ms": 7200, "end_ms": 8000, "confidence": 0.98, "timing_source": "earlybird_stream"},
            ],
        },
    ]
    return repo.save_transcription_atomic(
        recording_id=rec["id"],
        audio_asset=asset,
        clips=clips,
        segments_with_words=segments,
        engine=engine,
    )


def test_init_db_pragmas(tmp_path: Path) -> None:
    db_path = tmp_path / "openplaud.db"
    repo = RecordingRepository(db_path)
    repo.init_db()

    conn = sqlite3.connect(db_path)
    try:
        journal_mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        assert str(journal_mode).lower() == "wal"
        conn.execute("PRAGMA foreign_keys = ON;")
        fk = conn.execute("PRAGMA foreign_keys;").fetchone()[0]
        assert fk == 1
    finally:
        conn.close()


def test_crud_fts_revisions_and_revert(tmp_path: Path) -> None:
    repo = RecordingRepository(tmp_path / "openplaud.db")
    repo.init_db()

    detail = _seed_recording(repo, title="Quarterly Sync")
    rec_id = detail["id"]
    assert detail["status"] == "ready"
    assert len(detail["segments"]) == 2
    assert len(detail["segments"][0]["words"]) == 4
    assert detail["raw_text"] == "hello world spectrogram test\n\nneural speech editing note"
    assert detail["active_text"] == detail["raw_text"]

    # FTS5 hits title and raw text.
    assert [r["id"] for r in repo.list_recordings(query="Quarterly")] == [rec_id]
    assert [r["id"] for r in repo.list_recordings(query="spectrogram")] == [rec_id]
    # Special characters are escaped cleanly instead of throwing OperationalError.
    assert repo.list_recordings(query='foo"bar (baz): *^') == []
    assert repo.list_recordings(query='"""***^^^') == []
    # Whitespace-only query behaves as unfiltered listing.
    assert [r["id"] for r in repo.list_recordings(query="   ")] == [rec_id]

    # Manual edit revision updates active_text and FTS5 while keeping raw_text immutable.
    s1_id = detail["segments"][0]["id"]
    s2_id = detail["segments"][1]["id"]
    manual_rev = repo.create_revision_atomic(
        recording_id=rec_id,
        provider="manual",
        model_name="user",
        prompt_version="manual_v1",
        segment_map={s1_id: "Hello world spectrogram calibrated.", s2_id: "Neural speech editing note."},
        full_refined_text="Hello world spectrogram calibrated.\n\nNeural speech editing note.",
        retention_score=1.0,
        activate=True,
    )
    updated = repo.get_recording_detail(rec_id)
    assert updated is not None
    assert updated["active_revision_id"] == manual_rev["id"]
    assert updated["raw_text"] == "hello world spectrogram test\n\nneural speech editing note"
    assert "calibrated" in updated["active_text"]
    assert [r["id"] for r in repo.list_recordings(query="calibrated")] == [rec_id]
    # Still searchable by immutable raw term.
    assert [r["id"] for r in repo.list_recordings(query="test")] == [rec_id]

    # Refined revision chained from manual edit.
    stub_rev = repo.create_revision_atomic(
        recording_id=rec_id,
        provider="stub",
        model_name="deterministic_stub_v1",
        prompt_version="stub_v1",
        segment_map={s1_id: "Hello world spectrogram polished.", s2_id: "Neural speech editing note."},
        full_refined_text="Hello world spectrogram polished.\n\nNeural speech editing note.",
        retention_score=0.98,
        parent_revision_id=manual_rev["id"],
        activate=True,
    )
    assert [r["id"] for r in repo.list_recordings(query="polished")] == [rec_id]

    # Reject foreign/non-existent revision IDs.
    with pytest.raises(ValueError, match="does not belong"):
        repo.update_recording_metadata(rec_id, active_revision_id="non-existent-rev")

    # Explicit revert to Raw (active_revision_id=None).
    reverted = repo.update_recording_metadata(rec_id, active_revision_id=None)
    assert reverted["active_revision_id"] is None
    assert reverted["active_revision"] is None
    assert reverted["active_text"] == reverted["raw_text"]
    assert repo.list_recordings(query="polished") == []
    assert [r["id"] for r in repo.list_recordings(query="spectrogram")] == [rec_id]

    # Switching back to stub revision restores active_text.
    restored = repo.update_recording_metadata(rec_id, active_revision_id=stub_rev["id"])
    assert restored["active_revision_id"] == stub_rev["id"]
    assert "polished" in restored["active_text"]


def test_atomic_split_keep_original_and_archive(tmp_path: Path) -> None:
    repo = RecordingRepository(tmp_path / "openplaud.db")
    repo.init_db()

    orig = _seed_recording(repo, title="Original Split", duration_ms=10000, asset_name="orig.wav")
    orig_id = orig["id"]
    asset1 = _make_sample_asset(repo, name="p1.wav", duration_ms=4000)
    asset2 = _make_sample_asset(repo, name="p2.wav", duration_ms=6000)

    def _bundle(title: str, asset: dict, start_ms: int, end_ms: int, raw: str) -> dict:
        return {
            "recording": {
                "title": title,
                "status": "ready",
                "transcription_engine": "earlybird",
                "total_duration_ms": asset["duration_ms"],
            },
            "audio_asset": asset,
            "clips": [
                {
                    "order_index": 0,
                    "source_asset_id": asset["id"],
                    "source_start_ms": 0,
                    "source_end_ms": asset["duration_ms"],
                    "timeline_start_ms": 0,
                    "timeline_end_ms": asset["duration_ms"],
                    "source_recording_id": orig_id,
                }
            ],
            "segments": [
                {
                    "clip_index": 0,
                    "order_index": 0,
                    "start_ms": start_ms,
                    "end_ms": end_ms,
                    "raw_text": raw,
                    "pause_before_ms": start_ms,
                    "words": [],
                }
            ],
        }

    # keep_original=True leaves original visible.
    p1, p2 = repo.commit_split_atomic(
        orig_id,
        _bundle("Part 1", asset1, 500, 3000, "first half"),
        _bundle("Part 2", asset2, 1000, 4000, "second half"),
        keep_original=True,
    )
    assert p1["archived"] is False and p2["archived"] is False
    still_orig = repo.get_recording_detail(orig_id)
    assert still_orig is not None and still_orig["archived"] is False

    # keep_original=False archives original.
    asset3 = _make_sample_asset(repo, name="p3.wav", duration_ms=4000)
    asset4 = _make_sample_asset(repo, name="p4.wav", duration_ms=6000)
    repo.commit_split_atomic(
        orig_id,
        _bundle("Part 1b", asset3, 500, 3000, "first half b"),
        _bundle("Part 2b", asset4, 1000, 4000, "second half b"),
        keep_original=False,
    )
    archived_orig = repo.get_recording_detail(orig_id)
    assert archived_orig is not None and archived_orig["archived"] is True
    visible_ids = {r["id"] for r in repo.list_recordings(include_archived=False)}
    assert orig_id not in visible_ids
    all_ids = {r["id"] for r in repo.list_recordings(include_archived=True)}
    assert orig_id in all_ids


def test_atomic_stitch_and_delete_preserves_audio_assets(tmp_path: Path) -> None:
    repo = RecordingRepository(tmp_path / "openplaud.db")
    repo.init_db()

    rec_a = _seed_recording(repo, title="Clip A", duration_ms=4000, asset_name="a.wav")
    rec_b = _seed_recording(repo, title="Clip B", duration_ms=5000, asset_name="b.wav")
    merged_asset = _make_sample_asset(repo, name="merged.wav", duration_ms=9500)

    stitched = repo.commit_stitch_atomic(
        {
            "recording": {
                "title": "Merged A+B",
                "status": "ready",
                "transcription_engine": "earlybird",
                "total_duration_ms": 9500,
            },
            "audio_asset": merged_asset,
            "clips": [
                {
                    "order_index": 0,
                    "source_asset_id": rec_a["active_audio_asset_id"],
                    "source_start_ms": 0,
                    "source_end_ms": 4000,
                    "timeline_start_ms": 0,
                    "timeline_end_ms": 4000,
                    "source_recording_id": rec_a["id"],
                },
                {
                    "order_index": 1,
                    "source_asset_id": rec_b["active_audio_asset_id"],
                    "source_start_ms": 0,
                    "source_end_ms": 5000,
                    "timeline_start_ms": 4500,
                    "timeline_end_ms": 9500,
                    "source_recording_id": rec_b["id"],
                },
            ],
            "segments": [
                {
                    "clip_index": 0,
                    "order_index": 0,
                    "start_ms": 500,
                    "end_ms": 3000,
                    "raw_text": "alpha",
                    "pause_before_ms": 500,
                    "words": [],
                },
                {
                    "clip_index": 1,
                    "order_index": 1,
                    "start_ms": 5000,
                    "end_ms": 8000,
                    "raw_text": "beta",
                    "pause_before_ms": 2000,
                    "words": [],
                },
            ],
        }
    )
    assert stitched["is_stitched"] is True
    assert len(stitched["clips"]) == 2
    assert stitched["clips"][0]["source_recording_id"] == rec_a["id"]
    assert stitched["clips"][1]["source_recording_id"] == rec_b["id"]

    # Deleting stitched recording removes recording row but preserves audio_assets.
    assert repo.delete_recording(stitched["id"]) is True
    assert repo.get_recording_detail(stitched["id"]) is None
    assert repo.get_audio_asset(merged_asset["id"]) is not None
    assert repo.get_audio_asset(rec_a["active_audio_asset_id"]) is not None
