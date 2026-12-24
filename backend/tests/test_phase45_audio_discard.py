"""Phase 4.5 tests covering auto-discard audio policy, spectrogram-only split/stitch, refresh-states, and migration."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from backend.app.audio.spectrogram import load_spectrogram
from backend.app.config import Settings
from backend.app.db.repository import RecordingRepository
from backend.app.main import create_app
from backend.app.services import OpenPlaudService

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
MEANDERING_WAV = FIXTURES_DIR / "meandering_sample.wav"
PHRASE1_WAV = FIXTURES_DIR / "phrase1_16k.wav"


def _import_wav(
    client: TestClient,
    wav_path: Path,
    *,
    title: str,
    engine: str = "earlybird",
) -> dict[str, Any]:
    with wav_path.open("rb") as fh:
        resp = client.post(
            "/api/recordings/import",
            params={"engine": engine, "sync": "true"},
            data={"title": title},
            files={"file": (wav_path.name, fh, "audio/wav")},
        )
    assert resp.status_code == 200, resp.text
    return resp.json()


def _assert_coherent_segments_and_words(rec: dict[str, Any]) -> None:
    assert len(rec["segments"]) >= 1
    prev_seg_start = 0
    for seg in rec["segments"]:
        assert 0 <= seg["start_ms"] <= seg["end_ms"]
        assert seg["start_ms"] >= prev_seg_start
        prev_seg_start = seg["start_ms"]
        prev_word_start = seg["start_ms"]
        for word in seg["words"]:
            assert seg["start_ms"] <= word["start_ms"] <= word["end_ms"] <= seg["end_ms"]
            assert word["start_ms"] >= prev_word_start
            prev_word_start = word["start_ms"]


def test_default_auto_discard_deletes_wav_and_keeps_spectrogram(tmp_path: Path) -> None:
    app = create_app(Settings(data_dir=tmp_path, _env_file=None))
    with TestClient(app) as client:
        r_settings = client.get("/api/settings")
        assert r_settings.status_code == 200, r_settings.text
        assert r_settings.json()["auto_discard_audio"] is True

        rec = _import_wav(client, MEANDERING_WAV, title="Auto Discard Check", engine="earlybird")
        rec_id = rec["id"]
        assert rec["status"] == "ready"
        assert rec["has_audio"] is False
        assert rec["has_spectrogram"] is True

        spec_path_str = rec.get("spectrogram_path")
        assert spec_path_str
        spec_path = Path(spec_path_str)
        assert spec_path.is_file()

        assert rec["active_audio_asset_id"] is None
        assert len(rec["clips"]) >= 1
        asset_id = rec["clips"][0]["source_asset_id"]
        assert asset_id
        asset = app.state.service.repo.get_audio_asset(asset_id)
        assert asset is not None
        assert asset["audio_discarded"] == 1
        assert not Path(asset["file_path"]).exists()

        r_audio = client.get(f"/api/recordings/{rec_id}/audio")
        assert r_audio.status_code == 404

        r_spec_meta = client.get(f"/api/recordings/{rec_id}/spectrogram")
        assert r_spec_meta.status_code == 200, r_spec_meta.text
        spec_meta = r_spec_meta.json()
        assert spec_meta["n_frames"] > 0
        assert spec_meta["n_mels"] > 0

        r_spec_bin = client.get(f"/api/recordings/{rec_id}/spectrogram/binary")
        assert r_spec_bin.status_code == 200, r_spec_bin.text
        assert len(r_spec_bin.content) == spec_meta["n_frames"] * spec_meta["n_mels"]

        r_retranscribe = client.post(
            f"/api/recordings/{rec_id}/retranscribe",
            json={"engine": "earlybird"},
        )
        assert r_retranscribe.status_code == 400


def test_failed_transcription_retains_audio_even_when_auto_discard_on(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = create_app(Settings(data_dir=tmp_path, _env_file=None))

    def _boom(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("simulated asr failure")

    monkeypatch.setattr(app.state.service.earlybird_engine, "transcribe_segments", _boom)

    with TestClient(app) as client:
        assert client.get("/api/settings").json()["auto_discard_audio"] is True

        rec = _import_wav(client, PHRASE1_WAV, title="Failure Retains Audio", engine="earlybird")
        assert rec["status"] == "error"
        assert rec["has_audio"] is True

        asset_id = rec["active_audio_asset_id"]
        assert asset_id
        asset = app.state.service.repo.get_audio_asset(asset_id)
        assert asset is not None
        assert asset["audio_discarded"] == 0
        assert Path(asset["file_path"]).is_file()


def test_spectrogram_only_split_and_stitch_and_mixed_stitch(tmp_path: Path) -> None:
    app = create_app(Settings(data_dir=tmp_path, _env_file=None))
    with TestClient(app) as client:
        orig = _import_wav(client, MEANDERING_WAV, title="Spec Note", engine="earlybird")
        assert orig["status"] == "ready"
        assert orig["has_audio"] is False
        assert orig["has_spectrogram"] is True
        orig_meta, _ = load_spectrogram(Path(orig["spectrogram_path"]))

        # Split spectrogram-only recording.
        r_split = client.post(
            f"/api/recordings/{orig['id']}/split",
            json={"split_ms": 16000, "smart_snap": True, "keep_original": True},
        )
        assert r_split.status_code == 200, r_split.text
        split_data = r_split.json()
        part1 = split_data["part1"]
        part2 = split_data["part2"]

        assert part1["title"] == "split_1: Spec Note"
        assert part2["title"] == "split_2: Spec Note"
        assert part1["has_audio"] is False
        assert part2["has_audio"] is False
        assert part1["has_spectrogram"] is True
        assert part2["has_spectrogram"] is True

        p1_meta, _ = load_spectrogram(Path(part1["spectrogram_path"]))
        p2_meta, _ = load_spectrogram(Path(part2["spectrogram_path"]))
        assert p1_meta["n_frames"] + p2_meta["n_frames"] == orig_meta["n_frames"]

        _assert_coherent_segments_and_words(part1)
        _assert_coherent_segments_and_words(part2)

        # Spectrogram-only stitch: [split_2, split_1].
        r_stitch = client.post(
            "/api/recordings/stitch",
            json={"recording_ids": [part2["id"], part1["id"]]},
        )
        assert r_stitch.status_code == 200, r_stitch.text
        stitched = r_stitch.json()
        assert stitched["title"].startswith("Stitched:")
        assert stitched["has_audio"] is False
        assert stitched["has_spectrogram"] is True
        assert stitched["is_stitched"] is True

        stitched_meta, _ = load_spectrogram(Path(stitched["spectrogram_path"]))
        assert stitched_meta["n_frames"] > 0

        part2_first = part2["segments"][0]["raw_text"]
        part1_first = part1["segments"][0]["raw_text"]
        idx_marker_p2 = stitched["raw_text"].find("[split_2: Spec Note] ")
        idx_marker_p1 = stitched["raw_text"].find("[split_1: Spec Note] ")
        assert idx_marker_p2 != -1 and idx_marker_p1 != -1
        assert idx_marker_p2 < idx_marker_p1
        idx_p2 = stitched["raw_text"].find(part2_first)
        idx_p1 = stitched["raw_text"].find(part1_first)
        assert idx_p2 != -1 and idx_p1 != -1
        assert idx_p2 < idx_p1

        assert len(stitched["clips"]) == 2
        assert [c["source_recording_id"] for c in stitched["clips"]] == [part2["id"], part1["id"]]
        assert stitched["clips"][0]["timeline_end_ms"] < stitched["clips"][1]["timeline_start_ms"]

        # Mixed stitch: [retained_rec (has_audio=True), split_1 (has_audio=False)].
        r_patch = client.patch("/api/settings", json={"auto_discard_audio": False})
        assert r_patch.status_code == 200, r_patch.text

        retained = _import_wav(client, PHRASE1_WAV, title="Retained Note", engine="earlybird")
        assert retained["status"] == "ready"
        assert retained["has_audio"] is True
        assert retained["has_spectrogram"] is True

        r_mixed = client.post(
            "/api/recordings/stitch",
            json={"recording_ids": [retained["id"], part1["id"]]},
        )
        assert r_mixed.status_code == 200, r_mixed.text
        mixed = r_mixed.json()
        assert mixed["has_audio"] is False
        assert mixed["has_spectrogram"] is True
        mixed_meta, _ = load_spectrogram(Path(mixed["spectrogram_path"]))
        assert mixed_meta["n_frames"] > 0

        retained_first = retained["segments"][0]["raw_text"]
        assert len(mixed["clips"]) == 2
        assert [c["source_recording_id"] for c in mixed["clips"]] == [retained["id"], part1["id"]]
        assert mixed["clips"][0]["timeline_end_ms"] < mixed["clips"][1]["timeline_start_ms"]
        assert len(mixed["segments"]) == len(retained["segments"]) + len(part1["segments"])
        assert mixed["segments"][0]["raw_text"] == f"[{retained['title']}] {retained_first}"
        assert mixed["segments"][len(retained["segments"])]["raw_text"] == f"[{part1['title']}] {part1_first}"
        assert mixed["raw_text"].startswith(f"[{retained['title']}] {retained_first}")
        for seg in part1["segments"]:
            assert seg["raw_text"] in mixed["raw_text"]


def test_refresh_states_irreversible_workflow(tmp_path: Path) -> None:
    app = create_app(Settings(data_dir=tmp_path, auto_discard_audio=False, _env_file=None))
    with TestClient(app) as client:
        rec1 = _import_wav(client, PHRASE1_WAV, title="Keep One", engine="earlybird")
        rec2 = _import_wav(client, PHRASE1_WAV, title="Keep Two", engine="earlybird")

        assert rec1["has_audio"] is True
        assert rec2["has_audio"] is True
        wav1 = Path(rec1["audio_asset"]["file_path"])
        wav2 = Path(rec2["audio_asset"]["file_path"])
        spec1 = Path(rec1["spectrogram_path"])
        spec2 = Path(rec2["spectrogram_path"])
        raw1 = rec1["raw_text"]
        raw2 = rec2["raw_text"]

        assert wav1.is_file()
        assert wav2.is_file()
        assert spec1.is_file()
        assert spec2.is_file()

        # Enable auto-discard and refresh -> irreversibly discards both WAV files.
        r_on = client.patch("/api/settings", json={"auto_discard_audio": True})
        assert r_on.status_code == 200, r_on.text

        r_refresh1 = client.post("/api/recordings/refresh-states")
        assert r_refresh1.status_code == 200, r_refresh1.text
        res1 = r_refresh1.json()
        assert res1["discarded_count"] == 2
        assert res1["remaining_with_audio"] == 0

        assert not wav1.exists()
        assert not wav2.exists()
        assert spec1.is_file()
        assert spec2.is_file()

        d1 = client.get(f"/api/recordings/{rec1['id']}").json()
        d2 = client.get(f"/api/recordings/{rec2['id']}").json()
        assert d1["raw_text"] == raw1
        assert d2["raw_text"] == raw2
        assert d1["has_audio"] is False
        assert d2["has_audio"] is False
        assert d1["has_spectrogram"] is True
        assert d2["has_spectrogram"] is True

        # Disable auto-discard and refresh again -> nothing can be restored.
        r_off = client.patch("/api/settings", json={"auto_discard_audio": False})
        assert r_off.status_code == 200, r_off.text

        r_refresh2 = client.post("/api/recordings/refresh-states")
        assert r_refresh2.status_code == 200, r_refresh2.text
        res2 = r_refresh2.json()
        assert res2["discarded_count"] == 0
        assert res2["remaining_with_audio"] == 0


def test_idempotent_sqlite_migration_from_legacy_schema(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy_openplaud.db"
    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(
            """
            CREATE TABLE audio_assets (
                id TEXT PRIMARY KEY,
                file_path TEXT NOT NULL,
                sample_rate INTEGER NOT NULL DEFAULT 16000,
                channels INTEGER NOT NULL DEFAULT 1,
                duration_ms INTEGER NOT NULL,
                sha256 TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE recordings (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                status TEXT NOT NULL CHECK(status IN ('recording','transcribing','ready','error')),
                transcription_engine TEXT NOT NULL CHECK(transcription_engine IN ('earlybird','google_agy')),
                active_audio_asset_id TEXT REFERENCES audio_assets(id),
                active_revision_id TEXT,
                total_duration_ms INTEGER NOT NULL DEFAULT 0,
                is_stitched INTEGER NOT NULL DEFAULT 0,
                error_message TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                archived INTEGER NOT NULL DEFAULT 0
            );
            """
        )
        conn.commit()
    finally:
        conn.close()

    repo = RecordingRepository(db_path)
    repo.init_db()
    repo.init_db()

    conn = sqlite3.connect(db_path)
    try:
        asset_cols = {
            row[1] for row in conn.execute("PRAGMA table_info(audio_assets)").fetchall()
        }
        rec_cols = {
            row[1] for row in conn.execute("PRAGMA table_info(recordings)").fetchall()
        }
    finally:
        conn.close()

    assert "audio_discarded" in asset_cols
    assert "spectrogram_path" in rec_cols


def test_stitch_retains_recording_titles_in_raw_words_revisions_and_polish(tmp_path: Path) -> None:
    app = create_app(Settings(data_dir=tmp_path, _env_file=None))
    with TestClient(app) as client:
        r1 = _import_wav(client, MEANDERING_WAV, title="Initial One", engine="earlybird")
        r2 = _import_wav(client, PHRASE1_WAV, title="Initial Two", engine="earlybird")

        p1 = client.patch(f"/api/recordings/{r1['id']}", json={"title": "R1"})
        assert p1.status_code == 200, p1.text
        r1 = p1.json()
        p2 = client.patch(f"/api/recordings/{r2['id']}", json={"title": "R2"})
        assert p2.status_code == 200, p2.text
        r2 = p2.json()

        r_stitch = client.post(
            "/api/recordings/stitch",
            json={"recording_ids": [r1["id"], r2["id"]]},
        )
        assert r_stitch.status_code == 200, r_stitch.text
        stitched = r_stitch.json()
        stitched_id = stitched["id"]

        _assert_coherent_segments_and_words(stitched)
        assert stitched["raw_text"].startswith("[R1] ")
        idx_r1 = stitched["raw_text"].find("[R1] ")
        idx_r2 = stitched["raw_text"].find("[R2] ")
        assert idx_r1 == 0 and idx_r2 > idx_r1

        first_seg = stitched["segments"][0]
        assert first_seg["words"][0]["word"] == "[R1]"
        assert first_seg["words"][0]["order_index"] == 0
        assert (
            first_seg["words"][0]["start_ms"]
            == first_seg["words"][0]["end_ms"]
            == first_seg["start_ms"]
        )

        r1_seg_count = len(r1["segments"])
        for seg in stitched["segments"][1:r1_seg_count]:
            assert not seg["raw_text"].startswith("[R1]")

        r2_first_seg = stitched["segments"][r1_seg_count]
        assert r2_first_seg["raw_text"].startswith("[R2] ")
        assert r2_first_seg["words"][0]["word"] == "[R2]"

        # Stub polish preserves leading markers verbatim and capitalizes following speech.
        r_refine = client.post(
            f"/api/recordings/{stitched_id}/refine",
            json={"provider": "stub"},
        )
        assert r_refine.status_code == 200, r_refine.text
        refined = r_refine.json()
        active_rev = refined["active_revision"]
        assert active_rev is not None
        refined_r1_text = active_rev["segment_map"][refined["segments"][0]["id"]]
        refined_r2_text = active_rev["segment_map"][refined["segments"][r1_seg_count]["id"]]
        assert refined_r1_text.startswith("[R1] ")
        assert refined_r2_text.startswith("[R2] ")
        r1_after_marker = refined_r1_text[len("[R1] ") :]
        r2_after_marker = refined_r2_text[len("[R2] ") :]
        first_alpha_r1 = next(ch for ch in r1_after_marker if ch.isalpha())
        first_alpha_r2 = next(ch for ch in r2_after_marker if ch.isalpha())
        assert first_alpha_r1.isupper()
        assert first_alpha_r2.isupper()

        # Plaintext export includes both markers.
        r_export = client.get(f"/api/recordings/{stitched_id}/export/txt")
        assert r_export.status_code == 200, r_export.text
        assert "[R1]" in r_export.text
        assert "[R2]" in r_export.text

        # Manual edits on R1 and R2 carried over on stitch preserve markers with high retention.
        r1_first_id = r1["segments"][0]["id"]
        r2_first_id = r2["segments"][0]["id"]
        e1 = client.post(
            f"/api/recordings/{r1['id']}/manual-edit",
            json={"segment_edits": {r1_first_id: r1["segments"][0]["raw_text"]}},
        )
        assert e1.status_code == 200, e1.text
        e2 = client.post(
            f"/api/recordings/{r2['id']}/manual-edit",
            json={"segment_edits": {r2_first_id: r2["segments"][0]["raw_text"]}},
        )
        assert e2.status_code == 200, e2.text

        r_stitch2 = client.post(
            "/api/recordings/stitch",
            json={"recording_ids": [r1["id"], r2["id"]]},
        )
        assert r_stitch2.status_code == 200, r_stitch2.text
        stitched2 = r_stitch2.json()
        carryover = stitched2["active_revision"]
        assert carryover is not None
        assert carryover["segment_map"][stitched2["segments"][0]["id"]].startswith("[R1] ")
        assert carryover["segment_map"][stitched2["segments"][r1_seg_count]["id"]].startswith("[R2] ")
        assert carryover["retention_score"] >= 0.95

        # No double-prefix when marker is already present.
        assert OpenPlaudService._prepend_marker_if_needed("[R1] hello", "[R1]") == (
            "[R1] hello",
            True,
        )
        r_rename_dup = client.patch(f"/api/recordings/{r1['id']}", json={"title": "R1"})
        assert r_rename_dup.status_code == 200, r_rename_dup.text
        r_dup_edit = client.post(
            f"/api/recordings/{r1['id']}/manual-edit",
            json={"segment_edits": {r1_first_id: f"[R1] {r1['segments'][0]['raw_text']}"}},
        )
        assert r_dup_edit.status_code == 200, r_dup_edit.text
        r_stitch_dup = client.post(
            "/api/recordings/stitch",
            json={"recording_ids": [r1["id"], r2["id"]]},
        )
        assert r_stitch_dup.status_code == 200, r_stitch_dup.text
        dup_active = r_stitch_dup.json()["active_revision"]
        assert dup_active is not None
        dup_seg0_text = dup_active["segment_map"][r_stitch_dup.json()["segments"][0]["id"]]
        assert dup_seg0_text.startswith("[R1] ")
        assert not dup_seg0_text.startswith("[R1] [R1]")
