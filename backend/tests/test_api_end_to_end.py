"""End-to-end FastAPI TestClient suite covering settings, Earlybird lifecycle, split, stitch, and agy ASR."""

from __future__ import annotations

import re
from pathlib import Path

import soundfile as sf
from fastapi.testclient import TestClient

from backend.app.config import Settings
from backend.app.main import create_app

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
MEANDERING_WAV = FIXTURES_DIR / "meandering_sample.wav"
PHRASE1_WAV = FIXTURES_DIR / "phrase1_16k.wav"


def _normalize_words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _compute_wer(ref: str, hyp: str) -> float:
    r = _normalize_words(ref)
    h = _normalize_words(hyp)
    if not r:
        return 0.0 if not h else 1.0
    dp = [[0] * (len(h) + 1) for _ in range(len(r) + 1)]
    for i in range(len(r) + 1):
        dp[i][0] = i
    for j in range(len(h) + 1):
        dp[0][j] = j
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            cost = 0 if r[i - 1] == h[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + cost,
            )
    return dp[len(r)][len(h)] / len(r)


def test_health_devices_and_settings(tmp_path: Path) -> None:
    app = create_app(Settings(data_dir=tmp_path))
    with TestClient(app) as client:
        r_health = client.get("/api/health")
        assert r_health.status_code == 200
        assert r_health.json()["status"] == "ok"

        r_dev = client.get("/api/devices")
        assert r_dev.status_code == 200
        assert isinstance(r_dev.json()["devices"], list)

        r_get = client.get("/api/settings")
        assert r_get.status_code == 200
        assert r_get.json()["default_asr_engine"] == "earlybird"

        r_patch = client.patch(
            "/api/settings",
            json={
                "default_asr_engine": "google_agy",
                "default_input_device": 1,
                "agy_model": "gemini-helium-low",
            },
        )
        assert r_patch.status_code == 200
        patched = r_patch.json()
        assert patched["default_asr_engine"] == "google_agy"
        assert patched["default_input_device"] == 1

        # Explicit null clears default_input_device cleanly.
        r_clear = client.patch("/api/settings", json={"default_input_device": None})
        assert r_clear.status_code == 200
        assert r_clear.json()["default_input_device"] is None

    # Persisted settings reload cleanly on a fresh app instance.
    app2 = create_app(Settings(data_dir=tmp_path))
    with TestClient(app2) as client2:
        r_get2 = client2.get("/api/settings")
        assert r_get2.status_code == 200
        assert r_get2.json()["default_asr_engine"] == "google_agy"
        assert r_get2.json()["default_input_device"] is None


def test_full_earlybird_lifecycle_edit_refine_split_stitch(tmp_path: Path) -> None:
    app = create_app(Settings(data_dir=tmp_path, auto_discard_audio=False))
    with TestClient(app) as client:
        # 1. Import meandering sample synchronously with Earlybird.
        with MEANDERING_WAV.open("rb") as fh:
            r_imp = client.post(
                "/api/recordings/import",
                params={"sync": "true"},
                data={"title": "Meandering Test", "engine": "earlybird"},
                files={"file": ("meandering_sample.wav", fh, "audio/wav")},
            )
        assert r_imp.status_code == 200, r_imp.text
        rec = r_imp.json()
        rec_id = rec["id"]
        assert rec["status"] == "ready"
        assert rec["transcription_engine"] == "earlybird"
        assert len(rec["segments"]) == 3

        all_words: list[dict] = []
        for seg in rec["segments"]:
            prev_start = seg["start_ms"]
            for w in seg["words"]:
                assert seg["start_ms"] <= w["start_ms"] <= w["end_ms"] <= seg["end_ms"]
                assert w["start_ms"] >= prev_start
                assert w["timing_source"] == "earlybird_stream"
                prev_start = w["start_ms"]
                all_words.append(w)
        assert len(all_words) == 48

        # FTS5 search hits "spectrogram".
        r_search = client.get("/api/recordings", params={"q": "spectrogram"})
        assert r_search.status_code == 200
        assert rec_id in [item["id"] for item in r_search.json()["recordings"]]

        # 2. Audio streaming & Range 206 + Spectrogram metadata/binary.
        r_audio = client.get(f"/api/recordings/{rec_id}/audio")
        assert r_audio.status_code == 200
        assert len(r_audio.content) > 1024

        r_range = client.get(
            f"/api/recordings/{rec_id}/audio",
            headers={"Range": "bytes=0-1023"},
        )
        assert r_range.status_code == 206
        assert len(r_range.content) == 1024

        r_spec = client.get(f"/api/recordings/{rec_id}/spectrogram")
        assert r_spec.status_code == 200
        spec_meta = r_spec.json()
        assert spec_meta["n_mels"] == 64
        assert spec_meta["n_frames"] > 0

        r_spec_bin = client.get(f"/api/recordings/{rec_id}/spectrogram/binary")
        assert r_spec_bin.status_code == 200
        assert len(r_spec_bin.content) == spec_meta["n_frames"] * spec_meta["n_mels"]

        # 3. Manual edit on segment 2 -> active revision is manual, raw_text immutable.
        orig_raw = rec["raw_text"]
        seg2 = rec["segments"][1]
        edited_seg2_text = "Sometimes when I think aloud I wander off topic with custommarker42."
        r_edit = client.post(
            f"/api/recordings/{rec_id}/manual-edit",
            json={"segment_edits": {seg2["id"]: edited_seg2_text}},
        )
        assert r_edit.status_code == 200, r_edit.text
        edited = r_edit.json()
        assert edited["active_revision"]["provider"] == "manual"
        assert edited["raw_text"] == orig_raw
        assert "custommarker42" in edited["active_text"]

        r_fts_edit = client.get("/api/recordings", params={"q": "custommarker42"})
        assert r_fts_edit.status_code == 200
        assert rec_id in [item["id"] for item in r_fts_edit.json()["recordings"]]

        # Explicit revert to Raw via PATCH {"active_revision_id": null}.
        r_revert = client.patch(
            f"/api/recordings/{rec_id}",
            json={"active_revision_id": None},
        )
        assert r_revert.status_code == 200
        reverted = r_revert.json()
        assert reverted["active_revision_id"] is None
        assert reverted["active_text"] == orig_raw

        # Unconfigured local_llm refine returns HTTP 400 clearly.
        r_400 = client.post(f"/api/recordings/{rec_id}/refine", json={"provider": "local_llm"})
        assert r_400.status_code == 400, r_400.text
        assert "local model" in r_400.json()["detail"].lower()

        # 4. Stub refine -> provider="stub", retention_score >= 0.95, raw_text immutable.
        r_ref = client.post(f"/api/recordings/{rec_id}/refine", json={"provider": "stub"})
        assert r_ref.status_code == 200, r_ref.text
        refined = r_ref.json()
        assert refined["active_revision"]["provider"] == "stub"
        assert refined["active_revision"]["retention_score"] >= 0.95
        assert refined["raw_text"] == orig_raw

        # 5. Split between utterances (between seg 1 end and seg 2 start).
        between_ms = (refined["segments"][0]["end_ms"] + refined["segments"][1]["start_ms"]) // 2
        r_split1 = client.post(
            f"/api/recordings/{rec_id}/split",
            json={"split_ms": between_ms, "smart_snap": True, "keep_original": True},
        )
        assert r_split1.status_code == 200, r_split1.text
        split1 = r_split1.json()
        assert split1["boundary_repolish_suggested"] is False
        part1 = split1["part1"]
        part2 = split1["part2"]
        assert len(part1["segments"]) == 1
        assert len(part2["segments"]) == 2
        assert part1["active_revision"]["provider"] == "stub"
        assert part2["active_revision"]["provider"] == "stub"
        assert part2["segments"][0]["start_ms"] < refined["segments"][1]["start_ms"]

        # Original is still retained and unarchived.
        r_orig = client.get(f"/api/recordings/{rec_id}")
        assert r_orig.status_code == 200
        assert r_orig.json()["archived"] is False

        # Both parts have valid spectrograms.
        assert client.get(f"/api/recordings/{part1['id']}/spectrogram").status_code == 200
        assert client.get(f"/api/recordings/{part2['id']}/spectrogram").status_code == 200

        # 6. Split mid-utterance inside seg 2.
        mid_ms = (refined["segments"][1]["start_ms"] + refined["segments"][1]["end_ms"]) // 2
        r_split2 = client.post(
            f"/api/recordings/{rec_id}/split",
            json={"split_ms": mid_ms, "smart_snap": True, "keep_original": True},
        )
        assert r_split2.status_code == 200, r_split2.text
        split2 = r_split2.json()
        assert split2["boundary_repolish_suggested"] is True
        mp1 = split2["part1"]
        mp2 = split2["part2"]
        assert len(mp1["segments"]) >= 2
        assert len(mp2["segments"]) >= 2
        orig_wav_info = sf.info(refined["audio_asset"]["file_path"])
        p1_wav_info = sf.info(mp1["audio_asset"]["file_path"])
        p2_wav_info = sf.info(mp2["audio_asset"]["file_path"])
        assert p1_wav_info.frames + p2_wav_info.frames == orig_wav_info.frames

        # 7. Stitch 3 recordings [part2, part1, part2].
        r_stitch = client.post(
            "/api/recordings/stitch",
            json={
                "recording_ids": [part2["id"], part1["id"], part2["id"]],
                "title": "Custom Stitched",
                "trim_dead_air": True,
                "pause_gap_ms": 500,
                "fade_ms": 25,
                "normalize_loudness": True,
            },
        )
        assert r_stitch.status_code == 200, r_stitch.text
        stitched = r_stitch.json()
        assert stitched["is_stitched"] is True
        assert len(stitched["clips"]) == 3
        assert [c["source_recording_id"] for c in stitched["clips"]] == [
            part2["id"],
            part1["id"],
            part2["id"],
        ]
        # Cumulative timeline timestamps increase strictly across clips.
        assert stitched["clips"][0]["timeline_end_ms"] < stitched["clips"][1]["timeline_start_ms"]
        assert stitched["clips"][1]["timeline_end_ms"] < stitched["clips"][2]["timeline_start_ms"]
        assert len(stitched["segments"]) == 5
        assert client.get(f"/api/recordings/{stitched['id']}/spectrogram").status_code == 200


def test_google_agy_transcription_api(tmp_path: Path) -> None:
    app = create_app(Settings(data_dir=tmp_path))
    with TestClient(app) as client:
        r_auth = client.get("/api/auth/google/status")
        assert r_auth.status_code == 200
        auth = r_auth.json()
        assert auth["available"] is True
        assert auth["authenticated"] is True

        with PHRASE1_WAV.open("rb") as fh:
            r_imp = client.post(
                "/api/recordings/import",
                params={"sync": "true"},
                data={"title": "Phrase 1 Agy", "engine": "google_agy"},
                files={"file": ("phrase1_16k.wav", fh, "audio/wav")},
            )
        assert r_imp.status_code == 200, r_imp.text
        rec = r_imp.json()
        assert rec["status"] == "ready", f"Transcription failed: {rec.get('error_message')}"
        assert rec["transcription_engine"] == "google_agy"
        assert len(rec["segments"]) >= 1

        text_lower = rec["raw_text"].lower()
        for keyword in ("neural", "speech", "recognition", "editing"):
            assert keyword in text_lower, f"Missing {keyword!r} in {rec['raw_text']!r}"

        expected_ref = (
            "Today I want to record a quick note about neural speech recognition "
            "and local audio editing."
        )
        wer = _compute_wer(expected_ref, rec["raw_text"])
        assert wer <= 0.15, f"WER {wer:.3f} too high for {rec['raw_text']!r}"

        words = [w for seg in rec["segments"] for w in seg["words"]]
        assert len(words) > 0
        for seg in rec["segments"]:
            prev_start = seg["start_ms"]
            for w in seg["words"]:
                assert w["timing_source"] == "vad_interpolated"
                assert seg["start_ms"] <= w["start_ms"] <= w["end_ms"] <= seg["end_ms"]
                assert w["start_ms"] >= prev_start
                prev_start = w["start_ms"]


def test_cors_expose_headers_and_spa_serving(tmp_path: Path) -> None:
    app = create_app(Settings(data_dir=tmp_path))
    with TestClient(app) as client:
        r_cors = client.get(
            "/api/health",
            headers={"Origin": "http://localhost:5173"},
        )
        assert r_cors.status_code == 200
        expose_header = r_cors.headers.get("access-control-expose-headers", "")
        exposed = {h.strip().lower() for h in expose_header.split(",") if h.strip()}
        assert "x-n-frames" in exposed, f"Missing X-N-Frames in {expose_header!r}"
        assert "x-duration-ms" in exposed, f"Missing X-Duration-Ms in {expose_header!r}"

        r_missing = client.get("/api/does-not-exist")
        assert r_missing.status_code == 404
        assert "application/json" in r_missing.headers.get("content-type", "")

        dist_index = app.state.service.settings.workspace_root / "frontend" / "dist" / "index.html"
        if dist_index.is_file():
            r_spa = client.get("/")
            assert r_spa.status_code == 200
            assert "text/html" in r_spa.headers.get("content-type", "")
            assert "OpenPlaud" in r_spa.text

