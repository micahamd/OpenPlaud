"""Phase 3.5 tests covering split naming, orphan cleanup, model discovery, fillerguard, async queue, and live polish."""

from __future__ import annotations

import re
import time
from pathlib import Path

from fastapi.testclient import TestClient

from backend.app.config import Settings
from backend.app.main import create_app
from backend.app.refinement.base import SegmentInput
from backend.app.refinement.guardrails import compute_retention_score

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
MEANDERING_WAV = FIXTURES_DIR / "meandering_sample.wav"
PHRASE1_WAV = FIXTURES_DIR / "phrase1_16k.wav"

_FILLER_RE = re.compile(r"\b(uh|um|hmm)\b", flags=re.IGNORECASE)


def test_sequential_split_prefix_naming_and_chained_splits(tmp_path: Path) -> None:
    app = create_app(Settings(data_dir=tmp_path))
    with TestClient(app) as client:
        with MEANDERING_WAV.open("rb") as fh:
            r_imp = client.post(
                "/api/recordings/import",
                params={"sync": "true"},
                data={"title": "Morning Notes", "engine": "earlybird"},
                files={"file": ("meandering_sample.wav", fh, "audio/wav")},
            )
        assert r_imp.status_code == 200, r_imp.text
        rec = r_imp.json()
        assert rec["status"] == "ready"
        rec_id = rec["id"]

        r_split1 = client.post(
            f"/api/recordings/{rec_id}/split",
            json={"split_ms": 21500, "smart_snap": True, "keep_original": True},
        )
        assert r_split1.status_code == 200, r_split1.text
        split1 = r_split1.json()
        part1 = split1["part1"]
        part2 = split1["part2"]
        assert part1["title"] == "split_1: Morning Notes"
        assert part2["title"] == "split_2: Morning Notes"

        r_split2 = client.post(
            f"/api/recordings/{part1['id']}/split",
            json={"split_ms": 10000, "smart_snap": True, "keep_original": True},
        )
        assert r_split2.status_code == 200, r_split2.text
        split2 = r_split2.json()
        part3 = split2["part1"]
        part4 = split2["part2"]
        assert part3["title"] == "split_3: Morning Notes"
        assert part4["title"] == "split_4: Morning Notes"


def test_delete_prunes_orphan_files_but_preserves_shared_assets(tmp_path: Path) -> None:
    app = create_app(Settings(data_dir=tmp_path, auto_discard_audio=False))
    with TestClient(app) as client:
        with PHRASE1_WAV.open("rb") as fh:
            r_imp = client.post(
                "/api/recordings/import",
                params={"sync": "true"},
                data={"title": "Delete Me", "engine": "earlybird"},
                files={"file": ("phrase1_16k.wav", fh, "audio/wav")},
            )
        assert r_imp.status_code == 200, r_imp.text
        rec = r_imp.json()
        rec_id = rec["id"]

        wav_path = Path(rec["audio_asset"]["file_path"])
        r_spec = client.get(f"/api/recordings/{rec_id}/spectrogram")
        assert r_spec.status_code == 200, r_spec.text
        spec_path_str = r_spec.json().get("spec_path")
        assert spec_path_str, f"Expected spec_path in spectrogram metadata: {r_spec.json()}"
        spec_path = Path(spec_path_str)

        assert wav_path.is_file(), f"Expected WAV file on disk: {wav_path}"
        assert spec_path.is_file(), f"Expected spectrogram file on disk: {spec_path}"

        r_del = client.delete(f"/api/recordings/{rec_id}")
        assert r_del.status_code == 200, r_del.text
        assert r_del.json()["deleted"] is True

        r_get = client.get(f"/api/recordings/{rec_id}")
        assert r_get.status_code == 404

        assert not wav_path.exists(), f"Orphan WAV was not deleted: {wav_path}"
        assert not spec_path.exists(), f"Orphan spec was not deleted: {spec_path}"


def test_model_discovery_endpoints_google_and_ollama(tmp_path: Path) -> None:
    app = create_app(Settings(data_dir=tmp_path))
    with TestClient(app) as client:
        r_google = client.get("/api/models/google")
        assert r_google.status_code == 200, r_google.text
        google_data = r_google.json()
        assert google_data["available"] is True, google_data
        google_ids = [m["id"] for m in google_data["models"]]
        assert "gemini-helium-low" in google_ids, f"Missing gemini-helium-low in {google_ids}"

        r_ollama = client.get("/api/models/ollama")
        assert r_ollama.status_code == 200, r_ollama.text
        ollama_data = r_ollama.json()
        assert ollama_data["running"] is True, ollama_data
        ollama_ids = [m["id"] for m in ollama_data["models"]]
        assert len(ollama_ids) >= 1, ollama_data
        assert "nemotron-3.5-bolt:e4b" in ollama_ids, (
            f"Missing nemotron-3.5-bolt:e4b in {ollama_ids}"
        )

        r_prompt = client.get("/api/refinement/prompt")
        assert r_prompt.status_code == 200, r_prompt.text
        prompt_data = r_prompt.json()
        assert prompt_data["prompt_version"] == "cleanup_v2"
        summary = prompt_data["summary"]
        assert "Structure, reformat, and refine" in summary
        assert "filler words" in summary
        assert "last resort" in summary

        r_settings = client.get("/api/settings")
        assert r_settings.status_code == 200, r_settings.text
        settings_data = r_settings.json()
        assert "polish_prompt_summary" in settings_data
        assert settings_data["polish_prompt_summary"] == summary

        print(
            f"[model_discovery] google_models={google_ids} "
            f"ollama_source={ollama_data['source']} ollama_models={ollama_ids}"
        )


def test_filler_word_removal_retention_guardrail() -> None:
    raw_segments = [
        SegmentInput(
            id="seg-1",
            text="Uh today I want to um record a quick note hmm erm ah about local audio editing.",
        )
    ]
    refined_map = {
        "seg-1": "Today I want to record a quick note about local audio editing."
    }
    score, flagged = compute_retention_score(raw_segments, refined_map)
    assert score == 1.0
    assert flagged == []


def test_parallel_back_to_back_transcription_queue(tmp_path: Path) -> None:
    app = create_app(Settings(data_dir=tmp_path))
    with TestClient(app) as client:
        with MEANDERING_WAV.open("rb") as fh1:
            r_imp1 = client.post(
                "/api/recordings/import",
                params={"engine": "earlybird", "sync": "false"},
                data={"title": "Batch Note 1"},
                files={"file": ("meandering_sample.wav", fh1, "audio/wav")},
            )
        with MEANDERING_WAV.open("rb") as fh2:
            r_imp2 = client.post(
                "/api/recordings/import",
                params={"engine": "earlybird", "sync": "false"},
                data={"title": "Batch Note 2"},
                files={"file": ("meandering_sample.wav", fh2, "audio/wav")},
            )

        assert r_imp1.status_code == 200, r_imp1.text
        assert r_imp2.status_code == 200, r_imp2.text
        id1 = r_imp1.json()["id"]
        id2 = r_imp2.json()["id"]
        target_ids = {id1, id2}

        deadline = time.monotonic() + 60.0
        statuses: dict[str, str] = {}
        while time.monotonic() < deadline:
            r_list = client.get("/api/recordings")
            assert r_list.status_code == 200, r_list.text
            by_id = {item["id"]: item for item in r_list.json()["recordings"]}
            statuses = {rid: by_id[rid]["status"] for rid in target_ids if rid in by_id}
            if any(st == "failed" for st in statuses.values()):
                break
            if len(statuses) == 2 and all(st == "ready" for st in statuses.values()):
                break
            time.sleep(0.25)

        assert statuses == {id1: "ready", id2: "ready"}, (
            f"Timed out or failed waiting for batch transcriptions: {statuses}"
        )

        for rid, expected_title in ((id1, "Batch Note 1"), (id2, "Batch Note 2")):
            r_detail = client.get(f"/api/recordings/{rid}")
            assert r_detail.status_code == 200, r_detail.text
            detail = r_detail.json()
            assert detail["title"] == expected_title
            assert detail["status"] == "ready"
            assert len(detail["segments"]) == 3, (
                f"Expected 3 segments for {expected_title}, got {len(detail['segments'])}"
            )
            text_lower = detail["raw_text"].lower()
            for kw in ("neural", "wander", "spectrogram"):
                assert kw in text_lower, f"Missing {kw!r} in {detail['raw_text']!r}"


def test_real_google_and_real_ollama_polish_with_fillers(tmp_path: Path) -> None:
    filler_text = (
        "uh   today  i want to um  record a quick note about neural speech recognition   "
        "and hmm local audio editing"
    )
    expected_keywords = ("neural", "speech", "recognition", "local", "audio", "editing")

    app = create_app(Settings(data_dir=tmp_path))
    with TestClient(app) as client:
        with PHRASE1_WAV.open("rb") as fh:
            r_imp = client.post(
                "/api/recordings/import",
                params={"engine": "earlybird", "sync": "true"},
                data={"title": "Filler Polish Test"},
                files={"file": ("phrase1_16k.wav", fh, "audio/wav")},
            )
        assert r_imp.status_code == 200, r_imp.text
        rec = r_imp.json()
        assert rec["status"] == "ready"
        rec_id = rec["id"]
        assert len(rec["segments"]) >= 1
        target_seg_id = rec["segments"][0]["id"]

        # Inject messy filler-heavy text via manual-edit.
        r_edit1 = client.post(
            f"/api/recordings/{rec_id}/manual-edit",
            json={"segment_edits": {target_seg_id: filler_text}},
        )
        assert r_edit1.status_code == 200, r_edit1.text

        # Test 1: REAL Google agy (gemini-helium-low).
        t0_google = time.perf_counter()
        r_google = client.post(
            f"/api/recordings/{rec_id}/refine",
            json={"provider": "google_agy"},
        )
        google_latency_s = time.perf_counter() - t0_google
        assert r_google.status_code == 200, r_google.text
        google_rec = r_google.json()
        google_rev = google_rec["active_revision"]
        assert google_rev is not None
        assert google_rev["provider"] == "google_agy"
        assert google_rev["retention_score"] >= 0.85

        google_cleaned = google_rec["active_text"]
        print(
            f"[google_agy_filler_polish] model={google_rev.get('model_name')} "
            f"latency_s={google_latency_s:.2f} "
            f"retention={google_rev['retention_score']:.4f} "
            f"flagged={google_rev.get('flagged_segment_ids')} "
            f"cleaned={google_cleaned!r}"
        )
        assert not _FILLER_RE.search(google_cleaned), (
            f"Standalone filler remained in Google output: {google_cleaned!r}"
        )
        google_lower = google_cleaned.lower()
        for kw in expected_keywords:
            assert kw in google_lower, f"Missing {kw!r} in Google output: {google_cleaned!r}"

        # Re-apply the exact same filler-heavy manual-edit for Ollama.
        r_edit2 = client.post(
            f"/api/recordings/{rec_id}/manual-edit",
            json={"segment_edits": {target_seg_id: filler_text}},
        )
        assert r_edit2.status_code == 200, r_edit2.text

        # Test 2: REAL Local Ollama (nemotron-3.5-bolt:e4b).
        r_patch = client.patch(
            "/api/settings",
            json={"local_llm_model": "nemotron-3.5-bolt:e4b"},
        )
        assert r_patch.status_code == 200, r_patch.text

        t0_ollama = time.perf_counter()
        r_ollama = client.post(
            f"/api/recordings/{rec_id}/refine",
            json={"provider": "local_llm"},
        )
        ollama_latency_s = time.perf_counter() - t0_ollama
        assert r_ollama.status_code == 200, r_ollama.text
        ollama_rec = r_ollama.json()
        ollama_rev = ollama_rec["active_revision"]
        assert ollama_rev is not None
        assert ollama_rev["provider"] == "local_llm"
        assert ollama_rev["model_name"] == "nemotron-3.5-bolt:e4b"
        assert ollama_rev["retention_score"] >= 0.85

        ollama_cleaned = ollama_rec["active_text"]
        print(
            f"[ollama_filler_polish] model={ollama_rev.get('model_name')} "
            f"latency_s={ollama_latency_s:.2f} "
            f"retention={ollama_rev['retention_score']:.4f} "
            f"flagged={ollama_rev.get('flagged_segment_ids')} "
            f"cleaned={ollama_cleaned!r}"
        )
        assert not _FILLER_RE.search(ollama_cleaned), (
            f"Standalone filler remained in Ollama output: {ollama_cleaned!r}"
        )
        ollama_lower = ollama_cleaned.lower()
        for kw in expected_keywords:
            assert kw in ollama_lower, f"Missing {kw!r} in Ollama output: {ollama_cleaned!r}"
