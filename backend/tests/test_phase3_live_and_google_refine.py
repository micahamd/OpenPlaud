"""Phase 3 tests covering settings persistence, live Earlybird streaming, local LLM, and Google agy refine."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from backend.app.asr.earlybird_engine import EarlybirdASREngine
from backend.app.audio.dsp import read_canonical_wav
from backend.app.audio.live_stream import LiveEarlybirdSession
from backend.app.config import Settings
from backend.app.main import create_app
from backend.app.refinement.base import SegmentInput
from backend.app.refinement.local_llm_provider import (
    LocalLlmRefinementProvider,
    _strip_thinking_tags,
)

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
MEANDERING_WAV = FIXTURES_DIR / "meandering_sample.wav"


def test_settings_phase3_persistence(tmp_path: Path) -> None:
    app = create_app(Settings(data_dir=tmp_path))
    with TestClient(app) as client:
        r_get = client.get("/api/settings")
        assert r_get.status_code == 200, r_get.text
        defaults = r_get.json()
        assert defaults["default_refinement_provider"] == "google_agy"
        assert defaults["live_transcription_enabled"] is True
        assert defaults["local_llm_base_url"] == "http://127.0.0.1:11434"
        assert defaults["local_llm_model"] is None
        assert defaults["local_llm_thinking_enabled"] is False

        r_patch = client.patch(
            "/api/settings",
            json={
                "default_refinement_provider": "stub",
                "live_transcription_enabled": False,
                "local_llm_base_url": "http://127.0.0.1:1234",
                "local_llm_model": "llama3.2:3b",
                "local_llm_thinking_enabled": True,
            },
        )
        assert r_patch.status_code == 200, r_patch.text
        patched = r_patch.json()
        assert patched["default_refinement_provider"] == "stub"
        assert patched["live_transcription_enabled"] is False
        assert patched["local_llm_base_url"] == "http://127.0.0.1:1234"
        assert patched["local_llm_model"] == "llama3.2:3b"
        assert patched["local_llm_thinking_enabled"] is True

        r_check = client.get("/api/settings")
        assert r_check.status_code == 200
        checked = r_check.json()
        assert checked["default_refinement_provider"] == "stub"
        assert checked["live_transcription_enabled"] is False
        assert checked["local_llm_base_url"] == "http://127.0.0.1:1234"
        assert checked["local_llm_model"] == "llama3.2:3b"
        assert checked["local_llm_thinking_enabled"] is True

    # Verify persistence across a fresh app instance pointing at the same data_dir.
    app2 = create_app(Settings(data_dir=tmp_path))
    with TestClient(app2) as client2:
        r_reload = client2.get("/api/settings")
        assert r_reload.status_code == 200, r_reload.text
        reloaded = r_reload.json()
        assert reloaded["default_refinement_provider"] == "stub"
        assert reloaded["live_transcription_enabled"] is False
        assert reloaded["local_llm_base_url"] == "http://127.0.0.1:1234"
        assert reloaded["local_llm_model"] == "llama3.2:3b"
        assert reloaded["local_llm_thinking_enabled"] is True
        assert app2.state.service.local_llm_refiner.thinking_enabled is True

        # Explicit null clears local_llm_model cleanly back to None.
        r_clear = client2.patch("/api/settings", json={"local_llm_model": None})
        assert r_clear.status_code == 200, r_clear.text
        assert r_clear.json()["local_llm_model"] is None

        r_after_clear = client2.get("/api/settings")
        assert r_after_clear.status_code == 200
        assert r_after_clear.json()["local_llm_model"] is None


def test_live_earlybird_session_streaming_meandering_sample() -> None:
    samples, sr = read_canonical_wav(MEANDERING_WAV, dtype="float32")
    assert sr == 16000
    assert samples.size > 0

    engine = EarlybirdASREngine()
    engine.get_model()

    events: list[dict[str, Any]] = []
    session = LiveEarlybirdSession(
        engine,
        on_update=events.append,
        pause_finalize_ms=1200,
        min_emit_interval_s=0.05,
    )
    session.start()

    chunk_size = 512  # 32 ms at 16 kHz
    try:
        for start in range(0, int(samples.size), chunk_size):
            # Yield briefly when queue approaches capacity so zero chunks are dropped.
            while session._queue.qsize() >= 200:
                time.sleep(0.01)
            session.push_pcm(samples[start : start + chunk_size])

        # Wait for the consumer thread to process all queued frames before stop().
        drain_deadline = time.monotonic() + 60.0
        while not session._queue.empty() and time.monotonic() < drain_deadline:
            time.sleep(0.02)
    finally:
        session.stop(timeout_s=10.0)

    assert not session.is_alive

    partial_events = [e for e in events if e.get("type") == "live_partial"]
    committed = session.committed
    combined_lower = " ".join(committed).lower()

    print(
        f"[live_earlybird] events={len(partial_events)} "
        f"committed_count={len(committed)} committed={committed!r}"
    )

    assert len(partial_events) > 1
    assert len(committed) >= 3
    for keyword in ("neural", "recognition", "wander", "spectrogram"):
        assert keyword in combined_lower, f"Missing {keyword!r} in {combined_lower!r}"


def test_local_llm_provider_unconfigured_and_mocked(monkeypatch: pytest.MonkeyPatch) -> None:
    unconfigured = LocalLlmRefinementProvider(model=None)
    with pytest.raises(ValueError):
        unconfigured.refine([SegmentInput(id="seg-1", text="Hello world.")])

    captured: dict[str, Any] = {}

    class _FakeResponse:
        status_code = 200
        text = ""

        def __init__(self, payload: dict[str, Any]) -> None:
            self._payload = payload

        def json(self) -> dict[str, Any]:
            return self._payload

    def _fake_post(url: str, *, json: dict[str, Any], timeout: float) -> _FakeResponse:
        captured["url"] = url
        captured["json"] = json
        captured["timeout"] = timeout
        fenced_content = (
            "```json\n"
            + '{"segments": [{"id": "seg-1", "text": "Hello world, neural speech."}]}\n'
            + "```"
        )
        return _FakeResponse(
            {
                "choices": [
                    {
                        "message": {
                            "content": fenced_content,
                        }
                    }
                ]
            }
        )

    monkeypatch.setattr(httpx, "post", _fake_post)

    provider = LocalLlmRefinementProvider(
        base_url="http://127.0.0.1:11434",
        model="llama3.2:3b",
    )
    segments = [
        SegmentInput(id="seg-1", text="the hello world neural speech"),
        SegmentInput(id="seg-2", text="Keep this second segment intact."),
    ]
    result = provider.refine(segments)

    assert captured["url"] == "http://127.0.0.1:11434/v1/chat/completions"
    assert captured["json"]["model"] == "llama3.2:3b"
    assert result.provider == "local_llm"
    assert result.model_name == "llama3.2:3b"
    assert result.segment_map["seg-1"] == "Hello world, neural speech."
    assert result.segment_map["seg-2"] == "Keep this second segment intact."
    assert result.retention_score == 1.0
    assert result.flagged_segment_ids == []


def test_primary_workflow_earlybird_transcribe_then_google_agy_polish(tmp_path: Path) -> None:
    app = create_app(Settings(data_dir=tmp_path))
    with TestClient(app) as client:
        with MEANDERING_WAV.open("rb") as fh:
            r_imp = client.post(
                "/api/recordings/import",
                params={"sync": "true"},
                data={"title": "Primary Workflow Meandering", "engine": "earlybird"},
                files={"file": ("meandering_sample.wav", fh, "audio/wav")},
            )
        assert r_imp.status_code == 200, r_imp.text
        rec = r_imp.json()
        rec_id = rec["id"]
        assert rec["status"] == "ready"
        assert rec["transcription_engine"] == "earlybird"
        assert len(rec["segments"]) == 3

        orig_raw_text = rec["raw_text"]
        orig_seg_raw = {seg["id"]: seg["raw_text"] for seg in rec["segments"]}
        assert len(orig_seg_raw) == 3

        r_ref = client.post(
            f"/api/recordings/{rec_id}/refine",
            json={"provider": "google_agy"},
        )
        assert r_ref.status_code == 200, r_ref.text
        refined = r_ref.json()
        active_rev = refined["active_revision"]
        assert active_rev is not None
        assert active_rev["provider"] == "google_agy"
        assert active_rev["retention_score"] >= 0.85

        seg_map = active_rev["segment_map"]
        for seg_id in orig_seg_raw:
            assert seg_id in seg_map, f"Missing segment id {seg_id!r} in segment_map"

        assert refined["raw_text"] == orig_raw_text
        for seg in refined["segments"]:
            assert seg["raw_text"] == orig_seg_raw[seg["id"]]

        active_lower = refined["active_text"].lower()
        for keyword in ("neural", "speech", "recognition", "wander", "spectrogram"):
            assert keyword in active_lower, f"Missing {keyword!r} in {refined['active_text']!r}"

        print(
            f"[google_agy_refine] retention={active_rev['retention_score']:.4f} "
            f"model={active_rev.get('model_name')} "
            f"flagged={active_rev.get('flagged_segment_ids')} "
            f"active_text={refined['active_text']!r}"
        )

        # Split cleanly between utterances and confirm both parts inherit google_agy revision.
        r_split = client.post(
            f"/api/recordings/{rec_id}/split",
            json={"split_ms": 21500, "smart_snap": True, "keep_original": True},
        )
        assert r_split.status_code == 200, r_split.text
        split_data = r_split.json()
        part1 = split_data["part1"]
        part2 = split_data["part2"]
        assert part1["active_revision"]["provider"] == "google_agy"
        assert part2["active_revision"]["provider"] == "google_agy"
        assert len(part1["segments"]) >= 1
        assert len(part2["segments"]) >= 1
        assert len(part1["segments"]) + len(part2["segments"]) == 3


def test_strip_thinking_tags_cases() -> None:
    assert (
        _strip_thinking_tags('<think>reasoning</think>\n{"segments": []}')
        == '{"segments": []}'
    )
    assert (
        _strip_thinking_tags('<THINK>step 1\nstep 2\nstep 3</think>\n\n{"segments": []}')
        == '{"segments": []}'
    )
    assert (
        _strip_thinking_tags('  </THINK>\n{"segments": []}')
        == '{"segments": []}'
    )
    assert _strip_thinking_tags("<think>unclosed reasoning only") == ""
    assert (
        _strip_thinking_tags('{"segments": []}\n<think>trailing unclosed')
        == '{"segments": []}'
    )


def test_local_llm_thinking_payload_and_400_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []

    class _FakeResponse:
        def __init__(self, status_code: int, payload: dict[str, Any] | None = None, text: str = "") -> None:
            self.status_code = status_code
            self._payload = payload or {}
            self.text = text

        def json(self) -> dict[str, Any]:
            return self._payload

    def _fake_post_ok(url: str, *, json: dict[str, Any], timeout: float) -> _FakeResponse:
        calls.append({"url": url, "json": json, "timeout": timeout})
        return _FakeResponse(
            200,
            {
                "choices": [
                    {
                        "message": {
                            "content": '{"segments": [{"id": "seg-1", "text": "Cleaned text."}]}'
                        }
                    }
                ]
            },
        )

    monkeypatch.setattr(httpx, "post", _fake_post_ok)

    default_provider = LocalLlmRefinementProvider(model="qwen3:4b")
    default_provider.refine([SegmentInput(id="seg-1", text="Cleaned text.")])
    assert len(calls) == 1
    assert calls[0]["json"]["temperature"] == 0.15
    assert calls[0]["json"]["top_p"] == 0.90
    assert calls[0]["json"]["think"] is False

    thinking_provider = LocalLlmRefinementProvider(model="qwen3:4b", thinking_enabled=True)
    thinking_provider.refine([SegmentInput(id="seg-1", text="Cleaned text.")])
    assert len(calls) == 2
    assert calls[1]["json"]["temperature"] == 0.15
    assert calls[1]["json"]["top_p"] == 0.90
    assert calls[1]["json"]["think"] is True

    calls.clear()

    def _fake_post_400_then_ok(url: str, *, json: dict[str, Any], timeout: float) -> _FakeResponse:
        calls.append({"url": url, "json": json, "timeout": timeout})
        if len(calls) == 1:
            return _FakeResponse(400, text="unknown field 'think'")
        return _FakeResponse(
            200,
            {
                "choices": [
                    {
                        "message": {
                            "content": (
                                "<think>Check punctuation.\nKeep all words.</think>\n"
                                '{"segments": [{"id": "seg-1", "text": "Hello world."}]}'
                            )
                        }
                    }
                ]
            },
        )

    monkeypatch.setattr(httpx, "post", _fake_post_400_then_ok)

    result = thinking_provider.refine([SegmentInput(id="seg-1", text="hello world")])
    assert len(calls) == 2
    assert calls[0]["json"]["think"] is True
    assert calls[0]["json"]["response_format"]["type"] == "json_schema"
    assert "think" not in calls[1]["json"]
    assert calls[1]["json"]["temperature"] == 0.15
    assert calls[1]["json"]["top_p"] == 0.90
    assert calls[1]["json"]["response_format"] == {"type": "json_object"}
    assert result.segment_map["seg-1"] == "Hello world."


def test_local_llm_thinking_enabled_persists_and_syncs(tmp_path: Path) -> None:
    from backend.app.services import OpenPlaudService

    svc = OpenPlaudService(Settings(data_dir=tmp_path))
    try:
        assert svc.settings.local_llm_thinking_enabled is False
        assert svc.local_llm_refiner.thinking_enabled is False

        updated = svc.update_settings({"local_llm_thinking_enabled": True})
        assert updated["local_llm_thinking_enabled"] is True
        assert svc.settings.local_llm_thinking_enabled is True
        assert svc.local_llm_refiner.thinking_enabled is True
    finally:
        svc.shutdown()

    reloaded_settings = Settings(data_dir=tmp_path)
    reloaded_settings.load_persisted_settings()
    assert reloaded_settings.local_llm_thinking_enabled is True

    svc2 = OpenPlaudService(Settings(data_dir=tmp_path))
    try:
        assert svc2.local_llm_refiner.thinking_enabled is True
        svc2.update_settings({"local_llm_thinking_enabled": False})
        assert svc2.local_llm_refiner.thinking_enabled is False
    finally:
        svc2.shutdown()
