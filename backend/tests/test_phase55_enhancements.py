"""Phase 5.5 tests covering new settings persistence/validation and pause/resume endpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from backend.app.config import Settings
from backend.app.main import create_app

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
PHRASE1_WAV = FIXTURES_DIR / "phrase1_16k.wav"


class _FakeRecorder:
    """Minimal headless recorder stub satisfying OpenPlaudService pause/resume contract."""

    def __init__(self, initial_elapsed_ms: int = 1234) -> None:
        self._is_paused = False
        self._elapsed_ms = initial_elapsed_ms

    @property
    def is_paused(self) -> bool:
        return self._is_paused

    @property
    def elapsed_ms(self) -> int:
        return self._elapsed_ms

    def pause(self) -> None:
        self._is_paused = True

    def resume(self) -> None:
        self._is_paused = False

    def stop(self) -> dict[str, Any]:
        return {}


def test_phase55_settings_defaults_validation_and_persistence(tmp_path: Path) -> None:
    app = create_app(Settings(data_dir=tmp_path, _env_file=None))
    with TestClient(app) as client:
        r_get = client.get("/api/settings")
        assert r_get.status_code == 200, r_get.text
        data = r_get.json()
        assert data["auto_chunk_seconds"] == 480
        assert data["rolling_buffer_enabled"] is False
        assert data["hybrid_uncertainty_routing"] is True

        r_invalid = client.patch("/api/settings", json={"auto_chunk_seconds": -1})
        assert r_invalid.status_code == 422, r_invalid.text

        r_patch = client.patch(
            "/api/settings",
            json={
                "auto_chunk_seconds": 300,
                "rolling_buffer_enabled": True,
                "hybrid_uncertainty_routing": False,
            },
        )
        assert r_patch.status_code == 200, r_patch.text
        patched = r_patch.json()
        assert patched["auto_chunk_seconds"] == 300
        assert patched["rolling_buffer_enabled"] is True
        assert patched["hybrid_uncertainty_routing"] is False

    # Re-create app with the same isolated data_dir to verify persistence.
    app_reloaded = create_app(Settings(data_dir=tmp_path, _env_file=None))
    with TestClient(app_reloaded) as client:
        r_after = client.get("/api/settings")
        assert r_after.status_code == 200, r_after.text
        persisted = r_after.json()
        assert persisted["auto_chunk_seconds"] == 300
        assert persisted["rolling_buffer_enabled"] is True
        assert persisted["hybrid_uncertainty_routing"] is False


def test_phase55_pause_and_resume_endpoints(tmp_path: Path) -> None:
    app = create_app(Settings(data_dir=tmp_path, _env_file=None))
    with TestClient(app) as client:
        # Unknown recording ID -> 404.
        assert client.post("/api/recordings/does-not-exist/pause").status_code == 404
        assert client.post("/api/recordings/does-not-exist/resume").status_code == 404

        # Non-recording (ready) recording -> 400.
        with PHRASE1_WAV.open("rb") as fh:
            r_import = client.post(
                "/api/recordings/import",
                params={"engine": "earlybird", "sync": "true"},
                data={"title": "Ready Note"},
                files={"file": (PHRASE1_WAV.name, fh, "audio/wav")},
            )
        assert r_import.status_code == 200, r_import.text
        ready_id = r_import.json()["id"]
        assert client.post(f"/api/recordings/{ready_id}/pause").status_code == 400
        assert client.post(f"/api/recordings/{ready_id}/resume").status_code == 400

        # Recording DB row without an attached active recorder -> 400.
        detached = app.state.service.repo.create_recording(
            title="Detached Session",
            transcription_engine="earlybird",
            status="recording",
        )
        assert client.post(f"/api/recordings/{detached['id']}/pause").status_code == 400
        assert client.post(f"/api/recordings/{detached['id']}/resume").status_code == 400

        # Attached fake recorder -> 200 with {id, is_paused, elapsed_ms}.
        active = app.state.service.repo.create_recording(
            title="Live Session",
            transcription_engine="earlybird",
            status="recording",
        )
        active_id = active["id"]
        fake_recorder = _FakeRecorder(initial_elapsed_ms=2500)
        with app.state.service._lock:
            app.state.service._recorders[active_id] = fake_recorder

        r_pause = client.post(f"/api/recordings/{active_id}/pause")
        assert r_pause.status_code == 200, r_pause.text
        assert r_pause.json() == {
            "id": active_id,
            "is_paused": True,
            "elapsed_ms": 2500,
        }

        r_resume = client.post(f"/api/recordings/{active_id}/resume")
        assert r_resume.status_code == 200, r_resume.text
        assert r_resume.json() == {
            "id": active_id,
            "is_paused": False,
            "elapsed_ms": 2500,
        }
