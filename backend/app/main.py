"""FastAPI application factory and REST/WebSocket routes for OpenPlaud."""

from __future__ import annotations

import shutil
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import (
    FastAPI,
    File,
    Form,
    HTTPException,
    Query,
    Response,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.app.config import Settings
from backend.app.db.repository import _UNSET
from backend.app.schemas import (
    DevicesResponse,
    EmailExportRequest,
    EmailExportResponse,
    GoogleAuthStatusResponse,
    GoogleModelsResponse,
    HealthResponse,
    ManualEditRequest,
    OllamaModelsResponse,
    PauseResumeResponse,
    RecordingsListResponse,
    RefinementPromptResponse,
    RefineRequest,
    RefreshStatesResponse,
    RetranscribeRequest,
    SettingsResponse,
    SettingsUpdateRequest,
    SpectrogramMetaResponse,
    SplitRequest,
    SplitResponse,
    StartRecordingRequest,
    StitchRequest,
    UpdateRecordingRequest,
)
from backend.app.services import OpenPlaudService


def _handle_service_error(exc: Exception) -> HTTPException:
    if isinstance(exc, KeyError):
        return HTTPException(status_code=404, detail=str(exc))
    if isinstance(exc, ValueError):
        return HTTPException(status_code=400, detail=str(exc))
    if isinstance(exc, NotImplementedError):
        return HTTPException(status_code=501, detail=str(exc))
    return HTTPException(status_code=500, detail=str(exc))


def create_app(settings: Settings | None = None) -> FastAPI:
    service = OpenPlaudService(settings=settings)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        service.settings.ensure_dirs()
        service.repo.init_db()
        yield
        service.shutdown()

    application = FastAPI(title="OpenPlaud API", version="0.1.0", lifespan=lifespan)
    application.state.service = service

    application.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=[
            "X-Sample-Rate",
            "X-Hop-Length",
            "X-N-Mels",
            "X-N-Frames",
            "X-Duration-Ms",
            "X-Frame-Ms",
            "Content-Disposition",
        ],
    )

    @application.get("/api/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(status="ok", version="0.1.0")

    @application.get("/api/devices", response_model=DevicesResponse)
    def list_devices() -> DevicesResponse:
        return DevicesResponse(devices=service.list_devices())

    @application.get("/api/settings", response_model=SettingsResponse)
    def get_settings_endpoint() -> dict[str, Any]:
        return service.get_settings_dict()

    @application.patch("/api/settings", response_model=SettingsResponse)
    def update_settings_endpoint(body: SettingsUpdateRequest) -> dict[str, Any]:
        updates = {k: getattr(body, k) for k in body.model_fields_set}
        try:
            return service.update_settings(updates)
        except Exception as exc:
            raise _handle_service_error(exc) from exc

    @application.get("/api/auth/google/status", response_model=GoogleAuthStatusResponse)
    def google_auth_status() -> dict[str, Any]:
        return service.get_google_auth_status()

    @application.get("/api/models/google", response_model=GoogleModelsResponse)
    def list_google_models_endpoint() -> dict[str, Any]:
        return service.get_google_models()

    @application.get("/api/models/ollama", response_model=OllamaModelsResponse)
    def list_ollama_models_endpoint() -> dict[str, Any]:
        return service.get_ollama_models()

    @application.get("/api/refinement/prompt", response_model=RefinementPromptResponse)
    def get_refinement_prompt_endpoint() -> dict[str, Any]:
        return service.get_refinement_prompt()

    @application.post("/api/recordings/start")
    def start_recording(body: StartRecordingRequest | None = None) -> dict[str, Any]:
        req = body or StartRecordingRequest()
        try:
            return service.start_recording(
                title=req.title,
                engine=req.engine,
                device_index=req.device_index,
            )
        except Exception as exc:
            raise _handle_service_error(exc) from exc

    @application.post("/api/recordings/{recording_id}/pause", response_model=PauseResumeResponse)
    def pause_recording(recording_id: str) -> dict[str, Any]:
        try:
            return service.pause_recording(recording_id)
        except Exception as exc:
            raise _handle_service_error(exc) from exc

    @application.post("/api/recordings/{recording_id}/resume", response_model=PauseResumeResponse)
    def resume_recording(recording_id: str) -> dict[str, Any]:
        try:
            return service.resume_recording(recording_id)
        except Exception as exc:
            raise _handle_service_error(exc) from exc

    @application.post("/api/recordings/{recording_id}/stop")
    def stop_recording(
        recording_id: str,
        sync: bool = Query(default=False),
    ) -> dict[str, Any]:
        try:
            return service.stop_recording(recording_id, run_sync=sync)
        except Exception as exc:
            raise _handle_service_error(exc) from exc

    @application.post("/api/recordings/import")
    def import_recording(
        file: UploadFile = File(...),
        title: str | None = Form(default=None),
        engine: str | None = Form(default=None),
        title_q: str | None = Query(default=None, alias="title"),
        engine_q: str | None = Query(default=None, alias="engine"),
        sync: bool = Query(default=False),
    ) -> dict[str, Any]:
        assert service.settings.tmp_dir is not None
        service.settings.tmp_dir.mkdir(parents=True, exist_ok=True)
        suffix = Path(file.filename or "").suffix or ".bin"
        tmp_path = service.settings.tmp_dir / f"upload_{uuid.uuid4()}{suffix}"
        resolved_title = title if title is not None else title_q
        if resolved_title is None and file.filename:
            resolved_title = Path(file.filename).stem
        resolved_engine = engine if engine is not None else engine_q

        try:
            with tmp_path.open("wb") as out_fh:
                shutil.copyfileobj(file.file, out_fh)
            return service.import_recording(
                src_path=tmp_path,
                title=resolved_title,
                engine=resolved_engine,
                run_sync=sync,
            )
        except Exception as exc:
            raise _handle_service_error(exc) from exc
        finally:
            try:
                file.file.close()
            except Exception:
                pass
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass

    @application.post("/api/recordings/stitch")
    def stitch_recordings(body: StitchRequest) -> dict[str, Any]:
        try:
            return service.stitch_recordings(
                recording_ids=body.recording_ids,
                title=body.title,
                trim_dead_air=body.trim_dead_air,
                pause_gap_ms=body.pause_gap_ms,
                fade_ms=body.fade_ms,
                normalize_loudness=body.normalize_loudness,
            )
        except Exception as exc:
            raise _handle_service_error(exc) from exc

    @application.post("/api/recordings/refresh-states", response_model=RefreshStatesResponse)
    def refresh_recording_states() -> dict[str, Any]:
        try:
            return service.refresh_recording_states()
        except Exception as exc:
            raise _handle_service_error(exc) from exc

    @application.post("/api/recordings/{recording_id}/retranscribe")
    def retranscribe_recording(
        recording_id: str,
        body: RetranscribeRequest | None = None,
        sync: bool = Query(default=False),
    ) -> dict[str, Any]:
        req = body or RetranscribeRequest()
        try:
            return service.retranscribe_recording(
                recording_id=recording_id,
                engine=req.engine,
                run_sync=sync,
            )
        except Exception as exc:
            raise _handle_service_error(exc) from exc

    @application.get("/api/recordings", response_model=RecordingsListResponse)
    def list_recordings(
        q: str | None = Query(default=None),
        include_archived: bool = Query(default=False),
    ) -> RecordingsListResponse:
        return RecordingsListResponse(
            recordings=service.list_recordings(query=q, include_archived=include_archived)
        )

    @application.get("/api/recordings/{recording_id}")
    def get_recording(recording_id: str) -> dict[str, Any]:
        try:
            return service.get_recording_detail(recording_id)
        except Exception as exc:
            raise _handle_service_error(exc) from exc

    @application.patch("/api/recordings/{recording_id}")
    def update_recording(
        recording_id: str,
        body: UpdateRecordingRequest,
    ) -> dict[str, Any]:
        fields = body.model_fields_set
        kwargs: dict[str, Any] = {
            "title": body.title if "title" in fields else _UNSET,
            "archived": body.archived if "archived" in fields else _UNSET,
            "active_revision_id": (
                body.active_revision_id if "active_revision_id" in fields else _UNSET
            ),
        }
        try:
            return service.update_recording(recording_id, **kwargs)
        except Exception as exc:
            raise _handle_service_error(exc) from exc

    @application.delete("/api/recordings/{recording_id}")
    def delete_recording(recording_id: str) -> dict[str, Any]:
        try:
            service.delete_recording(recording_id)
            return {"deleted": True, "id": recording_id}
        except Exception as exc:
            raise _handle_service_error(exc) from exc

    @application.get("/api/recordings/{recording_id}/audio")
    def get_recording_audio(recording_id: str) -> FileResponse:
        try:
            wav_path = service.get_recording_audio_path(recording_id)
        except Exception as exc:
            raise _handle_service_error(exc) from exc
        return FileResponse(path=str(wav_path), media_type="audio/wav", filename=wav_path.name)

    @application.get(
        "/api/recordings/{recording_id}/spectrogram",
        response_model=SpectrogramMetaResponse,
    )
    def get_spectrogram_meta(recording_id: str) -> dict[str, Any]:
        try:
            return service.get_spectrogram_info(recording_id)
        except Exception as exc:
            raise _handle_service_error(exc) from exc

    @application.get("/api/recordings/{recording_id}/spectrogram/binary")
    def get_spectrogram_binary(recording_id: str) -> Response:
        try:
            meta, raw_bytes = service.get_spectrogram_binary(recording_id)
        except Exception as exc:
            raise _handle_service_error(exc) from exc
        headers = {
            "X-Sample-Rate": str(meta["sample_rate"]),
            "X-Hop-Length": str(meta["hop_length"]),
            "X-N-Mels": str(meta["n_mels"]),
            "X-N-Frames": str(meta["n_frames"]),
            "X-Duration-Ms": str(meta["duration_ms"]),
            "X-Frame-Ms": f"{meta['frame_ms']:.4f}",
        }
        return Response(
            content=raw_bytes,
            media_type="application/octet-stream",
            headers=headers,
        )

    @application.post("/api/recordings/{recording_id}/manual-edit")
    def manual_edit(recording_id: str, body: ManualEditRequest) -> dict[str, Any]:
        try:
            return service.apply_manual_edit(recording_id, body.segment_edits)
        except Exception as exc:
            raise _handle_service_error(exc) from exc

    @application.post("/api/recordings/{recording_id}/refine")
    def refine_recording(recording_id: str, body: RefineRequest | None = None) -> dict[str, Any]:
        req = body or RefineRequest()
        try:
            return service.refine_recording(recording_id, provider_name=req.provider)
        except Exception as exc:
            raise _handle_service_error(exc) from exc

    @application.get("/api/recordings/{recording_id}/export/txt")
    def export_recording_txt(
        recording_id: str,
        version: Literal["active", "raw"] = Query(default="active"),
        include_timestamps: bool = Query(default=False),
    ) -> Response:
        try:
            filename, text = service.export_recording_plaintext(
                recording_id,
                version=version,
                include_timestamps=include_timestamps,
            )
        except Exception as exc:
            raise _handle_service_error(exc) from exc
        return Response(
            content=text,
            media_type="text/plain; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    @application.post(
        "/api/recordings/{recording_id}/export/email",
        response_model=EmailExportResponse,
    )
    def export_recording_email(
        recording_id: str,
        body: EmailExportRequest | None = None,
    ) -> dict[str, Any]:
        req = body or EmailExportRequest()
        try:
            return service.email_recording_plaintext(
                recording_id,
                to_email=req.to_email,
                subject=req.subject,
                version=req.version,
                include_timestamps=req.include_timestamps,
                attach_txt=req.attach_txt,
            )
        except Exception as exc:
            raise _handle_service_error(exc) from exc

    @application.post("/api/recordings/{recording_id}/split", response_model=SplitResponse)
    def split_recording(recording_id: str, body: SplitRequest) -> dict[str, Any]:
        try:
            return service.split_recording(
                recording_id=recording_id,
                split_ms=body.split_ms,
                smart_snap=body.smart_snap,
                keep_original=body.keep_original,
            )
        except Exception as exc:
            raise _handle_service_error(exc) from exc

    @application.websocket("/ws/events")
    async def global_events_ws(websocket: WebSocket) -> None:
        await websocket.accept()
        sub = service.event_hub.subscribe_global()
        _loop, queue = sub
        try:
            while True:
                event = await queue.get()
                await websocket.send_json(event)
        except WebSocketDisconnect:
            pass
        finally:
            service.event_hub.unsubscribe_global(sub)

    @application.websocket("/ws/recordings/{recording_id}")
    async def recording_ws(websocket: WebSocket, recording_id: str) -> None:
        await websocket.accept()
        sub = service.event_hub.subscribe(recording_id)
        _loop, queue = sub
        try:
            while True:
                event = await queue.get()
                await websocket.send_json(event)
        except WebSocketDisconnect:
            pass
        finally:
            service.event_hub.unsubscribe(recording_id, sub)

    dist_dir = service.settings.workspace_root / "frontend" / "dist"
    index_html = dist_dir / "index.html"
    if index_html.is_file():
        assets_dir = dist_dir / "assets"
        if assets_dir.is_dir():
            application.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

        resolved_dist = dist_dir.resolve()

        @application.get("/{full_path:path}")
        def serve_spa(full_path: str) -> FileResponse:
            if (
                full_path == "api"
                or full_path.startswith("api/")
                or full_path == "ws"
                or full_path.startswith("ws/")
            ):
                raise HTTPException(status_code=404, detail="Not found")
            if full_path:
                candidate = (resolved_dist / full_path).resolve()
                if (
                    candidate.is_relative_to(resolved_dist)
                    and candidate != resolved_dist
                    and candidate.is_file()
                ):
                    return FileResponse(path=str(candidate))
            return FileResponse(path=str(index_html))

    return application


app = create_app()
