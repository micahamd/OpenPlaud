"""Application orchestration layer for OpenPlaud recording, ASR, editing, split, and stitch."""

from __future__ import annotations

import asyncio
import re
import threading
import uuid
from collections import Counter
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from backend.app.asr.base import SegmentResult
from backend.app.asr.earlybird_engine import EarlybirdASREngine
from backend.app.asr.google_agy_engine import (
    GoogleAgyASREngine,
    check_agy_status,
    list_google_models,
)
from backend.app.audio.dsp import read_canonical_wav, slice_wav_lossless, stitch_wavs_smart
from backend.app.audio.live_stream import LiveEarlybirdSession
from backend.app.audio.recorder import (
    AudioRecorder,
    import_audio_to_canonical_wav,
    list_input_devices,
)
from backend.app.audio.spectrogram import (
    compute_spectrogram,
    load_spectrogram,
    slice_spectrogram_binary,
    stitch_spectrograms_binary,
)
from backend.app.audio.vad import SileroVADSegmenter
from backend.app.config import Settings, get_settings
from backend.app.db.repository import _UNSET, RecordingRepository
from backend.app.export.email_sender import send_transcript_email
from backend.app.export.formatter import format_recording_plaintext, sanitize_export_filename
from backend.app.refinement.base import SegmentInput
from backend.app.refinement.google_agy_provider import GoogleAgyRefinementProvider
from backend.app.refinement.guardrails import compute_retention_score
from backend.app.refinement.local_llm_provider import (
    LocalLlmRefinementProvider,
    list_ollama_models,
)
from backend.app.refinement.prompts import (
    POLISH_PROMPT_SUMMARY,
    PROMPT_VERSION,
    parse_personal_dictionary,
    serialize_personal_dictionary,
)
from backend.app.refinement.stub_provider import DeterministicStubRefinementProvider


class RecordingEventHub:
    """Thread-safe per-recording and global WebSocket event broadcaster."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._subscribers: dict[
            str, set[tuple[asyncio.AbstractEventLoop, asyncio.Queue[dict[str, Any]]]]
        ] = {}
        self._global_subscribers: set[
            tuple[asyncio.AbstractEventLoop, asyncio.Queue[dict[str, Any]]]
        ] = set()

    def subscribe(
        self, recording_id: str
    ) -> tuple[asyncio.AbstractEventLoop, asyncio.Queue[dict[str, Any]]]:
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        sub = (loop, queue)
        with self._lock:
            self._subscribers.setdefault(recording_id, set()).add(sub)
        return sub

    def unsubscribe(
        self,
        recording_id: str,
        sub: tuple[asyncio.AbstractEventLoop, asyncio.Queue[dict[str, Any]]],
    ) -> None:
        with self._lock:
            subs = self._subscribers.get(recording_id)
            if subs is None:
                return
            subs.discard(sub)
            if not subs:
                del self._subscribers[recording_id]

    def publish(self, recording_id: str, event: dict[str, Any]) -> None:
        with self._lock:
            subs = list(self._subscribers.get(recording_id, ()))
        for loop, queue in subs:
            try:
                loop.call_soon_threadsafe(queue.put_nowait, event)
            except RuntimeError:
                pass

    def subscribe_global(
        self,
    ) -> tuple[asyncio.AbstractEventLoop, asyncio.Queue[dict[str, Any]]]:
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        sub = (loop, queue)
        with self._lock:
            self._global_subscribers.add(sub)
        return sub

    def unsubscribe_global(
        self,
        sub: tuple[asyncio.AbstractEventLoop, asyncio.Queue[dict[str, Any]]],
    ) -> None:
        with self._lock:
            self._global_subscribers.discard(sub)

    def publish_global(self, event: dict[str, Any]) -> None:
        with self._lock:
            subs = list(self._global_subscribers)
        for loop, queue in subs:
            try:
                loop.call_soon_threadsafe(queue.put_nowait, event)
            except RuntimeError:
                pass


class OpenPlaudService:
    """Coordinates SQLite persistence, audio capture/DSP, VAD, ASR, and refinement."""

    def __init__(self, settings: Settings | None = None) -> None:
        if settings is None:
            self.settings = get_settings()
        else:
            self.settings = settings
            self.settings.load_persisted_settings()
        self.settings.ensure_dirs()

        assert self.settings.db_path is not None
        assert self.settings.audio_dir is not None
        assert self.settings.spectrogram_dir is not None
        assert self.settings.tmp_dir is not None

        self.repo = RecordingRepository(self.settings.db_path)
        self.repo.init_db()

        self.vad = SileroVADSegmenter()
        self.earlybird_engine = EarlybirdASREngine(
            repo=self.settings.earlybird_repo,
            threads=self.settings.earlybird_threads,
        )
        self.google_engine = GoogleAgyASREngine(
            agy_executable=self.settings.agy_executable,
            model=self.settings.agy_model,
        )
        self.stub_refiner = DeterministicStubRefinementProvider()
        self.google_refiner = GoogleAgyRefinementProvider(
            agy_executable=self.settings.agy_executable,
            model=self.settings.agy_model,
        )
        self.local_llm_refiner = LocalLlmRefinementProvider(
            base_url=self.settings.local_llm_base_url,
            model=self.settings.local_llm_model,
            thinking_enabled=self.settings.local_llm_thinking_enabled,
        )

        self.event_hub = RecordingEventHub()
        self._lock = threading.Lock()
        self._recorders: dict[str, AudioRecorder] = {}
        self._recorder_assets: dict[str, str] = {}
        self._live_sessions: dict[str, LiveEarlybirdSession] = {}
        self._local_asr_executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="openplaud-local-asr",
        )
        self._google_asr_executor = ThreadPoolExecutor(
            max_workers=2,
            thread_name_prefix="openplaud-google-asr",
        )
        self._futures: dict[str, Future[None]] = {}

    def shutdown(self) -> None:
        """Gracefully release bounded transcription executors."""
        self._local_asr_executor.shutdown(wait=False, cancel_futures=False)
        self._google_asr_executor.shutdown(wait=False, cancel_futures=False)

    def _emit_recording_updated(self, recording_id: str, status: str) -> None:
        self.event_hub.publish_global(
            {
                "type": "recording_updated",
                "recording_id": recording_id,
                "status": status,
            }
        )

    def _spec_path(self, asset_id: str) -> Path:
        assert self.settings.spectrogram_dir is not None
        return self.settings.spectrogram_dir / f"{asset_id}.spec"

    def _audio_path(self, asset_id: str) -> Path:
        assert self.settings.audio_dir is not None
        return self.settings.audio_dir / f"{asset_id}.wav"

    def get_settings_dict(self) -> dict[str, Any]:
        return {
            "default_asr_engine": self.settings.default_asr_engine,
            "default_input_device": self.settings.default_input_device,
            "agy_model": self.settings.agy_model,
            "default_refinement_provider": self.settings.default_refinement_provider,
            "live_transcription_enabled": self.settings.live_transcription_enabled,
            "auto_discard_audio": self.settings.auto_discard_audio,
            "auto_chunk_seconds": self.settings.auto_chunk_seconds,
            "rolling_buffer_enabled": self.settings.rolling_buffer_enabled,
            "hybrid_uncertainty_routing": self.settings.hybrid_uncertainty_routing,
            "local_llm_base_url": self.settings.local_llm_base_url,
            "local_llm_model": self.settings.local_llm_model,
            "local_llm_thinking_enabled": self.settings.local_llm_thinking_enabled,
            "smtp_host": self.settings.smtp_host,
            "smtp_port": self.settings.smtp_port,
            "smtp_username": self.settings.smtp_username,
            "smtp_from_email": self.settings.smtp_from_email,
            "smtp_use_tls": self.settings.smtp_use_tls,
            "default_email_to": self.settings.default_email_to,
            "personal_dictionary": self.settings.personal_dictionary,
            "smtp_password_configured": self.settings.smtp_password_configured,
            "smtp_configured": self.settings.smtp_configured,
            "agy_executable": self.settings.agy_executable,
            "ffmpeg_executable": self.settings.ffmpeg_executable,
            "vad_min_silence_ms": self.settings.vad_min_silence_ms,
            "vad_speech_pad_ms": self.settings.vad_speech_pad_ms,
            "vad_max_segment_ms": self.settings.vad_max_segment_ms,
            "polish_prompt_summary": POLISH_PROMPT_SUMMARY,
        }

    def update_settings(self, updates: dict[str, Any]) -> dict[str, Any]:
        if "personal_dictionary" in updates:
            updates = dict(updates)
            updates["personal_dictionary"] = serialize_personal_dictionary(
                updates["personal_dictionary"]
            )
        self.settings.save_persisted_settings(updates)
        if "agy_model" in updates:
            self.google_engine.model = self.settings.agy_model
            self.google_refiner.model = self.settings.agy_model
        if "local_llm_base_url" in updates:
            self.local_llm_refiner.base_url = self.settings.local_llm_base_url
        if "local_llm_model" in updates:
            self.local_llm_refiner.model = self.settings.local_llm_model
        if "local_llm_thinking_enabled" in updates:
            self.local_llm_refiner.thinking_enabled = self.settings.local_llm_thinking_enabled
        return self.get_settings_dict()

    def get_google_auth_status(self) -> dict[str, Any]:
        return check_agy_status(
            agy_executable=self.settings.agy_executable,
            model=self.settings.agy_model,
        )

    def get_google_models(self) -> dict[str, Any]:
        return list_google_models(agy_executable=self.settings.agy_executable)

    def get_ollama_models(self) -> dict[str, Any]:
        return list_ollama_models(base_url=self.settings.local_llm_base_url)

    def get_refinement_prompt(self) -> dict[str, str]:
        return {
            "prompt_version": PROMPT_VERSION,
            "summary": POLISH_PROMPT_SUMMARY,
        }

    def list_devices(self) -> list[dict[str, Any]]:
        return list_input_devices()

    def list_recordings(
        self,
        query: str | None = None,
        include_archived: bool = False,
    ) -> list[dict[str, Any]]:
        return self.repo.list_recordings(query=query, include_archived=include_archived)

    def get_recording_detail(self, recording_id: str) -> dict[str, Any]:
        detail = self.repo.get_recording_detail(recording_id)
        if detail is None:
            raise KeyError(f"Recording not found: {recording_id}")
        return detail

    def update_recording(
        self,
        recording_id: str,
        *,
        title: Any = _UNSET,
        archived: Any = _UNSET,
        active_revision_id: Any = _UNSET,
    ) -> dict[str, Any]:
        if self.repo.get_recording_detail(recording_id) is None:
            raise KeyError(f"Recording not found: {recording_id}")
        return self.repo.update_recording_metadata(
            recording_id,
            title=title,
            archived=archived,
            active_revision_id=active_revision_id,
        )

    def delete_recording(self, recording_id: str) -> None:
        with self._lock:
            recorder = self._recorders.pop(recording_id, None)
            self._recorder_assets.pop(recording_id, None)
            live_session = self._live_sessions.pop(recording_id, None)
        if recorder is not None:
            try:
                recorder.stop()
            except Exception:
                pass
        if live_session is not None:
            try:
                live_session.stop()
            except Exception:
                pass
        deleted, orphaned_assets, orphan_spec_paths = (
            self.repo.delete_recording_and_prune_orphan_assets(recording_id)
        )
        if not deleted:
            raise KeyError(f"Recording not found: {recording_id}")

        for asset in orphaned_assets:
            raw_wav = asset.get("file_path")
            if raw_wav and str(raw_wav).strip():
                try:
                    Path(str(raw_wav)).unlink(missing_ok=True)
                except OSError:
                    pass
            legacy_spec_path = self._spec_path(asset["id"])
            try:
                legacy_spec_path.unlink(missing_ok=True)
            except OSError:
                pass

        for raw_spec in orphan_spec_paths:
            if raw_spec and str(raw_spec).strip():
                try:
                    Path(str(raw_spec)).unlink(missing_ok=True)
                except OSError:
                    pass

        self._emit_recording_updated(recording_id, "deleted")

    def _launch_transcription(
        self,
        recording_id: str,
        asset: dict[str, Any],
        engine_name: str,
        run_sync: bool,
    ) -> None:
        if run_sync:
            self._run_transcription(recording_id, asset, engine_name)
            return

        if engine_name == "google_agy":
            executor = self._google_asr_executor
        else:
            executor = self._local_asr_executor

        future = executor.submit(self._run_transcription, recording_id, asset, engine_name)
        with self._lock:
            self._futures[recording_id] = future

        def _cleanup(done_future: Future[None]) -> None:
            with self._lock:
                if self._futures.get(recording_id) is done_future:
                    self._futures.pop(recording_id, None)

        future.add_done_callback(_cleanup)

    def start_recording(
        self,
        title: str | None = None,
        engine: str | None = None,
        device_index: int | None = None,
    ) -> dict[str, Any]:
        chosen_engine = engine or self.settings.default_asr_engine
        if chosen_engine not in ("earlybird", "google_agy"):
            raise ValueError(f"Unsupported ASR engine: {chosen_engine!r}")
        chosen_device = (
            device_index if device_index is not None else self.settings.default_input_device
        )
        rec_title = (title or "").strip() or f"Recording {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"

        recording = self.repo.create_recording(
            title=rec_title,
            transcription_engine=chosen_engine,
            status="recording",
        )
        rec_id = recording["id"]
        asset_id = str(uuid.uuid4())
        wav_path = self._audio_path(asset_id)

        def _on_level(payload: dict[str, Any]) -> None:
            self.event_hub.publish(rec_id, payload)

        live_session: LiveEarlybirdSession | None = None
        pcm_callback = None
        if chosen_engine == "earlybird" and self.settings.live_transcription_enabled:
            try:
                candidate = LiveEarlybirdSession(
                    earlybird_engine=self.earlybird_engine,
                    on_update=lambda event: self.event_hub.publish(rec_id, event),
                )
                candidate.start()
                live_session = candidate
                pcm_callback = candidate.push_pcm
            except Exception:
                live_session = None
                pcm_callback = None

        recorder = AudioRecorder(
            output_wav=wav_path,
            device_index=chosen_device,
            level_callback=_on_level,
            pcm_callback=pcm_callback,
        )
        try:
            recorder.start()
        except Exception as exc:
            if live_session is not None:
                try:
                    live_session.stop()
                except Exception:
                    pass
            self.repo.update_recording_status(rec_id, "error", error_message=str(exc))
            self.event_hub.publish(rec_id, {"type": "error", "error": str(exc)})
            self._emit_recording_updated(rec_id, "error")
            raise

        with self._lock:
            self._recorders[rec_id] = recorder
            self._recorder_assets[rec_id] = asset_id
            if live_session is not None:
                self._live_sessions[rec_id] = live_session

        self._emit_recording_updated(rec_id, "recording")
        return self.get_recording_detail(rec_id)

    def pause_recording(self, recording_id: str) -> dict[str, Any]:
        self.get_recording_detail(recording_id)
        with self._lock:
            recorder = self._recorders.get(recording_id)
        if recorder is None:
            raise ValueError(f"Recording is not actively recording: {recording_id}")
        recorder.pause()
        elapsed_ms = recorder.elapsed_ms
        is_paused = recorder.is_paused
        self.event_hub.publish(
            recording_id,
            {"type": "pause_state", "is_paused": is_paused, "elapsed_ms": elapsed_ms},
        )
        self._emit_recording_updated(recording_id, "paused")
        return {"id": recording_id, "is_paused": is_paused, "elapsed_ms": elapsed_ms}

    def resume_recording(self, recording_id: str) -> dict[str, Any]:
        self.get_recording_detail(recording_id)
        with self._lock:
            recorder = self._recorders.get(recording_id)
        if recorder is None:
            raise ValueError(f"Recording is not actively recording: {recording_id}")
        recorder.resume()
        elapsed_ms = recorder.elapsed_ms
        is_paused = recorder.is_paused
        self.event_hub.publish(
            recording_id,
            {"type": "pause_state", "is_paused": is_paused, "elapsed_ms": elapsed_ms},
        )
        self._emit_recording_updated(recording_id, "recording")
        return {"id": recording_id, "is_paused": is_paused, "elapsed_ms": elapsed_ms}

    def stop_recording(self, recording_id: str, run_sync: bool = False) -> dict[str, Any]:
        detail = self.get_recording_detail(recording_id)
        with self._lock:
            recorder = self._recorders.pop(recording_id, None)
            asset_id = self._recorder_assets.pop(recording_id, None)
            live_session = self._live_sessions.pop(recording_id, None)

        if recorder is None:
            if live_session is not None:
                try:
                    live_session.stop()
                except Exception:
                    pass
            raise ValueError(f"Recording is not actively recording: {recording_id}")

        wav_meta = recorder.stop()
        if live_session is not None:
            try:
                live_session.stop()
            except Exception:
                pass
        resolved_asset_id = asset_id or Path(wav_meta["file_path"]).stem
        asset = self.repo.create_audio_asset(
            file_path=wav_meta["file_path"],
            duration_ms=wav_meta["duration_ms"],
            sha256=wav_meta["sha256"],
            sample_rate=wav_meta["sample_rate"],
            channels=wav_meta["channels"],
            asset_id=resolved_asset_id,
        )
        spec_path = self._spec_path(asset["id"])
        compute_spectrogram(Path(asset["file_path"]), spec_path)
        self.repo.set_recording_spectrogram_path(recording_id, str(spec_path))

        self.repo.update_recording_status(
            recording_id,
            status="transcribing",
            error_message=None,
            total_duration_ms=asset["duration_ms"],
            active_audio_asset_id=asset["id"],
        )
        self._emit_recording_updated(recording_id, "transcribing")
        engine_name = detail["transcription_engine"]
        self._launch_transcription(recording_id, asset, engine_name, run_sync=run_sync)
        return self.get_recording_detail(recording_id)

    def import_recording(
        self,
        src_path: Path,
        title: str | None = None,
        engine: str | None = None,
        run_sync: bool = False,
    ) -> dict[str, Any]:
        source = Path(src_path)
        if not source.is_file():
            raise ValueError(f"Source audio file does not exist: {source}")

        chosen_engine = engine or self.settings.default_asr_engine
        if chosen_engine not in ("earlybird", "google_agy"):
            raise ValueError(f"Unsupported ASR engine: {chosen_engine!r}")
        rec_title = (title or "").strip() or source.stem or "Imported Recording"

        recording = self.repo.create_recording(
            title=rec_title,
            transcription_engine=chosen_engine,
            status="transcribing",
        )
        rec_id = recording["id"]
        asset_id = str(uuid.uuid4())
        dest_wav = self._audio_path(asset_id)

        try:
            wav_meta = import_audio_to_canonical_wav(
                source,
                dest_wav,
                ffmpeg_path=self.settings.ffmpeg_executable,
            )
            asset = self.repo.create_audio_asset(
                file_path=wav_meta["file_path"],
                duration_ms=wav_meta["duration_ms"],
                sha256=wav_meta["sha256"],
                sample_rate=wav_meta["sample_rate"],
                channels=wav_meta["channels"],
                asset_id=asset_id,
            )
            spec_path = self._spec_path(asset["id"])
            compute_spectrogram(Path(asset["file_path"]), spec_path)
            self.repo.set_recording_spectrogram_path(rec_id, str(spec_path))
            self.repo.update_recording_status(
                rec_id,
                status="transcribing",
                error_message=None,
                total_duration_ms=asset["duration_ms"],
                active_audio_asset_id=asset["id"],
            )
        except Exception as exc:
            self.repo.update_recording_status(rec_id, "error", error_message=str(exc))
            self.event_hub.publish(rec_id, {"type": "error", "error": str(exc)})
            self._emit_recording_updated(rec_id, "error")
            raise

        self._emit_recording_updated(rec_id, "transcribing")
        self._launch_transcription(rec_id, asset, chosen_engine, run_sync=run_sync)
        return self.get_recording_detail(rec_id)

    def _discard_audio_for_recording(self, recording_id: str) -> bool:
        res = self.repo.discard_recording_audio_atomic(recording_id)
        for raw_path in res.get("unlinked_paths", []):
            if raw_path and str(raw_path).strip():
                try:
                    Path(str(raw_path)).unlink(missing_ok=True)
                except OSError:
                    pass
        return bool(res.get("discarded", False))

    def refresh_recording_states(self) -> dict[str, Any]:
        discarded_count = 0
        if self.settings.auto_discard_audio:
            for rid in self.repo.list_ready_recording_ids_with_audio():
                if self._discard_audio_for_recording(rid):
                    discarded_count += 1
                    self._emit_recording_updated(rid, "ready")
        remaining_with_audio = len(self.repo.list_ready_recording_ids_with_audio())
        return {
            "auto_discard_audio": self.settings.auto_discard_audio,
            "discarded_count": discarded_count,
            "remaining_with_audio": remaining_with_audio,
            "recordings": self.list_recordings(),
        }

    def retranscribe_recording(
        self,
        recording_id: str,
        engine: str | None = None,
        run_sync: bool = False,
    ) -> dict[str, Any]:
        detail = self.get_recording_detail(recording_id)
        if not detail.get("has_audio"):
            raise ValueError(
                "Audio has been discarded for this recording and cannot be re-transcribed."
            )
        asset = detail.get("audio_asset")
        if asset is None:
            raise ValueError(
                "Audio has been discarded for this recording and cannot be re-transcribed."
            )

        chosen_engine = engine or detail["transcription_engine"] or self.settings.default_asr_engine
        if chosen_engine not in ("earlybird", "google_agy"):
            raise ValueError(f"Unsupported ASR engine: {chosen_engine!r}")

        self.repo.update_recording_status(
            recording_id,
            status="transcribing",
            error_message=None,
        )
        self._emit_recording_updated(recording_id, "transcribing")
        self._launch_transcription(recording_id, asset, chosen_engine, run_sync=run_sync)
        return self.get_recording_detail(recording_id)

    def _run_transcription(
        self,
        recording_id: str,
        asset: dict[str, Any],
        engine_name: str,
    ) -> None:
        try:
            samples, sr = read_canonical_wav(Path(asset["file_path"]), dtype="float32")
            vad_segments = self.vad.segment_waveform(
                samples,
                sr=sr,
                min_silence_ms=self.settings.vad_min_silence_ms,
                speech_pad_ms=self.settings.vad_speech_pad_ms,
                max_segment_ms=self.settings.vad_max_segment_ms,
            )

            self.event_hub.publish(
                recording_id,
                {
                    "type": "status",
                    "status": "transcribing",
                    "segments_total": len(vad_segments),
                },
            )
            self._emit_recording_updated(recording_id, "transcribing")

            def _progress_cb(index: int, total: int, seg: SegmentResult) -> None:
                self.event_hub.publish(
                    recording_id,
                    {
                        "type": "segment",
                        "index": index,
                        "total": total,
                        "text": seg.text,
                        "start_ms": seg.start_ms,
                        "end_ms": seg.end_ms,
                    },
                )

            if engine_name == "earlybird":
                asr_result = self.earlybird_engine.transcribe_segments(
                    samples,
                    sr,
                    vad_segments,
                    progress_cb=_progress_cb,
                )
            elif engine_name == "google_agy":
                self.google_engine.model = self.settings.agy_model
                asr_result = self.google_engine.transcribe_segments(
                    samples,
                    sr,
                    vad_segments,
                    progress_cb=_progress_cb,
                )
            else:
                raise ValueError(f"Unsupported ASR engine: {engine_name!r}")

            duration_ms = int(asset["duration_ms"])
            clips = [
                {
                    "id": str(uuid.uuid4()),
                    "order_index": 0,
                    "source_asset_id": asset["id"],
                    "source_start_ms": 0,
                    "source_end_ms": duration_ms,
                    "timeline_start_ms": 0,
                    "timeline_end_ms": duration_ms,
                    "source_recording_id": None,
                }
            ]

            segments_with_words: list[dict[str, Any]] = []
            for seg_idx, seg in enumerate(asr_result.segments):
                segments_with_words.append(
                    {
                        "id": str(uuid.uuid4()),
                        "clip_index": 0,
                        "order_index": seg_idx,
                        "start_ms": int(seg.start_ms),
                        "end_ms": int(seg.end_ms),
                        "raw_text": seg.text,
                        "pause_before_ms": int(seg.pause_before_ms),
                        "words": [
                            {
                                "id": str(uuid.uuid4()),
                                "order_index": w_idx,
                                "word": w.word,
                                "start_ms": int(w.start_ms),
                                "end_ms": int(w.end_ms),
                                "confidence": float(w.confidence),
                                "timing_source": w.timing_source,
                            }
                            for w_idx, w in enumerate(seg.words)
                        ],
                    }
                )

            existing_rec = self.repo.get_recording_detail(recording_id)
            persisted_spec_path: str | None = None
            if (
                existing_rec is not None
                and existing_rec.get("spectrogram_path")
                and str(existing_rec["spectrogram_path"]).strip()
                and Path(str(existing_rec["spectrogram_path"])).is_file()
            ):
                persisted_spec_path = str(existing_rec["spectrogram_path"])
            else:
                spec_path = self._spec_path(asset["id"])
                if not spec_path.is_file() and asset.get("file_path"):
                    wav_path = Path(str(asset["file_path"]))
                    if wav_path.is_file():
                        compute_spectrogram(wav_path, spec_path)
                if spec_path.is_file():
                    persisted_spec_path = str(spec_path)

            self.repo.save_transcription_atomic(
                recording_id=recording_id,
                audio_asset=asset,
                clips=clips,
                segments_with_words=segments_with_words,
                engine=engine_name,
                spectrogram_path=persisted_spec_path if persisted_spec_path is not None else _UNSET,
            )
            if self.settings.auto_discard_audio:
                self._discard_audio_for_recording(recording_id)
            self.event_hub.publish(
                recording_id,
                {"type": "ready", "recording_id": recording_id},
            )
            self._emit_recording_updated(recording_id, "ready")
        except Exception as exc:
            self.repo.update_recording_status(
                recording_id,
                status="error",
                error_message=str(exc),
            )
            self.event_hub.publish(
                recording_id,
                {"type": "error", "error": str(exc)},
            )
            self._emit_recording_updated(recording_id, "error")

    def apply_manual_edit(
        self,
        recording_id: str,
        segment_edits: dict[str, str],
    ) -> dict[str, Any]:
        detail = self.get_recording_detail(recording_id)
        segments = detail["segments"]
        valid_ids = {s["id"] for s in segments}
        unknown_ids = [sid for sid in segment_edits if sid not in valid_ids]
        if unknown_ids:
            raise ValueError(f"Invalid segment ID(s) for recording {recording_id}: {unknown_ids}")

        active_rev = detail.get("active_revision")
        base_map: dict[str, str] = (
            dict(active_rev["segment_map"]) if active_rev is not None else {}
        )
        segment_map: dict[str, str] = {}
        for seg in segments:
            sid = seg["id"]
            if sid in segment_edits:
                segment_map[sid] = str(segment_edits[sid])
            elif sid in base_map:
                segment_map[sid] = str(base_map[sid])
            else:
                segment_map[sid] = str(seg["raw_text"])

        full_refined_text = "\n\n".join(
            segment_map[s["id"]].strip() for s in segments if segment_map[s["id"]].strip()
        )
        raw_inputs = [SegmentInput(id=s["id"], text=s["raw_text"]) for s in segments]
        retention_score, flagged_ids = compute_retention_score(raw_inputs, segment_map)

        self.repo.create_revision_atomic(
            recording_id=recording_id,
            provider="manual",
            model_name="user",
            prompt_version="manual_v1",
            segment_map=segment_map,
            full_refined_text=full_refined_text,
            retention_score=retention_score,
            flagged_segment_ids=flagged_ids,
            parent_revision_id=detail.get("active_revision_id"),
            activate=True,
        )
        return self.get_recording_detail(recording_id)

    def refine_recording(
        self,
        recording_id: str,
        provider_name: str | None = None,
    ) -> dict[str, Any]:
        detail = self.get_recording_detail(recording_id)
        chosen = provider_name or self.settings.default_refinement_provider
        if chosen == "stub":
            refiner = self.stub_refiner
        elif chosen == "google_agy":
            self.google_refiner.model = self.settings.agy_model
            refiner = self.google_refiner
        elif chosen == "local_llm":
            self.local_llm_refiner.base_url = self.settings.local_llm_base_url
            self.local_llm_refiner.model = self.settings.local_llm_model
            self.local_llm_refiner.thinking_enabled = self.settings.local_llm_thinking_enabled
            refiner = self.local_llm_refiner
        else:
            raise ValueError(f"Unsupported refinement provider: {chosen!r}")

        segments = detail["segments"]
        active_rev = detail.get("active_revision")
        active_map: dict[str, str] = (
            dict(active_rev["segment_map"]) if active_rev is not None else {}
        )

        raw_inputs = [SegmentInput(id=s["id"], text=s["raw_text"]) for s in segments]
        current_inputs = [
            SegmentInput(id=s["id"], text=active_map.get(s["id"], s["raw_text"]))
            for s in segments
        ]
        result = refiner.refine(
            current_inputs,
            personal_dictionary=parse_personal_dictionary(
                self.settings.personal_dictionary
            ),
        )
        retention_score, flagged_ids = compute_retention_score(raw_inputs, result.segment_map)

        self.repo.create_revision_atomic(
            recording_id=recording_id,
            provider=result.provider,
            model_name=result.model_name,
            prompt_version=result.prompt_version,
            segment_map=result.segment_map,
            full_refined_text=result.full_text,
            retention_score=retention_score,
            flagged_segment_ids=flagged_ids,
            parent_revision_id=detail.get("active_revision_id"),
            activate=True,
        )
        return self.get_recording_detail(recording_id)

    @staticmethod
    def _build_revision_for_part(
        part_segments: list[dict[str, Any]],
        part_seg_active_map: dict[str, str],
        source_revision: dict[str, Any] | None,
    ) -> tuple[list[dict[str, Any]], str | None]:
        if source_revision is None or not part_segments:
            return [], None

        rev_id = str(uuid.uuid4())
        segment_map: dict[str, str] = {}
        raw_inputs: list[SegmentInput] = []
        parts: list[str] = []
        for seg in part_segments:
            sid = seg["id"]
            text = part_seg_active_map.get(sid, seg["raw_text"])
            segment_map[sid] = text
            raw_inputs.append(SegmentInput(id=sid, text=seg["raw_text"]))
            if text.strip():
                parts.append(text.strip())

        full_text = "\n\n".join(parts)
        retention_score, flagged_ids = compute_retention_score(raw_inputs, segment_map)
        revision = {
            "id": rev_id,
            "provider": source_revision["provider"],
            "model_name": source_revision["model_name"],
            "prompt_version": source_revision["prompt_version"],
            "parent_revision_id": None,
            "segment_map": segment_map,
            "full_refined_text": full_text,
            "retention_score": retention_score,
            "flagged_segment_ids": flagged_ids,
        }
        return [revision], rev_id

    @staticmethod
    def _recompute_pauses(segments: list[dict[str, Any]]) -> None:
        prev_end = 0
        for idx, seg in enumerate(segments):
            seg["order_index"] = idx
            seg_start = int(seg["start_ms"])
            seg["pause_before_ms"] = seg_start if idx == 0 else max(0, seg_start - prev_end)
            prev_end = int(seg["end_ms"])

    @staticmethod
    def _clone_words(
        words: list[dict[str, Any]],
        offset_ms: int,
        min_ms: int,
        max_ms: int,
    ) -> list[dict[str, Any]]:
        cloned: list[dict[str, Any]] = []
        for w_idx, w in enumerate(words):
            w_start = max(min_ms, min(max_ms, int(w["start_ms"]) + offset_ms))
            w_end = max(w_start, min(max_ms, int(w["end_ms"]) + offset_ms))
            cloned.append(
                {
                    "id": str(uuid.uuid4()),
                    "order_index": w_idx,
                    "word": w["word"],
                    "start_ms": w_start,
                    "end_ms": w_end,
                    "confidence": float(w.get("confidence", 1.0)),
                    "timing_source": w["timing_source"],
                }
            )
        return cloned

    @staticmethod
    def _format_stitch_title_marker(title: str | None) -> str:
        cleaned = " ".join(str(title or "").split())
        return f"[{cleaned}]" if cleaned else ""

    @staticmethod
    def _prepend_marker_if_needed(text: str, marker: str) -> tuple[str, bool]:
        if not marker:
            return (text, False)
        stripped = text.strip()
        if not stripped:
            return (text, False)
        if stripped == marker or stripped.startswith(f"{marker} "):
            return (stripped, True)
        return (f"{marker} {stripped}", True)

    def split_recording(
        self,
        recording_id: str,
        split_ms: int,
        smart_snap: bool = True,
        keep_original: bool = True,
    ) -> dict[str, Any]:
        detail = self.get_recording_detail(recording_id)
        has_audio = bool(detail.get("has_audio"))
        has_spec = bool(detail.get("has_spectrogram"))
        asset = detail.get("audio_asset")

        total_duration_ms = int(
            detail["total_duration_ms"]
            or (asset["duration_ms"] if asset is not None else 0)
        )
        if total_duration_ms <= 0 or split_ms <= 0 or split_ms >= total_duration_ms:
            raise ValueError(
                f"split_ms ({split_ms}) must be strictly between 0 and {total_duration_ms}."
            )

        part1_asset_id = str(uuid.uuid4())
        part2_asset_id = str(uuid.uuid4())
        part1_spec_file = self._spec_path(part1_asset_id)
        part2_spec_file = self._spec_path(part2_asset_id)

        p1_spec_path: str | None = None
        p2_spec_path: str | None = None
        split_sample = 0

        if has_audio:
            assert asset is not None
            src_wav = Path(asset["file_path"])
            part1_wav = self._audio_path(part1_asset_id)
            part2_wav = self._audio_path(part2_asset_id)

            slice_info = slice_wav_lossless(
                src_wav=src_wav,
                split_ms=int(split_ms),
                out_part1=part1_wav,
                out_part2=part2_wav,
                smart_snap=smart_snap,
            )
            effective_split_ms = int(slice_info["effective_split_ms"])
            split_sample = int(slice_info["split_sample"])
            p1_info = slice_info["part1"]
            p2_info = slice_info["part2"]
            p1_dur = int(p1_info["duration_ms"])
            p2_dur = int(p2_info["duration_ms"])

            compute_spectrogram(part1_wav, part1_spec_file)
            compute_spectrogram(part2_wav, part2_spec_file)
            p1_spec_path = str(part1_spec_file)
            p2_spec_path = str(part2_spec_file)

            part1_audio_asset = {
                "id": part1_asset_id,
                "file_path": p1_info["file_path"],
                "sample_rate": p1_info["sample_rate"],
                "channels": p1_info["channels"],
                "duration_ms": p1_dur,
                "sha256": p1_info["sha256"],
                "audio_discarded": False,
            }
            part2_audio_asset = {
                "id": part2_asset_id,
                "file_path": p2_info["file_path"],
                "sample_rate": p2_info["sample_rate"],
                "channels": p2_info["channels"],
                "duration_ms": p2_dur,
                "sha256": p2_info["sha256"],
                "audio_discarded": False,
            }
        else:
            if has_spec:
                spec_slice = slice_spectrogram_binary(
                    src_spec=Path(str(detail["spectrogram_path"])),
                    split_ms=int(split_ms),
                    out_part1=part1_spec_file,
                    out_part2=part2_spec_file,
                    smart_snap=smart_snap,
                )
                effective_split_ms = int(spec_slice["effective_split_ms"])
                split_sample = int(spec_slice["split_frame"])
                p1_dur = int(spec_slice["part1"]["duration_ms"])
                p2_dur = int(spec_slice["part2"]["duration_ms"])
                p1_spec_path = str(part1_spec_file)
                p2_spec_path = str(part2_spec_file)
            else:
                effective_split_ms = int(split_ms)
                split_sample = 0
                p1_dur = effective_split_ms
                p2_dur = max(1, total_duration_ms - effective_split_ms)
                p1_spec_path = None
                p2_spec_path = None

            part1_audio_asset = {
                "id": part1_asset_id,
                "file_path": "",
                "sample_rate": 16000,
                "channels": 1,
                "duration_ms": p1_dur,
                "sha256": "",
                "audio_discarded": True,
            }
            part2_audio_asset = {
                "id": part2_asset_id,
                "file_path": "",
                "sample_rate": 16000,
                "channels": 1,
                "duration_ms": p2_dur,
                "sha256": "",
                "audio_discarded": True,
            }

        p1_clip_id = str(uuid.uuid4())
        p2_clip_id = str(uuid.uuid4())

        active_rev = detail.get("active_revision")
        active_map: dict[str, str] = (
            dict(active_rev["segment_map"]) if active_rev is not None else {}
        )

        p1_segments: list[dict[str, Any]] = []
        p2_segments: list[dict[str, Any]] = []
        p1_active_map: dict[str, str] = {}
        p2_active_map: dict[str, str] = {}
        boundary_repolish_suggested = False

        for seg in detail["segments"]:
            sid = seg["id"]
            s_start = int(seg["start_ms"])
            s_end = int(seg["end_ms"])
            words = seg.get("words", [])
            orig_active = active_map.get(sid, seg["raw_text"])

            if s_end <= effective_split_ms:
                new_id = str(uuid.uuid4())
                cl_start = max(0, min(p1_dur, s_start))
                cl_end = max(cl_start, min(p1_dur, s_end))
                p1_segments.append(
                    {
                        "id": new_id,
                        "clip_id": p1_clip_id,
                        "order_index": len(p1_segments),
                        "start_ms": cl_start,
                        "end_ms": cl_end,
                        "raw_text": seg["raw_text"],
                        "pause_before_ms": 0,
                        "words": self._clone_words(words, 0, cl_start, cl_end),
                    }
                )
                p1_active_map[new_id] = orig_active
            elif s_start >= effective_split_ms:
                new_id = str(uuid.uuid4())
                cl_start = max(0, min(p2_dur, s_start - effective_split_ms))
                cl_end = max(cl_start, min(p2_dur, s_end - effective_split_ms))
                p2_segments.append(
                    {
                        "id": new_id,
                        "clip_id": p2_clip_id,
                        "order_index": len(p2_segments),
                        "start_ms": cl_start,
                        "end_ms": cl_end,
                        "raw_text": seg["raw_text"],
                        "pause_before_ms": 0,
                        "words": self._clone_words(words, -effective_split_ms, cl_start, cl_end),
                    }
                )
                p2_active_map[new_id] = orig_active
            else:
                left_words = [
                    w
                    for w in words
                    if (int(w["start_ms"]) + int(w["end_ms"])) / 2.0 < effective_split_ms
                ]
                right_words = [
                    w
                    for w in words
                    if (int(w["start_ms"]) + int(w["end_ms"])) / 2.0 >= effective_split_ms
                ]

                if left_words and right_words:
                    boundary_repolish_suggested = True
                    # Part 1 split segment
                    p1_id = str(uuid.uuid4())
                    p1_s = max(0, min(p1_dur, s_start))
                    p1_e = max(p1_s, p1_dur)
                    p1_raw = " ".join(w["word"] for w in left_words)
                    p1_segments.append(
                        {
                            "id": p1_id,
                            "clip_id": p1_clip_id,
                            "order_index": len(p1_segments),
                            "start_ms": p1_s,
                            "end_ms": p1_e,
                            "raw_text": p1_raw,
                            "pause_before_ms": 0,
                            "words": self._clone_words(left_words, 0, p1_s, p1_e),
                        }
                    )
                    p1_active_map[p1_id] = p1_raw

                    # Part 2 split segment
                    p2_id = str(uuid.uuid4())
                    p2_s = 0
                    p2_e = max(0, min(p2_dur, s_end - effective_split_ms))
                    p2_raw = " ".join(w["word"] for w in right_words)
                    p2_segments.append(
                        {
                            "id": p2_id,
                            "clip_id": p2_clip_id,
                            "order_index": len(p2_segments),
                            "start_ms": p2_s,
                            "end_ms": p2_e,
                            "raw_text": p2_raw,
                            "pause_before_ms": 0,
                            "words": self._clone_words(right_words, -effective_split_ms, p2_s, p2_e),
                        }
                    )
                    p2_active_map[p2_id] = p2_raw
                elif left_words:
                    new_id = str(uuid.uuid4())
                    cl_start = max(0, min(p1_dur, s_start))
                    cl_end = max(cl_start, p1_dur)
                    p1_segments.append(
                        {
                            "id": new_id,
                            "clip_id": p1_clip_id,
                            "order_index": len(p1_segments),
                            "start_ms": cl_start,
                            "end_ms": cl_end,
                            "raw_text": seg["raw_text"],
                            "pause_before_ms": 0,
                            "words": self._clone_words(words, 0, cl_start, cl_end),
                        }
                    )
                    p1_active_map[new_id] = orig_active
                elif right_words:
                    new_id = str(uuid.uuid4())
                    cl_start = 0
                    cl_end = max(0, min(p2_dur, s_end - effective_split_ms))
                    p2_segments.append(
                        {
                            "id": new_id,
                            "clip_id": p2_clip_id,
                            "order_index": len(p2_segments),
                            "start_ms": cl_start,
                            "end_ms": cl_end,
                            "raw_text": seg["raw_text"],
                            "pause_before_ms": 0,
                            "words": self._clone_words(words, -effective_split_ms, cl_start, cl_end),
                        }
                    )
                    p2_active_map[new_id] = orig_active
                else:
                    left_overlap = effective_split_ms - s_start
                    right_overlap = s_end - effective_split_ms
                    if left_overlap >= right_overlap:
                        new_id = str(uuid.uuid4())
                        cl_start = max(0, min(p1_dur, s_start))
                        cl_end = max(cl_start, p1_dur)
                        p1_segments.append(
                            {
                                "id": new_id,
                                "clip_id": p1_clip_id,
                                "order_index": len(p1_segments),
                                "start_ms": cl_start,
                                "end_ms": cl_end,
                                "raw_text": seg["raw_text"],
                                "pause_before_ms": 0,
                                "words": [],
                            }
                        )
                        p1_active_map[new_id] = orig_active
                    else:
                        new_id = str(uuid.uuid4())
                        cl_start = 0
                        cl_end = max(0, min(p2_dur, s_end - effective_split_ms))
                        p2_segments.append(
                            {
                                "id": new_id,
                                "clip_id": p2_clip_id,
                                "order_index": len(p2_segments),
                                "start_ms": cl_start,
                                "end_ms": cl_end,
                                "raw_text": seg["raw_text"],
                                "pause_before_ms": 0,
                                "words": [],
                            }
                        )
                        p2_active_map[new_id] = orig_active

        self._recompute_pauses(p1_segments)
        self._recompute_pauses(p2_segments)

        p1_revs, p1_active_rev_id = self._build_revision_for_part(
            p1_segments, p1_active_map, active_rev
        )
        p2_revs, p2_active_rev_id = self._build_revision_for_part(
            p2_segments, p2_active_map, active_rev
        )

        orig_title = detail["title"]
        base_title = re.sub(r"^split_\d+\s*:\s*", "", orig_title, flags=re.IGNORECASE).strip()
        if not base_title:
            base_title = orig_title.strip()
        start_idx = self.repo.get_next_split_index(base_title)
        engine = detail["transcription_engine"]

        part1_rec_dict: dict[str, Any] = {
            "title": f"split_{start_idx}: {base_title}",
            "status": "ready",
            "transcription_engine": engine,
            "total_duration_ms": p1_dur,
            "is_stitched": False,
            "spectrogram_path": p1_spec_path,
        }
        part2_rec_dict: dict[str, Any] = {
            "title": f"split_{start_idx + 1}: {base_title}",
            "status": "ready",
            "transcription_engine": engine,
            "total_duration_ms": p2_dur,
            "is_stitched": False,
            "spectrogram_path": p2_spec_path,
        }
        if not has_audio:
            part1_rec_dict["active_audio_asset_id"] = None
            part2_rec_dict["active_audio_asset_id"] = None

        part1_bundle = {
            "recording": part1_rec_dict,
            "audio_asset": part1_audio_asset,
            "clips": [
                {
                    "id": p1_clip_id,
                    "order_index": 0,
                    "source_asset_id": part1_asset_id,
                    "source_start_ms": 0,
                    "source_end_ms": p1_dur,
                    "timeline_start_ms": 0,
                    "timeline_end_ms": p1_dur,
                    "source_recording_id": recording_id,
                }
            ],
            "segments": p1_segments,
            "revisions": p1_revs,
            "active_revision_id": p1_active_rev_id,
        }

        part2_bundle = {
            "recording": part2_rec_dict,
            "audio_asset": part2_audio_asset,
            "clips": [
                {
                    "id": p2_clip_id,
                    "order_index": 0,
                    "source_asset_id": part2_asset_id,
                    "source_start_ms": 0,
                    "source_end_ms": p2_dur,
                    "timeline_start_ms": 0,
                    "timeline_end_ms": p2_dur,
                    "source_recording_id": recording_id,
                }
            ],
            "segments": p2_segments,
            "revisions": p2_revs,
            "active_revision_id": p2_active_rev_id,
        }

        part1_detail, part2_detail = self.repo.commit_split_atomic(
            original_recording_id=recording_id,
            part1_bundle=part1_bundle,
            part2_bundle=part2_bundle,
            keep_original=keep_original,
        )
        if has_audio and self.settings.auto_discard_audio:
            self._discard_audio_for_recording(part1_detail["id"])
            self._discard_audio_for_recording(part2_detail["id"])
            part1_detail = self.get_recording_detail(part1_detail["id"])
            part2_detail = self.get_recording_detail(part2_detail["id"])
        self._emit_recording_updated(part1_detail["id"], "ready")
        self._emit_recording_updated(part2_detail["id"], "ready")
        return {
            "effective_split_ms": effective_split_ms,
            "split_sample": split_sample,
            "boundary_repolish_suggested": boundary_repolish_suggested,
            "part1": part1_detail,
            "part2": part2_detail,
        }

    def stitch_recordings(
        self,
        recording_ids: list[str],
        title: str | None = None,
        trim_dead_air: bool = True,
        pause_gap_ms: int = 500,
        fade_ms: int = 25,
        normalize_loudness: bool = True,
    ) -> dict[str, Any]:
        if len(recording_ids) < 2:
            raise ValueError("At least 2 recording IDs are required to stitch.")

        details: list[dict[str, Any]] = [
            self.get_recording_detail(rid) for rid in recording_ids
        ]
        all_have_audio = all(bool(d.get("has_audio")) for d in details)

        new_asset_id = str(uuid.uuid4())
        out_spec = self._spec_path(new_asset_id)
        merged_spec_path: str | None = None

        if all_have_audio:
            clip_inputs: list[dict[str, Any]] = []
            for detail in details:
                asset = detail["audio_asset"]
                segs = detail["segments"]
                clip_inputs.append(
                    {
                        "wav_path": Path(asset["file_path"]),
                        "speech_start_ms": int(segs[0]["start_ms"]) if segs else None,
                        "speech_end_ms": int(segs[-1]["end_ms"]) if segs else None,
                    }
                )
            out_wav = self._audio_path(new_asset_id)
            stitch_info = stitch_wavs_smart(
                clips=clip_inputs,
                out_wav=out_wav,
                trim_dead_air=trim_dead_air,
                pause_gap_ms=int(pause_gap_ms),
                fade_ms=int(fade_ms),
                normalize_loudness=normalize_loudness,
            )
            new_dur_ms = int(stitch_info["duration_ms"])
            compute_spectrogram(out_wav, out_spec)
            merged_spec_path = str(out_spec)
            clip_mappings = stitch_info["clip_mappings"]
            stitched_audio_asset = {
                "id": new_asset_id,
                "file_path": stitch_info["file_path"],
                "sample_rate": stitch_info["sample_rate"],
                "channels": stitch_info["channels"],
                "duration_ms": new_dur_ms,
                "sha256": stitch_info["sha256"],
                "audio_discarded": False,
            }
        else:
            all_have_spec = all(bool(d.get("has_spectrogram")) for d in details)
            if all_have_spec:
                spec_entries: list[dict[str, Any]] = []
                for detail in details:
                    segs = detail["segments"]
                    spec_entries.append(
                        {
                            "spec_path": Path(str(detail["spectrogram_path"])),
                            "speech_start_ms": int(segs[0]["start_ms"]) if segs else None,
                            "speech_end_ms": int(segs[-1]["end_ms"]) if segs else None,
                            "duration_ms": int(detail.get("total_duration_ms") or 0),
                        }
                    )
                stitch_info = stitch_spectrograms_binary(
                    spec_entries=spec_entries,
                    out_spec=out_spec,
                    trim_dead_air=trim_dead_air,
                    pause_gap_ms=int(pause_gap_ms),
                )
                new_dur_ms = int(stitch_info["duration_ms"])
                clip_mappings = stitch_info["clip_mappings"]
                merged_spec_path = str(out_spec)
            else:
                cursor_ms = 0
                clip_mappings = []
                for idx, detail in enumerate(details):
                    if idx > 0 and pause_gap_ms > 0:
                        cursor_ms += int(pause_gap_ms)
                    src_dur = max(1, int(detail.get("total_duration_ms") or 0))
                    clip_mappings.append(
                        {
                            "index": idx,
                            "trim_start_ms": 0,
                            "trim_end_ms": src_dur,
                            "timeline_start_ms": cursor_ms,
                            "timeline_end_ms": cursor_ms + src_dur,
                        }
                    )
                    cursor_ms += src_dur
                new_dur_ms = cursor_ms
                merged_spec_path = None

            stitched_audio_asset = {
                "id": new_asset_id,
                "file_path": "",
                "sample_rate": 16000,
                "channels": 1,
                "duration_ms": new_dur_ms,
                "sha256": "",
                "audio_discarded": True,
            }

        merged_clips: list[dict[str, Any]] = []
        merged_segments: list[dict[str, Any]] = []
        merged_active_map: dict[str, str] = {}
        active_providers: list[str] = []
        any_active_rev = False

        for idx, (src_detail, mapping) in enumerate(zip(details, clip_mappings)):
            clip_id = str(uuid.uuid4())
            tl_start = int(mapping["timeline_start_ms"])
            tl_end = int(mapping["timeline_end_ms"])
            trim_start = int(mapping["trim_start_ms"])
            trim_end = int(mapping["trim_end_ms"])
            offset = tl_start - trim_start

            src_clip_asset_id = src_detail.get("active_audio_asset_id")
            if not src_clip_asset_id:
                src_clips = src_detail.get("clips") or []
                if src_clips and src_clips[0].get("source_asset_id"):
                    src_clip_asset_id = src_clips[0]["source_asset_id"]
                else:
                    src_clip_asset_id = new_asset_id

            merged_clips.append(
                {
                    "id": clip_id,
                    "order_index": idx,
                    "source_asset_id": src_clip_asset_id,
                    "source_start_ms": trim_start,
                    "source_end_ms": trim_end,
                    "timeline_start_ms": tl_start,
                    "timeline_end_ms": tl_end,
                    "source_recording_id": src_detail["id"],
                }
            )

            src_rev = src_detail.get("active_revision")
            src_active_map: dict[str, str] = {}
            if src_rev is not None:
                any_active_rev = True
                active_providers.append(str(src_rev["provider"]))
                src_active_map = dict(src_rev["segment_map"])

            title_marker = self._format_stitch_title_marker(src_detail.get("title"))
            raw_prefixed = False
            active_prefixed = False

            for seg in src_detail["segments"]:
                new_seg_id = str(uuid.uuid4())
                s_start = max(tl_start, min(tl_end, int(seg["start_ms"]) + offset))
                s_end = max(s_start, min(tl_end, int(seg["end_ms"]) + offset))
                cloned_words = self._clone_words(seg.get("words", []), offset, s_start, s_end)
                raw_text = str(seg["raw_text"])
                if title_marker and not raw_prefixed and raw_text.strip():
                    raw_text, applied = self._prepend_marker_if_needed(raw_text, title_marker)
                    raw_prefixed = True
                    if applied and cloned_words and cloned_words[0]["word"] != title_marker:
                        for w in cloned_words:
                            w["order_index"] += 1
                        cloned_words.insert(
                            0,
                            {
                                "id": str(uuid.uuid4()),
                                "order_index": 0,
                                "word": title_marker,
                                "start_ms": s_start,
                                "end_ms": s_start,
                                "confidence": 1.0,
                                "timing_source": cloned_words[0]["timing_source"],
                            },
                        )
                merged_segments.append(
                    {
                        "id": new_seg_id,
                        "clip_id": clip_id,
                        "order_index": len(merged_segments),
                        "start_ms": s_start,
                        "end_ms": s_end,
                        "raw_text": raw_text,
                        "pause_before_ms": 0,
                        "words": cloned_words,
                    }
                )
                active_text = str(src_active_map.get(seg["id"], seg["raw_text"]))
                if title_marker and not active_prefixed and active_text.strip():
                    active_text, _ = self._prepend_marker_if_needed(active_text, title_marker)
                    active_prefixed = True
                merged_active_map[new_seg_id] = active_text

        self._recompute_pauses(merged_segments)

        revisions: list[dict[str, Any]] = []
        active_revision_id: str | None = None
        if any_active_rev and merged_segments:
            ai_providers = [p for p in active_providers if p != "manual"]
            if ai_providers:
                chosen_provider = Counter(ai_providers).most_common(1)[0][0]
            else:
                chosen_provider = "manual"
            if chosen_provider not in ("stub", "google_agy", "local_llm", "manual"):
                chosen_provider = "manual"

            raw_inputs = [SegmentInput(id=s["id"], text=s["raw_text"]) for s in merged_segments]
            full_text = "\n\n".join(
                merged_active_map[s["id"]].strip()
                for s in merged_segments
                if merged_active_map[s["id"]].strip()
            )
            retention_score, flagged_ids = compute_retention_score(raw_inputs, merged_active_map)
            active_revision_id = str(uuid.uuid4())
            revisions.append(
                {
                    "id": active_revision_id,
                    "provider": chosen_provider,
                    "model_name": "stitched_carryover",
                    "prompt_version": "stitch_v1",
                    "parent_revision_id": None,
                    "segment_map": merged_active_map,
                    "full_refined_text": full_text,
                    "retention_score": retention_score,
                    "flagged_segment_ids": flagged_ids,
                }
            )

        rec_title = (title or "").strip() or (
            "Stitched: " + " + ".join(d["title"] for d in details[:2])
            + (f" (+{len(details) - 2})" if len(details) > 2 else "")
        )
        engine = details[0]["transcription_engine"]

        stitched_rec_dict: dict[str, Any] = {
            "title": rec_title,
            "status": "ready",
            "transcription_engine": engine,
            "total_duration_ms": new_dur_ms,
            "is_stitched": True,
            "spectrogram_path": merged_spec_path,
        }
        if not all_have_audio:
            stitched_rec_dict["active_audio_asset_id"] = None

        stitched_bundle = {
            "recording": stitched_rec_dict,
            "audio_asset": stitched_audio_asset,
            "clips": merged_clips,
            "segments": merged_segments,
            "revisions": revisions,
            "active_revision_id": active_revision_id,
        }
        stitched_detail = self.repo.commit_stitch_atomic(stitched_bundle)
        if all_have_audio and self.settings.auto_discard_audio:
            self._discard_audio_for_recording(stitched_detail["id"])
            stitched_detail = self.get_recording_detail(stitched_detail["id"])
        self._emit_recording_updated(stitched_detail["id"], "ready")
        return stitched_detail

    def get_recording_audio_path(self, recording_id: str) -> Path:
        detail = self.get_recording_detail(recording_id)
        if not detail.get("has_audio"):
            raise KeyError("Audio was discarded for this recording.")
        asset = detail.get("audio_asset")
        if asset is None:
            raise KeyError("Audio was discarded for this recording.")
        wav_path = Path(asset["file_path"])
        if not wav_path.is_file():
            raise KeyError("Audio was discarded for this recording.")
        return wav_path

    def _ensure_spectrogram_file(self, recording_id: str) -> Path:
        detail = self.get_recording_detail(recording_id)
        spec_raw = detail.get("spectrogram_path")
        if spec_raw and str(spec_raw).strip():
            spec_candidate = Path(str(spec_raw))
            if spec_candidate.is_file():
                return spec_candidate

        if detail.get("has_audio"):
            asset = detail.get("audio_asset")
            if asset is not None:
                legacy_spec = self._spec_path(asset["id"])
                if legacy_spec.is_file():
                    self.repo.set_recording_spectrogram_path(recording_id, str(legacy_spec))
                    return legacy_spec
                wav_path = Path(asset["file_path"])
                if wav_path.is_file():
                    compute_spectrogram(wav_path, legacy_spec)
                    self.repo.set_recording_spectrogram_path(recording_id, str(legacy_spec))
                    return legacy_spec

        raise KeyError("Spectrogram not available for this recording.")

    def get_spectrogram_info(self, recording_id: str) -> dict[str, Any]:
        spec_path = self._ensure_spectrogram_file(recording_id)
        meta, _ = load_spectrogram(spec_path)
        return meta

    def get_spectrogram_binary(self, recording_id: str) -> tuple[dict[str, Any], bytes]:
        spec_path = self._ensure_spectrogram_file(recording_id)
        return load_spectrogram(spec_path)

    def export_recording_plaintext(
        self,
        recording_id: str,
        *,
        version: Literal["active", "raw"] = "active",
        include_timestamps: bool = False,
    ) -> tuple[str, str]:
        detail = self.get_recording_detail(recording_id)
        filename = sanitize_export_filename(str(detail.get("title") or ""), ext=".txt")
        plaintext = format_recording_plaintext(
            detail,
            version=version,
            include_timestamps=include_timestamps,
        )
        return filename, plaintext

    def email_recording_plaintext(
        self,
        recording_id: str,
        *,
        to_email: str | None = None,
        subject: str | None = None,
        version: Literal["active", "raw"] = "active",
        include_timestamps: bool = False,
        attach_txt: bool = False,
    ) -> dict[str, Any]:
        detail = self.get_recording_detail(recording_id)
        target_email = (to_email or self.settings.default_email_to or "").strip()
        if not target_email:
            raise ValueError("Recipient email address is required.")

        if not self.settings.smtp_host:
            raise ValueError(
                "SMTP email is not configured yet. Configure SMTP Host in Settings and set "
                "SMTP_PASSWORD in .env (see .env.example)."
            )

        from_email = self.settings.smtp_from_email or self.settings.smtp_username
        if not from_email:
            raise ValueError(
                "SMTP sender email (From Email or Username) is not configured."
            )

        if self.settings.smtp_username and not self.settings.smtp_password:
            raise ValueError("SMTP_PASSWORD is not set in .env or environment variables.")

        filename, plaintext = self.export_recording_plaintext(
            recording_id,
            version=version,
            include_timestamps=include_timestamps,
        )
        resolved_subject = (subject or "").strip() or (
            f"OpenPlaud Transcript: {detail.get('title') or 'Untitled Recording'}"
        )
        return send_transcript_email(
            smtp_host=self.settings.smtp_host,
            smtp_port=self.settings.smtp_port,
            smtp_username=self.settings.smtp_username,
            smtp_password=self.settings.smtp_password,
            from_email=from_email,
            to_email=target_email,
            subject=resolved_subject,
            body_text=plaintext,
            use_tls=self.settings.smtp_use_tls,
            attachment_filename=filename if attach_txt else None,
        )
