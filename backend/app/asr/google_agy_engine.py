"""ASR provider backed by Google Antigravity CLI (`agy`) multimodal read_file."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from backend.app.asr.base import (
    ASRProvider,
    SegmentResult,
    TranscriptionResult,
    interpolate_word_timings,
)

if TYPE_CHECKING:
    from backend.app.audio.vad import VADSegment

DEFAULT_AGY_EXECUTABLE = r"C:\Users\micah\AppData\Local\agy\bin\agy.exe"
DEFAULT_AGY_MODEL = "gemini-helium-low"
TARGET_SAMPLE_RATE = 16000
_ALLOWED_TOOLS = {"read_file"}

_BATCH_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "segments": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "index": {"type": "integer"},
                    "text": {"type": "string"},
                },
                "required": ["index", "text"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["segments"],
    "additionalProperties": False,
}


def resolve_agy_executable(configured: str | None = None) -> str | None:
    """Resolve the `agy` CLI executable path from config, PATH, or default fallback."""
    if configured:
        cfg_path = Path(configured)
        if cfg_path.is_file():
            return str(cfg_path)
        found_cfg = shutil.which(configured)
        if found_cfg:
            return found_cfg

    found_path = shutil.which("agy")
    if found_path:
        return found_path

    fallback = Path(DEFAULT_AGY_EXECUTABLE)
    if fallback.is_file():
        return str(fallback)

    return None


def _parse_models_output(stdout: str) -> list[str]:
    models: list[str] = []
    for line in stdout.splitlines():
        stripped = line.strip()
        if not stripped or stripped.lower().startswith("fetching "):
            continue
        if "\t" in stripped:
            model_id = stripped.split("\t", 1)[0].strip()
            if model_id:
                models.append(model_id)
    return models


def list_google_models(agy_executable: str | None = None) -> dict[str, Any]:
    """List available Google Antigravity CLI (`agy`) models as {id, label} entries."""
    fallback_entry = {"id": "gemini-helium-low", "label": "Gemini Helium (Low)"}
    agy_path = resolve_agy_executable(agy_executable)
    if agy_path is None:
        return {
            "available": False,
            "models": [],
            "default_model": DEFAULT_AGY_MODEL,
            "error": "agy executable not found",
        }

    try:
        proc = subprocess.run(
            [agy_path, "models"],
            capture_output=True,
            text=True,
            timeout=20,
            encoding="utf-8",
            errors="replace",
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {
            "available": False,
            "models": [fallback_entry],
            "default_model": DEFAULT_AGY_MODEL,
            "error": str(exc),
        }

    if proc.returncode != 0:
        err_text = (proc.stderr or proc.stdout or "").strip()[:300] or f"exit code {proc.returncode}"
        return {
            "available": False,
            "models": [fallback_entry],
            "default_model": DEFAULT_AGY_MODEL,
            "error": err_text,
        }

    models: list[dict[str, str]] = []
    for raw_line in proc.stdout.splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.lower().startswith("fetching "):
            continue
        if "\t" in stripped:
            slug, label = stripped.split("\t", 1)
            slug = slug.strip()
            label = label.strip() or slug
            if slug:
                models.append({"id": slug, "label": label})

    if not models:
        models = [fallback_entry]

    return {
        "available": True,
        "models": models,
        "default_model": DEFAULT_AGY_MODEL,
        "error": None,
    }


def _parse_usage_summary(stdout: str) -> str:
    entries: list[str] = []
    gemini_entries: list[str] = []
    for line in stdout.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        parts = [p.strip() for p in stripped.split("\t")]
        if len(parts) >= 3:
            group, limit_name, pct = parts[0], parts[1], parts[2]
            item = f"{group}: {limit_name} {pct}"
            entries.append(item)
            if "gemini" in group.lower():
                gemini_entries.append(f"{limit_name} {pct}")
        else:
            entries.append(stripped)
    if gemini_entries:
        return "Gemini Models - " + ", ".join(gemini_entries)
    return "; ".join(entries)


def check_agy_status(
    agy_executable: str | None = None,
    model: str = DEFAULT_AGY_MODEL,
) -> dict[str, Any]:
    """Probe `agy models` and `agy usage` without leaking secrets or tokens."""
    exe = resolve_agy_executable(agy_executable)
    if exe is None:
        return {
            "available": False,
            "authenticated": False,
            "executable": None,
            "model": model,
            "model_available": False,
            "quota_summary": "agy executable not found",
        }

    available_models: list[str] = []
    models_ok = False
    usage_ok = False
    quota_summary = ""
    auth_error = False

    try:
        models_proc = subprocess.run(
            [exe, "models"],
            capture_output=True,
            text=True,
            timeout=20,
            encoding="utf-8",
            errors="replace",
        )
        models_ok = models_proc.returncode == 0
        if models_ok:
            available_models = _parse_models_output(models_proc.stdout)
        else:
            err_l = (models_proc.stderr or "").lower()
            if any(tok in err_l for tok in ("auth", "login", "unauthorized", "401")):
                auth_error = True
    except (OSError, subprocess.TimeoutExpired):
        models_ok = False

    try:
        usage_proc = subprocess.run(
            [exe, "usage"],
            capture_output=True,
            text=True,
            timeout=20,
            encoding="utf-8",
            errors="replace",
        )
        usage_ok = usage_proc.returncode == 0
        if usage_ok:
            quota_summary = _parse_usage_summary(usage_proc.stdout)
        else:
            err_l = (usage_proc.stderr or "").lower()
            if any(tok in err_l for tok in ("auth", "login", "unauthorized", "401")):
                auth_error = True
            if not quota_summary:
                quota_summary = "usage unavailable"
    except (OSError, subprocess.TimeoutExpired):
        usage_ok = False
        if not quota_summary:
            quota_summary = "usage check timed out"

    authenticated = (models_ok or usage_ok) and not auth_error and bool(available_models or (usage_ok and quota_summary))
    return {
        "available": True,
        "authenticated": authenticated,
        "executable": exe,
        "model": model,
        "model_available": model in available_models,
        "quota_summary": quota_summary,
    }


def _ensure_16k_mono_f32(samples_f32: np.ndarray, sr: int) -> np.ndarray:
    audio = np.asarray(samples_f32, dtype=np.float32)
    if audio.ndim > 1:
        audio = audio.mean(axis=-1).astype(np.float32, copy=False)
    if sr != TARGET_SAMPLE_RATE and audio.size > 0:
        g = math.gcd(int(sr), TARGET_SAMPLE_RATE)
        audio = resample_poly(audio, TARGET_SAMPLE_RATE // g, int(sr) // g).astype(
            np.float32, copy=False
        )
    return audio


def _parse_and_audit_stream_json(stdout: str) -> tuple[dict[str, Any] | None, list[str]]:
    """Parse NDJSON output from `agy --output-format stream-json` and audit tool calls."""
    result_envelope: dict[str, Any] | None = None
    tool_names: list[str] = []

    for raw_line in stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict):
            continue

        ev_type = event.get("event")
        if ev_type == "result" and isinstance(event.get("result"), dict):
            result_envelope = event["result"]
        elif ev_type == "step_update":
            su = event.get("step_update")
            if isinstance(su, dict) and su.get("step_type") == "tool":
                t_name = su.get("tool_name")
                if isinstance(t_name, str) and t_name:
                    tool_names.append(t_name)

    return result_envelope, tool_names


class GoogleAgyASREngine(ASRProvider):
    """Batch ASR engine invoking `agy` with isolated temp WAVs and read_file auditing."""

    engine_name = "google_agy"

    def __init__(
        self,
        agy_executable: str | None = None,
        model: str = DEFAULT_AGY_MODEL,
        batch_size: int = 8,
        timeout_s: int = 180,
    ) -> None:
        self.agy_executable = agy_executable
        self.model = model
        self.batch_size = max(1, int(batch_size))
        self.timeout_s = int(timeout_s)

    def _run_batch(self, temp_dir: Path, entries: list[tuple[int, str]]) -> dict[int, str]:
        if not entries:
            return {}

        agy_path = resolve_agy_executable(self.agy_executable)
        if agy_path is None:
            raise RuntimeError(
                f"Google Antigravity CLI (agy) not found (checked config, PATH, and {DEFAULT_AGY_EXECUTABLE})"
            )

        schema_path = temp_dir / "batch_schema.json"
        schema_path.write_text(json.dumps(_BATCH_SCHEMA, indent=2), encoding="utf-8")

        listing = "\n".join(f"- index {idx}: {filename}" for idx, filename in entries)
        prompt = (
            "You are a verbatim English audio transcriber. "
            "Call the read_file tool on EVERY WAV file listed below in the current directory. "
            "Transcribe the spoken English in each file verbatim with natural punctuation, "
            "without summarizing, omitting, or dropping any words. "
            "NEVER run shell commands, terminal commands, or scripts. "
            "Return ONLY the structured JSON matching the schema with one entry per listed index.\n\n"
            f"Audio files:\n{listing}"
        )

        # Phase 0 requirement: ALL flags MUST precede --print <prompt>.
        cmd = [
            agy_path,
            "--output-format",
            "stream-json",
            "--json-schema",
            str(schema_path),
            "--disable-slash-commands",
            "--model",
            self.model,
            "--print",
            prompt,
        ]

        try:
            proc = subprocess.run(
                cmd,
                cwd=str(temp_dir),
                capture_output=True,
                text=True,
                timeout=self.timeout_s,
                encoding="utf-8",
                errors="replace",
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"agy transcription timed out after {self.timeout_s}s") from exc

        envelope, tool_names = _parse_and_audit_stream_json(proc.stdout)

        disallowed = [name for name in tool_names if name not in _ALLOWED_TOOLS]
        if disallowed:
            unique_bad = ", ".join(sorted(set(disallowed)))
            raise RuntimeError(f"agy invoked disallowed tool(s) during transcription: {unique_bad}")

        if proc.returncode != 0:
            err_detail = (proc.stderr or proc.stdout or "").strip()[:500]
            raise RuntimeError(f"agy exited with code {proc.returncode}: {err_detail}")

        if envelope is None:
            raise RuntimeError("agy stream-json output did not contain a final result event")

        payload = envelope.get("structured_output")
        if not isinstance(payload, dict) or not isinstance(payload.get("segments"), list):
            raise RuntimeError("agy result event missing structured_output.segments list")

        transcribed: dict[int, str] = {}
        for item in payload["segments"]:
            if not isinstance(item, dict):
                continue
            if "index" in item and "text" in item and isinstance(item["text"], str):
                transcribed[int(item["index"])] = item["text"].strip()
        return transcribed

    def transcribe_segments(
        self,
        samples_f32: np.ndarray,
        sr: int,
        vad_segments: list[VADSegment],
        progress_cb: Callable[[int, int, SegmentResult], None] | None = None,
    ) -> TranscriptionResult:
        audio = _ensure_16k_mono_f32(samples_f32, sr)
        total_segments = len(vad_segments)
        if total_segments == 0 or audio.size == 0:
            return TranscriptionResult(
                engine=self.engine_name,
                segments=[],
                total_duration_ms=0,
                inference_seconds=0.0,
                rtf=0.0,
            )

        scale = TARGET_SAMPLE_RATE / sr if sr != TARGET_SAMPLE_RATE else 1.0
        indexed_chunks: list[tuple[int, VADSegment, np.ndarray]] = []
        total_speech_samples = 0

        for idx, seg in enumerate(vad_segments):
            s_idx = max(0, int(round(seg.start_sample * scale)))
            e_idx = min(audio.shape[0], int(round(seg.end_sample * scale)))
            chunk = audio[s_idx:e_idx]
            if chunk.size == 0:
                continue
            indexed_chunks.append((idx, seg, chunk))
            total_speech_samples += int(chunk.shape[0])

        if not indexed_chunks:
            return TranscriptionResult(
                engine=self.engine_name,
                segments=[],
                total_duration_ms=0,
                inference_seconds=0.0,
                rtf=0.0,
            )

        results: list[SegmentResult] = []
        t0 = time.perf_counter()

        for batch_start in range(0, len(indexed_chunks), self.batch_size):
            batch = indexed_chunks[batch_start : batch_start + self.batch_size]
            with tempfile.TemporaryDirectory(prefix="openplaud_agy_asr_") as tmpdir:
                tmp_path = Path(tmpdir)
                entries: list[tuple[int, str]] = []
                for idx, _seg, chunk in batch:
                    filename = f"seg_{idx}.wav"
                    sf.write(str(tmp_path / filename), chunk, TARGET_SAMPLE_RATE, subtype="PCM_16")
                    entries.append((idx, filename))

                batch_texts = self._run_batch(tmp_path, entries)

                # Retry once per missing index as a single-file call.
                for idx, filename in entries:
                    if idx not in batch_texts:
                        single_texts = self._run_batch(tmp_path, [(idx, filename)])
                        if idx in single_texts:
                            batch_texts[idx] = single_texts[idx]

                for idx, seg, _chunk in batch:
                    text = batch_texts.get(idx, "").strip()
                    words = interpolate_word_timings(
                        text=text,
                        start_ms=int(seg.start_ms),
                        end_ms=int(seg.end_ms),
                        confidence=1.0,
                        timing_source="vad_interpolated",
                    )
                    seg_result = SegmentResult(
                        start_ms=int(seg.start_ms),
                        end_ms=int(seg.end_ms),
                        pause_before_ms=int(seg.pause_before_ms),
                        text=text,
                        words=words,
                    )
                    results.append(seg_result)
                    if progress_cb is not None:
                        progress_cb(idx, total_segments, seg_result)

        total_infer_s = time.perf_counter() - t0
        total_speech_s = total_speech_samples / TARGET_SAMPLE_RATE
        total_duration_ms = int(round(total_speech_s * 1000.0))
        rtf = total_infer_s / total_speech_s if total_speech_s > 0 else 0.0

        return TranscriptionResult(
            engine=self.engine_name,
            segments=results,
            total_duration_ms=total_duration_ms,
            inference_seconds=total_infer_s,
            rtf=rtf,
        )
