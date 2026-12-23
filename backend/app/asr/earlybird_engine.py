"""Local streaming ASR provider backed by vendored Earlybird-29M."""

from __future__ import annotations

import importlib.util
import math
import os
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

import numpy as np
from scipy.signal import resample_poly

from backend.app.asr.base import (
    ASRProvider,
    SegmentResult,
    TranscriptionResult,
    WordResult,
)

if TYPE_CHECKING:
    from backend.app.audio.vad import VADSegment

DEFAULT_EARLYBIRD_REPO = "sahilmahendrakar/Earlybird-29M"
TARGET_SAMPLE_RATE = 16000
_VENDOR_EARLYBIRD_PATH = Path(__file__).resolve().parents[2] / "vendor" / "earlybird.py"

_MODEL_LOCK = threading.Lock()
_MODEL_CACHE: dict[tuple[str, int], Any] = {}
_EARLYBIRD_CLS: Any | None = None


def _load_vendor_earlybird_class() -> Any:
    """Load Earlybird from backend/vendor/earlybird.py without modifying it."""
    global _EARLYBIRD_CLS
    if _EARLYBIRD_CLS is not None:
        return _EARLYBIRD_CLS

    # Phase 0 fix: prevent expired cached HuggingFace tokens from causing HTTP 401.
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"

    spec = importlib.util.spec_from_file_location(
        "openplaud_vendor_earlybird",
        str(_VENDOR_EARLYBIRD_PATH),
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load spec for {_VENDOR_EARLYBIRD_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    _EARLYBIRD_CLS = module.Earlybird
    return _EARLYBIRD_CLS


def _get_earlybird_model(repo: str, threads: int) -> Any:
    """Thread-safe lazy singleton loader keyed by (repo, threads)."""
    key = (repo, threads)
    with _MODEL_LOCK:
        cached = _MODEL_CACHE.get(key)
        if cached is not None:
            return cached
        # Ensure implicit token remains disabled before invoking from_pretrained().
        os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
        earlybird_cls = _load_vendor_earlybird_class()
        model = earlybird_cls.from_pretrained(repo, threads=threads)
        _MODEL_CACHE[key] = model
        return model


def _ensure_16k_mono_f32(samples_f32: np.ndarray, sr: int) -> np.ndarray:
    """Normalize input waveform to 1-D float32 mono at 16 kHz."""
    audio = np.asarray(samples_f32, dtype=np.float32)
    if audio.ndim > 1:
        audio = audio.mean(axis=-1).astype(np.float32, copy=False)
    if sr != TARGET_SAMPLE_RATE and audio.size > 0:
        g = math.gcd(int(sr), TARGET_SAMPLE_RATE)
        up = TARGET_SAMPLE_RATE // g
        down = int(sr) // g
        audio = resample_poly(audio, up, down).astype(np.float32, copy=False)
    return audio


class EarlybirdASREngine(ASRProvider):
    """Streaming ASR engine using Earlybird-29M on CPU."""

    engine_name = "earlybird"
    STEP_SAMPLES = 1280  # 80 ms at 16 kHz
    LOOKBACK_MS = 220  # Calibrated from Phase 0 smoke test (mean lag +320 ms, min_s=240 ms)

    def __init__(self, repo: str = DEFAULT_EARLYBIRD_REPO, threads: int = 1) -> None:
        self.repo = repo
        self.threads = threads

    def get_model(self) -> Any:
        """Return the cached singleton Earlybird model instance (thread-safe)."""
        return _get_earlybird_model(self.repo, self.threads)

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

        eb = self.get_model()
        scale = TARGET_SAMPLE_RATE / sr if sr != TARGET_SAMPLE_RATE else 1.0

        results: list[SegmentResult] = []
        total_infer_s = 0.0
        total_speech_samples = 0

        for idx, seg in enumerate(vad_segments):
            s_idx = max(0, int(round(seg.start_sample * scale)))
            e_idx = min(audio.shape[0], int(round(seg.end_sample * scale)))
            chunk_audio = audio[s_idx:e_idx]
            if chunk_audio.size == 0:
                continue

            total_speech_samples += int(chunk_audio.shape[0])
            word_first_seen: dict[int, tuple[str, float]] = {}

            def _record_update(update: Any) -> None:
                upd_time = float(update.time)
                for w_idx, (w_str, _conf) in enumerate(update.words):
                    prev = word_first_seen.get(w_idx)
                    if prev is None or prev[0] != w_str:
                        word_first_seen[w_idx] = (w_str, upd_time)

            # Fresh stream per VAD segment to avoid leaking KV/conv state across pauses.
            stream = eb.stream(guess=2)
            t0 = time.perf_counter()
            pos = 0
            n_samples = int(chunk_audio.shape[0])
            while pos < n_samples:
                piece = chunk_audio[pos : pos + self.STEP_SAMPLES]
                pos += int(piece.shape[0])
                for upd in stream.feed(piece):
                    _record_update(upd)
            final_update = stream.finish()
            _record_update(final_update)
            total_infer_s += time.perf_counter() - t0

            final_text = str(final_update.text).strip()
            final_words = list(final_update.words)
            final_time_s = float(final_update.time)

            # Commit every word from final_update regardless of confidence.
            word_results: list[WordResult] = []
            if final_words:
                seg_start = int(seg.start_ms)
                seg_end = max(seg_start, int(seg.end_ms))
                w_starts: list[int] = []
                for w_idx, (w_str, _w_conf) in enumerate(final_words):
                    entry = word_first_seen.get(w_idx)
                    first_seen_s = entry[1] if entry is not None else final_time_s
                    raw_ms = seg_start + int(round(first_seen_s * 1000.0)) - self.LOOKBACK_MS
                    clamped = max(seg_start, min(seg_end, raw_ms))
                    if w_idx > 0:
                        clamped = max(clamped, w_starts[w_idx - 1])
                    w_starts.append(clamped)

                n_words = len(final_words)
                for w_idx, (w_str, w_conf) in enumerate(final_words):
                    w_start = w_starts[w_idx]
                    if w_idx < n_words - 1:
                        w_end = max(w_start, w_starts[w_idx + 1])
                    else:
                        w_end = max(w_start, seg_end)
                    word_results.append(
                        WordResult(
                            word=str(w_str),
                            start_ms=w_start,
                            end_ms=w_end,
                            confidence=float(w_conf),
                            timing_source="earlybird_stream",
                        )
                    )

            seg_result = SegmentResult(
                start_ms=int(seg.start_ms),
                end_ms=int(seg.end_ms),
                pause_before_ms=int(seg.pause_before_ms),
                text=final_text,
                words=word_results,
            )
            results.append(seg_result)
            if progress_cb is not None:
                progress_cb(idx, total_segments, seg_result)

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
