"""Silero ONNX Voice Activity Detection segmenter with long-segment splitting."""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass

import numpy as np
import torch
from scipy.signal import resample_poly
from silero_vad import get_speech_timestamps, load_silero_vad

from backend.app.audio.dsp import CANONICAL_SR

_SPLIT_MIN_OFFSET_MS = 18000
_ENERGY_WINDOW_MS = 100
_VAD_INFER_LOCK = threading.Lock()


@dataclass
class VADSegment:
    """Speech segment detected by VAD in canonical 16 kHz sample and ms units."""

    start_sample: int
    end_sample: int
    start_ms: int
    end_ms: int
    pause_before_ms: int


class SileroVADSegmenter:
    """Thread-safe lazy singleton wrapper around Silero VAD (ONNX)."""

    _load_lock = threading.Lock()
    _model = None

    @classmethod
    def _get_model(cls):
        if cls._model is None:
            with cls._load_lock:
                if cls._model is None:
                    cls._model = load_silero_vad(onnx=True)
        return cls._model

    @staticmethod
    def _prepare_mono_16k(samples: np.ndarray, sr: int) -> np.ndarray:
        """Convert arbitrary input waveform to contiguous 1-D float32 at 16 kHz."""
        arr = np.asarray(samples)
        if arr.ndim == 0:
            arr = arr.reshape(1)
        elif arr.ndim > 1:
            arr = arr[:, 0] if arr.shape[1] == 1 else np.mean(arr.astype(np.float32), axis=1)

        if np.issubdtype(arr.dtype, np.integer):
            if arr.dtype == np.int16:
                mono = arr.astype(np.float32) / 32768.0
            elif arr.dtype == np.int32:
                mono = arr.astype(np.float32) / 2147483648.0
            else:
                info = np.iinfo(arr.dtype)
                scale = float(max(abs(info.min), info.max)) or 1.0
                mono = arr.astype(np.float32) / scale
        else:
            mono = arr.astype(np.float32, copy=False)

        mono = np.nan_to_num(mono, nan=0.0, posinf=1.0, neginf=-1.0)
        sample_rate = int(sr)
        if sample_rate != CANONICAL_SR and mono.size > 0:
            g = math.gcd(CANONICAL_SR, sample_rate)
            up = CANONICAL_SR // g
            down = sample_rate // g
            mono = resample_poly(mono, up, down).astype(np.float32, copy=False)

        return np.ascontiguousarray(mono, dtype=np.float32)

    @staticmethod
    def _find_lowest_energy_cut(
        mono: np.ndarray,
        start: int,
        end: int,
        max_samples: int,
        min_offset_samples: int,
        win_samples: int,
    ) -> int:
        """Find the midpoint of the quietest 100 ms window inside the split search span."""
        search_upper = min(end, start + max_samples)
        if max_samples <= min_offset_samples:
            search_lower = start + max(1, max_samples // 2)
        else:
            search_lower = start + min_offset_samples

        search_lower = max(start + 1, min(search_upper, search_lower))
        if search_upper - search_lower >= win_samples:
            seg = mono[search_lower:search_upper].astype(np.float64, copy=False)
            csum = np.concatenate(([0.0], np.cumsum(seg * seg)))
            energies = csum[win_samples:] - csum[:-win_samples]
            best_rel = int(np.argmin(energies))
            cut = search_lower + best_rel + (win_samples // 2)
        else:
            cut = (search_lower + search_upper) // 2

        return int(max(start + 1, min(end - 1, cut)))

    def segment_waveform(
        self,
        samples: np.ndarray,
        sr: int = CANONICAL_SR,
        min_silence_ms: int = 1200,
        speech_pad_ms: int = 150,
        max_segment_ms: int = 25000,
    ) -> list[VADSegment]:
        """Detect speech spans and split any chunk longer than max_segment_ms."""
        mono = self._prepare_mono_16k(samples, sr)
        n = int(mono.shape[0])
        if n == 0:
            return []

        model = self._get_model()
        with _VAD_INFER_LOCK:
            raw_timestamps = get_speech_timestamps(
                torch.from_numpy(mono),
                model,
                sampling_rate=CANONICAL_SR,
                min_silence_duration_ms=int(min_silence_ms),
                speech_pad_ms=int(speech_pad_ms),
                return_seconds=False,
            )

        max_samples = max(2, int(round(max_segment_ms * CANONICAL_SR / 1000.0)))
        min_offset_samples = int(round(_SPLIT_MIN_OFFSET_MS * CANONICAL_SR / 1000.0))
        win_samples = int(round(_ENERGY_WINDOW_MS * CANONICAL_SR / 1000.0))

        spans: list[tuple[int, int]] = []
        for ts in raw_timestamps:
            s = max(0, min(n, int(ts["start"])))
            e = max(0, min(n, int(ts["end"])))
            if e <= s:
                continue

            while e - s > max_samples:
                cut = self._find_lowest_energy_cut(
                    mono=mono,
                    start=s,
                    end=e,
                    max_samples=max_samples,
                    min_offset_samples=min_offset_samples,
                    win_samples=win_samples,
                )
                spans.append((s, cut))
                s = cut

            if e > s:
                spans.append((s, e))

        spans.sort(key=lambda item: (item[0], item[1]))
        segments: list[VADSegment] = []
        prev_end_ms = 0
        for idx, (s, e) in enumerate(spans):
            start_ms = int(round(s * 1000 / CANONICAL_SR))
            end_ms = int(round(e * 1000 / CANONICAL_SR))
            pause_before_ms = start_ms if idx == 0 else max(0, start_ms - prev_end_ms)
            segments.append(
                VADSegment(
                    start_sample=s,
                    end_sample=e,
                    start_ms=start_ms,
                    end_ms=end_ms,
                    pause_before_ms=pause_before_ms,
                )
            )
            prev_end_ms = end_ms

        return segments
