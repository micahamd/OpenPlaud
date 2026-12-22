"""Deterministic DSP utilities for canonical 16 kHz mono PCM_16 WAV audio."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

CANONICAL_SR = 16000
_HASH_CHUNK_BYTES = 1024 * 1024


def compute_sha256(path: Path) -> str:
    """Compute the SHA-256 hex digest of a file using chunked reads."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            chunk = fh.read(_HASH_CHUNK_BYTES)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _to_mono_1d(samples: np.ndarray, dtype: str) -> np.ndarray:
    """Ensure audio array is 1-D contiguous mono in the requested dtype."""
    arr = np.asarray(samples)
    if arr.ndim == 0:
        arr = arr.reshape(1)
    elif arr.ndim > 1:
        if arr.shape[1] == 1:
            arr = arr[:, 0]
        elif dtype == "int16":
            mono_f = np.mean(arr.astype(np.float32), axis=1)
            arr = np.clip(np.round(mono_f), -32768.0, 32767.0).astype(np.int16)
        else:
            arr = np.mean(arr.astype(np.float32), axis=1)

    target_dtype = np.dtype(dtype)
    if arr.dtype != target_dtype:
        arr = arr.astype(target_dtype)
    return np.ascontiguousarray(arr)


def read_canonical_wav(path: Path, dtype: str = "float32") -> tuple[np.ndarray, int]:
    """Read a WAV file as a contiguous 1-D mono array and return (samples, sample_rate)."""
    samples, sr = sf.read(str(path), dtype=dtype, always_2d=False)
    mono = _to_mono_1d(samples, dtype=dtype)
    return mono, int(sr)


def _to_pcm16_1d(samples: np.ndarray) -> np.ndarray:
    """Convert a float or integer sample array safely to 1-D contiguous int16."""
    arr = np.asarray(samples)
    if arr.ndim == 0:
        arr = arr.reshape(1)
    elif arr.ndim > 1:
        if arr.shape[1] == 1:
            arr = arr[:, 0]
        elif np.issubdtype(arr.dtype, np.floating):
            arr = np.mean(arr.astype(np.float32), axis=1)
        else:
            arr = np.mean(arr.astype(np.float32), axis=1) / 32768.0

    if arr.dtype == np.int16:
        return np.ascontiguousarray(arr)
    if np.issubdtype(arr.dtype, np.floating):
        clean = np.nan_to_num(arr.astype(np.float32, copy=False), nan=0.0, posinf=1.0, neginf=-1.0)
        clipped = np.clip(clean, -1.0, 1.0)
        return np.ascontiguousarray(np.round(clipped * 32767.0).astype(np.int16))
    return np.ascontiguousarray(np.clip(arr, -32768, 32767).astype(np.int16))


def write_canonical_wav_pcm16(path: Path, samples: np.ndarray, sr: int = CANONICAL_SR) -> dict:
    """Write mono PCM_16 WAV file, creating parent directories, and return file metadata."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pcm16 = _to_pcm16_1d(samples)
    sample_rate = int(sr)
    sf.write(str(out_path), pcm16, sample_rate, subtype="PCM_16")
    frames = int(pcm16.shape[0])
    duration_ms = int(round(frames * 1000 / sample_rate)) if sample_rate > 0 else 0
    return {
        "file_path": str(out_path),
        "sample_rate": sample_rate,
        "channels": 1,
        "duration_ms": duration_ms,
        "sha256": compute_sha256(out_path),
        "frames": frames,
    }


def _resample_float32(samples: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Resample 1-D float32 audio cleanly via polyphase filtering."""
    if orig_sr == target_sr or samples.size == 0:
        return np.ascontiguousarray(samples, dtype=np.float32)
    g = math.gcd(int(orig_sr), int(target_sr))
    up = int(target_sr) // g
    down = int(orig_sr) // g
    resampled = resample_poly(samples.astype(np.float32, copy=False), up, down)
    return np.ascontiguousarray(resampled, dtype=np.float32)


def find_smart_snap_sample(
    samples_f32: np.ndarray,
    target_sample: int,
    sr: int = CANONICAL_SR,
    window_ms: int = 80,
) -> int:
    """Find a quiet zero-crossing sample near target_sample within +/- window_ms."""
    arr = _to_mono_1d(samples_f32, dtype="float32")
    n = int(arr.shape[0])
    if n < 2:
        raise ValueError("Audio must contain at least 2 samples to find a split point.")

    win = max(0, int(round(window_ms * sr / 1000.0)))
    lo = max(1, int(target_sample) - win)
    hi = min(n - 1, int(target_sample) + win)
    if lo > hi:
        return max(1, min(n - 1, int(target_sample)))

    sub = max(1, int(round(10 * sr / 1000.0)))
    span = hi - lo + 1

    if span <= sub:
        best_start = lo
        best_end = hi + 1
    else:
        seg = arr[lo : hi + 1].astype(np.float64, copy=False)
        csum = np.concatenate(([0.0], np.cumsum(seg * seg)))
        energies = csum[sub:] - csum[:-sub]
        best_rel = int(np.argmin(energies))
        best_start = lo + best_rel
        best_end = best_start + sub

    best_zc: int | None = None
    best_zc_key: tuple[float, int] | None = None
    for idx in range(best_start, best_end):
        if arr[idx - 1] * arr[idx] <= 0.0:
            key = (float(abs(arr[idx])), abs(idx - int(target_sample)))
            if best_zc_key is None or key < best_zc_key:
                best_zc_key = key
                best_zc = idx

    if best_zc is not None:
        return int(max(1, min(n - 1, best_zc)))

    rel_min = int(np.argmin(np.abs(arr[best_start:best_end])))
    return int(max(1, min(n - 1, best_start + rel_min)))


def slice_wav_lossless(
    src_wav: Path,
    split_ms: int,
    out_part1: Path,
    out_part2: Path,
    smart_snap: bool = True,
    snap_window_ms: int = 80,
) -> dict:
    """Split a PCM_16 WAV into two lossless PCM_16 halves with optional smart snapping."""
    samples, sr = sf.read(str(src_wav), dtype="int16", always_2d=False)
    samples = _to_mono_1d(samples, dtype="int16")
    sr = int(sr)
    n = int(samples.shape[0])
    if n < 2:
        raise ValueError("Source WAV must contain at least 2 samples to slice.")

    target_sample = int(round(split_ms * sr / 1000.0))
    target_sample = max(1, min(n - 1, target_sample))

    if smart_snap:
        cut = find_smart_snap_sample(
            samples.astype(np.float32) / 32768.0,
            target_sample,
            sr=sr,
            window_ms=snap_window_ms,
        )
    else:
        cut = target_sample

    cut = max(1, min(n - 1, int(cut)))
    part1 = samples[:cut]
    part2 = samples[cut:]
    assert len(part1) + len(part2) == len(samples)

    info1 = write_canonical_wav_pcm16(out_part1, part1, sr=sr)
    info2 = write_canonical_wav_pcm16(out_part2, part2, sr=sr)

    return {
        "effective_split_ms": int(round(cut * 1000 / sr)),
        "split_sample": int(cut),
        "part1": info1,
        "part2": info2,
    }


def _normalize_active_rms(
    seg: np.ndarray,
    sr: int,
    target_rms_dbfs: float,
) -> np.ndarray:
    """Normalize segment loudness using active 20 ms frames above -45 dBFS."""
    if seg.size == 0:
        return seg
    clean = np.nan_to_num(seg.astype(np.float32, copy=True), nan=0.0, posinf=1.0, neginf=-1.0)
    frame_len = max(1, int(round(20 * sr / 1000.0)))
    thresh_ms = (10.0 ** (-45.0 / 20.0)) ** 2

    if clean.size >= frame_len:
        num_frames = clean.size // frame_len
        frames = clean[: num_frames * frame_len].reshape(num_frames, frame_len)
        frame_ms = np.mean(frames * frames, axis=1)
        active = frame_ms > thresh_ms
        if np.any(active):
            active_rms = float(np.sqrt(np.mean(frame_ms[active])))
        else:
            active_rms = float(np.sqrt(np.mean(clean * clean)))
    else:
        active_rms = float(np.sqrt(np.mean(clean * clean)))

    if math.isfinite(active_rms) and active_rms > 1e-12:
        target_rms = 10.0 ** (target_rms_dbfs / 20.0)
        max_gain = 10.0 ** (18.0 / 20.0)
        gain = min(target_rms / active_rms, max_gain)
        clean *= np.float32(gain)

    peak = float(np.max(np.abs(clean)))
    if math.isfinite(peak) and peak > 0.98:
        clean *= np.float32(0.98 / peak)

    return np.nan_to_num(clean, nan=0.0, posinf=0.98, neginf=-0.98)


def _apply_fades(seg: np.ndarray, sr: int, fade_ms: int) -> np.ndarray:
    """Apply linear fade-in and fade-out ramps clamped to one quarter of segment length."""
    if seg.size == 0 or fade_ms <= 0:
        return seg
    fade_samples = int(round(fade_ms * sr / 1000.0))
    fade_len = min(fade_samples, seg.size // 4)
    if fade_len <= 0:
        return seg
    out = seg.copy()
    out[:fade_len] *= np.linspace(0.0, 1.0, fade_len, dtype=np.float32)
    out[-fade_len:] *= np.linspace(1.0, 0.0, fade_len, dtype=np.float32)
    return out


def stitch_wavs_smart(
    clips: list[dict],
    out_wav: Path,
    trim_dead_air: bool = True,
    trim_margin_ms: int = 250,
    pause_gap_ms: int = 500,
    fade_ms: int = 25,
    normalize_loudness: bool = True,
    target_rms_dbfs: float = -20.0,
) -> dict:
    """Trim, loudness-normalize, fade, and concatenate clips into a canonical 16 kHz WAV."""
    sr = CANONICAL_SR
    gap_samples = max(0, int(round(pause_gap_ms * sr / 1000.0)))
    pieces: list[np.ndarray] = []
    clip_mappings: list[dict] = []
    cursor = 0

    for idx, clip in enumerate(clips):
        wav_path = Path(clip["wav_path"])
        samples, clip_sr = read_canonical_wav(wav_path, dtype="float32")
        if clip_sr != sr:
            samples = _resample_float32(samples, clip_sr, sr)

        n = int(samples.shape[0])
        dur_ms = int(round(n * 1000 / sr)) if sr > 0 else 0
        speech_start_ms = clip.get("speech_start_ms")
        speech_end_ms = clip.get("speech_end_ms")

        if (
            trim_dead_air
            and speech_start_ms is not None
            and speech_end_ms is not None
            and int(speech_end_ms) > int(speech_start_ms)
        ):
            start_ms = max(0, int(speech_start_ms) - int(trim_margin_ms))
            end_ms = min(dur_ms, int(speech_end_ms) + int(trim_margin_ms))
            trim_start_sample = max(0, min(n, int(round(start_ms * sr / 1000.0))))
            trim_end_sample = max(trim_start_sample, min(n, int(round(end_ms * sr / 1000.0))))
        else:
            trim_start_sample = 0
            trim_end_sample = n

        seg = samples[trim_start_sample:trim_end_sample].astype(np.float32, copy=True)

        if normalize_loudness and seg.size > 0:
            seg = _normalize_active_rms(seg, sr=sr, target_rms_dbfs=target_rms_dbfs)

        seg = _apply_fades(seg, sr=sr, fade_ms=fade_ms)

        timeline_start = cursor
        timeline_end = cursor + int(seg.shape[0])
        clip_mappings.append(
            {
                "index": idx,
                "trim_start_ms": int(round(trim_start_sample * 1000 / sr)),
                "trim_end_ms": int(round(trim_end_sample * 1000 / sr)),
                "timeline_start_ms": int(round(timeline_start * 1000 / sr)),
                "timeline_end_ms": int(round(timeline_end * 1000 / sr)),
            }
        )

        pieces.append(seg)
        cursor = timeline_end

        if idx < len(clips) - 1 and gap_samples > 0:
            pieces.append(np.zeros(gap_samples, dtype=np.float32))
            cursor += gap_samples

    stitched = np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.float32)
    info = write_canonical_wav_pcm16(out_wav, stitched, sr=sr)
    info["clip_mappings"] = clip_mappings
    return info
