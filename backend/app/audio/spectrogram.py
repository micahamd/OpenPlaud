"""Pure NumPy/SciPy HTK Mel-spectrogram binary generator and reader (OPSP v1)."""

from __future__ import annotations

import functools
import struct
from pathlib import Path

import numpy as np
from scipy.signal import stft

from backend.app.audio.dsp import read_canonical_wav

MAGIC = b"OPSP"
VERSION = 1
HEADER_FMT = "<4sIIIIII"
_HEADER_SIZE = struct.calcsize(HEADER_FMT)
N_FFT = 512
HOP_LENGTH = 320
N_MELS = 64
FMIN = 20.0
FMAX = 8000.0
DB_MIN = -80.0
DB_MAX = 0.0


def _hz_to_mel(hz: np.ndarray | float) -> np.ndarray | float:
    return 2595.0 * np.log10(1.0 + np.asarray(hz, dtype=np.float64) / 700.0)


def _mel_to_hz(mel: np.ndarray | float) -> np.ndarray:
    return 700.0 * (10.0 ** (np.asarray(mel, dtype=np.float64) / 2595.0) - 1.0)


@functools.lru_cache(maxsize=8)
def _build_mel_filterbank(
    sr: int,
    n_fft: int,
    n_mels: int,
    fmin: float,
    fmax: float,
) -> np.ndarray:
    """Build a cached HTK triangular Mel filterbank of shape (n_mels, n_fft // 2 + 1)."""
    n_freqs = n_fft // 2 + 1
    fft_freqs = np.linspace(0.0, float(sr) / 2.0, n_freqs, dtype=np.float64)
    mel_min = _hz_to_mel(float(fmin))
    mel_max = _hz_to_mel(float(fmax))
    mel_points = np.linspace(mel_min, mel_max, n_mels + 2, dtype=np.float64)
    hz_points = _mel_to_hz(mel_points)

    fb = np.zeros((n_mels, n_freqs), dtype=np.float32)
    for m in range(n_mels):
        f_left = hz_points[m]
        f_center = hz_points[m + 1]
        f_right = hz_points[m + 2]
        denom_up = max(f_center - f_left, 1e-12)
        denom_down = max(f_right - f_center, 1e-12)
        lower = (fft_freqs - f_left) / denom_up
        upper = (f_right - fft_freqs) / denom_down
        fb[m] = np.maximum(0.0, np.minimum(lower, upper)).astype(np.float32)

    return fb


def _write_opsp_file(
    out_path: Path,
    matrix_u8: np.ndarray,
    *,
    sample_rate: int,
    hop_length: int,
    duration_ms: int,
) -> dict:
    """Write a contiguous uint8 (n_frames, n_mels) spectrogram matrix as OPSP v1."""
    arr = np.ascontiguousarray(matrix_u8, dtype=np.uint8)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D spectrogram matrix, got shape {arr.shape}.")
    n_frames, n_mels = int(arr.shape[0]), int(arr.shape[1])
    sr = int(sample_rate)
    hop = int(hop_length)
    dur_ms = int(duration_ms)

    resolved_out = Path(out_path)
    resolved_out.parent.mkdir(parents=True, exist_ok=True)
    header = struct.pack(
        HEADER_FMT,
        MAGIC,
        VERSION,
        sr,
        hop,
        n_mels,
        n_frames,
        dur_ms,
    )
    with resolved_out.open("wb") as fh:
        fh.write(header)
        fh.write(arr.tobytes())

    return {
        "spec_path": str(resolved_out),
        "sample_rate": sr,
        "hop_length": hop,
        "n_mels": n_mels,
        "n_frames": n_frames,
        "duration_ms": dur_ms,
        "frame_ms": hop * 1000 / sr if sr > 0 else 0.0,
    }


def compute_spectrogram(wav_path: Path, out_spec_path: Path) -> dict:
    """Compute a time-major uint8 HTK Mel-spectrogram and write OPSP binary file."""
    samples, sr = read_canonical_wav(Path(wav_path), dtype="float32")
    sr = int(sr)
    n_samples = int(samples.shape[0])
    duration_ms = int(round(n_samples * 1000 / sr)) if sr > 0 else 0

    if n_samples < N_FFT:
        padded = np.zeros(N_FFT, dtype=np.float32)
        if n_samples > 0:
            padded[:n_samples] = samples
        signal = padded
    else:
        signal = samples

    _, _, zxx = stft(
        signal,
        fs=sr,
        window="hann",
        nperseg=N_FFT,
        noverlap=N_FFT - HOP_LENGTH,
        nfft=N_FFT,
        boundary="zeros",
        padded=True,
        scaling="spectrum",
    )
    power = (np.abs(zxx) ** 2).astype(np.float32)
    fmax = min(FMAX, float(sr) / 2.0)
    fb = _build_mel_filterbank(sr, N_FFT, N_MELS, FMIN, fmax)
    mel_power = fb @ power
    mel_db = 10.0 * np.log10(np.maximum(mel_power, 1e-10))
    mel_db = np.clip(mel_db, DB_MIN, DB_MAX)
    norm = ((mel_db - DB_MIN) / (DB_MAX - DB_MIN)) * 255.0
    spec_u8 = np.ascontiguousarray(np.round(norm).astype(np.uint8).T, dtype=np.uint8)

    if spec_u8.shape[0] == 0:
        spec_u8 = np.zeros((1, N_MELS), dtype=np.uint8)

    return _write_opsp_file(
        Path(out_spec_path),
        spec_u8,
        sample_rate=sr,
        hop_length=HOP_LENGTH,
        duration_ms=duration_ms,
    )


def find_spectrogram_smart_snap_frame(
    matrix_u8: np.ndarray,
    target_frame: int,
    frame_ms: float,
    window_ms: int = 80,
) -> int:
    """Find the lowest-energy frame within ±window_ms of target_frame, strictly in [1, n_frames - 1]."""
    n_frames = int(matrix_u8.shape[0])
    if n_frames < 2:
        raise ValueError(f"Spectrogram needs at least 2 frames to snap, got {n_frames}.")
    win_frames = int(round(window_ms / frame_ms)) if frame_ms > 0 else 0
    start_f = max(1, int(target_frame) - max(0, win_frames))
    end_f = min(n_frames - 1, int(target_frame) + max(0, win_frames))
    if start_f > end_f:
        return max(1, min(n_frames - 1, int(target_frame)))
    window = matrix_u8[start_f : end_f + 1]
    means = np.mean(window, axis=1)
    best_offset = int(np.argmin(means))
    return int(start_f + best_offset)


def slice_spectrogram_binary(
    src_spec: Path,
    split_ms: int,
    out_part1: Path,
    out_part2: Path,
    smart_snap: bool = True,
    snap_window_ms: int = 80,
) -> dict:
    """Split an OPSP v1 spectrogram binary into two valid OPSP v1 files."""
    meta, raw_bytes = load_spectrogram(Path(src_spec))
    n_frames = int(meta["n_frames"])
    n_mels = int(meta["n_mels"])
    sample_rate = int(meta["sample_rate"])
    hop_length = int(meta["hop_length"])
    duration_ms = int(meta["duration_ms"])
    frame_ms = float(meta["frame_ms"])

    if n_frames < 2:
        raise ValueError(f"Cannot split spectrogram with fewer than 2 frames (got {n_frames}).")

    matrix = np.frombuffer(raw_bytes, dtype=np.uint8).reshape((n_frames, n_mels))
    if frame_ms > 0:
        raw_target = int(round(split_ms / frame_ms))
    else:
        raw_target = int(round((split_ms / max(1, duration_ms)) * n_frames))
    target_frame = max(1, min(n_frames - 1, raw_target))

    if smart_snap and n_frames >= 3:
        cut_frame = find_spectrogram_smart_snap_frame(
            matrix,
            target_frame=target_frame,
            frame_ms=frame_ms,
            window_ms=snap_window_ms,
        )
    else:
        cut_frame = target_frame

    effective_split_ms = max(
        1,
        min(max(1, duration_ms - 1), int(round(cut_frame * frame_ms))),
    )
    part1_dur = effective_split_ms
    part2_dur = max(1, duration_ms - effective_split_ms)

    meta1 = _write_opsp_file(
        Path(out_part1),
        matrix[:cut_frame],
        sample_rate=sample_rate,
        hop_length=hop_length,
        duration_ms=part1_dur,
    )
    meta2 = _write_opsp_file(
        Path(out_part2),
        matrix[cut_frame:],
        sample_rate=sample_rate,
        hop_length=hop_length,
        duration_ms=part2_dur,
    )
    return {
        "effective_split_ms": int(effective_split_ms),
        "split_frame": int(cut_frame),
        "part1": meta1,
        "part2": meta2,
    }


def stitch_spectrograms_binary(
    spec_entries: list[dict],
    out_spec: Path,
    trim_dead_air: bool = True,
    trim_margin_ms: int = 250,
    pause_gap_ms: int = 500,
) -> dict:
    """Concatenate multiple OPSP v1 spectrogram binaries with optional dead-air trim and pause gaps."""
    if not spec_entries:
        raise ValueError("spec_entries must not be empty.")

    base_sr: int | None = None
    base_hop: int | None = None
    base_mels: int | None = None
    base_frame_ms: float = 0.0

    parts: list[np.ndarray] = []
    clip_mappings: list[dict] = []
    cursor_ms = 0

    for idx, entry in enumerate(spec_entries):
        spec_path = Path(entry["spec_path"])
        meta, raw_bytes = load_spectrogram(spec_path)
        sr = int(meta["sample_rate"])
        hop = int(meta["hop_length"])
        n_mels = int(meta["n_mels"])
        n_frames = int(meta["n_frames"])
        frame_ms = float(meta["frame_ms"])
        src_dur_ms = int(entry.get("duration_ms") or meta["duration_ms"])

        if base_sr is None:
            base_sr = sr
            base_hop = hop
            base_mels = n_mels
            base_frame_ms = frame_ms
        elif sr != base_sr or hop != base_hop or n_mels != base_mels:
            raise ValueError(
                f"Spectrogram format mismatch for {spec_path}: "
                f"got ({sr}, {hop}, {n_mels}), expected ({base_sr}, {base_hop}, {base_mels})."
            )

        if n_frames <= 0:
            raise ValueError(f"Spectrogram has no frames: {spec_path}")

        matrix = np.frombuffer(raw_bytes, dtype=np.uint8).reshape((n_frames, n_mels))
        trim_start_frame = 0
        trim_end_frame = n_frames

        if trim_dead_air and frame_ms > 0:
            speech_start_ms = entry.get("speech_start_ms")
            speech_end_ms = entry.get("speech_end_ms")
            if speech_start_ms is not None and speech_end_ms is not None:
                t_start_ms = max(0, int(speech_start_ms) - int(trim_margin_ms))
                t_end_ms = min(src_dur_ms, int(speech_end_ms) + int(trim_margin_ms))
                sf = max(0, min(n_frames - 1, int(round(t_start_ms / frame_ms))))
                ef = max(sf + 1, min(n_frames, int(round(t_end_ms / frame_ms))))
                if 0 <= sf < ef <= n_frames:
                    trim_start_frame = sf
                    trim_end_frame = ef

        trim_start_ms = 0 if trim_start_frame == 0 else int(round(trim_start_frame * frame_ms))
        if trim_end_frame == n_frames:
            trim_end_ms = src_dur_ms
        else:
            trim_end_ms = max(
                trim_start_ms + 1,
                min(src_dur_ms, int(round(trim_end_frame * frame_ms))),
            )

        gap_frames = int(round(pause_gap_ms / base_frame_ms)) if (idx > 0 and pause_gap_ms > 0 and base_frame_ms > 0) else 0
        if gap_frames > 0:
            parts.append(np.zeros((gap_frames, base_mels), dtype=np.uint8))
            cursor_ms += int(round(gap_frames * base_frame_ms))

        clip_slice = matrix[trim_start_frame:trim_end_frame]
        parts.append(clip_slice)

        clip_dur_ms = max(1, trim_end_ms - trim_start_ms)
        tl_start_ms = cursor_ms
        tl_end_ms = tl_start_ms + clip_dur_ms
        cursor_ms = tl_end_ms

        clip_mappings.append(
            {
                "index": idx,
                "trim_start_ms": int(trim_start_ms),
                "trim_end_ms": int(trim_end_ms),
                "timeline_start_ms": int(tl_start_ms),
                "timeline_end_ms": int(tl_end_ms),
            }
        )

    assert base_sr is not None and base_hop is not None and base_mels is not None
    merged_matrix = np.ascontiguousarray(np.concatenate(parts, axis=0), dtype=np.uint8)
    total_frames = int(merged_matrix.shape[0])
    total_ms = int(cursor_ms)

    _write_opsp_file(
        Path(out_spec),
        merged_matrix,
        sample_rate=base_sr,
        hop_length=base_hop,
        duration_ms=total_ms,
    )
    return {
        "spec_path": str(Path(out_spec)),
        "duration_ms": total_ms,
        "n_frames": total_frames,
        "clip_mappings": clip_mappings,
    }


def load_spectrogram(spec_path: Path) -> tuple[dict, bytes]:
    """Read and validate an OPSP v1 spectrogram binary file."""
    path = Path(spec_path)
    data = path.read_bytes()
    if len(data) < _HEADER_SIZE:
        raise ValueError(f"Spectrogram file too short: {len(data)} bytes (expected >= {_HEADER_SIZE}).")

    magic, version, sample_rate, hop_length, n_mels, n_frames, duration_ms = struct.unpack(
        HEADER_FMT, data[:_HEADER_SIZE]
    )
    if magic != MAGIC:
        raise ValueError(f"Invalid spectrogram magic: {magic!r} (expected {MAGIC!r}).")
    if version != VERSION:
        raise ValueError(f"Unsupported spectrogram version: {version} (expected {VERSION}).")

    raw = data[_HEADER_SIZE:]
    expected_bytes = int(n_frames) * int(n_mels)
    if len(raw) != expected_bytes:
        raise ValueError(
            f"Spectrogram payload size mismatch: got {len(raw)} bytes, expected {expected_bytes}."
        )

    metadata = {
        "spec_path": str(path),
        "sample_rate": int(sample_rate),
        "hop_length": int(hop_length),
        "n_mels": int(n_mels),
        "n_frames": int(n_frames),
        "duration_ms": int(duration_ms),
        "frame_ms": int(hop_length) * 1000 / int(sample_rate) if sample_rate > 0 else 0.0,
    }
    return metadata, raw
