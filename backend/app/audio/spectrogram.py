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

    n_frames = int(spec_u8.shape[0])
    out_path = Path(out_spec_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    header = struct.pack(
        HEADER_FMT,
        MAGIC,
        VERSION,
        sr,
        HOP_LENGTH,
        N_MELS,
        n_frames,
        duration_ms,
    )
    with out_path.open("wb") as fh:
        fh.write(header)
        fh.write(spec_u8.tobytes())

    return {
        "spec_path": str(out_path),
        "sample_rate": sr,
        "hop_length": HOP_LENGTH,
        "n_mels": N_MELS,
        "n_frames": n_frames,
        "duration_ms": duration_ms,
        "frame_ms": HOP_LENGTH * 1000 / sr if sr > 0 else 0.0,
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
