"""Live microphone recorder and ffmpeg-based canonical WAV importer."""

from __future__ import annotations

import math
import shutil
import subprocess
import threading
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import sounddevice as sd
import soundfile as sf
from scipy.signal import resample_poly

from backend.app.audio.dsp import CANONICAL_SR, compute_sha256

_FALLBACK_FFMPEG = Path(r"C:\ffmpeg\bin\ffmpeg.exe")
_LEVEL_INTERVAL_S = 1.0 / 15.0


def _get_default_input_index() -> int | None:
    """Safely extract the default input device index from sounddevice."""
    try:
        default_dev = sd.default.device
        if isinstance(default_dev, (tuple, list)):
            idx = default_dev[0]
        else:
            idx = default_dev[0]
        if idx is None or int(idx) < 0:
            return None
        return int(idx)
    except Exception:
        return None


def list_input_devices() -> list[dict]:
    """Return metadata dicts for all PortAudio devices with input channels."""
    default_input_idx = _get_default_input_index()
    devices = sd.query_devices()
    results: list[dict] = []
    for idx, dev in enumerate(devices):
        max_in = int(dev.get("max_input_channels", 0))
        if max_in > 0:
            results.append(
                {
                    "index": int(idx),
                    "name": str(dev.get("name", "")),
                    "max_input_channels": max_in,
                    "default_samplerate": float(dev.get("default_samplerate", 0.0)),
                    "is_default": default_input_idx is not None and int(idx) == default_input_idx,
                }
            )
    return results


class AudioRecorder:
    """Thread-safe mono 16 kHz PCM_16 microphone recorder with PortAudio rate fallback."""

    def __init__(
        self,
        output_wav: Path,
        device_index: int | None = None,
        target_sr: int = CANONICAL_SR,
        level_callback: Callable[[dict], None] | None = None,
        pcm_callback: Callable[[np.ndarray], None] | None = None,
        flush_interval_s: float = 1.0,
    ) -> None:
        self.output_wav = Path(output_wav)
        self.device_index = device_index
        self.target_sr = int(target_sr)
        self.level_callback = level_callback
        self.pcm_callback = pcm_callback
        self.flush_interval_s = float(flush_interval_s)

        self._lock = threading.Lock()
        self._sf: sf.SoundFile | None = None
        self._stream: sd.InputStream | None = None
        self._frames_written: int = 0
        self._capture_sr: int = int(target_sr)
        self._is_recording: bool = False
        self._is_paused: bool = False
        self._stopped: bool = False
        self._stop_result: dict | None = None
        self._last_flush_time: float = 0.0
        self._last_level_time: float = 0.0

    @property
    def is_recording(self) -> bool:
        with self._lock:
            return self._is_recording

    @property
    def is_paused(self) -> bool:
        with self._lock:
            return self._is_paused

    def pause(self) -> None:
        """Pause frame capture and active elapsed duration tracking."""
        with self._lock:
            if not self._is_recording:
                raise RuntimeError("AudioRecorder is not recording.")
            self._is_paused = True

    def resume(self) -> None:
        """Resume frame capture and active elapsed duration tracking."""
        with self._lock:
            if not self._is_recording:
                raise RuntimeError("AudioRecorder is not recording.")
            self._is_paused = False

    @property
    def elapsed_ms(self) -> int:
        with self._lock:
            return int(round(self._frames_written * 1000 / self.target_sr)) if self.target_sr > 0 else 0

    @property
    def capture_sample_rate(self) -> int:
        with self._lock:
            return self._capture_sr

    def _query_fallback_samplerate(self) -> int:
        """Query the selected (or default) input device's default sample rate."""
        if self.device_index is not None:
            info = sd.query_devices(self.device_index, kind="input")
        else:
            default_idx = _get_default_input_index()
            if default_idx is not None:
                info = sd.query_devices(default_idx, kind="input")
            else:
                info = sd.query_devices(kind="input")
        return int(round(float(info["default_samplerate"])))

    def _audio_callback(self, indata: np.ndarray, frames: int, time_info, status) -> None:
        del frames, time_info, status
        arr = np.asarray(indata, dtype=np.float32)
        if arr.ndim > 1:
            mono = arr[:, 0] if arr.shape[1] == 1 else np.mean(arr, axis=1)
        else:
            mono = arr

        capture_sr = self._capture_sr
        if capture_sr != self.target_sr and mono.size > 0:
            g = math.gcd(self.target_sr, capture_sr)
            up = self.target_sr // g
            down = capture_sr // g
            mono = resample_poly(mono, up, down).astype(np.float32, copy=False)

        mono = np.nan_to_num(mono, nan=0.0, posinf=1.0, neginf=-1.0)
        mono_clipped = np.clip(mono, -1.0, 1.0)
        pcm16 = np.round(mono_clipped * 32767.0).astype(np.int16)

        if mono_clipped.size > 0:
            rms = float(np.sqrt(np.mean(mono_clipped * mono_clipped)))
            peak = float(np.max(np.abs(mono_clipped)))
        else:
            rms = 0.0
            peak = 0.0

        cb: Callable[[dict], None] | None = None
        payload: dict | None = None
        pcm_cb: Callable[[np.ndarray], None] | None = None

        with self._lock:
            if not self._is_recording or self._sf is None:
                return
            now = time.monotonic()
            if self._is_paused:
                if self.level_callback is not None and (now - self._last_level_time) >= _LEVEL_INTERVAL_S:
                    self._last_level_time = now
                    elapsed_ms = int(round(self._frames_written * 1000 / self.target_sr))
                    cb = self.level_callback
                    payload = {
                        "type": "level",
                        "rms": 0.0,
                        "peak": 0.0,
                        "elapsed_ms": elapsed_ms,
                        "is_paused": True,
                    }
            else:
                self._sf.write(pcm16)
                self._frames_written += int(pcm16.shape[0])
                if now - self._last_flush_time >= self.flush_interval_s:
                    self._sf.flush()
                    self._last_flush_time = now
                if self.level_callback is not None and (now - self._last_level_time) >= _LEVEL_INTERVAL_S:
                    self._last_level_time = now
                    elapsed_ms = int(round(self._frames_written * 1000 / self.target_sr))
                    cb = self.level_callback
                    payload = {
                        "type": "level",
                        "rms": rms,
                        "peak": peak,
                        "elapsed_ms": elapsed_ms,
                        "is_paused": False,
                    }
                pcm_cb = self.pcm_callback

        if pcm_cb is not None and mono_clipped.size > 0:
            try:
                pcm_cb(mono_clipped.copy())
            except Exception:
                pass

        if cb is not None and payload is not None:
            try:
                cb(payload)
            except Exception:
                pass

    def start(self) -> None:
        """Open output WAV and start capturing from the input device."""
        with self._lock:
            if self._is_recording:
                raise RuntimeError("AudioRecorder is already recording.")
            self.output_wav.parent.mkdir(parents=True, exist_ok=True)
            sound_file = sf.SoundFile(
                str(self.output_wav),
                mode="w",
                samplerate=self.target_sr,
                channels=1,
                subtype="PCM_16",
            )
            self._sf = sound_file
            self._frames_written = 0
            self._capture_sr = self.target_sr
            self._stopped = False
            self._stop_result = None
            self._last_flush_time = time.monotonic()
            self._last_level_time = 0.0
            self._is_paused = False
            self._is_recording = True

        stream: sd.InputStream | None = None
        try:
            try:
                stream = sd.InputStream(
                    samplerate=self.target_sr,
                    channels=1,
                    dtype="float32",
                    device=self.device_index,
                    callback=self._audio_callback,
                )
            except sd.PortAudioError:
                fallback_sr = self._query_fallback_samplerate()
                if fallback_sr <= 0:
                    raise
                with self._lock:
                    self._capture_sr = fallback_sr
                stream = sd.InputStream(
                    samplerate=fallback_sr,
                    channels=1,
                    dtype="float32",
                    device=self.device_index,
                    callback=self._audio_callback,
                )

            with self._lock:
                self._stream = stream
            stream.start()
        except Exception:
            if stream is not None:
                try:
                    stream.close()
                except Exception:
                    pass
            with self._lock:
                self._is_recording = False
                self._is_paused = False
                self._stream = None
                if self._sf is not None:
                    try:
                        self._sf.flush()
                    except Exception:
                        pass
                    try:
                        self._sf.close()
                    except Exception:
                        pass
                    self._sf = None
            raise

    def stop(self) -> dict:
        """Stop recording, close files, and return canonical WAV metadata (idempotent)."""
        with self._lock:
            if self._stopped and self._stop_result is not None:
                return dict(self._stop_result)
            stream = self._stream
            self._stream = None

        if stream is not None:
            try:
                stream.stop()
            finally:
                stream.close()

        with self._lock:
            self._is_recording = False
            self._is_paused = False
            sound_file = self._sf
            self._sf = None
            if sound_file is not None:
                sound_file.flush()
                sound_file.close()
            frames_written = self._frames_written

        duration_ms = int(round(frames_written * 1000 / self.target_sr)) if self.target_sr > 0 else 0
        sha256 = compute_sha256(self.output_wav) if self.output_wav.exists() else ""
        result = {
            "file_path": str(self.output_wav),
            "sample_rate": self.target_sr,
            "channels": 1,
            "duration_ms": duration_ms,
            "sha256": sha256,
        }

        with self._lock:
            self._stopped = True
            self._stop_result = dict(result)
        return result


def _resolve_ffmpeg(ffmpeg_path: str | None) -> str:
    """Locate ffmpeg from explicit path, PATH, or C:\\ffmpeg\\bin\\ffmpeg.exe."""
    if ffmpeg_path:
        return str(ffmpeg_path)
    which = shutil.which("ffmpeg")
    if which:
        return which
    if _FALLBACK_FFMPEG.is_file():
        return str(_FALLBACK_FFMPEG)
    raise FileNotFoundError("ffmpeg executable not found in PATH or C:\\ffmpeg\\bin\\ffmpeg.exe.")


def import_audio_to_canonical_wav(
    src_path: Path,
    dest_wav: Path,
    ffmpeg_path: str | None = None,
) -> dict:
    """Transcode any ffmpeg-supported audio file to canonical 16 kHz mono PCM_16 WAV."""
    src = Path(src_path)
    dest = Path(dest_wav)
    dest.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_exe = _resolve_ffmpeg(ffmpeg_path)

    proc = subprocess.run(
        [
            ffmpeg_exe,
            "-y",
            "-i",
            str(src),
            "-ac",
            "1",
            "-ar",
            str(CANONICAL_SR),
            "-c:a",
            "pcm_s16le",
            str(dest),
        ],
        capture_output=True,
        text=True,
        timeout=180,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed (exit {proc.returncode}): {proc.stderr.strip()}")

    info = sf.info(str(dest))
    duration_ms = int(round(info.frames * 1000 / CANONICAL_SR))
    return {
        "file_path": str(dest),
        "sample_rate": CANONICAL_SR,
        "channels": 1,
        "duration_ms": duration_ms,
        "sha256": compute_sha256(dest),
    }
