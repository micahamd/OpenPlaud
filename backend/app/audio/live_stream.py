"""Live streaming Earlybird transcription session driven by Silero ONNX VAD."""

from __future__ import annotations

import queue
import threading
import time
from collections import deque
from collections.abc import Callable
from typing import Any

import numpy as np
import torch
from silero_vad import load_silero_vad

from backend.app.asr.earlybird_engine import EarlybirdASREngine

_SAMPLE_RATE = 16000
_VAD_FRAME_SAMPLES = 512  # 32 ms at 16 kHz
_EARLYBIRD_STEP_SAMPLES = 1280  # 80 ms at 16 kHz
_PRE_ROLL_FRAMES = 8  # ~256 ms pre-roll ring buffer
_QUEUE_MAXSIZE = 256
_DRAIN_MAX_SECONDS = 1.0


class LiveEarlybirdSession:
    """Consumes live 16 kHz float32 PCM chunks in a daemon thread with Silero VAD."""

    def __init__(
        self,
        earlybird_engine: EarlybirdASREngine,
        on_update: Callable[[dict[str, Any]], None],
        pause_finalize_ms: int = 1200,
        max_utterance_ms: int = 25000,
        min_emit_interval_s: float = 0.2,
        vad_threshold: float = 0.5,
    ) -> None:
        self.earlybird_engine = earlybird_engine
        self.on_update = on_update
        self.pause_finalize_ms = int(pause_finalize_ms)
        self.max_utterance_ms = int(max_utterance_ms)
        self.min_emit_interval_s = float(min_emit_interval_s)
        self.vad_threshold = float(vad_threshold)

        self._queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=_QUEUE_MAXSIZE)
        self._stop_event = threading.Event()
        self._state_lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._committed: list[str] = []

    @property
    def is_alive(self) -> bool:
        with self._state_lock:
            return self._thread is not None and self._thread.is_alive()

    @property
    def committed(self) -> list[str]:
        with self._state_lock:
            return list(self._committed)

    def push_pcm(self, chunk_f32: np.ndarray) -> None:
        """Non-blocking PCM enqueue safe to call from the PortAudio callback thread."""
        arr = np.asarray(chunk_f32, dtype=np.float32)
        if arr.ndim > 1:
            arr = arr.reshape(-1)
        if arr.size == 0:
            return
        try:
            self._queue.put_nowait(arr)
        except queue.Full:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._queue.put_nowait(arr)
            except queue.Full:
                pass

    def start(self) -> None:
        """Start the background live transcription consumer thread (idempotent)."""
        with self._state_lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            self._committed = []
            thread = threading.Thread(
                target=self._run_loop,
                name="openplaud-live-earlybird",
                daemon=True,
            )
            self._thread = thread
        thread.start()

    def stop(self, timeout_s: float = 5.0) -> None:
        """Signal stop, drain buffered audio briefly, finalize utterance, and join (idempotent)."""
        self._stop_event.set()
        with self._state_lock:
            thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=timeout_s)
        with self._state_lock:
            if self._thread is thread and (thread is None or not thread.is_alive()):
                self._thread = None

    def _emit_safe(
        self,
        utterance_index: int,
        partial_text: str,
        guess: list[str],
    ) -> None:
        with self._state_lock:
            committed_copy = list(self._committed)
        payload: dict[str, Any] = {
            "type": "live_partial",
            "utterance_index": utterance_index,
            "committed": committed_copy,
            "partial_text": partial_text,
            "guess": list(guess),
        }
        try:
            self.on_update(payload)
        except Exception:
            pass

    def _run_loop(self) -> None:
        try:
            vad_model = load_silero_vad(onnx=True)
            vad_model.reset_states()
            eb = self.earlybird_engine.get_model()
        except Exception:
            return

        pause_finalize_samples = max(
            _VAD_FRAME_SAMPLES,
            int(round(self.pause_finalize_ms * _SAMPLE_RATE / 1000.0)),
        )
        max_utterance_samples = max(
            _VAD_FRAME_SAMPLES,
            int(round(self.max_utterance_ms * _SAMPLE_RATE / 1000.0)),
        )

        vad_buf = np.empty(0, dtype=np.float32)
        eb_buf = np.empty(0, dtype=np.float32)
        pre_roll: deque[np.ndarray] = deque(maxlen=_PRE_ROLL_FRAMES)

        speaking = False
        stream: Any | None = None
        utterance_index = 0
        silence_samples = 0
        utterance_samples = 0
        current_text = ""
        current_guess: list[str] = []
        last_emit_time = 0.0

        def _feed_eb(samples: np.ndarray, flush_tail: bool = False) -> None:
            nonlocal eb_buf, current_text, current_guess
            if stream is None:
                return
            if samples.size > 0:
                eb_buf = np.concatenate((eb_buf, samples)) if eb_buf.size > 0 else samples
            while eb_buf.size >= _EARLYBIRD_STEP_SAMPLES:
                piece = eb_buf[:_EARLYBIRD_STEP_SAMPLES]
                eb_buf = eb_buf[_EARLYBIRD_STEP_SAMPLES:]
                for upd in stream.feed(piece):
                    current_text = str(upd.text).strip()
                    current_guess = [str(w) for w, _ in upd.guess]
            if flush_tail and eb_buf.size > 0:
                for upd in stream.feed(eb_buf):
                    current_text = str(upd.text).strip()
                    current_guess = [str(w) for w, _ in upd.guess]
                eb_buf = np.empty(0, dtype=np.float32)

        def _finalize_utterance() -> None:
            nonlocal speaking, stream, utterance_index, silence_samples
            nonlocal utterance_samples, current_text, current_guess, eb_buf, last_emit_time
            if stream is None:
                speaking = False
                return
            try:
                _feed_eb(np.empty(0, dtype=np.float32), flush_tail=True)
                final = stream.finish()
                final_text = str(final.text).strip()
                if final_text:
                    with self._state_lock:
                        self._committed.append(final_text)
            except Exception:
                pass
            finally:
                stream = None
                speaking = False
                eb_buf = np.empty(0, dtype=np.float32)
                pre_roll.clear()
                silence_samples = 0
                utterance_samples = 0
                current_text = ""
                current_guess = []
                utterance_index += 1
                try:
                    vad_model.reset_states()
                except Exception:
                    pass
                last_emit_time = time.monotonic()
                self._emit_safe(utterance_index, "", [])

        def _process_frame(frame: np.ndarray) -> None:
            nonlocal speaking, stream, silence_samples, utterance_samples
            nonlocal current_text, current_guess, eb_buf, last_emit_time
            prob = float(vad_model(torch.from_numpy(frame), _SAMPLE_RATE).item())
            now = time.monotonic()

            if not speaking:
                if prob >= self.vad_threshold:
                    speaking = True
                    stream = eb.stream(guess=2)
                    eb_buf = np.empty(0, dtype=np.float32)
                    if pre_roll:
                        seed = np.concatenate((*pre_roll, frame))
                        pre_roll.clear()
                    else:
                        seed = frame
                    silence_samples = 0
                    utterance_samples = int(seed.size)
                    current_text = ""
                    current_guess = []
                    _feed_eb(seed, flush_tail=False)
                    last_emit_time = now
                    self._emit_safe(utterance_index, current_text, current_guess)
                else:
                    pre_roll.append(frame)
            else:
                prev_text = current_text
                prev_guess = current_guess
                _feed_eb(frame, flush_tail=False)
                utterance_samples += _VAD_FRAME_SAMPLES
                if prob >= self.vad_threshold:
                    silence_samples = 0
                else:
                    silence_samples += _VAD_FRAME_SAMPLES

                if (
                    silence_samples >= pause_finalize_samples
                    or utterance_samples >= max_utterance_samples
                ):
                    _finalize_utterance()
                else:
                    first_text = (not prev_text) and bool(current_text)
                    changed = (current_text != prev_text) or (current_guess != prev_guess)
                    if first_text or (changed and (now - last_emit_time) >= self.min_emit_interval_s):
                        last_emit_time = now
                        self._emit_safe(utterance_index, current_text, current_guess)

        def _consume_chunk(chunk: np.ndarray) -> None:
            nonlocal vad_buf
            if chunk.size == 0:
                return
            arr = np.ascontiguousarray(chunk, dtype=np.float32)
            vad_buf = np.concatenate((vad_buf, arr)) if vad_buf.size > 0 else arr
            pos = 0
            n = int(vad_buf.size)
            while n - pos >= _VAD_FRAME_SAMPLES:
                frame = np.ascontiguousarray(
                    vad_buf[pos : pos + _VAD_FRAME_SAMPLES],
                    dtype=np.float32,
                )
                pos += _VAD_FRAME_SAMPLES
                _process_frame(frame)
            if pos > 0:
                vad_buf = vad_buf[pos:]

        while not self._stop_event.is_set():
            try:
                chunk = self._queue.get(timeout=0.05)
            except queue.Empty:
                continue
            _consume_chunk(chunk)

        # Drain remaining queued items briefly before exiting.
        drain_deadline = time.monotonic() + _DRAIN_MAX_SECONDS
        while time.monotonic() < drain_deadline:
            try:
                chunk = self._queue.get_nowait()
            except queue.Empty:
                break
            _consume_chunk(chunk)

        if speaking and stream is not None:
            if vad_buf.size > 0:
                _feed_eb(np.ascontiguousarray(vad_buf, dtype=np.float32), flush_tail=True)
                vad_buf = np.empty(0, dtype=np.float32)
            _finalize_utterance()
