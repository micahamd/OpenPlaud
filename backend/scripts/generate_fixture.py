"""Generate deterministic spoken-English test audio fixtures using Windows SAPI."""

from __future__ import annotations

import json
import math
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

TARGET_SR = 16000
LEADING_SILENCE_S = 1.0
TRAILING_SILENCE_S = 1.0
PHRASE1_PAD_S = 0.2

PHRASES = [
    {
        "id": "seg_1",
        "pause_before_s": LEADING_SILENCE_S,
        "text": (
            "Today I want to record a quick note about neural speech "
            "recognition and local audio editing."
        ),
    },
    {
        "id": "seg_2",
        "pause_before_s": 5.0,
        "text": (
            "Sometimes when I think out loud I wander off topic and pause "
            "for several seconds before finishing my thought."
        ),
    },
    {
        "id": "seg_3",
        "pause_before_s": 8.0,
        "text": (
            "Finally we need to split transcripts accurately using both "
            "words and a spectrogram."
        ),
    },
]

FIXTURES_DIR = Path(__file__).resolve().parent.parent / "tests" / "fixtures"


def synthesize_phrase_to_wav(text: str, output_wav: Path) -> None:
    """Synthesize a single text phrase to a WAV file via Windows SpeechSynthesizer."""
    escaped_text = text.replace("'", "''")
    escaped_path = str(output_wav).replace("'", "''")
    ps_script = (
        "Add-Type -AssemblyName System.Speech; "
        "$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        "$synth.Rate = 0; "
        "$synth.Volume = 100; "
        f"$synth.SetOutputToWaveFile('{escaped_path}'); "
        f"$synth.Speak('{escaped_text}'); "
        "$synth.Dispose()"
    )
    result = subprocess.run(
        ["powershell", "-NoProfile", "-NonInteractive", "-Command", ps_script],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"PowerShell SpeechSynthesizer failed (exit {result.returncode}): "
            f"stdout={result.stdout!r} stderr={result.stderr!r}"
        )


def load_mono_16k(wav_path: Path) -> np.ndarray:
    """Load a WAV file as mono float32 resampled cleanly to 16000 Hz."""
    audio, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
    mono = audio.mean(axis=1).astype(np.float32)
    if sr != TARGET_SR:
        g = math.gcd(TARGET_SR, sr)
        up = TARGET_SR // g
        down = sr // g
        mono = resample_poly(mono, up, down).astype(np.float32)
    return np.clip(mono, -1.0, 1.0)


def main() -> None:
    FIXTURES_DIR.mkdir(parents=True, exist_ok=True)

    chunks: list[np.ndarray] = []
    segments: list[dict[str, object]] = []
    phrase1_audio: np.ndarray | None = None
    cursor_samples = 0

    with tempfile.TemporaryDirectory(prefix="openplaud_sapi_") as tmpdir:
        tmp_path = Path(tmpdir)
        for index, phrase in enumerate(PHRASES, start=1):
            pause_s = float(phrase["pause_before_s"])
            pause_samples = int(round(pause_s * TARGET_SR))
            chunks.append(np.zeros(pause_samples, dtype=np.float32))
            cursor_samples += pause_samples

            raw_wav = tmp_path / f"phrase_{index}.wav"
            synthesize_phrase_to_wav(str(phrase["text"]), raw_wav)
            pcm = load_mono_16k(raw_wav)

            if index == 1:
                phrase1_audio = pcm

            start_samples = cursor_samples
            end_samples = start_samples + len(pcm)
            chunks.append(pcm)
            cursor_samples = end_samples

            start_ms = round(start_samples * 1000.0 / TARGET_SR)
            end_ms = round(end_samples * 1000.0 / TARGET_SR)
            segments.append(
                {
                    "id": phrase["id"],
                    "text": phrase["text"],
                    "start_ms": start_ms,
                    "end_ms": end_ms,
                    "duration_ms": end_ms - start_ms,
                    "pause_before_ms": round(pause_s * 1000.0),
                }
            )

    trailing_samples = int(round(TRAILING_SILENCE_S * TARGET_SR))
    chunks.append(np.zeros(trailing_samples, dtype=np.float32))
    cursor_samples += trailing_samples

    full_audio = np.clip(np.concatenate(chunks), -1.0, 1.0)
    total_duration_ms = round(len(full_audio) * 1000.0 / TARGET_SR)

    meandering_wav = FIXTURES_DIR / "meandering_sample.wav"
    meandering_json = FIXTURES_DIR / "meandering_sample.json"
    phrase1_wav = FIXTURES_DIR / "phrase1_16k.wav"

    sf.write(str(meandering_wav), full_audio, TARGET_SR, subtype="PCM_16")

    if phrase1_audio is None:
        raise RuntimeError("Phrase 1 audio was not synthesized.")
    pad_samples = int(round(PHRASE1_PAD_S * TARGET_SR))
    pad = np.zeros(pad_samples, dtype=np.float32)
    phrase1_padded = np.clip(np.concatenate([pad, phrase1_audio, pad]), -1.0, 1.0)
    sf.write(str(phrase1_wav), phrase1_padded, TARGET_SR, subtype="PCM_16")

    metadata = {
        "sample_rate": TARGET_SR,
        "duration_ms": total_duration_ms,
        "segments": segments,
    }
    meandering_json.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    print(f"Wrote {meandering_wav}")
    print(f"Wrote {meandering_json}")
    print(f"Wrote {phrase1_wav}")


if __name__ == "__main__":
    main()
