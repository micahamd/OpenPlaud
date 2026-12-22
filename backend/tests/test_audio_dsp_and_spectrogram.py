"""Tests for Silero VAD, lossless split/stitch DSP, spectrogram OPSP v1, and ffmpeg import."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import soundfile as sf

from backend.app.audio.dsp import (
    CANONICAL_SR,
    read_canonical_wav,
    slice_wav_lossless,
    stitch_wavs_smart,
)
from backend.app.audio.recorder import import_audio_to_canonical_wav
from backend.app.audio.spectrogram import HOP_LENGTH, N_MELS, compute_spectrogram, load_spectrogram
from backend.app.audio.vad import SileroVADSegmenter

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
MEANDERING_WAV = FIXTURES_DIR / "meandering_sample.wav"
MEANDERING_JSON = FIXTURES_DIR / "meandering_sample.json"
PHRASE1_WAV = FIXTURES_DIR / "phrase1_16k.wav"


def test_silero_vad_on_meandering_sample() -> None:
    meta = json.loads(MEANDERING_JSON.read_text(encoding="utf-8"))
    samples, sr = read_canonical_wav(MEANDERING_WAV, dtype="float32")
    assert sr == CANONICAL_SR

    vad = SileroVADSegmenter()
    segments = vad.segment_waveform(
        samples,
        sr=sr,
        min_silence_ms=1200,
        speech_pad_ms=150,
        max_segment_ms=25000,
    )
    assert len(segments) == 3

    for expected, actual in zip(meta["segments"], segments):
        assert abs(actual.start_ms - expected["start_ms"]) < 800
        assert abs(actual.end_ms - expected["end_ms"]) < 800

    # Verify the 5 s and 8 s silence gaps are excluded.
    assert segments[1].pause_before_ms > 3500
    assert segments[2].pause_before_ms > 6000


def test_silero_vad_max_segment_ms_capping() -> None:
    phrase, sr = read_canonical_wav(PHRASE1_WAV, dtype="float32")
    assert sr == CANONICAL_SR

    # Concatenate repeated speech with very brief 120 ms dips to exceed 35 s continuously.
    short_gap = np.zeros(int(0.12 * sr), dtype=np.float32)
    chunks: list[np.ndarray] = []
    total_len = 0
    target_len = int(35 * sr)
    while total_len < target_len:
        chunks.append(phrase)
        total_len += phrase.shape[0]
        if total_len < target_len:
            chunks.append(short_gap)
            total_len += short_gap.shape[0]
    long_wave = np.concatenate(chunks)
    assert long_wave.shape[0] >= target_len

    vad = SileroVADSegmenter()
    segments = vad.segment_waveform(
        long_wave,
        sr=sr,
        min_silence_ms=1200,
        speech_pad_ms=150,
        max_segment_ms=25000,
    )
    assert len(segments) >= 2
    for seg in segments:
        assert (seg.end_ms - seg.start_ms) <= 25000


def test_lossless_wav_split_and_smart_snap(tmp_path: Path) -> None:
    orig_samples, sr = sf.read(str(MEANDERING_WAV), dtype="int16")
    assert sr == CANONICAL_SR

    p1_path = tmp_path / "part1.wav"
    p2_path = tmp_path / "part2.wav"
    result = slice_wav_lossless(
        src_wav=MEANDERING_WAV,
        split_ms=9000,
        out_part1=p1_path,
        out_part2=p2_path,
        smart_snap=True,
    )
    p1_samples, sr1 = sf.read(str(p1_path), dtype="int16")
    p2_samples, sr2 = sf.read(str(p2_path), dtype="int16")
    assert sr1 == sr and sr2 == sr
    assert len(p1_samples) + len(p2_samples) == len(orig_samples)
    assert np.array_equal(np.concatenate([p1_samples, p2_samples]), orig_samples)

    # Smart snap lands within +/-80 ms of 9000 ms and sits at a quiet zero-crossing.
    assert abs(result["effective_split_ms"] - 9000) <= 85
    cut = result["split_sample"]
    assert abs(int(orig_samples[cut])) <= 50


def test_smart_stitch_custom_order_and_normalization(tmp_path: Path) -> None:
    meta = json.loads(MEANDERING_JSON.read_text(encoding="utf-8"))
    samples, sr = sf.read(str(MEANDERING_WAV), dtype="int16")

    clip_paths: dict[str, Path] = {}
    clip_specs: dict[str, dict] = {}
    for seg in meta["segments"]:
        # Include 500 ms extra leading/trailing silence to exercise dead-air trimming.
        s_ms = max(0, seg["start_ms"] - 500)
        e_ms = min(meta["duration_ms"], seg["end_ms"] + 500)
        s_idx = int(round(s_ms * sr / 1000.0))
        e_idx = int(round(e_ms * sr / 1000.0))
        piece = samples[s_idx:e_idx]
        if seg["id"] == "seg_1":
            # Make seg_1 quieter so normalization must boost it safely without clipping.
            piece = np.round(piece.astype(np.float32) * 0.25).astype(np.int16)
        out = tmp_path / f"{seg['id']}.wav"
        sf.write(str(out), piece, sr, subtype="PCM_16")
        clip_paths[seg["id"]] = out
        clip_specs[seg["id"]] = {
            "wav_path": out,
            "speech_start_ms": seg["start_ms"] - s_ms,
            "speech_end_ms": seg["end_ms"] - s_ms,
        }

    order = ["seg_3", "seg_1", "seg_2"]
    out_wav = tmp_path / "stitched.wav"
    pause_gap_ms = 500
    info = stitch_wavs_smart(
        clips=[clip_specs[k] for k in order],
        out_wav=out_wav,
        trim_dead_air=True,
        trim_margin_ms=250,
        pause_gap_ms=pause_gap_ms,
        fade_ms=25,
        normalize_loudness=True,
    )

    assert len(info["clip_mappings"]) == 3
    m0, m1, m2 = info["clip_mappings"]
    assert m1["timeline_start_ms"] - m0["timeline_end_ms"] == pause_gap_ms
    assert m2["timeline_start_ms"] - m1["timeline_end_ms"] == pause_gap_ms
    expected_total = (
        (m0["timeline_end_ms"] - m0["timeline_start_ms"])
        + (m1["timeline_end_ms"] - m1["timeline_start_ms"])
        + (m2["timeline_end_ms"] - m2["timeline_start_ms"])
        + 2 * pause_gap_ms
    )
    assert abs(info["duration_ms"] - expected_total) <= 2

    stitched_f32, stitched_sr = read_canonical_wav(out_wav, dtype="float32")
    assert stitched_sr == CANONICAL_SR
    assert np.all(np.isfinite(stitched_f32))
    assert float(np.max(np.abs(stitched_f32))) <= 1.0


def test_spectrogram_opsp_roundtrip(tmp_path: Path) -> None:
    spec_path = tmp_path / "test.spec"
    meta_w = compute_spectrogram(MEANDERING_WAV, spec_path)
    assert spec_path.is_file()
    assert meta_w["n_mels"] == N_MELS
    assert meta_w["hop_length"] == HOP_LENGTH
    assert meta_w["sample_rate"] == CANONICAL_SR

    meta_r, raw = load_spectrogram(spec_path)
    assert meta_r["sample_rate"] == meta_w["sample_rate"]
    assert meta_r["hop_length"] == meta_w["hop_length"]
    assert meta_r["n_mels"] == meta_w["n_mels"]
    assert meta_r["n_frames"] == meta_w["n_frames"]
    assert meta_r["duration_ms"] == meta_w["duration_ms"]
    assert len(raw) == meta_r["n_frames"] * meta_r["n_mels"]

    matrix = np.frombuffer(raw, dtype=np.uint8).reshape(meta_r["n_frames"], meta_r["n_mels"])
    assert int(matrix.max()) > int(matrix.min())


def test_ffmpeg_import_44k_stereo_to_canonical_16k_mono(tmp_path: Path) -> None:
    sr_in = 44100
    t = np.linspace(0.0, 1.0, sr_in, endpoint=False, dtype=np.float32)
    left = 0.4 * np.sin(2.0 * np.pi * 440.0 * t)
    right = 0.4 * np.sin(2.0 * np.pi * 880.0 * t)
    stereo = np.stack([left, right], axis=1)

    src_wav = tmp_path / "stereo_44k.wav"
    sf.write(str(src_wav), stereo, sr_in, subtype="PCM_16")

    dest_wav = tmp_path / "canonical_16k.wav"
    meta = import_audio_to_canonical_wav(src_wav, dest_wav)
    assert meta["sample_rate"] == CANONICAL_SR
    assert meta["channels"] == 1
    assert abs(meta["duration_ms"] - 1000) <= 20

    info = sf.info(str(dest_wav))
    assert info.samplerate == CANONICAL_SR
    assert info.channels == 1
    assert info.subtype == "PCM_16"
