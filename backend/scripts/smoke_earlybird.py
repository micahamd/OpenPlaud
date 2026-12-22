"""Phase 0 Step 0.4 - Smoke Test 1: Silero VAD + Earlybird-29M."""

from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path

# Avoid HTTP 401 when an expired cached HF token is present on the machine.
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")

import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[2]
VENDOR_DIR = ROOT / "backend" / "vendor"
FIXTURE_WAV = ROOT / "backend" / "tests" / "fixtures" / "meandering_sample.wav"
FIXTURE_JSON = ROOT / "backend" / "tests" / "fixtures" / "meandering_sample.json"
OUT_JSON = ROOT / "data" / "smoke_earlybird_results.json"

REPO_ID = "sahilmahendrakar/Earlybird-29M"
SR = 16000
CHUNK_SAMPLES = 1280  # 80 ms at 16 kHz
CONF_THRESHOLD = 0.7

if str(VENDOR_DIR) not in sys.path:
    sys.path.insert(0, str(VENDOR_DIR))

from earlybird import Earlybird  # noqa: E402
from silero_vad import get_speech_timestamps, load_silero_vad  # noqa: E402


def norm_word(w: str) -> str:
    return re.sub(r"[^a-z0-9']+", "", w.lower())


def norm_tokens(text: str) -> list[str]:
    return [t for t in (norm_word(w) for w in text.split()) if t]


def levenshtein_words(ref: list[str], hyp: list[str]) -> dict:
    n, m = len(ref), len(hyp)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,      # deletion
                dp[i][j - 1] + 1,      # insertion
                dp[i - 1][j - 1] + cost,  # substitution
            )
    edits = dp[n][m]
    # Backtrack counts
    i, j = n, m
    subs = dels = ins = exact = 0
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + (0 if ref[i - 1] == hyp[j - 1] else 1):
            if ref[i - 1] == hyp[j - 1]:
                exact += 1
            else:
                subs += 1
            i -= 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            dels += 1
            i -= 1
        else:
            ins += 1
            j -= 1
    wer = edits / n if n > 0 else (0.0 if m == 0 else 1.0)
    return {
        "ref_word_count": n,
        "hyp_word_count": m,
        "exact_matches": exact,
        "substitutions": subs,
        "deletions": dels,
        "insertions": ins,
        "edits": edits,
        "wer": round(wer, 4),
        "exact_text_match_normalized": ref == hyp,
    }


def main() -> None:
    print(f"Loading fixture: {FIXTURE_WAV}")
    audio, sr = sf.read(str(FIXTURE_WAV), dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    assert sr == SR, f"Expected {SR} Hz, got {sr}"
    total_samples = len(audio)
    total_duration_ms = round(total_samples / SR * 1000.0, 2)
    print(f"Audio: {total_samples} samples, {sr} Hz, {total_duration_ms} ms")

    with open(FIXTURE_JSON, "r", encoding="utf-8") as f:
        gt = json.load(f)
    gt_segments = gt["segments"]

    # ------------------------------------------------------------------
    # Step A: Silero VAD
    # ------------------------------------------------------------------
    print("\n--- Step A: Silero VAD (onnx=True) ---")
    t_vad_load0 = time.perf_counter()
    vad_model = load_silero_vad(onnx=True)
    vad_load_s = time.perf_counter() - t_vad_load0

    t_vad0 = time.perf_counter()
    speech_ts = get_speech_timestamps(
        torch.from_numpy(audio),
        vad_model,
        sampling_rate=SR,
        return_seconds=False,
    )
    vad_infer_s = time.perf_counter() - t_vad0

    vad_segments = []
    for idx, ts in enumerate(speech_ts):
        start_sample = int(ts["start"])
        end_sample = int(ts["end"])
        start_ms = round(start_sample / SR * 1000.0, 2)
        end_ms = round(end_sample / SR * 1000.0, 2)
        seg_info = {
            "vad_index": idx,
            "start_sample": start_sample,
            "end_sample": end_sample,
            "start_ms": start_ms,
            "end_ms": end_ms,
            "duration_ms": round(end_ms - start_ms, 2),
        }
        if idx < len(gt_segments):
            g = gt_segments[idx]
            seg_info["gt_id"] = g["id"]
            seg_info["gt_start_ms"] = g["start_ms"]
            seg_info["gt_end_ms"] = g["end_ms"]
            seg_info["delta_start_ms"] = round(start_ms - g["start_ms"], 2)
            seg_info["delta_end_ms"] = round(end_ms - g["end_ms"], 2)
        vad_segments.append(seg_info)
        delta_str = ""
        if "delta_start_ms" in seg_info:
            delta_str = (
                f" | GT=[{seg_info['gt_start_ms']}, {seg_info['gt_end_ms']}]"
                f" | delta=({seg_info['delta_start_ms']:+.2f}, {seg_info['delta_end_ms']:+.2f}) ms"
            )
        print(f"  VAD seg {idx}: [{start_ms:.2f}, {end_ms:.2f}] ms ({seg_info['duration_ms']:.2f} ms){delta_str}")

    vad_gaps = []
    for i in range(1, len(vad_segments)):
        gap_ms = round(vad_segments[i]["start_ms"] - vad_segments[i - 1]["end_ms"], 2)
        vad_gaps.append({
            "between": [i - 1, i],
            "gap_start_ms": vad_segments[i - 1]["end_ms"],
            "gap_end_ms": vad_segments[i]["start_ms"],
            "gap_duration_ms": gap_ms,
        })
        print(f"  VAD gap {i-1}->{i}: [{vad_segments[i-1]['end_ms']:.2f}, {vad_segments[i]['start_ms']:.2f}] ms ({gap_ms:.2f} ms)")

    exact_3_segments = len(vad_segments) == 3
    print(f"VAD load={vad_load_s:.3f}s, infer={vad_infer_s:.3f}s, count={len(vad_segments)} (exact_3={exact_3_segments})")

    # ------------------------------------------------------------------
    # Step B: Load Earlybird-29M
    # ------------------------------------------------------------------
    print(f"\n--- Step B: Loading Earlybird-29M ({REPO_ID}) ---")
    t_load0 = time.perf_counter()
    eb = Earlybird.from_pretrained(REPO_ID)
    eb_load_s = time.perf_counter() - t_load0
    print(f"Earlybird-29M load time: {eb_load_s:.3f} s (torch threads={torch.get_num_threads()})")

    # ------------------------------------------------------------------
    # Step C: Streaming inference per VAD segment (80 ms chunks)
    # ------------------------------------------------------------------
    print("\n--- Step C: Streaming inference (80 ms / 1280-sample chunks) ---")
    segment_results = []
    total_infer_s = 0.0
    total_audio_s = 0.0

    for seg in vad_segments:
        s_idx = seg["start_sample"]
        e_idx = seg["end_sample"]
        seg_audio = audio[s_idx:e_idx]
        seg_audio_s = len(seg_audio) / SR
        seg_start_ms = seg["start_ms"]
        seg_end_ms = seg["end_ms"]

        stream = eb.stream()
        updates = []
        t0 = time.perf_counter()
        pos = 0
        while pos < len(seg_audio):
            chunk = seg_audio[pos : pos + CHUNK_SAMPLES]
            pos += len(chunk)
            for u in stream.feed(chunk):
                updates.append({
                    "frame_time_ms_rel": round(u.time * 1000.0, 2),
                    "frame_time_ms_global": round(seg_start_ms + u.time * 1000.0, 2),
                    "text": u.text,
                    "words": [(w, float(p)) for w, p in u.words],
                    "guess": [(w, float(p)) for w, p in u.guess],
                    "is_finish": False,
                })
        final_u = stream.finish()
        infer_s = time.perf_counter() - t0

        updates.append({
            "frame_time_ms_rel": round(final_u.time * 1000.0, 2),
            "frame_time_ms_global": round(seg_start_ms + final_u.time * 1000.0, 2),
            "text": final_u.text,
            "words": [(w, float(p)) for w, p in final_u.words],
            "guess": [(w, float(p)) for w, p in final_u.guess],
            "is_finish": True,
        })

        rtf = infer_s / seg_audio_s if seg_audio_s > 0 else 0.0
        total_infer_s += infer_s
        total_audio_s += seg_audio_s

        # Track word-level first-seen, stabilized (>=0.7), and final confidence
        final_words = updates[-1]["words"]
        final_frame_rel = updates[-1]["frame_time_ms_rel"]
        final_frame_global = updates[-1]["frame_time_ms_global"]
        word_timings = []

        for w_idx, (fw, fc) in enumerate(final_words):
            nw = norm_word(fw)
            first_seen_rel = None
            first_seen_global = None
            stabilized_rel = None
            stabilized_global = None
            reached_07 = False
            revisions_after_first = 0

            # Also find start of final contiguous run matching nw at index w_idx
            run_start = len(updates) - 1
            while run_start > 0:
                prev_words = updates[run_start - 1]["words"]
                if w_idx < len(prev_words) and norm_word(prev_words[w_idx][0]) == nw:
                    run_start -= 1
                else:
                    break

            for u_idx, upd in enumerate(updates):
                uw = upd["words"]
                if w_idx < len(uw) and norm_word(uw[w_idx][0]) == nw:
                    if first_seen_rel is None:
                        first_seen_rel = upd["frame_time_ms_rel"]
                        first_seen_global = upd["frame_time_ms_global"]
                    if u_idx >= run_start and not reached_07 and uw[w_idx][1] >= CONF_THRESHOLD:
                        stabilized_rel = upd["frame_time_ms_rel"]
                        stabilized_global = upd["frame_time_ms_global"]
                        reached_07 = True
                elif first_seen_rel is not None:
                    revisions_after_first += 1

            if not reached_07:
                stabilized_rel = final_frame_rel
                stabilized_global = final_frame_global

            # First frame where any word appeared at index w_idx (even if later revised)
            word_timings.append({
                "index": w_idx,
                "word": fw,
                "normalized": nw,
                "first_seen_rel_ms": first_seen_rel,
                "first_seen_global_ms": first_seen_global,
                "stable_run_start_rel_ms": updates[run_start]["frame_time_ms_rel"],
                "stabilized_rel_ms": stabilized_rel,
                "stabilized_global_ms": stabilized_global,
                "reached_conf_0_7": reached_07,
                "final_confidence": round(fc, 4),
                "revisions_after_first": revisions_after_first,
            })

        # Step D: Compare against eb.transcribe() on the same segment
        t_tr0 = time.perf_counter()
        transcribe_text = eb.transcribe(seg_audio, sr=SR)
        transcribe_s = time.perf_counter() - t_tr0

        # Step E: Ground-truth comparison + empirical boundary deltas
        gt_text = gt_segments[seg["vad_index"]]["text"] if seg["vad_index"] < len(gt_segments) else ""
        stream_vs_gt = levenshtein_words(norm_tokens(gt_text), norm_tokens(final_u.text))
        transcribe_vs_stream_exact = final_u.text == transcribe_text

        first_w = word_timings[0] if word_timings else None
        last_w = word_timings[-1] if word_timings else None
        boundary_deltas = {}
        if first_w and last_w:
            boundary_deltas = {
                "first_word": first_w["word"],
                "first_word_first_seen_minus_vad_start_ms": round(first_w["first_seen_global_ms"] - seg_start_ms, 2),
                "first_word_stabilized_minus_vad_start_ms": round(first_w["stabilized_global_ms"] - seg_start_ms, 2),
                "last_word": last_w["word"],
                "last_word_first_seen_minus_vad_end_ms": round(last_w["first_seen_global_ms"] - seg_end_ms, 2),
                "last_word_stabilized_minus_vad_end_ms": round(last_w["stabilized_global_ms"] - seg_end_ms, 2),
                "last_word_reached_conf_0_7": last_w["reached_conf_0_7"],
            }

        # Compact text progression log (only changes)
        progression = []
        last_t = None
        for upd in updates:
            if upd["text"] != last_t:
                progression.append({
                    "frame_time_ms_rel": upd["frame_time_ms_rel"],
                    "text": upd["text"],
                    "guess": [w for w, _ in upd["guess"]],
                    "is_finish": upd["is_finish"],
                })
                last_t = upd["text"]

        print(f"\n  Segment {seg['vad_index']} [{seg_start_ms:.2f}, {seg_end_ms:.2f}] ms ({seg_audio_s:.3f}s)")
        print(f"    Stream infer: {infer_s:.3f}s | RTF: {rtf:.3f} | updates: {len(updates)}")
        print(f"    Transcribe  : {transcribe_s:.3f}s | matches stream: {transcribe_vs_stream_exact}")
        print(f"    GT          : {gt_text}")
        print(f"    Stream text : {final_u.text}")
        print(f"    Transc text : {transcribe_text}")
        print(f"    WER (norm)  : {stream_vs_gt['wer']:.4f} (exact={stream_vs_gt['exact_matches']}, sub={stream_vs_gt['substitutions']}, del={stream_vs_gt['deletions']}, ins={stream_vs_gt['insertions']})")
        if boundary_deltas:
            print(
                f"    Boundary    : first '{boundary_deltas['first_word']}' "
                f"first_seen={boundary_deltas['first_word_first_seen_minus_vad_start_ms']:+.2f}ms, "
                f"stab={boundary_deltas['first_word_stabilized_minus_vad_start_ms']:+.2f}ms vs VAD start | "
                f"last '{boundary_deltas['last_word']}' "
                f"first_seen={boundary_deltas['last_word_first_seen_minus_vad_end_ms']:+.2f}ms, "
                f"stab={boundary_deltas['last_word_stabilized_minus_vad_end_ms']:+.2f}ms vs VAD end"
            )

        segment_results.append({
            "vad_index": seg["vad_index"],
            "vad_start_ms": seg_start_ms,
            "vad_end_ms": seg_end_ms,
            "audio_duration_s": round(seg_audio_s, 4),
            "n_updates": len(updates),
            "stream_inference_s": round(infer_s, 4),
            "rtf": round(rtf, 4),
            "transcribe_inference_s": round(transcribe_s, 4),
            "stream_text": final_u.text,
            "transcribe_text": transcribe_text,
            "transcribe_matches_stream": transcribe_vs_stream_exact,
            "gt_text": gt_text,
            "gt_comparison": stream_vs_gt,
            "boundary_deltas": boundary_deltas,
            "word_timings": word_timings,
            "text_progression": progression,
        })

    # Silence-gap hallucination check & full-recording transcribe check
    print("\n--- Step D: Hallucination checks (silence gaps + full recording) ---")
    gap_checks = []
    for g in vad_gaps:
        gs = int(round(g["gap_start_ms"] / 1000.0 * SR))
        ge = int(round(g["gap_end_ms"] / 1000.0 * SR))
        gap_text = eb.transcribe(audio[gs:ge], sr=SR)
        gap_checks.append({
            "between": g["between"],
            "gap_start_ms": g["gap_start_ms"],
            "gap_end_ms": g["gap_end_ms"],
            "gap_duration_ms": g["gap_duration_ms"],
            "transcribe_text": gap_text,
            "hallucination_detected": bool(gap_text.strip()),
        })
        print(f"  Gap {g['between']} [{g['gap_start_ms']:.2f}, {g['gap_end_ms']:.2f}] ms -> {gap_text!r}")

    t_full0 = time.perf_counter()
    full_transcribe_text = eb.transcribe(audio, sr=SR)
    full_transcribe_s = time.perf_counter() - t_full0
    full_gt_text = " ".join(s["text"] for s in gt_segments)
    full_vs_gt = levenshtein_words(norm_tokens(full_gt_text), norm_tokens(full_transcribe_text))
    print(f"  Full recording transcribe ({full_transcribe_s:.3f}s): {full_transcribe_text!r}")
    print(f"  Full vs GT WER (norm): {full_vs_gt['wer']:.4f}")

    overall_rtf = total_infer_s / total_audio_s if total_audio_s > 0 else 0.0
    print(f"\nOverall speech audio: {total_audio_s:.3f}s | Overall stream infer: {total_infer_s:.3f}s | Overall RTF: {overall_rtf:.3f}")

    results = {
        "repo_id": REPO_ID,
        "fixture_wav": str(FIXTURE_WAV),
        "fixture_json": str(FIXTURE_JSON),
        "sample_rate": SR,
        "total_duration_ms": total_duration_ms,
        "chunk_samples": CHUNK_SAMPLES,
        "chunk_ms": round(CHUNK_SAMPLES / SR * 1000.0, 2),
        "confidence_threshold": CONF_THRESHOLD,
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "torch_num_threads": torch.get_num_threads(),
        "silero_vad": {
            "onnx": True,
            "load_s": round(vad_load_s, 4),
            "infer_s": round(vad_infer_s, 4),
            "exact_3_segments": exact_3_segments,
            "segments": vad_segments,
            "gaps": vad_gaps,
        },
        "earlybird": {
            "load_s": round(eb_load_s, 4),
            "total_speech_audio_s": round(total_audio_s, 4),
            "total_stream_infer_s": round(total_infer_s, 4),
            "overall_rtf": round(overall_rtf, 4),
            "segments": segment_results,
            "silence_gap_checks": gap_checks,
            "full_recording_transcribe": {
                "infer_s": round(full_transcribe_s, 4),
                "text": full_transcribe_text,
                "vs_gt": full_vs_gt,
            },
        },
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved results to {OUT_JSON}")


if __name__ == "__main__":
    main()
