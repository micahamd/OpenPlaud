"""Phase 0 Step 0.5: Smoke Test 2 for Google Antigravity CLI (`agy`).

Tests:
  A) Structured JSON text cleanup via `--output-format json --json-schema --print`.
  B) Multimodal audio transcription:
     - B1: `@backend/tests/fixtures/phrase1_16k.wav` in workspace, tools forbidden,
           using `--output-format stream-json` to audit any hidden tool calls.
     - B2: Isolated temp dir copy (`clip_smoke_test.wav`) with `@clip_smoke_test.wav`,
           tools forbidden, using `--output-format stream-json`.
     - B3: Isolated temp dir copy (`clip_smoke_test.wav`), `read_file` allowed (no shell),
           without `--dangerously-skip-permissions` (tests default approval behavior).
     - B4: Isolated temp dir copy (`clip_smoke_test.wav`), `read_file` allowed (no shell),
           with `--dangerously-skip-permissions` (only run if B3 does not invoke read_file cleanly).

Saves structured results to `d:\\Python Projects\\OpenPlaud\\data\\smoke_agy_results.json`.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

WORKSPACE_ROOT = Path(r"d:\Python Projects\OpenPlaud")
FIXTURE_WAV = WORKSPACE_ROOT / "backend" / "tests" / "fixtures" / "phrase1_16k.wav"
OUTPUT_JSON = WORKSPACE_ROOT / "data" / "smoke_agy_results.json"
DEFAULT_AGY = Path(r"C:\Users\micah\AppData\Local\agy\bin\agy.exe")
MODEL = "gemini-helium-low"

GROUND_TRUTH_B = (
    "Today I want to record a quick note about neural speech recognition "
    "and local audio editing."
)

SEGMENTS_A = [
    {
        "id": 1,
        "text": (
            "today i want to uh record a quick note about neural speech "
            "recognision and um local audio editing"
        ),
    },
    {
        "id": 2,
        "text": (
            "sometimes when i think out loud i wander off topic and pause "
            "for severel seconds before finishng my thot"
        ),
    },
]

SCHEMA_A: dict[str, Any] = {
    "type": "object",
    "properties": {
        "segments": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "text": {"type": "string"},
                },
                "required": ["id", "text"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["segments"],
    "additionalProperties": False,
}

SCHEMA_B: dict[str, Any] = {
    "type": "object",
    "properties": {
        "transcript": {"type": "string"},
    },
    "required": ["transcript"],
    "additionalProperties": False,
}


def resolve_agy_path() -> str:
    found = shutil.which("agy")
    if found:
        return found
    if DEFAULT_AGY.exists():
        return str(DEFAULT_AGY)
    raise FileNotFoundError(
        f"Could not locate agy executable (checked PATH and {DEFAULT_AGY})"
    )


def normalize_words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


def word_error_rate(reference: str, hypothesis: str) -> float:
    ref = normalize_words(reference)
    hyp = normalize_words(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    dp = list(range(len(hyp) + 1))
    for i, rw in enumerate(ref, start=1):
        prev = dp[0]
        dp[0] = i
        for j, hw in enumerate(hyp, start=1):
            cost = 0 if rw == hw else 1
            tmp = dp[j]
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = tmp
    return round(dp[len(hyp)] / len(ref), 4)


def run_agy(args: list[str], cwd: Path, timeout: int = 120) -> dict[str, Any]:
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            args,
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=timeout,
            encoding="utf-8",
            errors="replace",
        )
        latency = round(time.perf_counter() - t0, 3)
        return {
            "returncode": proc.returncode,
            "latency_sec": latency,
            "stdout": proc.stdout,
            "stderr": proc.stderr,
            "timed_out": False,
        }
    except subprocess.TimeoutExpired as exc:
        latency = round(time.perf_counter() - t0, 3)
        return {
            "returncode": None,
            "latency_sec": latency,
            "stdout": exc.stdout if isinstance(exc.stdout, str) else "",
            "stderr": exc.stderr if isinstance(exc.stderr, str) else "",
            "timed_out": True,
        }


def parse_json_envelope(stdout: str) -> tuple[dict[str, Any] | None, str | None]:
    stripped = stdout.strip()
    if not stripped:
        return None, "empty stdout"
    try:
        obj = json.loads(stripped)
        if isinstance(obj, dict):
            return obj, None
        return {"_non_dict_root": obj}, None
    except json.JSONDecodeError as exc:
        return None, f"json decode error: {exc}"


def parse_stream_json(stdout: str) -> tuple[dict[str, Any] | None, list[dict[str, Any]], list[str]]:
    result_envelope: dict[str, Any] | None = None
    tool_calls: list[dict[str, Any]] = []
    errors: list[str] = []
    for line in stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError as exc:
            errors.append(f"bad NDJSON line: {exc}")
            continue
        if not isinstance(ev, dict):
            continue
        ev_type = ev.get("event")
        if ev_type == "result" and isinstance(ev.get("result"), dict):
            result_envelope = ev["result"]
        elif ev_type == "step_update":
            su = ev.get("step_update", {})
            if isinstance(su, dict) and su.get("step_type") == "tool" and su.get("state") == "DONE":
                tool_calls.append(
                    {
                        "step_index": su.get("step_index"),
                        "tool_name": su.get("tool_name"),
                        "duration_seconds": su.get("duration_seconds"),
                        "parameters": su.get("tool_info", {}).get("parameters")
                        if isinstance(su.get("tool_info"), dict)
                        else None,
                    }
                )
    return result_envelope, tool_calls, errors


def check_retention_a(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict) or "segments" not in payload:
        return {"valid_schema": False, "reason": "missing 'segments' key"}
    segs = payload["segments"]
    if not isinstance(segs, list) or len(segs) != 2:
        return {
            "valid_schema": False,
            "reason": f"expected 2 segments, got {type(segs).__name__}",
        }
    by_id: dict[int, str] = {}
    for item in segs:
        if not isinstance(item, dict) or set(item.keys()) != {"id", "text"}:
            return {"valid_schema": False, "reason": f"unexpected item shape: {item}"}
        if not isinstance(item["id"], int) or not isinstance(item["text"], str):
            return {"valid_schema": False, "reason": f"bad field types: {item}"}
        by_id[item["id"]] = item["text"]
    if set(by_id.keys()) != {1, 2}:
        return {"valid_schema": False, "reason": f"expected ids {{1, 2}}, got {set(by_id.keys())}"}

    expected_keywords = {
        1: [
            "today",
            "want",
            "record",
            "quick",
            "note",
            "neural",
            "speech",
            "recognition",
            "local",
            "audio",
            "editing",
        ],
        2: [
            "sometimes",
            "think",
            "loud",
            "wander",
            "topic",
            "pause",
            "several",
            "seconds",
            "finishing",
            "thought",
        ],
    }
    missing: dict[str, list[str]] = {}
    for sid, kws in expected_keywords.items():
        words = set(normalize_words(by_id[sid]))
        miss = [w for w in kws if w not in words]
        if miss:
            missing[str(sid)] = miss
    return {
        "valid_schema": True,
        "segments_by_id": {str(k): v for k, v in sorted(by_id.items())},
        "missing_keywords": missing,
        "all_content_retained": len(missing) == 0,
    }


def run_test_a(agy_path: str, schema_path: Path) -> dict[str, Any]:
    prompt = (
        "You are cleaning up raw speech transcript segments. "
        "Fix spelling, capitalization, punctuation, and minor grammar only. "
        "Do NOT summarize, omit, or drop any content. "
        "Do NOT run any tools or shell commands. "
        "Return ONLY the JSON object matching the required schema.\n\n"
        "Segments:\n"
        f"1: {SEGMENTS_A[0]['text']}\n"
        f"2: {SEGMENTS_A[1]['text']}"
    )
    cmd = [
        agy_path,
        "--output-format",
        "json",
        "--json-schema",
        str(schema_path),
        "--disable-slash-commands",
        "--model",
        MODEL,
        "--print",
        prompt,
    ]
    res = run_agy(cmd, cwd=WORKSPACE_ROOT)
    envelope, parse_err = parse_json_envelope(res["stdout"])
    payload = envelope.get("structured_output") if isinstance(envelope, dict) else None
    retention = check_retention_a(payload)
    return {
        "command_flags": cmd[1:-1] + ["<prompt>"],
        "returncode": res["returncode"],
        "timed_out": res["timed_out"],
        "latency_sec": res["latency_sec"],
        "stderr_preview": res["stderr"][:1500],
        "parse_error": parse_err,
        "envelope_keys": list(envelope.keys()) if isinstance(envelope, dict) else None,
        "envelope_raw": envelope,
        "parsed_payload": payload,
        "retention_check": retention,
    }


def run_test_b_stream(
    agy_path: str,
    schema_path: Path,
    cwd: Path,
    label: str,
    prompt: str,
    extra_flags: list[str] | None = None,
) -> dict[str, Any]:
    flags = [
        "--output-format",
        "stream-json",
        "--json-schema",
        str(schema_path),
        "--disable-slash-commands",
        "--model",
        MODEL,
    ]
    if extra_flags:
        flags.extend(extra_flags)
    flags.append("--print")
    cmd = [agy_path] + flags + [prompt]
    res = run_agy(cmd, cwd=cwd)
    envelope, tool_calls, parse_errors = parse_stream_json(res["stdout"])
    payload = envelope.get("structured_output") if isinstance(envelope, dict) else None
    transcript = None
    valid_schema = False
    if (
        isinstance(payload, dict)
        and set(payload.keys()) == {"transcript"}
        and isinstance(payload["transcript"], str)
    ):
        valid_schema = True
        transcript = payload["transcript"]
    wer = word_error_rate(GROUND_TRUTH_B, transcript) if transcript is not None else None
    exact_match = (
        normalize_words(transcript) == normalize_words(GROUND_TRUTH_B)
        if transcript is not None
        else False
    )
    return {
        "attempt_label": label,
        "cwd": str(cwd),
        "command_flags": flags + ["<prompt>"],
        "returncode": res["returncode"],
        "timed_out": res["timed_out"],
        "latency_sec": res["latency_sec"],
        "stderr_preview": res["stderr"][:1500],
        "parse_errors": parse_errors,
        "envelope_keys": list(envelope.keys()) if isinstance(envelope, dict) else None,
        "envelope_raw": envelope,
        "tool_calls": tool_calls,
        "parsed_payload": payload,
        "valid_schema": valid_schema,
        "transcript": transcript,
        "ground_truth": GROUND_TRUTH_B,
        "word_error_rate": wer,
        "normalized_exact_match": exact_match,
    }


def main() -> int:
    if not FIXTURE_WAV.exists():
        raise FileNotFoundError(f"Fixture WAV not found: {FIXTURE_WAV}")

    agy_path = resolve_agy_path()
    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="openplaud_smoke_agy_") as tmpdir:
        tmp = Path(tmpdir)
        schema_a_path = tmp / "schema_a.json"
        schema_b_path = tmp / "schema_b.json"
        schema_a_path.write_text(json.dumps(SCHEMA_A, indent=2), encoding="utf-8")
        schema_b_path.write_text(json.dumps(SCHEMA_B, indent=2), encoding="utf-8")

        iso_dir = tmp / "iso_audio"
        iso_dir.mkdir()
        iso_wav = iso_dir / "clip_smoke_test.wav"
        shutil.copy2(FIXTURE_WAV, iso_wav)

        print(f"Using agy: {agy_path}")
        print(f"Model: {MODEL}")

        print("Running Test A (structured JSON text cleanup)...")
        test_a = run_test_a(agy_path, schema_a_path)
        print(
            f"Test A: rc={test_a['returncode']} latency={test_a['latency_sec']}s "
            f"valid_schema={test_a['retention_check'].get('valid_schema')} "
            f"all_retained={test_a['retention_check'].get('all_content_retained')}"
        )

        test_b_attempts: list[dict[str, Any]] = []

        print("Running Test B1 (workspace @ref, tools forbidden, stream-json)...")
        b1 = run_test_b_stream(
            agy_path,
            schema_b_path,
            cwd=WORKSPACE_ROOT,
            label="B1_workspace_at_ref_no_tools",
            prompt=(
                "Transcribe the spoken English in this audio file verbatim with punctuation. "
                "Do not run tools or shell commands. "
                "Audio: @backend/tests/fixtures/phrase1_16k.wav"
            ),
        )
        test_b_attempts.append(b1)
        print(
            f"Test B1: rc={b1['returncode']} latency={b1['latency_sec']}s "
            f"tools={len(b1['tool_calls'])} wer={b1['word_error_rate']} "
            f"exact={b1['normalized_exact_match']}"
        )

        print("Running Test B2 (isolated @ref, tools forbidden, stream-json)...")
        b2 = run_test_b_stream(
            agy_path,
            schema_b_path,
            cwd=iso_dir,
            label="B2_isolated_at_ref_no_tools",
            prompt=(
                "Transcribe the spoken English in this audio file verbatim with punctuation. "
                "Do not run tools or shell commands. "
                "Audio: @clip_smoke_test.wav"
            ),
        )
        test_b_attempts.append(b2)
        print(
            f"Test B2: rc={b2['returncode']} latency={b2['latency_sec']}s "
            f"tools={len(b2['tool_calls'])} wer={b2['word_error_rate']} "
            f"exact={b2['normalized_exact_match']}"
        )

        print("Running Test B3 (isolated read_file allowed, default permissions, stream-json)...")
        b3 = run_test_b_stream(
            agy_path,
            schema_b_path,
            cwd=iso_dir,
            label="B3_isolated_read_file_default_perms",
            prompt=(
                "Transcribe the spoken English in the audio file clip_smoke_test.wav verbatim "
                "with punctuation. You may use read_file on clip_smoke_test.wav; do not run "
                "shell commands or scripts."
            ),
        )
        test_b_attempts.append(b3)
        print(
            f"Test B3: rc={b3['returncode']} latency={b3['latency_sec']}s "
            f"tools={[t['tool_name'] for t in b3['tool_calls']]} wer={b3['word_error_rate']} "
            f"exact={b3['normalized_exact_match']}"
        )

        if not b3["normalized_exact_match"] or not b3["tool_calls"]:
            print("Running Test B4 (isolated read_file allowed, --dangerously-skip-permissions)...")
            b4 = run_test_b_stream(
                agy_path,
                schema_b_path,
                cwd=iso_dir,
                label="B4_isolated_read_file_skip_perms",
                prompt=(
                    "Transcribe the spoken English in the audio file clip_smoke_test.wav verbatim "
                    "with punctuation. You may use read_file on clip_smoke_test.wav; do not run "
                    "shell commands or scripts."
                ),
                extra_flags=["--dangerously-skip-permissions"],
            )
            test_b_attempts.append(b4)
            print(
                f"Test B4: rc={b4['returncode']} latency={b4['latency_sec']}s "
                f"tools={[t['tool_name'] for t in b4['tool_calls']]} wer={b4['word_error_rate']} "
                f"exact={b4['normalized_exact_match']}"
            )

        results = {
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "agy_path": agy_path,
            "model": MODEL,
            "workspace_root": str(WORKSPACE_ROOT),
            "fixture_wav": str(FIXTURE_WAV),
            "test_a": test_a,
            "test_b_attempts": test_b_attempts,
            "notes": [
                "Initial attempt failed with exit code 2 because `--print` consumed `--output-format` as its prompt argument; placing `--print <prompt>` last fixed it.",
                "B1/B2 test whether `@path` inline-attaches binary audio in `agy --print`.",
                "B3/B4 test genuine native multimodal audio transcription via `read_file` in an isolated temp directory with zero repo context.",
            ],
        }
        OUTPUT_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved results to: {OUTPUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
