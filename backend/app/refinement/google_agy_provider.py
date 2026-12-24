"""Transcript refinement provider backed by Google Antigravity CLI (`agy`)."""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

from backend.app.asr.google_agy_engine import resolve_agy_executable
from backend.app.refinement.base import RefinementProvider, RefinementResult, SegmentInput
from backend.app.refinement.guardrails import compute_retention_score
from backend.app.refinement.prompts import (
    CLEANUP_JSON_SCHEMA,
    PROMPT_VERSION,
    build_cleanup_prompt,
)


class GoogleAgyRefinementProvider(RefinementProvider):
    """Refines transcript segments in batches via `agy` structured JSON output."""

    provider = "google_agy"
    prompt_version = PROMPT_VERSION

    def __init__(
        self,
        agy_executable: str | None = None,
        model: str = "gemini-helium-low",
        batch_size: int = 15,
        timeout_s: int = 120,
    ) -> None:
        self.agy_executable = agy_executable
        self.model = model
        self.batch_size = max(1, int(batch_size))
        self.timeout_s = int(timeout_s)

    def _refine_batch(
        self,
        agy_path: str,
        batch: list[SegmentInput],
        personal_dictionary: list[str] | None = None,
    ) -> dict[str, str]:
        prompt = build_cleanup_prompt(batch, personal_dictionary=personal_dictionary)
        with tempfile.TemporaryDirectory(prefix="openplaud_agy_refine_") as tmpdir:
            temp_dir = Path(tmpdir)
            schema_path = temp_dir / "schema.json"
            schema_path.write_text(
                json.dumps(CLEANUP_JSON_SCHEMA, indent=2),
                encoding="utf-8",
            )

            # Phase 0 verified flag order: ALL flags MUST precede --print <prompt>.
            cmd = [
                agy_path,
                "--output-format",
                "json",
                "--json-schema",
                str(schema_path),
                "--disable-slash-commands",
                "--model",
                self.model,
                "--print",
                prompt,
            ]

            try:
                proc = subprocess.run(
                    cmd,
                    cwd=str(temp_dir),
                    capture_output=True,
                    text=True,
                    timeout=self.timeout_s,
                    encoding="utf-8",
                    errors="replace",
                )
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError(f"agy refinement timed out after {self.timeout_s}s") from exc

        if proc.returncode != 0:
            err_detail = (proc.stderr or proc.stdout or "").strip()[:500]
            raise RuntimeError(f"agy refinement exited with code {proc.returncode}: {err_detail}")

        try:
            envelope = json.loads(proc.stdout)
        except json.JSONDecodeError as exc:
            snippet = (proc.stdout or "").strip()[:300]
            raise RuntimeError(f"agy refinement returned invalid JSON envelope: {snippet}") from exc

        if not isinstance(envelope, dict):
            raise RuntimeError("agy refinement JSON envelope is not an object")

        structured = envelope.get("structured_output")
        if not isinstance(structured, dict) or not isinstance(structured.get("segments"), list):
            raise RuntimeError("agy refinement envelope missing structured_output.segments list")

        returned: dict[str, str] = {}
        for item in structured["segments"]:
            if not isinstance(item, dict):
                continue
            if "id" in item and "text" in item and item["text"] is not None:
                returned[str(item["id"])] = str(item["text"]).strip()

        resolved: dict[str, str] = {}
        for seg in batch:
            cleaned = returned.get(seg.id, "").strip()
            resolved[seg.id] = cleaned if cleaned else seg.text
        return resolved

    def refine(
        self,
        segments: list[SegmentInput],
        personal_dictionary: list[str] | None = None,
    ) -> RefinementResult:
        if not segments:
            return RefinementResult(
                provider=self.provider,
                model_name=self.model,
                prompt_version=self.prompt_version,
                segment_map={},
                full_text="",
                retention_score=1.0,
                flagged_segment_ids=[],
            )

        agy_path = resolve_agy_executable(self.agy_executable)
        if agy_path is None:
            raise RuntimeError("Google Antigravity CLI (agy) executable not found.")

        segment_map: dict[str, str] = {}
        for start in range(0, len(segments), self.batch_size):
            batch = segments[start : start + self.batch_size]
            segment_map.update(
                self._refine_batch(
                    agy_path,
                    batch,
                    personal_dictionary=personal_dictionary,
                )
            )

        full_text = "\n\n".join(
            cleaned
            for seg in segments
            if (cleaned := segment_map[seg.id].strip())
        )
        retention_score, flagged_segment_ids = compute_retention_score(segments, segment_map)

        return RefinementResult(
            provider=self.provider,
            model_name=self.model,
            prompt_version=self.prompt_version,
            segment_map=segment_map,
            full_text=full_text,
            retention_score=retention_score,
            flagged_segment_ids=flagged_segment_ids,
        )
