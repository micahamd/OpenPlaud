from __future__ import annotations

import json
import re
import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_UNSET: Any = object()
_SCHEMA_PATH = Path(__file__).resolve().with_name("schema.sql")
_PREVIEW_LEN = 200


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _new_id() -> str:
    return str(uuid.uuid4())


class RecordingRepository:
    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys = ON;")
            conn.execute("PRAGMA journal_mode = WAL;")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    @staticmethod
    def _escape_fts_query(query: str) -> str:
        tokens = re.findall(r"[\w']+", query)
        cleaned = [tok.strip("'") for tok in tokens]
        cleaned = [tok for tok in cleaned if tok]
        if not cleaned:
            return ""
        return " ".join(f'"{tok}"*' for tok in cleaned)

    @staticmethod
    def _row_to_recording(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "title": row["title"],
            "status": row["status"],
            "transcription_engine": row["transcription_engine"],
            "active_audio_asset_id": row["active_audio_asset_id"],
            "spectrogram_path": row["spectrogram_path"],
            "active_revision_id": row["active_revision_id"],
            "total_duration_ms": row["total_duration_ms"],
            "is_stitched": bool(row["is_stitched"]),
            "error_message": row["error_message"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "archived": bool(row["archived"]),
        }

    @staticmethod
    def _compute_media_flags(row_dict: dict[str, Any]) -> dict[str, bool]:
        asset_id = row_dict.get("active_audio_asset_id")
        asset_discarded = row_dict.get("audio_discarded")
        asset_path = row_dict.get("audio_file_path")
        if "audio_asset" in row_dict and isinstance(row_dict["audio_asset"], dict):
            asset = row_dict["audio_asset"]
            if asset_discarded is None:
                asset_discarded = asset.get("audio_discarded")
            if asset_path is None:
                asset_path = asset.get("file_path")
        has_audio = bool(
            asset_id
            and str(asset_id).strip()
            and asset_discarded is not None
            and int(asset_discarded) == 0
            and asset_path
            and str(asset_path).strip()
            and Path(str(asset_path)).is_file()
        )
        spec_path = row_dict.get("spectrogram_path")
        has_spectrogram = bool(
            spec_path
            and str(spec_path).strip()
            and Path(str(spec_path)).is_file()
        )
        return {
            "has_audio": has_audio,
            "has_spectrogram": has_spectrogram,
        }

    @staticmethod
    def _row_to_revision(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "recording_id": row["recording_id"],
            "provider": row["provider"],
            "model_name": row["model_name"],
            "prompt_version": row["prompt_version"],
            "parent_revision_id": row["parent_revision_id"],
            "segment_map": json.loads(row["segment_map_json"]),
            "segment_map_json": row["segment_map_json"],
            "full_refined_text": row["full_refined_text"],
            "retention_score": row["retention_score"],
            "flagged_segment_ids": json.loads(row["flagged_segment_ids_json"]),
            "flagged_segment_ids_json": row["flagged_segment_ids_json"],
            "created_at": row["created_at"],
        }

    @staticmethod
    def _refresh_fts(conn: sqlite3.Connection, recording_id: str) -> None:
        conn.execute(
            "DELETE FROM recordings_fts WHERE recording_id = ?",
            (recording_id,),
        )
        rec = conn.execute(
            "SELECT id, title, active_revision_id FROM recordings WHERE id = ?",
            (recording_id,),
        ).fetchone()
        if rec is None:
            return

        seg_rows = conn.execute(
            """
            SELECT raw_text
            FROM transcript_segments
            WHERE recording_id = ?
            ORDER BY order_index ASC
            """,
            (recording_id,),
        ).fetchall()
        raw_text = "\n\n".join(r["raw_text"] for r in seg_rows if r["raw_text"])

        active_text = raw_text
        if rec["active_revision_id"]:
            rev = conn.execute(
                """
                SELECT full_refined_text
                FROM refinement_revisions
                WHERE id = ? AND recording_id = ?
                """,
                (rec["active_revision_id"], recording_id),
            ).fetchone()
            if rev is not None:
                active_text = rev["full_refined_text"]

        conn.execute(
            """
            INSERT INTO recordings_fts (recording_id, title, raw_text, active_text)
            VALUES (?, ?, ?, ?)
            """,
            (recording_id, rec["title"], raw_text, active_text),
        )

    @staticmethod
    def _ensure_audio_asset_row(
        conn: sqlite3.Connection,
        asset: dict[str, Any],
    ) -> str:
        asset_id = asset.get("id") or _new_id()
        existing = conn.execute(
            "SELECT id FROM audio_assets WHERE id = ?",
            (asset_id,),
        ).fetchone()
        if existing is not None:
            return str(existing["id"])

        created_at = asset.get("created_at") or _utc_now()
        conn.execute(
            """
            INSERT INTO audio_assets (
                id, file_path, sample_rate, channels, duration_ms, sha256,
                audio_discarded, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                asset_id,
                str(asset["file_path"]),
                int(asset.get("sample_rate", 16000)),
                int(asset.get("channels", 1)),
                int(asset["duration_ms"]),
                str(asset["sha256"]),
                int(bool(asset.get("audio_discarded", False))),
                created_at,
            ),
        )
        return asset_id

    def init_db(self) -> None:
        schema_sql = _SCHEMA_PATH.read_text(encoding="utf-8")
        with self._connect() as conn:
            conn.executescript(schema_sql)
            conn.execute("PRAGMA foreign_keys = ON;")

            asset_cols = {
                str(row["name"])
                for row in conn.execute("PRAGMA table_info(audio_assets)").fetchall()
            }
            if "audio_discarded" not in asset_cols:
                conn.execute(
                    "ALTER TABLE audio_assets ADD COLUMN audio_discarded INTEGER NOT NULL DEFAULT 0"
                )

            rec_cols = {
                str(row["name"])
                for row in conn.execute("PRAGMA table_info(recordings)").fetchall()
            }
            if "spectrogram_path" not in rec_cols:
                conn.execute(
                    "ALTER TABLE recordings ADD COLUMN spectrogram_path TEXT"
                )

    def create_audio_asset(
        self,
        file_path: str | Path,
        duration_ms: int,
        sha256: str,
        sample_rate: int = 16000,
        channels: int = 1,
        asset_id: str | None = None,
        audio_discarded: bool = False,
    ) -> dict[str, Any]:
        resolved_id = asset_id or _new_id()
        created_at = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO audio_assets (
                    id, file_path, sample_rate, channels, duration_ms, sha256,
                    audio_discarded, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    resolved_id,
                    str(file_path),
                    int(sample_rate),
                    int(channels),
                    int(duration_ms),
                    sha256,
                    int(bool(audio_discarded)),
                    created_at,
                ),
            )
            row = conn.execute(
                "SELECT * FROM audio_assets WHERE id = ?",
                (resolved_id,),
            ).fetchone()
            assert row is not None
            return dict(row)

    def get_audio_asset(self, asset_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM audio_assets WHERE id = ?",
                (asset_id,),
            ).fetchone()
            return dict(row) if row is not None else None

    def create_recording(
        self,
        title: str,
        transcription_engine: str,
        status: str = "recording",
        active_audio_asset_id: str | None = None,
        total_duration_ms: int = 0,
        is_stitched: bool = False,
        recording_id: str | None = None,
        spectrogram_path: str | None = None,
    ) -> dict[str, Any]:
        resolved_id = recording_id or _new_id()
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO recordings (
                    id, title, status, transcription_engine, active_audio_asset_id,
                    spectrogram_path, active_revision_id, total_duration_ms, is_stitched,
                    error_message, created_at, updated_at, archived
                )
                VALUES (?, ?, ?, ?, ?, ?, NULL, ?, ?, NULL, ?, ?, 0)
                """,
                (
                    resolved_id,
                    title,
                    status,
                    transcription_engine,
                    active_audio_asset_id,
                    spectrogram_path,
                    int(total_duration_ms),
                    int(bool(is_stitched)),
                    now,
                    now,
                ),
            )
            self._refresh_fts(conn, resolved_id)
            row = conn.execute(
                "SELECT * FROM recordings WHERE id = ?",
                (resolved_id,),
            ).fetchone()
            assert row is not None
            return self._row_to_recording(row)

    def set_recording_spectrogram_path(
        self,
        recording_id: str,
        spectrogram_path: str | None,
    ) -> None:
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE recordings
                SET spectrogram_path = ?, updated_at = ?
                WHERE id = ?
                """,
                (spectrogram_path, now, recording_id),
            )

    def update_recording_status(
        self,
        recording_id: str,
        status: str,
        error_message: str | None = None,
        total_duration_ms: int | None = None,
        active_audio_asset_id: str | None = None,
    ) -> dict[str, Any] | None:
        now = _utc_now()
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT id FROM recordings WHERE id = ?",
                (recording_id,),
            ).fetchone()
            if existing is None:
                return None

            sets = ["status = ?", "error_message = ?", "updated_at = ?"]
            params: list[Any] = [status, error_message, now]
            if total_duration_ms is not None:
                sets.append("total_duration_ms = ?")
                params.append(int(total_duration_ms))
            if active_audio_asset_id is not None:
                sets.append("active_audio_asset_id = ?")
                params.append(active_audio_asset_id)
            params.append(recording_id)

            conn.execute(
                f"UPDATE recordings SET {', '.join(sets)} WHERE id = ?",
                tuple(params),
            )
            row = conn.execute(
                "SELECT * FROM recordings WHERE id = ?",
                (recording_id,),
            ).fetchone()
            return self._row_to_recording(row) if row is not None else None

    def save_transcription_atomic(
        self,
        recording_id: str,
        audio_asset: dict[str, Any] | None,
        clips: list[dict[str, Any]],
        segments_with_words: list[dict[str, Any]],
        engine: str,
        spectrogram_path: Any = _UNSET,
    ) -> dict[str, Any]:
        now = _utc_now()
        with self._connect() as conn:
            rec_row = conn.execute(
                "SELECT * FROM recordings WHERE id = ?",
                (recording_id,),
            ).fetchone()
            if rec_row is None:
                raise ValueError(f"Recording not found: {recording_id}")

            active_asset_id: str | None = rec_row["active_audio_asset_id"]
            asset_duration_ms: int | None = None
            if audio_asset is not None:
                active_asset_id = self._ensure_audio_asset_row(conn, audio_asset)
                if "duration_ms" in audio_asset and audio_asset["duration_ms"] is not None:
                    asset_duration_ms = int(audio_asset["duration_ms"])

            conn.execute(
                "DELETE FROM transcript_words WHERE recording_id = ?",
                (recording_id,),
            )
            conn.execute(
                "DELETE FROM transcript_segments WHERE recording_id = ?",
                (recording_id,),
            )
            conn.execute(
                "DELETE FROM recording_clips WHERE recording_id = ?",
                (recording_id,),
            )

            clip_ids: list[str] = []
            max_clip_end = 0
            for idx, clip in enumerate(clips):
                clip_id = clip.get("id") or _new_id()
                clip_ids.append(clip_id)
                source_asset_id = clip.get("source_asset_id") or active_asset_id
                if source_asset_id is None:
                    raise ValueError("Clip requires source_asset_id or audio_asset")
                timeline_end_ms = int(clip["timeline_end_ms"])
                if timeline_end_ms > max_clip_end:
                    max_clip_end = timeline_end_ms
                conn.execute(
                    """
                    INSERT INTO recording_clips (
                        id, recording_id, order_index, source_asset_id,
                        source_start_ms, source_end_ms, timeline_start_ms,
                        timeline_end_ms, source_recording_id
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        clip_id,
                        recording_id,
                        int(clip.get("order_index", idx)),
                        source_asset_id,
                        int(clip["source_start_ms"]),
                        int(clip["source_end_ms"]),
                        int(clip["timeline_start_ms"]),
                        timeline_end_ms,
                        clip.get("source_recording_id"),
                    ),
                )

            max_seg_end = 0
            for seg_idx, seg in enumerate(segments_with_words):
                seg_id = seg.get("id") or _new_id()
                clip_id = seg.get("clip_id")
                if not clip_id:
                    if "clip_index" in seg and seg["clip_index"] is not None:
                        clip_id = clip_ids[int(seg["clip_index"])]
                    elif clip_ids:
                        clip_id = clip_ids[0]
                    else:
                        raise ValueError("Segments require at least one clip")

                seg_end_ms = int(seg["end_ms"])
                if seg_end_ms > max_seg_end:
                    max_seg_end = seg_end_ms

                conn.execute(
                    """
                    INSERT INTO transcript_segments (
                        id, recording_id, clip_id, order_index,
                        start_ms, end_ms, raw_text, pause_before_ms
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        seg_id,
                        recording_id,
                        clip_id,
                        int(seg.get("order_index", seg_idx)),
                        int(seg["start_ms"]),
                        seg_end_ms,
                        str(seg["raw_text"]),
                        int(seg.get("pause_before_ms", 0)),
                    ),
                )

                for word_idx, word in enumerate(seg.get("words", [])):
                    word_id = word.get("id") or _new_id()
                    conn.execute(
                        """
                        INSERT INTO transcript_words (
                            id, segment_id, recording_id, order_index,
                            word, start_ms, end_ms, confidence, timing_source
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            word_id,
                            seg_id,
                            recording_id,
                            int(word.get("order_index", word_idx)),
                            str(word["word"]),
                            int(word["start_ms"]),
                            int(word["end_ms"]),
                            float(word.get("confidence", 1.0)),
                            str(word["timing_source"]),
                        ),
                    )

            total_duration_ms = (
                asset_duration_ms
                if asset_duration_ms is not None
                else max(max_clip_end, max_seg_end)
            )
            resolved_spec_path = (
                rec_row["spectrogram_path"]
                if spectrogram_path is _UNSET
                else spectrogram_path
            )
            conn.execute(
                """
                UPDATE recordings
                SET status = 'ready',
                    transcription_engine = ?,
                    active_audio_asset_id = ?,
                    spectrogram_path = ?,
                    active_revision_id = NULL,
                    total_duration_ms = ?,
                    error_message = NULL,
                    updated_at = ?
                WHERE id = ?
                """,
                (
                    engine,
                    active_asset_id,
                    resolved_spec_path,
                    int(total_duration_ms),
                    now,
                    recording_id,
                ),
            )
            self._refresh_fts(conn, recording_id)
            detail = self._get_recording_detail_conn(conn, recording_id)
            assert detail is not None
            return detail

    def list_recordings(
        self,
        query: str | None = None,
        include_archived: bool = False,
    ) -> list[dict[str, Any]]:
        params: list[Any] = []
        where_clauses: list[str] = []
        join_clause = ""

        if query is not None and query.strip():
            fts_query = self._escape_fts_query(query)
            if not fts_query:
                return []
            join_clause = "INNER JOIN recordings_fts ON recordings_fts.recording_id = r.id"
            where_clauses.append("recordings_fts MATCH ?")
            params.append(fts_query)

        if not include_archived:
            where_clauses.append("r.archived = 0")

        where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""

        sql = f"""
            SELECT
                r.id,
                r.title,
                r.status,
                r.transcription_engine,
                r.active_audio_asset_id,
                r.spectrogram_path,
                r.active_revision_id,
                r.total_duration_ms,
                r.is_stitched,
                r.error_message,
                r.archived,
                r.created_at,
                r.updated_at,
                aa.file_path AS audio_file_path,
                aa.audio_discarded AS audio_discarded,
                (
                    SELECT COUNT(*)
                    FROM refinement_revisions rv
                    WHERE rv.recording_id = r.id
                ) AS revision_count,
                (
                    SELECT rv.provider
                    FROM refinement_revisions rv
                    WHERE rv.id = r.active_revision_id AND rv.recording_id = r.id
                ) AS active_provider,
                (
                    SELECT COALESCE(NULLIF(rv.full_refined_text, ''), '')
                    FROM refinement_revisions rv
                    WHERE rv.id = r.active_revision_id AND rv.recording_id = r.id
                ) AS active_refined_text,
                (
                    SELECT GROUP_CONCAT(sub.raw_text, ' ')
                    FROM (
                        SELECT s.raw_text
                        FROM transcript_segments s
                        WHERE s.recording_id = r.id
                        ORDER BY s.order_index ASC
                    ) sub
                ) AS joined_raw_text
            FROM recordings r
            LEFT JOIN audio_assets aa ON aa.id = r.active_audio_asset_id
            {join_clause}
            {where_sql}
            ORDER BY r.created_at DESC, r.rowid DESC
        """

        with self._connect() as conn:
            rows = conn.execute(sql, tuple(params)).fetchall()

            results: list[dict[str, Any]] = []
            for row in rows:
                refined = row["active_refined_text"] or ""
                raw = row["joined_raw_text"] or ""
                source_text = refined if row["active_revision_id"] and refined else raw
                flags = self._compute_media_flags(
                    {
                        "active_audio_asset_id": row["active_audio_asset_id"],
                        "audio_discarded": row["audio_discarded"],
                        "audio_file_path": row["audio_file_path"],
                        "spectrogram_path": row["spectrogram_path"],
                    }
                )
                results.append(
                    {
                        "id": row["id"],
                        "title": row["title"],
                        "status": row["status"],
                        "transcription_engine": row["transcription_engine"],
                        "active_audio_asset_id": row["active_audio_asset_id"],
                        "spectrogram_path": row["spectrogram_path"],
                        "has_audio": flags["has_audio"],
                        "has_spectrogram": flags["has_spectrogram"],
                        "active_revision_id": row["active_revision_id"],
                        "total_duration_ms": row["total_duration_ms"],
                        "is_stitched": bool(row["is_stitched"]),
                        "error_message": row["error_message"],
                        "archived": bool(row["archived"]),
                        "created_at": row["created_at"],
                        "updated_at": row["updated_at"],
                        "revision_count": int(row["revision_count"]),
                        "active_provider": row["active_provider"],
                        "preview_text": source_text[:_PREVIEW_LEN],
                    }
                )
            return results

    def _get_recording_detail_conn(
        self,
        conn: sqlite3.Connection,
        recording_id: str,
    ) -> dict[str, Any] | None:
        rec_row = conn.execute(
            "SELECT * FROM recordings WHERE id = ?",
            (recording_id,),
        ).fetchone()
        if rec_row is None:
            return None

        detail = self._row_to_recording(rec_row)

        audio_asset: dict[str, Any] | None = None
        if detail["active_audio_asset_id"]:
            asset_row = conn.execute(
                "SELECT * FROM audio_assets WHERE id = ?",
                (detail["active_audio_asset_id"],),
            ).fetchone()
            if asset_row is not None:
                audio_asset = dict(asset_row)

        clip_rows = conn.execute(
            """
            SELECT * FROM recording_clips
            WHERE recording_id = ?
            ORDER BY order_index ASC
            """,
            (recording_id,),
        ).fetchall()
        clips = [dict(r) for r in clip_rows]

        seg_rows = conn.execute(
            """
            SELECT * FROM transcript_segments
            WHERE recording_id = ?
            ORDER BY order_index ASC
            """,
            (recording_id,),
        ).fetchall()

        word_rows = conn.execute(
            """
            SELECT * FROM transcript_words
            WHERE recording_id = ?
            ORDER BY segment_id ASC, order_index ASC
            """,
            (recording_id,),
        ).fetchall()
        words_by_segment: dict[str, list[dict[str, Any]]] = {}
        for w in word_rows:
            words_by_segment.setdefault(w["segment_id"], []).append(dict(w))

        segments: list[dict[str, Any]] = []
        for s in seg_rows:
            seg_dict = dict(s)
            seg_dict["words"] = words_by_segment.get(s["id"], [])
            segments.append(seg_dict)

        rev_rows = conn.execute(
            """
            SELECT * FROM refinement_revisions
            WHERE recording_id = ?
            ORDER BY created_at ASC, rowid ASC
            """,
            (recording_id,),
        ).fetchall()
        revisions = [self._row_to_revision(r) for r in rev_rows]

        active_revision: dict[str, Any] | None = None
        if detail["active_revision_id"]:
            for rev in revisions:
                if rev["id"] == detail["active_revision_id"]:
                    active_revision = rev
                    break

        raw_text = "\n\n".join(s["raw_text"] for s in segments if s["raw_text"])
        active_text = active_revision["full_refined_text"] if active_revision else raw_text

        flags = self._compute_media_flags(
            {
                "active_audio_asset_id": detail["active_audio_asset_id"],
                "audio_discarded": audio_asset.get("audio_discarded") if audio_asset else None,
                "audio_file_path": audio_asset.get("file_path") if audio_asset else None,
                "spectrogram_path": detail.get("spectrogram_path"),
            }
        )
        detail["has_audio"] = flags["has_audio"]
        detail["has_spectrogram"] = flags["has_spectrogram"]
        detail["audio_asset"] = audio_asset
        detail["clips"] = clips
        detail["segments"] = segments
        detail["revisions"] = revisions
        detail["active_revision"] = active_revision
        detail["raw_text"] = raw_text
        detail["active_text"] = active_text
        return detail

    def get_recording_detail(self, recording_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            return self._get_recording_detail_conn(conn, recording_id)

    def update_recording_metadata(
        self,
        recording_id: str,
        *,
        title: Any = _UNSET,
        archived: Any = _UNSET,
        active_revision_id: Any = _UNSET,
    ) -> dict[str, Any]:
        now = _utc_now()
        with self._connect() as conn:
            rec_row = conn.execute(
                "SELECT id FROM recordings WHERE id = ?",
                (recording_id,),
            ).fetchone()
            if rec_row is None:
                raise ValueError(f"Recording not found: {recording_id}")

            sets: list[str] = ["updated_at = ?"]
            params: list[Any] = [now]

            if title is not _UNSET:
                sets.append("title = ?")
                params.append(str(title))
            if archived is not _UNSET:
                sets.append("archived = ?")
                params.append(int(bool(archived)))
            if active_revision_id is not _UNSET:
                if active_revision_id is not None:
                    rev = conn.execute(
                        """
                        SELECT id FROM refinement_revisions
                        WHERE id = ? AND recording_id = ?
                        """,
                        (active_revision_id, recording_id),
                    ).fetchone()
                    if rev is None:
                        raise ValueError(
                            f"Revision {active_revision_id!r} does not belong to recording {recording_id!r}"
                        )
                sets.append("active_revision_id = ?")
                params.append(active_revision_id)

            params.append(recording_id)
            conn.execute(
                f"UPDATE recordings SET {', '.join(sets)} WHERE id = ?",
                tuple(params),
            )
            self._refresh_fts(conn, recording_id)
            detail = self._get_recording_detail_conn(conn, recording_id)
            assert detail is not None
            return detail

    def delete_recording(self, recording_id: str) -> bool:
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM recordings_fts WHERE recording_id = ?",
                (recording_id,),
            )
            cursor = conn.execute(
                "DELETE FROM recordings WHERE id = ?",
                (recording_id,),
            )
            return cursor.rowcount > 0

    def discard_recording_audio_atomic(self, recording_id: str) -> dict[str, Any]:
        """Detach active audio from a recording and mark its asset discarded if unreferenced."""
        now = _utc_now()
        with self._connect() as conn:
            rec_row = conn.execute(
                "SELECT active_audio_asset_id FROM recordings WHERE id = ?",
                (recording_id,),
            ).fetchone()
            if rec_row is None or not rec_row["active_audio_asset_id"]:
                return {"discarded": False, "unlinked_paths": []}

            asset_id = str(rec_row["active_audio_asset_id"])
            asset_row = conn.execute(
                "SELECT file_path FROM audio_assets WHERE id = ?",
                (asset_id,),
            ).fetchone()
            conn.execute(
                "UPDATE recordings SET active_audio_asset_id = NULL, updated_at = ? WHERE id = ?",
                (now, recording_id),
            )
            remaining = int(
                conn.execute(
                    "SELECT COUNT(*) FROM recordings WHERE active_audio_asset_id = ?",
                    (asset_id,),
                ).fetchone()[0]
            )
            if remaining == 0:
                conn.execute(
                    "UPDATE audio_assets SET audio_discarded = 1 WHERE id = ?",
                    (asset_id,),
                )
                file_path_str = (
                    str(asset_row["file_path"])
                    if asset_row is not None and asset_row["file_path"]
                    else ""
                )
                return {
                    "discarded": True,
                    "unlinked_paths": [file_path_str] if file_path_str.strip() else [],
                }
            return {"discarded": True, "unlinked_paths": []}

    def list_ready_recording_ids_with_audio(self) -> list[str]:
        """Return IDs of ready recordings whose active audio asset has not been discarded."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT r.id
                FROM recordings r
                INNER JOIN audio_assets aa ON aa.id = r.active_audio_asset_id
                WHERE r.status = 'ready'
                  AND r.active_audio_asset_id IS NOT NULL
                  AND aa.audio_discarded = 0
                ORDER BY r.created_at DESC, r.rowid DESC
                """
            ).fetchall()
            return [str(r["id"]) for r in rows]

    def delete_recording_and_prune_orphan_assets(
        self, recording_id: str
    ) -> tuple[bool, list[dict[str, Any]], list[str]]:
        """Delete a recording and remove any audio_assets and spectrogram files no longer referenced."""
        with self._connect() as conn:
            rec_row = conn.execute(
                "SELECT id, active_audio_asset_id, spectrogram_path FROM recordings WHERE id = ?",
                (recording_id,),
            ).fetchone()
            if rec_row is None:
                return False, [], []

            captured_spec_path = (
                str(rec_row["spectrogram_path"])
                if rec_row["spectrogram_path"] and str(rec_row["spectrogram_path"]).strip()
                else ""
            )

            candidate_ids: set[str] = set()
            if rec_row["active_audio_asset_id"]:
                candidate_ids.add(str(rec_row["active_audio_asset_id"]))

            clip_rows = conn.execute(
                "SELECT source_asset_id FROM recording_clips WHERE recording_id = ?",
                (recording_id,),
            ).fetchall()
            for crow in clip_rows:
                if crow["source_asset_id"]:
                    candidate_ids.add(str(crow["source_asset_id"]))

            conn.execute(
                "DELETE FROM recordings_fts WHERE recording_id = ?",
                (recording_id,),
            )
            conn.execute(
                "DELETE FROM recordings WHERE id = ?",
                (recording_id,),
            )

            orphaned_assets: list[dict[str, Any]] = []
            for asset_id in sorted(candidate_ids):
                rec_refs = conn.execute(
                    "SELECT COUNT(*) FROM recordings WHERE active_audio_asset_id = ?",
                    (asset_id,),
                ).fetchone()[0]
                clip_refs = conn.execute(
                    "SELECT COUNT(*) FROM recording_clips WHERE source_asset_id = ?",
                    (asset_id,),
                ).fetchone()[0]
                if rec_refs == 0 and clip_refs == 0:
                    asset_row = conn.execute(
                        "SELECT id, file_path FROM audio_assets WHERE id = ?",
                        (asset_id,),
                    ).fetchone()
                    if asset_row is not None:
                        orphaned_assets.append(
                            {
                                "id": str(asset_row["id"]),
                                "file_path": str(asset_row["file_path"]),
                            }
                        )
                        conn.execute(
                            "DELETE FROM audio_assets WHERE id = ?",
                            (asset_id,),
                        )

            orphan_spec_paths: list[str] = []
            if captured_spec_path:
                spec_refs = conn.execute(
                    "SELECT COUNT(*) FROM recordings WHERE spectrogram_path = ?",
                    (captured_spec_path,),
                ).fetchone()[0]
                if spec_refs == 0:
                    orphan_spec_paths.append(captured_spec_path)

            return True, orphaned_assets, orphan_spec_paths

    def get_next_split_index(self, base_title: str) -> int:
        """Return next sequential split index for titles matching `split_<N>: <base_title>`."""
        target = base_title.strip().lower()
        max_n = 0
        with self._connect() as conn:
            rows = conn.execute("SELECT title FROM recordings").fetchall()
        for row in rows:
            title = str(row["title"] or "").strip()
            match = re.match(r"^split_(\d+):\s*(.+)$", title, flags=re.IGNORECASE)
            if match and match.group(2).strip().lower() == target:
                idx = int(match.group(1))
                if idx > max_n:
                    max_n = idx
        return max_n + 1

    def create_revision_atomic(
        self,
        recording_id: str,
        provider: str,
        model_name: str,
        prompt_version: str,
        segment_map: dict[str, str],
        full_refined_text: str,
        retention_score: float = 1.0,
        flagged_segment_ids: list[str] | None = None,
        parent_revision_id: str | None = None,
        activate: bool = True,
    ) -> dict[str, Any]:
        revision_id = _new_id()
        now = _utc_now()
        flagged = list(flagged_segment_ids) if flagged_segment_ids is not None else []
        with self._connect() as conn:
            rec_row = conn.execute(
                "SELECT id FROM recordings WHERE id = ?",
                (recording_id,),
            ).fetchone()
            if rec_row is None:
                raise ValueError(f"Recording not found: {recording_id}")

            if parent_revision_id is not None:
                parent_row = conn.execute(
                    """
                    SELECT id FROM refinement_revisions
                    WHERE id = ? AND recording_id = ?
                    """,
                    (parent_revision_id, recording_id),
                ).fetchone()
                if parent_row is None:
                    raise ValueError(
                        f"Parent revision {parent_revision_id!r} does not belong to recording {recording_id!r}"
                    )

            conn.execute(
                """
                INSERT INTO refinement_revisions (
                    id, recording_id, provider, model_name, prompt_version,
                    parent_revision_id, segment_map_json, full_refined_text,
                    retention_score, flagged_segment_ids_json, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    revision_id,
                    recording_id,
                    provider,
                    model_name,
                    prompt_version,
                    parent_revision_id,
                    json.dumps(segment_map),
                    full_refined_text,
                    float(retention_score),
                    json.dumps(flagged),
                    now,
                ),
            )
            if activate:
                conn.execute(
                    """
                    UPDATE recordings
                    SET active_revision_id = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (revision_id, now, recording_id),
                )
            self._refresh_fts(conn, recording_id)
            row = conn.execute(
                "SELECT * FROM refinement_revisions WHERE id = ?",
                (revision_id,),
            ).fetchone()
            assert row is not None
            return self._row_to_revision(row)

    def _insert_recording_bundle(
        self,
        conn: sqlite3.Connection,
        bundle: dict[str, Any],
    ) -> str:
        rec = dict(bundle["recording"])
        recording_id = rec.get("id") or _new_id()
        now = _utc_now()
        created_at = rec.get("created_at") or now
        updated_at = rec.get("updated_at") or created_at

        provenance_asset_id: str | None = None
        if bundle.get("audio_asset") is not None:
            provenance_asset_id = self._ensure_audio_asset_row(conn, bundle["audio_asset"])

        if "active_audio_asset_id" in rec:
            active_asset_id = rec["active_audio_asset_id"]
        else:
            active_asset_id = provenance_asset_id

        spectrogram_path = bundle.get("spectrogram_path", rec.get("spectrogram_path"))

        conn.execute(
            """
            INSERT INTO recordings (
                id, title, status, transcription_engine, active_audio_asset_id,
                spectrogram_path, active_revision_id, total_duration_ms, is_stitched,
                error_message, created_at, updated_at, archived
            )
            VALUES (?, ?, ?, ?, ?, ?, NULL, ?, ?, ?, ?, ?, ?)
            """,
            (
                recording_id,
                str(rec["title"]),
                str(rec.get("status", "ready")),
                str(rec["transcription_engine"]),
                active_asset_id,
                spectrogram_path,
                int(rec.get("total_duration_ms", 0)),
                int(bool(rec.get("is_stitched", False))),
                rec.get("error_message"),
                created_at,
                updated_at,
                int(bool(rec.get("archived", False))),
            ),
        )

        clip_ids: list[str] = []
        for idx, clip in enumerate(bundle.get("clips", [])):
            clip_id = clip.get("id") or _new_id()
            clip_ids.append(clip_id)
            source_asset_id = (
                clip.get("source_asset_id") or active_asset_id or provenance_asset_id
            )
            if source_asset_id is None:
                raise ValueError("Bundle clip requires source_asset_id or audio_asset")
            conn.execute(
                """
                INSERT INTO recording_clips (
                    id, recording_id, order_index, source_asset_id,
                    source_start_ms, source_end_ms, timeline_start_ms,
                    timeline_end_ms, source_recording_id
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    clip_id,
                    recording_id,
                    int(clip.get("order_index", idx)),
                    source_asset_id,
                    int(clip["source_start_ms"]),
                    int(clip["source_end_ms"]),
                    int(clip["timeline_start_ms"]),
                    int(clip["timeline_end_ms"]),
                    clip.get("source_recording_id"),
                ),
            )

        segments = bundle.get("segments", bundle.get("segments_with_words", []))
        for seg_idx, seg in enumerate(segments):
            seg_id = seg.get("id") or _new_id()
            clip_id = seg.get("clip_id")
            if not clip_id:
                if "clip_index" in seg and seg["clip_index"] is not None:
                    clip_id = clip_ids[int(seg["clip_index"])]
                elif clip_ids:
                    clip_id = clip_ids[0]
                else:
                    raise ValueError("Bundle segment requires clip_id or at least one clip")

            conn.execute(
                """
                INSERT INTO transcript_segments (
                    id, recording_id, clip_id, order_index,
                    start_ms, end_ms, raw_text, pause_before_ms
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    seg_id,
                    recording_id,
                    clip_id,
                    int(seg.get("order_index", seg_idx)),
                    int(seg["start_ms"]),
                    int(seg["end_ms"]),
                    str(seg["raw_text"]),
                    int(seg.get("pause_before_ms", 0)),
                ),
            )

            for word_idx, word in enumerate(seg.get("words", [])):
                word_id = word.get("id") or _new_id()
                conn.execute(
                    """
                    INSERT INTO transcript_words (
                        id, segment_id, recording_id, order_index,
                        word, start_ms, end_ms, confidence, timing_source
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        word_id,
                        seg_id,
                        recording_id,
                        int(word.get("order_index", word_idx)),
                        str(word["word"]),
                        int(word["start_ms"]),
                        int(word["end_ms"]),
                        float(word.get("confidence", 1.0)),
                        str(word["timing_source"]),
                    ),
                )

        inserted_revision_ids: list[str] = []
        for rev in bundle.get("revisions", []):
            rev_id = rev.get("id") or _new_id()
            inserted_revision_ids.append(rev_id)
            seg_map_json = (
                rev["segment_map_json"]
                if "segment_map_json" in rev
                else json.dumps(rev.get("segment_map", {}))
            )
            flagged_json = (
                rev["flagged_segment_ids_json"]
                if "flagged_segment_ids_json" in rev
                else json.dumps(rev.get("flagged_segment_ids", []))
            )
            conn.execute(
                """
                INSERT INTO refinement_revisions (
                    id, recording_id, provider, model_name, prompt_version,
                    parent_revision_id, segment_map_json, full_refined_text,
                    retention_score, flagged_segment_ids_json, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rev_id,
                    recording_id,
                    str(rev["provider"]),
                    str(rev["model_name"]),
                    str(rev["prompt_version"]),
                    rev.get("parent_revision_id"),
                    seg_map_json,
                    str(rev["full_refined_text"]),
                    float(rev.get("retention_score", 1.0)),
                    flagged_json,
                    rev.get("created_at") or now,
                ),
            )

        active_revision_id = bundle.get("active_revision_id", rec.get("active_revision_id"))
        if active_revision_id:
            conn.execute(
                "UPDATE recordings SET active_revision_id = ? WHERE id = ?",
                (active_revision_id, recording_id),
            )

        self._refresh_fts(conn, recording_id)
        return recording_id

    def commit_split_atomic(
        self,
        original_recording_id: str,
        part1_bundle: dict[str, Any],
        part2_bundle: dict[str, Any],
        keep_original: bool = True,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        now = _utc_now()
        with self._connect() as conn:
            orig = conn.execute(
                "SELECT id FROM recordings WHERE id = ?",
                (original_recording_id,),
            ).fetchone()
            if orig is None:
                raise ValueError(f"Original recording not found: {original_recording_id}")

            part1_id = self._insert_recording_bundle(conn, part1_bundle)
            part2_id = self._insert_recording_bundle(conn, part2_bundle)

            if not keep_original:
                conn.execute(
                    "UPDATE recordings SET archived = 1, updated_at = ? WHERE id = ?",
                    (now, original_recording_id),
                )

            part1_detail = self._get_recording_detail_conn(conn, part1_id)
            part2_detail = self._get_recording_detail_conn(conn, part2_id)
            assert part1_detail is not None and part2_detail is not None
            return part1_detail, part2_detail

    def commit_stitch_atomic(
        self,
        stitched_bundle: dict[str, Any],
    ) -> dict[str, Any]:
        bundle_copy = dict(stitched_bundle)
        rec_copy = dict(stitched_bundle["recording"])
        rec_copy["is_stitched"] = True
        bundle_copy["recording"] = rec_copy

        with self._connect() as conn:
            stitched_id = self._insert_recording_bundle(conn, bundle_copy)
            detail = self._get_recording_detail_conn(conn, stitched_id)
            assert detail is not None
            return detail
