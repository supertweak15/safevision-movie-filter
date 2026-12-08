"""Versioned SQLite metadata cache for SafeVision 2.0 (Analyze Once, Stream Anytime).

Design guarantees:
- WAL mode for safe concurrent reads during streaming.
- Read-only mode (URI ``mode=ro``) for streaming workers so playback failures
  cannot corrupt cached metadata.
- Atomic run lifecycle: runs stay ``IN_PROGRESS`` until ``finalize_run()``
  validates integrity and transitions them to ``COMPLETE``.
- Fast O(log N) random access by frame index or timestamp for seeking.
- Reliable invalidation on source changes, schema changes, model changes,
  or configuration changes.
"""

from __future__ import annotations

import bisect
import hashlib
import json
import os
import sqlite3
import urllib.parse
import uuid
import zlib
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

CURRENT_SCHEMA_VERSION = 1
FAST_FINGERPRINT_CHUNK_BYTES = 4 * 1024 * 1024  # 4 MiB head + mid + tail


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def compute_fast_file_fingerprint(
    file_path: str | Path,
    chunk_bytes: int = FAST_FINGERPRINT_CHUNK_BYTES,
) -> tuple[str, int]:
    """Compute a fast, deterministic fingerprint from file size + head/mid/tail bytes.

    Opens the source movie strictly read-only.
    """
    path = Path(file_path)
    size = path.stat().st_size
    hasher = hashlib.sha256()
    hasher.update(f"size:{size}:chunk:{chunk_bytes}:".encode("utf-8"))
    with path.open("rb") as handle:
        if size <= chunk_bytes * 3:
            while True:
                block = handle.read(1024 * 1024)
                if not block:
                    break
                hasher.update(block)
        else:
            # Head
            hasher.update(b":head:")
            hasher.update(handle.read(chunk_bytes))
            # Middle
            mid_offset = max(0, (size // 2) - (chunk_bytes // 2))
            handle.seek(mid_offset)
            hasher.update(b":mid:")
            hasher.update(handle.read(chunk_bytes))
            # Tail
            handle.seek(max(0, size - chunk_bytes))
            hasher.update(b":tail:")
            hasher.update(handle.read(chunk_bytes))
    return hasher.hexdigest().upper(), size


def compute_config_fingerprint(
    models: dict[str, Any],
    renderer_params: dict[str, Any],
    profanity_params: dict[str, Any],
    schema_version: int = CURRENT_SCHEMA_VERSION,
) -> str:
    payload = {
        "schema_version": schema_version,
        "models": models,
        "renderer_params": renderer_params,
        "profanity_params": profanity_params,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def encode_mask_zlib_bits(mask: np.ndarray) -> tuple[bytes, int, int, tuple[int, int, int, int]]:
    """Bitpack and zlib-compress a 2D boolean/uint8 binary mask.

    Returns ``(compressed_bytes, width, height, (x0, y0, x1, y1))`` in mask coordinates.
    """
    if mask.ndim != 2:
        raise ValueError(f"Expected 2D mask, got shape {mask.shape}")
    bool_mask = np.ascontiguousarray(mask > 0, dtype=np.bool_)
    height, width = bool_mask.shape
    ys, xs = np.nonzero(bool_mask)
    if len(xs) == 0:
        bbox = (0, 0, 0, 0)
    else:
        bbox = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    packed = np.packbits(bool_mask.reshape(-1), bitorder="big")
    compressed = zlib.compress(packed.tobytes(), level=6)
    return compressed, int(width), int(height), bbox


def decode_mask_zlib_bits(blob: bytes, width: int, height: int) -> np.ndarray:
    """Decode a zlib-compressed bitpacked binary mask back into a ``(height, width)`` bool array."""
    raw = zlib.decompress(blob)
    total_bits = int(width) * int(height)
    bits = np.unpackbits(np.frombuffer(raw, dtype=np.uint8), bitorder="big")[:total_bits]
    return bits.reshape((int(height), int(width))).astype(np.bool_, copy=False)


@dataclass(frozen=True)
class MovieIdentity:
    source_fingerprint: str
    source_path: str
    file_size_bytes: int
    duration_seconds: float
    fps_num: int
    fps_den: int
    width: int
    height: int
    video_stream: dict[str, Any] = field(default_factory=dict)
    audio_stream: dict[str, Any] = field(default_factory=dict)
    sha256_full: str | None = None

    @property
    def fps(self) -> float:
        return float(self.fps_num) / float(self.fps_den) if self.fps_den else 0.0


@dataclass(frozen=True)
class ProfanityEventRecord:
    audio_stream_index: int
    word: str
    word_start_sec: float
    word_end_sec: float
    mute_start_sec: float
    mute_end_sec: float
    confidence: float | None = None
    model_version: str = "faster-whisper:large-v3"


@dataclass(frozen=True)
class NudityDetectionRecord:
    frame_index: int
    timestamp_sec: float
    detector: str
    class_name: str
    confidence: float
    x0: float
    y0: float
    x1: float
    y1: float
    track_id: int | None = None
    is_keyframe: bool = False


@dataclass(frozen=True)
class NudityTrackRecord:
    track_id: int
    class_name: str
    start_frame: int
    end_frame: int
    max_confidence: float
    keyframe_count: int
    blurred_frame_count: int
    propagation_backend: str = "opencv_dis_flow"


@dataclass(frozen=True)
class FrameMaskRecord:
    frame_index: int
    pts_ms: int
    timestamp_sec: float
    mask_width: int
    mask_height: int
    mask_zlib_bits: bytes
    union_x0: int
    union_y0: int
    union_x1: int
    union_y1: int
    blur_kernel: int = 401
    safety_dilation: int = 18
    feather: int = 12
    mask_encoding: str = "zlib_packbits_v1"
    track_ids_csv: str = ""

    def decode_mask(self) -> np.ndarray:
        return decode_mask_zlib_bits(self.mask_zlib_bits, self.mask_width, self.mask_height)


@dataclass(frozen=True)
class AnalysisRunRecord:
    run_id: str
    source_fingerprint: str
    schema_version: int
    status: str
    reporting_mode: str
    config_fingerprint: str
    models: dict[str, Any]
    renderer_params: dict[str, Any]
    profanity_params: dict[str, Any]
    created_utc: str
    completed_utc: str | None = None


_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS cache_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS movies (
    source_fingerprint TEXT PRIMARY KEY,
    source_path TEXT NOT NULL,
    sha256_full TEXT,
    file_size_bytes INTEGER NOT NULL,
    duration_seconds REAL NOT NULL,
    fps_num INTEGER NOT NULL,
    fps_den INTEGER NOT NULL,
    width INTEGER NOT NULL,
    height INTEGER NOT NULL,
    video_stream_json TEXT NOT NULL,
    audio_stream_json TEXT NOT NULL,
    updated_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS analysis_runs (
    run_id TEXT PRIMARY KEY,
    source_fingerprint TEXT NOT NULL REFERENCES movies(source_fingerprint) ON DELETE CASCADE,
    schema_version INTEGER NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('IN_PROGRESS', 'COMPLETE', 'FAILED', 'INVALIDATED')),
    reporting_mode TEXT NOT NULL,
    config_fingerprint TEXT NOT NULL,
    models_json TEXT NOT NULL,
    renderer_params_json TEXT NOT NULL,
    profanity_params_json TEXT NOT NULL,
    created_utc TEXT NOT NULL,
    completed_utc TEXT
);

CREATE INDEX IF NOT EXISTS idx_runs_lookup
    ON analysis_runs (source_fingerprint, config_fingerprint, schema_version, status);

CREATE TABLE IF NOT EXISTS profanity_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL REFERENCES analysis_runs(run_id) ON DELETE CASCADE,
    audio_stream_index INTEGER NOT NULL,
    word TEXT NOT NULL,
    word_start_sec REAL NOT NULL,
    word_end_sec REAL NOT NULL,
    mute_start_sec REAL NOT NULL,
    mute_end_sec REAL NOT NULL,
    confidence REAL,
    model_version TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_profanity_time
    ON profanity_events (run_id, mute_start_sec, mute_end_sec);

CREATE TABLE IF NOT EXISTS nudity_tracks (
    run_id TEXT NOT NULL REFERENCES analysis_runs(run_id) ON DELETE CASCADE,
    track_id INTEGER NOT NULL,
    class_name TEXT NOT NULL,
    start_frame INTEGER NOT NULL,
    end_frame INTEGER NOT NULL,
    max_confidence REAL NOT NULL,
    keyframe_count INTEGER NOT NULL,
    blurred_frame_count INTEGER NOT NULL,
    propagation_backend TEXT NOT NULL,
    PRIMARY KEY (run_id, track_id)
);

CREATE TABLE IF NOT EXISTS nudity_detections (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL REFERENCES analysis_runs(run_id) ON DELETE CASCADE,
    frame_index INTEGER NOT NULL,
    timestamp_sec REAL NOT NULL,
    detector TEXT NOT NULL,
    class_name TEXT NOT NULL,
    confidence REAL NOT NULL,
    x0 REAL NOT NULL,
    y0 REAL NOT NULL,
    x1 REAL NOT NULL,
    y1 REAL NOT NULL,
    track_id INTEGER,
    is_keyframe INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_detections_frame
    ON nudity_detections (run_id, frame_index);

CREATE TABLE IF NOT EXISTS frame_masks (
    run_id TEXT NOT NULL REFERENCES analysis_runs(run_id) ON DELETE CASCADE,
    frame_index INTEGER NOT NULL,
    pts_ms INTEGER NOT NULL,
    timestamp_sec REAL NOT NULL,
    mask_width INTEGER NOT NULL,
    mask_height INTEGER NOT NULL,
    mask_encoding TEXT NOT NULL,
    mask_zlib_bits BLOB NOT NULL,
    union_x0 INTEGER NOT NULL,
    union_y0 INTEGER NOT NULL,
    union_x1 INTEGER NOT NULL,
    union_y1 INTEGER NOT NULL,
    blur_kernel INTEGER NOT NULL,
    safety_dilation INTEGER NOT NULL,
    feather INTEGER NOT NULL,
    track_ids_csv TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (run_id, frame_index)
);

CREATE INDEX IF NOT EXISTS idx_frame_masks_pts
    ON frame_masks (run_id, pts_ms);

CREATE INDEX IF NOT EXISTS idx_frame_masks_time
    ON frame_masks (run_id, timestamp_sec);

CREATE TABLE IF NOT EXISTS analysis_checkpoints (
    run_id TEXT NOT NULL REFERENCES analysis_runs(run_id) ON DELETE CASCADE,
    stage_name TEXT NOT NULL,
    item_index INTEGER NOT NULL,
    status TEXT NOT NULL,
    elapsed_seconds REAL NOT NULL DEFAULT 0.0,
    detail TEXT NOT NULL DEFAULT '',
    updated_utc TEXT NOT NULL,
    PRIMARY KEY (run_id, stage_name, item_index)
);
"""


class SafeVisionMetadataCache:
    """SQLite-backed versioned metadata cache with WAL concurrency and atomic validation."""

    def __init__(self, db_path: str | Path, *, read_only: bool = False) -> None:
        self.db_path = Path(db_path).resolve()
        self.read_only = read_only
        if read_only:
            if not self.db_path.is_file():
                raise FileNotFoundError(f"Metadata cache does not exist: {self.db_path}")
            encoded = urllib.parse.quote(self.db_path.as_posix(), safe="/:")
            uri = f"file:///{encoded.lstrip('/')}?mode=ro"
            self._conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
            self._conn.row_factory = sqlite3.Row
            self._conn.execute("PRAGMA query_only = ON;")
        else:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
            self._conn.row_factory = sqlite3.Row
            self._conn.execute("PRAGMA journal_mode = WAL;")
            self._conn.execute("PRAGMA synchronous = NORMAL;")
            self._conn.execute("PRAGMA foreign_keys = ON;")
            self._init_schema()

    @classmethod
    def open_readonly(cls, db_path: str | Path) -> "SafeVisionMetadataCache":
        return cls(db_path, read_only=True)

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.executescript(_SCHEMA_SQL)
            self._conn.execute(
                "INSERT OR REPLACE INTO cache_meta (key, value) VALUES (?, ?)",
                ("schema_version", str(CURRENT_SCHEMA_VERSION)),
            )

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "SafeVisionMetadataCache":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _require_writable(self) -> None:
        if self.read_only:
            raise PermissionError("Metadata cache is opened in read-only streaming mode")

    def schema_version(self) -> int:
        row = self._conn.execute(
            "SELECT value FROM cache_meta WHERE key = 'schema_version'"
        ).fetchone()
        return int(row["value"]) if row else 0

    def upsert_movie(self, movie: MovieIdentity) -> None:
        self._require_writable()
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO movies (
                    source_fingerprint, source_path, sha256_full, file_size_bytes,
                    duration_seconds, fps_num, fps_den, width, height,
                    video_stream_json, audio_stream_json, updated_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(source_fingerprint) DO UPDATE SET
                    source_path = excluded.source_path,
                    sha256_full = COALESCE(excluded.sha256_full, movies.sha256_full),
                    file_size_bytes = excluded.file_size_bytes,
                    duration_seconds = excluded.duration_seconds,
                    fps_num = excluded.fps_num,
                    fps_den = excluded.fps_den,
                    width = excluded.width,
                    height = excluded.height,
                    video_stream_json = excluded.video_stream_json,
                    audio_stream_json = excluded.audio_stream_json,
                    updated_utc = excluded.updated_utc
                """,
                (
                    movie.source_fingerprint,
                    movie.source_path,
                    movie.sha256_full,
                    int(movie.file_size_bytes),
                    float(movie.duration_seconds),
                    int(movie.fps_num),
                    int(movie.fps_den),
                    int(movie.width),
                    int(movie.height),
                    json.dumps(movie.video_stream, sort_keys=True),
                    json.dumps(movie.audio_stream, sort_keys=True),
                    utc_now_iso(),
                ),
            )

    def get_movie(self, source_fingerprint: str) -> MovieIdentity | None:
        row = self._conn.execute(
            "SELECT * FROM movies WHERE source_fingerprint = ?",
            (source_fingerprint,),
        ).fetchone()
        if row is None:
            return None
        return MovieIdentity(
            source_fingerprint=row["source_fingerprint"],
            source_path=row["source_path"],
            sha256_full=row["sha256_full"],
            file_size_bytes=int(row["file_size_bytes"]),
            duration_seconds=float(row["duration_seconds"]),
            fps_num=int(row["fps_num"]),
            fps_den=int(row["fps_den"]),
            width=int(row["width"]),
            height=int(row["height"]),
            video_stream=json.loads(row["video_stream_json"]),
            audio_stream=json.loads(row["audio_stream_json"]),
        )

    def create_or_resume_run(
        self,
        movie: MovieIdentity,
        models: dict[str, Any],
        renderer_params: dict[str, Any],
        profanity_params: dict[str, Any],
        reporting_mode: str = "PRODUCTION",
        run_id: str | None = None,
    ) -> AnalysisRunRecord:
        """Create a new ``IN_PROGRESS`` run or resume an existing matching ``IN_PROGRESS`` run."""
        self._require_writable()
        self.upsert_movie(movie)
        cfg_fp = compute_config_fingerprint(
            models=models,
            renderer_params=renderer_params,
            profanity_params=profanity_params,
            schema_version=CURRENT_SCHEMA_VERSION,
        )
        if run_id is None:
            existing = self._conn.execute(
                """
                SELECT * FROM analysis_runs
                WHERE source_fingerprint = ?
                  AND config_fingerprint = ?
                  AND schema_version = ?
                  AND status = 'IN_PROGRESS'
                ORDER BY created_utc DESC
                LIMIT 1
                """,
                (movie.source_fingerprint, cfg_fp, CURRENT_SCHEMA_VERSION),
            ).fetchone()
            if existing is not None:
                return self._row_to_run(existing)

        rid = run_id or uuid.uuid4().hex
        created = utc_now_iso()
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO analysis_runs (
                    run_id, source_fingerprint, schema_version, status, reporting_mode,
                    config_fingerprint, models_json, renderer_params_json,
                    profanity_params_json, created_utc, completed_utc
                ) VALUES (?, ?, ?, 'IN_PROGRESS', ?, ?, ?, ?, ?, ?, NULL)
                """,
                (
                    rid,
                    movie.source_fingerprint,
                    CURRENT_SCHEMA_VERSION,
                    reporting_mode.upper(),
                    cfg_fp,
                    json.dumps(models, sort_keys=True),
                    json.dumps(renderer_params, sort_keys=True),
                    json.dumps(profanity_params, sort_keys=True),
                    created,
                ),
            )
        return self.get_run(rid)  # type: ignore[return-value]

    def get_run(self, run_id: str) -> AnalysisRunRecord | None:
        row = self._conn.execute(
            "SELECT * FROM analysis_runs WHERE run_id = ?",
            (run_id,),
        ).fetchone()
        return self._row_to_run(row) if row is not None else None

    def find_valid_run(
        self,
        source_fingerprint: str,
        config_fingerprint: str,
        *,
        expected_file_size: int | None = None,
        expected_duration: float | None = None,
        duration_tolerance: float = 0.1,
        schema_version: int = CURRENT_SCHEMA_VERSION,
    ) -> AnalysisRunRecord | None:
        """Return the latest validated ``COMPLETE`` run matching source, config, and schema.

        Never returns ``IN_PROGRESS``, ``FAILED``, or ``INVALIDATED`` runs.
        """
        movie = self.get_movie(source_fingerprint)
        if movie is None:
            return None
        if expected_file_size is not None and movie.file_size_bytes != expected_file_size:
            return None
        if (
            expected_duration is not None
            and abs(movie.duration_seconds - expected_duration) > duration_tolerance
        ):
            return None

        row = self._conn.execute(
            """
            SELECT * FROM analysis_runs
            WHERE source_fingerprint = ?
              AND config_fingerprint = ?
              AND schema_version = ?
              AND status = 'COMPLETE'
            ORDER BY completed_utc DESC
            LIMIT 1
            """,
            (source_fingerprint, config_fingerprint, schema_version),
        ).fetchone()
        return self._row_to_run(row) if row is not None else None

    def list_completed_runs(self) -> list[tuple[AnalysisRunRecord, MovieIdentity]]:
        rows = self._conn.execute(
            """
            SELECT r.*, m.source_path, m.sha256_full, m.file_size_bytes,
                   m.duration_seconds, m.fps_num, m.fps_den, m.width, m.height,
                   m.video_stream_json, m.audio_stream_json
            FROM analysis_runs r
            JOIN movies m ON m.source_fingerprint = r.source_fingerprint
            WHERE r.status = 'COMPLETE' AND r.schema_version = ?
            ORDER BY r.completed_utc DESC
            """,
            (CURRENT_SCHEMA_VERSION,),
        ).fetchall()
        results: list[tuple[AnalysisRunRecord, MovieIdentity]] = []
        for row in rows:
            run = self._row_to_run(row)
            movie = MovieIdentity(
                source_fingerprint=row["source_fingerprint"],
                source_path=row["source_path"],
                sha256_full=row["sha256_full"],
                file_size_bytes=int(row["file_size_bytes"]),
                duration_seconds=float(row["duration_seconds"]),
                fps_num=int(row["fps_num"]),
                fps_den=int(row["fps_den"]),
                width=int(row["width"]),
                height=int(row["height"]),
                video_stream=json.loads(row["video_stream_json"]),
                audio_stream=json.loads(row["audio_stream_json"]),
            )
            results.append((run, movie))
        return results

    def replace_profanity_events(
        self, run_id: str, events: Sequence[ProfanityEventRecord]
    ) -> int:
        self._require_writable()
        with self._conn:
            self._conn.execute("DELETE FROM profanity_events WHERE run_id = ?", (run_id,))
            self._conn.executemany(
                """
                INSERT INTO profanity_events (
                    run_id, audio_stream_index, word, word_start_sec, word_end_sec,
                    mute_start_sec, mute_end_sec, confidence, model_version
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        run_id,
                        int(ev.audio_stream_index),
                        ev.word,
                        float(ev.word_start_sec),
                        float(ev.word_end_sec),
                        float(ev.mute_start_sec),
                        float(ev.mute_end_sec),
                        None if ev.confidence is None else float(ev.confidence),
                        ev.model_version,
                    )
                    for ev in events
                ],
            )
        return len(events)

    def add_nudity_tracks(self, run_id: str, tracks: Sequence[NudityTrackRecord]) -> int:
        self._require_writable()
        with self._conn:
            self._conn.executemany(
                """
                INSERT OR REPLACE INTO nudity_tracks (
                    run_id, track_id, class_name, start_frame, end_frame,
                    max_confidence, keyframe_count, blurred_frame_count, propagation_backend
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        run_id,
                        int(t.track_id),
                        t.class_name,
                        int(t.start_frame),
                        int(t.end_frame),
                        float(t.max_confidence),
                        int(t.keyframe_count),
                        int(t.blurred_frame_count),
                        t.propagation_backend,
                    )
                    for t in tracks
                ],
            )
        return len(tracks)

    def add_nudity_detections(
        self, run_id: str, detections: Sequence[NudityDetectionRecord]
    ) -> int:
        self._require_writable()
        with self._conn:
            self._conn.executemany(
                """
                INSERT INTO nudity_detections (
                    run_id, frame_index, timestamp_sec, detector, class_name,
                    confidence, x0, y0, x1, y1, track_id, is_keyframe
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        run_id,
                        int(d.frame_index),
                        float(d.timestamp_sec),
                        d.detector,
                        d.class_name,
                        float(d.confidence),
                        float(d.x0),
                        float(d.y0),
                        float(d.x1),
                        float(d.y1),
                        None if d.track_id is None else int(d.track_id),
                        1 if d.is_keyframe else 0,
                    )
                    for d in detections
                ],
            )
        return len(detections)

    def upsert_frame_masks(self, run_id: str, masks: Iterable[FrameMaskRecord]) -> int:
        """Batched atomic insert/update of frame-level compressed binary masks."""
        self._require_writable()
        rows = [
            (
                run_id,
                int(m.frame_index),
                int(m.pts_ms),
                float(m.timestamp_sec),
                int(m.mask_width),
                int(m.mask_height),
                m.mask_encoding,
                sqlite3.Binary(m.mask_zlib_bits),
                int(m.union_x0),
                int(m.union_y0),
                int(m.union_x1),
                int(m.union_y1),
                int(m.blur_kernel),
                int(m.safety_dilation),
                int(m.feather),
                m.track_ids_csv,
            )
            for m in masks
        ]
        if not rows:
            return 0
        with self._conn:
            self._conn.executemany(
                """
                INSERT OR REPLACE INTO frame_masks (
                    run_id, frame_index, pts_ms, timestamp_sec,
                    mask_width, mask_height, mask_encoding, mask_zlib_bits,
                    union_x0, union_y0, union_x1, union_y1,
                    blur_kernel, safety_dilation, feather, track_ids_csv
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
        return len(rows)

    def record_checkpoint(
        self,
        run_id: str,
        stage_name: str,
        item_index: int,
        status: str = "COMPLETE",
        elapsed_seconds: float = 0.0,
        detail: str = "",
    ) -> None:
        self._require_writable()
        with self._conn:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO analysis_checkpoints (
                    run_id, stage_name, item_index, status, elapsed_seconds, detail, updated_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (run_id, stage_name, int(item_index), status, float(elapsed_seconds), detail, utc_now_iso()),
            )

    def completed_checkpoints(self, run_id: str, stage_name: str) -> set[int]:
        rows = self._conn.execute(
            """
            SELECT item_index FROM analysis_checkpoints
            WHERE run_id = ? AND stage_name = ? AND status = 'COMPLETE'
            """,
            (run_id, stage_name),
        ).fetchall()
        return {int(r["item_index"]) for r in rows}

    def validate_run(self, run_id: str) -> dict[str, Any]:
        """Validate run integrity before marking complete."""
        run = self.get_run(run_id)
        if run is None:
            raise ValueError(f"Unknown run_id: {run_id}")
        movie = self.get_movie(run.source_fingerprint)
        if movie is None:
            raise ValueError(f"Missing movie record for {run.source_fingerprint}")
        if movie.duration_seconds <= 0 or movie.width <= 0 or movie.height <= 0:
            raise ValueError("Invalid movie stream geometry or duration")

        bad_prof = self._conn.execute(
            """
            SELECT COUNT(*) AS cnt FROM profanity_events
            WHERE run_id = ? AND (mute_end_sec < mute_start_sec OR mute_start_sec < 0)
            """,
            (run_id,),
        ).fetchone()["cnt"]
        if bad_prof:
            raise ValueError(f"Found {bad_prof} invalid profanity mute interval(s)")

        bad_masks = self._conn.execute(
            """
            SELECT COUNT(*) AS cnt FROM frame_masks
            WHERE run_id = ? AND (mask_width <= 0 OR mask_height <= 0 OR length(mask_zlib_bits) = 0)
            """,
            (run_id,),
        ).fetchone()["cnt"]
        if bad_masks:
            raise ValueError(f"Found {bad_masks} corrupt frame mask record(s)")

        # Spot-check mask decompression on first and last mask rows
        sample_rows = self._conn.execute(
            """
            SELECT frame_index, mask_width, mask_height, mask_zlib_bits
            FROM frame_masks WHERE run_id = ?
            ORDER BY frame_index ASC LIMIT 1
            """,
            (run_id,),
        ).fetchall()
        sample_rows += self._conn.execute(
            """
            SELECT frame_index, mask_width, mask_height, mask_zlib_bits
            FROM frame_masks WHERE run_id = ?
            ORDER BY frame_index DESC LIMIT 1
            """,
            (run_id,),
        ).fetchall()
        for row in sample_rows:
            decoded = decode_mask_zlib_bits(
                bytes(row["mask_zlib_bits"]), int(row["mask_width"]), int(row["mask_height"])
            )
            if decoded.shape != (int(row["mask_height"]), int(row["mask_width"])):
                raise ValueError(f"Mask decode shape mismatch at frame {row['frame_index']}")

        counts = {
            "profanity_events": self._count("profanity_events", run_id),
            "nudity_tracks": self._count("nudity_tracks", run_id),
            "nudity_detections": self._count("nudity_detections", run_id),
            "frame_masks": self._count("frame_masks", run_id),
            "checkpoints": self._count("analysis_checkpoints", run_id),
        }
        return {"valid": True, "run_id": run_id, "counts": counts}

    def finalize_run(self, run_id: str) -> dict[str, Any]:
        """Validate and atomically transition a run from ``IN_PROGRESS`` to ``COMPLETE``."""
        self._require_writable()
        report = self.validate_run(run_id)
        completed = utc_now_iso()
        with self._conn:
            self._conn.execute(
                "UPDATE analysis_runs SET status = 'COMPLETE', completed_utc = ? WHERE run_id = ?",
                (completed, run_id),
            )
        report["status"] = "COMPLETE"
        report["completed_utc"] = completed
        return report

    def fail_run(self, run_id: str) -> None:
        self._require_writable()
        with self._conn:
            self._conn.execute(
                "UPDATE analysis_runs SET status = 'FAILED' WHERE run_id = ?",
                (run_id,),
            )

    def get_profanity_events_range(
        self,
        run_id: str,
        start_sec: float | None = None,
        end_sec: float | None = None,
    ) -> list[ProfanityEventRecord]:
        if start_sec is None and end_sec is None:
            rows = self._conn.execute(
                "SELECT * FROM profanity_events WHERE run_id = ? ORDER BY mute_start_sec ASC",
                (run_id,),
            ).fetchall()
        else:
            s = -1.0 if start_sec is None else float(start_sec)
            e = 1e12 if end_sec is None else float(end_sec)
            rows = self._conn.execute(
                """
                SELECT * FROM profanity_events
                WHERE run_id = ? AND mute_end_sec >= ? AND mute_start_sec <= ?
                ORDER BY mute_start_sec ASC
                """,
                (run_id, s, e),
            ).fetchall()
        return [
            ProfanityEventRecord(
                audio_stream_index=int(r["audio_stream_index"]),
                word=str(r["word"]),
                word_start_sec=float(r["word_start_sec"]),
                word_end_sec=float(r["word_end_sec"]),
                mute_start_sec=float(r["mute_start_sec"]),
                mute_end_sec=float(r["mute_end_sec"]),
                confidence=None if r["confidence"] is None else float(r["confidence"]),
                model_version=str(r["model_version"]),
            )
            for r in rows
        ]

    def get_frame_masks_range(
        self, run_id: str, start_frame: int, end_frame: int
    ) -> dict[int, FrameMaskRecord]:
        rows = self._conn.execute(
            """
            SELECT * FROM frame_masks
            WHERE run_id = ? AND frame_index BETWEEN ? AND ?
            ORDER BY frame_index ASC
            """,
            (run_id, int(start_frame), int(end_frame)),
        ).fetchall()
        return {int(r["frame_index"]): self._row_to_mask(r) for r in rows}

    def get_frame_masks_time_range(
        self, run_id: str, start_sec: float, end_sec: float
    ) -> dict[int, FrameMaskRecord]:
        rows = self._conn.execute(
            """
            SELECT * FROM frame_masks
            WHERE run_id = ? AND timestamp_sec BETWEEN ? AND ?
            ORDER BY frame_index ASC
            """,
            (run_id, float(start_sec), float(end_sec)),
        ).fetchall()
        return {int(r["frame_index"]): self._row_to_mask(r) for r in rows}

    def get_frame_masks_pts_range(
        self, run_id: str, start_pts_ms: int, end_pts_ms: int
    ) -> list[FrameMaskRecord]:
        """Query cached frame masks using the indexed demuxed source ``pts_ms`` range."""
        rows = self._conn.execute(
            """
            SELECT * FROM frame_masks
            WHERE run_id = ? AND pts_ms BETWEEN ? AND ?
            ORDER BY pts_ms ASC
            """,
            (run_id, int(start_pts_ms), int(end_pts_ms)),
        ).fetchall()
        return [self._row_to_mask(r) for r in rows]

    def get_all_blurred_frame_indices(self, run_id: str) -> list[int]:
        rows = self._conn.execute(
            "SELECT frame_index FROM frame_masks WHERE run_id = ? ORDER BY frame_index ASC",
            (run_id,),
        ).fetchall()
        return [int(r["frame_index"]) for r in rows]

    def get_run_summary(self, run_id: str) -> dict[str, Any]:
        run = self.get_run(run_id)
        if run is None:
            raise ValueError(f"Unknown run_id: {run_id}")
        movie = self.get_movie(run.source_fingerprint)
        return {
            "run": asdict(run),
            "movie": asdict(movie) if movie else None,
            "counts": {
                "profanity_events": self._count("profanity_events", run_id),
                "nudity_tracks": self._count("nudity_tracks", run_id),
                "nudity_detections": self._count("nudity_detections", run_id),
                "frame_masks": self._count("frame_masks", run_id),
                "checkpoints": self._count("analysis_checkpoints", run_id),
            },
            "cache_file_bytes": self.db_path.stat().st_size if self.db_path.is_file() else 0,
        }

    def _count(self, table: str, run_id: str) -> int:
        row = self._conn.execute(
            f"SELECT COUNT(*) AS cnt FROM {table} WHERE run_id = ?",
            (run_id,),
        ).fetchone()
        return int(row["cnt"])

    @staticmethod
    def _row_to_run(row: sqlite3.Row) -> AnalysisRunRecord:
        return AnalysisRunRecord(
            run_id=str(row["run_id"]),
            source_fingerprint=str(row["source_fingerprint"]),
            schema_version=int(row["schema_version"]),
            status=str(row["status"]),
            reporting_mode=str(row["reporting_mode"]),
            config_fingerprint=str(row["config_fingerprint"]),
            models=json.loads(row["models_json"]),
            renderer_params=json.loads(row["renderer_params_json"]),
            profanity_params=json.loads(row["profanity_params_json"]),
            created_utc=str(row["created_utc"]),
            completed_utc=None if row["completed_utc"] is None else str(row["completed_utc"]),
        )

    @staticmethod
    def _row_to_mask(row: sqlite3.Row) -> FrameMaskRecord:
        return FrameMaskRecord(
            frame_index=int(row["frame_index"]),
            pts_ms=int(row["pts_ms"]),
            timestamp_sec=float(row["timestamp_sec"]),
            mask_width=int(row["mask_width"]),
            mask_height=int(row["mask_height"]),
            mask_zlib_bits=bytes(row["mask_zlib_bits"]),
            union_x0=int(row["union_x0"]),
            union_y0=int(row["union_y0"]),
            union_x1=int(row["union_x1"]),
            union_y1=int(row["union_y1"]),
            blur_kernel=int(row["blur_kernel"]),
            safety_dilation=int(row["safety_dilation"]),
            feather=int(row["feather"]),
            mask_encoding=str(row["mask_encoding"]),
            track_ids_csv=str(row["track_ids_csv"]),
        )


class PTSMaskIndex:
    """Fast O(1) exact + O(log N) nearest-PTS lookup index for frame-accurate streaming.

    Matches decoded frames strictly by their actual demuxed source ``pts_ms``
    within half a frame period (``max_delta_ms``), preventing 1-2 frame seek
    boundary drift without ever snapping to an adjacent frame.
    """

    def __init__(self, records: Sequence[FrameMaskRecord]) -> None:
        ordered = sorted(records, key=lambda r: int(r.pts_ms))
        self._records: list[FrameMaskRecord] = ordered
        self._pts_list: list[int] = [int(r.pts_ms) for r in ordered]
        self._exact: dict[int, FrameMaskRecord] = {int(r.pts_ms): r for r in ordered}

    def __len__(self) -> int:
        return len(self._records)

    def lookup(
        self, target_pts_ms: int, *, max_delta_ms: int = 21
    ) -> tuple[FrameMaskRecord | None, int | None]:
        """Return ``(record, abs_delta_ms)`` for the closest mask within ``max_delta_ms``."""
        pts = int(target_pts_ms)
        exact = self._exact.get(pts)
        if exact is not None:
            return exact, 0
        if not self._pts_list:
            return None, None
        pos = bisect.bisect_left(self._pts_list, pts)
        best_rec: FrameMaskRecord | None = None
        best_delta: int | None = None
        for idx in (pos - 1, pos):
            if 0 <= idx < len(self._pts_list):
                delta = abs(self._pts_list[idx] - pts)
                if delta <= max_delta_ms and (best_delta is None or delta < best_delta):
                    best_delta = delta
                    best_rec = self._records[idx]
        return best_rec, best_delta


def atomic_publish_sqlite_cache(staging_path: str | Path, final_path: str | Path) -> Path:
    """Atomically publish a fully finalized SQLite cache file to its target path."""
    src = Path(staging_path).resolve()
    dst = Path(final_path).resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)
    # Flush WAL into main DB file before atomic rename
    conn = sqlite3.connect(str(src))
    try:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        conn.execute("PRAGMA journal_mode = DELETE;")
    finally:
        conn.close()
    os.replace(src, dst)
    return dst
