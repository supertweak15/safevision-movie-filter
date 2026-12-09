"""SafeVision 2.0 Full-Library Unattended Processing & Deployment Runner.

Authorized production orchestrator for Movies (D:\\Movies) and TV Shows (E:\\TV SHOWS):
- Builds or resumes a durable SQLite processing queue across all eligible Movies and TV Episodes
- Uses approved C4_fp_filtered_analyze_once_nvof_fs20 configuration (Fix #1/#2/#3)
- Enforces strict Moderate/Severe nudity blur + any-f-word profanity rules
- Reuses existing valid SQLite analysis caches (zero redundant analysis)
- Renders complete edited outputs (lossless -c:v copy for PROFANITY_ONLY, GPU NVDEC+NVENC for blur)
- Executes strict 14-step per-item deployment with SHA-256 backup preservation & Plex [SafeVision Edited] labeling
- Monitors active Plex playback and pauses/defers background GPU processing when users are watching
- Emits live structured telemetry for the PowerShell 7 dashboard
"""

from __future__ import annotations

import argparse
from concurrent.futures import Future, ThreadPoolExecutor
import gc
import json
import os
import re
import shutil
import sqlite3
import subprocess
import threading
import time
import traceback
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from .auto_analyzer import (
    EligibilityPolicy,
    MovieClassification,
    PROCESSING_MODE_SKIP,
    evaluate_eligibility,
    resolve_processing_mode,
    scan_subtitles_for_f_words,
)
from .cache import SafeVisionMetadataCache, compute_fast_file_fingerprint, utc_now_iso
from .full_movie_qualifier import (
    DEFAULT_WHISPER_BATCH_SIZE,
    DEFAULT_WHISPER_BEAM_SIZE,
    DEFAULT_WHISPER_MODEL,
    PersistentWhisperClient,
    run_full_movie_qualification,
)
from .library_deployer import (
    BackupConflictError,
    DEFAULT_MOVIE_BACKUP_ROOT,
    DEFAULT_MOVIE_ROOT,
    DEFAULT_TV_BACKUP_ROOT,
    DEFAULT_TV_ROOT,
    InsufficientDiskSpaceError,
    check_plex_active_playback,
    deploy_edited_item,
    render_full_edited_media,
)
from .media_library import LibraryConfig, MediaCatalog, MovieItem, TVEpisodeItem

PROJECT_ROOT = Path(r"E:\movie-content-filter")
DEFAULT_QUEUE_DB = PROJECT_ROOT / "cache" / "v2-metadata" / "safevision-v2-full-library-queue.sqlite"
DEFAULT_REPORTS_DIR = PROJECT_ROOT / "reports" / "v2-full-library"
DEFAULT_NVME_RENDER_TMP_DIR = Path(r"C:\SafeVisionTemp")
DEFAULT_FALLBACK_RENDER_TMP_DIR = PROJECT_ROOT / "cache" / "v2-render-tmp"
NVME_TMP_MIN_FREE_BYTES = 40 * 1024 * 1024 * 1024  # Only use C: NVMe scratch when >= 40 GB free


def resolve_default_render_tmp_dir() -> Path:
    """Prefer C: NVMe SSD scratch (12.6x faster than USB E:) when >= 40 GB free; else fallback to E:."""
    try:
        if shutil.disk_usage("C:\\").free >= NVME_TMP_MIN_FREE_BYTES:
            return DEFAULT_NVME_RENDER_TMP_DIR
    except OSError:
        pass
    return DEFAULT_FALLBACK_RENDER_TMP_DIR


DEFAULT_RENDER_TMP_DIR = resolve_default_render_tmp_dir()
DEFAULT_LIBRARY_CONFIG = PROJECT_ROOT / "config" / "safevision-v2-libraries.json"
EXISTING_QUAL_CACHES = [
    PROJECT_ROOT / "reports" / "v2-qualification" / "american-pie-2_C4_clip_fix1_fix2_2026-12-02_22-21" / "safevision-v2-metadata.sqlite",
]

_QUEUE_SQL = """
CREATE TABLE IF NOT EXISTS full_library_jobs (
    job_id INTEGER PRIMARY KEY AUTOINCREMENT,
    media_id TEXT NOT NULL UNIQUE,
    media_type TEXT NOT NULL,
    priority INTEGER NOT NULL DEFAULT 50,
    title TEXT NOT NULL,
    year TEXT NOT NULL DEFAULT '',
    series_title TEXT NOT NULL DEFAULT '',
    season_number INTEGER,
    episode_number INTEGER,
    file_path TEXT NOT NULL,
    file_size_bytes INTEGER NOT NULL,
    source_fingerprint TEXT NOT NULL,
    cache_db_path TEXT NOT NULL,
    existing_run_id TEXT,
    plex_rating_key TEXT,
    content_rating TEXT NOT NULL DEFAULT 'Unknown',
    nudity_level TEXT NOT NULL DEFAULT 'Unknown',
    kometa_labels_json TEXT NOT NULL DEFAULT '[]',
    run_profanity INTEGER NOT NULL DEFAULT 0,
    run_nudity_blur INTEGER NOT NULL DEFAULT 0,
    processing_mode TEXT NOT NULL DEFAULT 'SKIP',
    status TEXT NOT NULL CHECK (status IN (
        'QUEUED', 'RUNNING', 'COMPLETE', 'ALREADY_DEPLOYED', 'SKIPPED', 'FAILED', 'BLOCKED'
    )),
    reason TEXT NOT NULL DEFAULT '',
    error_message TEXT,
    deployed_path TEXT,
    backup_path TEXT,
    plex_new_title TEXT,
    elapsed_seconds REAL,
    created_utc TEXT NOT NULL,
    updated_utc TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_fl_jobs_status_prio
    ON full_library_jobs (status, priority, job_id);
"""


def _write_telemetry(path: Path, payload: dict[str, Any]) -> None:
    """Write dashboard telemetry atomically with Windows reader-lock retry; never crash a media job."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    data = json.dumps(payload, indent=2)
    for attempt in range(8):
        try:
            tmp.write_text(data, encoding="utf-8")
            os.replace(tmp, path)
            return
        except (PermissionError, OSError):
            if attempt < 7:
                time.sleep(0.03 * (attempt + 1))
    # Final fallback: write directly in-place if atomic rename stayed locked by dashboard reader
    try:
        path.write_text(data, encoding="utf-8")
    except OSError:
        pass


def _append_jsonl(path: Path, entry: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry) + "\n")


def _find_duplicate_video_folders(movies: list[MovieItem]) -> set[str]:
    """Identify movie folders containing multiple distinct video files (ambiguous source identity)."""
    by_parent: dict[str, list[str]] = {}
    for m in movies:
        p = Path(m.file_path)
        # Only flag multi-video subfolders (not loose files directly in D:\Movies root)
        if os.path.normcase(str(p.parent)) == os.path.normcase(str(DEFAULT_MOVIE_ROOT)):
            continue
        by_parent.setdefault(os.path.normcase(str(p.parent)), []).append(m.file_path)
    ambiguous_paths: set[str] = set()
    for folder_key, paths in by_parent.items():
        if len(paths) > 1:
            for fp in paths:
                ambiguous_paths.add(os.path.normcase(fp))
    return ambiguous_paths


_CENSORED_STEM_RE = re.compile(r"(?:[\s._\-]+censored\b|_censored\b)", re.IGNORECASE)
_CLEAN_ONLY_STEM_RE = re.compile(r"(?:[\s._\-]+clean\b|_clean\b)", re.IGNORECASE)


def _is_already_censored_filename(path_str: str) -> bool:
    return bool(_CENSORED_STEM_RE.search(Path(path_str).stem))


def _is_clean_only_filename(path_str: str) -> bool:
    stem = Path(path_str).stem
    return bool(_CLEAN_ONLY_STEM_RE.search(stem)) and not bool(_CENSORED_STEM_RE.search(stem))


def _has_existing_clean_tag(path_str: str) -> bool:
    name = Path(path_str).name.lower()
    return any(tok in name for tok in (".profanity-muted", ".partial"))


class FullLibraryOrchestrator:
    def __init__(
        self,
        *,
        queue_db_path: Path = DEFAULT_QUEUE_DB,
        reports_dir: Path = DEFAULT_REPORTS_DIR,
        render_tmp_dir: Path = DEFAULT_RENDER_TMP_DIR,
        library_config_path: Path = DEFAULT_LIBRARY_CONFIG,
        plex_token: str | None = None,
        movie_root: Path = DEFAULT_MOVIE_ROOT,
        tv_root: Path = DEFAULT_TV_ROOT,
        movie_backup_root: Path = DEFAULT_MOVIE_BACKUP_ROOT,
        tv_backup_root: Path = DEFAULT_TV_BACKUP_ROOT,
        update_plex: bool = True,
        pause_for_plex_playback: bool = False,
    ) -> None:
        self.queue_db_path = Path(queue_db_path).resolve()
        self.reports_dir = Path(reports_dir).resolve()
        self.render_tmp_dir = Path(render_tmp_dir).resolve()
        self.library_config_path = Path(library_config_path).resolve()
        self.plex_token = plex_token or os.environ.get("SAFEVISION_PLEX_TOKEN") or ""
        self.movie_root = Path(movie_root).resolve()
        self.tv_root = Path(tv_root).resolve()
        self.movie_backup_root = Path(movie_backup_root).resolve()
        self.tv_backup_root = Path(tv_backup_root).resolve()
        self.update_plex = update_plex
        env_pause = os.environ.get("SAFEVISION_PAUSE_FOR_PLEX", "").strip().lower() in ("1", "true", "yes")
        self.pause_for_plex_playback = bool(pause_for_plex_playback or env_pause)

        self.telemetry_path = self.reports_dir / "dashboard-telemetry.json"
        self.deploy_journal_path = self.reports_dir / "deployment-journal.jsonl"
        self.failed_log_path = self.reports_dir / "failed-items.jsonl"
        self.blocked_log_path = self.reports_dir / "blocked-items.jsonl"
        self.summary_path = self.reports_dir / "final-summary.json"

        self.queue_db_path.parent.mkdir(parents=True, exist_ok=True)
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        self.render_tmp_dir.mkdir(parents=True, exist_ok=True)

        self.lib_cfg = LibraryConfig.load(self.library_config_path)
        self.policy = EligibilityPolicy(
            include_unrated_for_blur=False,
            tv_include_unrated_for_blur=False,
            unattended_processing_enabled=True,
        )
        self._conn = sqlite3.connect(str(self.queue_db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode = WAL;")
        with self._conn:
            self._conn.executescript(_QUEUE_SQL)
            # Recover any job left in RUNNING from a prior interrupted process
            self._conn.execute(
                "UPDATE full_library_jobs SET status = 'QUEUED', updated_utc = ? WHERE status = 'RUNNING'",
                (utc_now_iso(),),
            )

        self.wall_t0 = time.perf_counter()
        self.warnings: list[str] = []
        self.errors: list[str] = []
        self.completed_durations: list[float] = []
        self._persistent_whisper: PersistentWhisperClient | None = None
        self._lock = threading.RLock()
        self._deploy_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sv2-deploy")
        self._audio_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sv2-wav-prefetch")
        self._pending_deploy_fut: Future[None] | None = None
        self._bg_deploy_title: str = ""
        self._fatal_disk_error: InsufficientDiskSpaceError | None = None
        self._prefetched_wav_job_id: int | None = None
        self._prefetched_wav_path: Path | None = None
        self._prefetched_wav_fut: Future[Path | None] | None = None

    def _shutdown_persistent_whisper(self) -> None:
        if self._persistent_whisper is not None:
            try:
                self._persistent_whisper.close()
            except Exception:
                pass
            self._persistent_whisper = None

    def _await_pending_deploy(self) -> None:
        fut = self._pending_deploy_fut
        if fut is not None:
            try:
                fut.result()
            finally:
                self._pending_deploy_fut = None
                self._bg_deploy_title = ""
        if self._fatal_disk_error is not None:
            err = self._fatal_disk_error
            self._fatal_disk_error = None
            raise err

    def _cancel_or_cleanup_prefetched_wav(self) -> None:
        if self._prefetched_wav_fut is not None:
            try:
                p = self._prefetched_wav_fut.result(timeout=5.0)
                if p is not None:
                    p.unlink(missing_ok=True)
            except Exception:
                pass
            self._prefetched_wav_fut = None
        if self._prefetched_wav_path is not None:
            try:
                self._prefetched_wav_path.unlink(missing_ok=True)
            except OSError:
                pass
            self._prefetched_wav_path = None
        self._prefetched_wav_job_id = None

    def _maybe_prefetch_next_wav(self, current_job_id: int) -> None:
        """Extract tiny 16 kHz mono WAV for the next queued Whisper job on CPU while GPU is busy."""
        with self._lock:
            nxt = self._conn.execute(
                "SELECT job_id, file_path, run_profanity FROM full_library_jobs "
                "WHERE status = 'QUEUED' AND job_id != ? ORDER BY priority ASC, job_id ASC LIMIT 1",
                (current_job_id,),
            ).fetchone()
        if nxt is None or not bool(nxt["run_profanity"]):
            return
        nxt_id = int(nxt["job_id"])
        if self._prefetched_wav_job_id == nxt_id:
            return
        self._cancel_or_cleanup_prefetched_wav()
        nxt_path = Path(str(nxt["file_path"]))
        if not nxt_path.is_file():
            return
        wav_out = self.render_tmp_dir / f"prefetch_wav_{nxt_id}.wav"

        def _extract() -> Path | None:
            try:
                wav_out.parent.mkdir(parents=True, exist_ok=True)
                subprocess.run(
                    [
                        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                        "-i", str(nxt_path), "-vn", "-ac", "1", "-ar", "16000",
                        "-c:a", "pcm_s16le", str(wav_out),
                    ],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                return wav_out if wav_out.is_file() and wav_out.stat().st_size > 1024 else None
            except Exception:
                wav_out.unlink(missing_ok=True)
                return None

        self._prefetched_wav_job_id = nxt_id
        self._prefetched_wav_path = wav_out
        self._prefetched_wav_fut = self._audio_pool.submit(_extract)

    def _consume_prefetched_wav(self, job_id: int) -> Path | None:
        if self._prefetched_wav_job_id != job_id or self._prefetched_wav_fut is None:
            return None
        try:
            res = self._prefetched_wav_fut.result()
        except Exception:
            res = None
        finally:
            self._prefetched_wav_fut = None
            self._prefetched_wav_job_id = None
            self._prefetched_wav_path = None
        return res

    def close(self) -> None:
        try:
            self._await_pending_deploy()
        except Exception:
            pass
        self._cancel_or_cleanup_prefetched_wav()
        self._deploy_pool.shutdown(wait=True)
        self._audio_pool.shutdown(wait=False)
        self._shutdown_persistent_whisper()
        with self._lock:
            self._conn.close()

    def _counts(self) -> dict[str, int]:
        with self._lock:
            rows = self._conn.execute("SELECT status, COUNT(*) AS cnt FROM full_library_jobs GROUP BY status").fetchall()
        c = {str(r["status"]): int(r["cnt"]) for r in rows}
        return {
            "QUEUED": c.get("QUEUED", 0),
            "RUNNING": c.get("RUNNING", 0),
            "COMPLETE": c.get("COMPLETE", 0),
            "ALREADY_DEPLOYED": c.get("ALREADY_DEPLOYED", 0),
            "SKIPPED": c.get("SKIPPED", 0),
            "FAILED": c.get("FAILED", 0),
            "BLOCKED": c.get("BLOCKED", 0),
        }

    def emit_dashboard(
        self,
        *,
        state: str,
        stage: str,
        current_item: str,
        current_item_pct: float,
        latest_action: str,
        plex_active: int = 0,
    ) -> None:
        with self._lock:
            cnt = self._counts()
            done_elig = cnt["COMPLETE"] + cnt["FAILED"]
            rem_elig = cnt["QUEUED"] + cnt["RUNNING"]
            tot_elig = max(1, done_elig + rem_elig)
            overall_pct = round(100.0 * (done_elig + (current_item_pct / 100.0 if cnt["RUNNING"] else 0.0)) / tot_elig, 2)
            elapsed = round(time.perf_counter() - self.wall_t0, 1)

            # Mode-aware ETA (separates blur movies from fast profanity-only movies/TV so ETA is accurate from second 1!)
            eta_sec: float | None = None
            eta_conf = "LOW"
            if rem_elig == 0:
                eta_sec = 0.0
                eta_conf = "HIGH"
            else:
                mode_rows = self._conn.execute(
                    "SELECT processing_mode, COUNT(*) AS cnt FROM full_library_jobs "
                    "WHERE status IN ('QUEUED', 'RUNNING') GROUP BY processing_mode"
                ).fetchall()
                rem_blur = sum(int(r["cnt"]) for r in mode_rows if str(r["processing_mode"]) in ("BOTH", "BLUR_ONLY"))
                rem_prof = sum(int(r["cnt"]) for r in mode_rows if str(r["processing_mode"]) == "PROFANITY_ONLY")

                comp_blur = [
                    float(r[0]) for r in self._conn.execute(
                        "SELECT elapsed_seconds FROM full_library_jobs "
                        "WHERE status='COMPLETE' AND processing_mode IN ('BOTH','BLUR_ONLY') AND elapsed_seconds > 30 "
                        "ORDER BY updated_utc DESC LIMIT 15"
                    ).fetchall()
                ]
                comp_prof = [
                    float(r[0]) for r in self._conn.execute(
                        "SELECT elapsed_seconds FROM full_library_jobs "
                        "WHERE status='COMPLETE' AND processing_mode='PROFANITY_ONLY' AND elapsed_seconds > 5 "
                        "ORDER BY updated_utc DESC LIMIT 20"
                    ).fetchall()
                ]
                # Measured Turbo baselines as priors when sample count is small (10m avg blur, 65s avg profanity-only)
                avg_blur_s = (sum(comp_blur) / len(comp_blur)) if comp_blur else 600.0
                avg_prof_s = (sum(comp_prof) / len(comp_prof)) if comp_prof else 65.0
                eta_sec = round(rem_blur * avg_blur_s + rem_prof * avg_prof_s, 1)
                n_samples = len(comp_blur) + len(comp_prof)
                eta_conf = "HIGH" if n_samples >= 12 else ("MEDIUM" if n_samples >= 4 else "LOW")

            bg_note = f" | [BG deploy: {self._bg_deploy_title}]" if self._bg_deploy_title else ""
            _write_telemetry(
                self.telemetry_path,
                {
                    "timestamp_utc": utc_now_iso(),
                    "operation": "SAFEVISION_2_0_FULL_LIBRARY",
                    "configuration": "C4_fp_filtered_analyze_once_nvof_fs20",
                    "state": state,
                    "stage": stage,
                    "current_item": current_item,
                    "current_item_percent": round(current_item_pct, 1),
                    "overall_percent": min(100.0, overall_pct),
                    "completed_items": cnt["COMPLETE"] + cnt["ALREADY_DEPLOYED"],
                    "newly_completed_items": cnt["COMPLETE"],
                    "already_deployed_items": cnt["ALREADY_DEPLOYED"],
                    "remaining_items": rem_elig,
                    "skipped_items": cnt["SKIPPED"],
                    "failed_items": cnt["FAILED"],
                    "blocked_items": cnt["BLOCKED"],
                    "elapsed_seconds": elapsed,
                    "eta_seconds": eta_sec,
                    "eta_confidence": eta_conf,
                    "plex_active_sessions": plex_active,
                    "latest_action": f"{latest_action}{bg_note}",
                    "warnings_count": len(self.warnings),
                    "errors_count": len(self.errors),
                    "recent_warnings": self.warnings[-5:],
                    "recent_errors": self.errors[-5:],
                },
            )

    def wait_for_plex_idle(self, current_item: str, stage: str) -> None:
        """Pause/defer background GPU processing whenever Plex has active playback (only if enabled)."""
        if not self.pause_for_plex_playback:
            return
        while True:
            active = check_plex_active_playback(self.lib_cfg.plex_base_url, self.plex_token)
            if active <= 0:
                return
            self._shutdown_persistent_whisper()
            self.emit_dashboard(
                state="PAUSED_FOR_PLEX_PLAYBACK",
                stage=f"Paused before {stage}",
                current_item=current_item,
                current_item_pct=0.0,
                latest_action=f"Deferring GPU work: {active} active Plex playback session(s) detected",
                plex_active=active,
            )
            time.sleep(10.0)

    def build_or_resume_queue(self) -> dict[str, int]:
        """Discover all Movies and TV Episodes via MediaCatalog + live Plex/Kometa and populate queue."""
        self.emit_dashboard(
            state="RUNNING",
            stage="Building Durable Full-Library Queue (Movies + TV Shows)",
            current_item="Querying Plex & scanning D:\\Movies + E:\\TV SHOWS",
            current_item_pct=5.0,
            latest_action="Refreshing catalog with live Plex Kometa labels",
        )
        catalog = MediaCatalog(
            self.lib_cfg,
            extra_cache_dbs=[p for p in EXISTING_QUAL_CACHES if p.is_file()],
            plex_token=self.plex_token,
        )
        summary = catalog.refresh(query_plex=bool(self.plex_token))
        if not catalog.plex_connected:
            self.warnings.append(f"Plex connection warning during queue build: {catalog.plex_error}")

        ambiguous_movie_paths = _find_duplicate_video_folders(catalog.movies)

        all_items: list[MovieItem | TVEpisodeItem] = list(catalog.movies)
        for ser in catalog.series:
            for season in ser.seasons:
                all_items.extend(season.episodes)

        total = len(all_items)
        now = utc_now_iso()

        existing_ids = {
            str(r["media_id"])
            for r in self._conn.execute("SELECT media_id FROM full_library_jobs").fetchall()
        }

        inserted = 0
        for idx, item in enumerate(all_items, start=1):
            if idx % 200 == 0 or idx == total:
                self.emit_dashboard(
                    state="RUNNING",
                    stage="Building Durable Full-Library Queue",
                    current_item=f"Evaluating {idx}/{total}: {item.title}",
                    current_item_pct=round(100.0 * idx / max(1, total), 1),
                    latest_action=f"Indexed {idx}/{total} library items (movies={summary['movies_count']}, tv_eps={summary['tv_episodes_count']})",
                )
            if item.media_id in existing_ids:
                continue

            fpath = Path(item.file_path)
            if not fpath.is_file():
                continue

            is_tv = item.media_type == "tv"
            display_title = (
                f"{item.series_title} {item.episode_code} - {item.title}" if is_tv else item.title
            )
            year = "" if is_tv else item.year
            series_title = item.series_title if is_tv else ""
            season_num = item.season_number if is_tv else None
            episode_num = item.episode_number if is_tv else None

            # 1. Already blurred (censored / _censored) or already labeled [SafeVision Edited] in Plex? Never reprocess!
            if _is_already_censored_filename(item.file_path) or "[safevision edited]" in item.title.lower() or any(
                lbl.strip().lower() == "safevision edited" for lbl in item.kometa_labels
            ):
                self._insert_job(
                    item=item,
                    display_title=display_title,
                    year=year,
                    series_title=series_title,
                    season_num=season_num,
                    episode_num=episode_num,
                    source_fp=f"pending:{item.media_id}:{item.file_size_bytes}",
                    file_size=item.file_size_bytes,
                    priority=99,
                    run_prof=False,
                    run_blur=False,
                    mode=PROCESSING_MODE_SKIP,
                    status="ALREADY_DEPLOYED",
                    reason="Already processed (censored filename or Plex [SafeVision Edited])",
                    now=now,
                )
                inserted += 1
                continue

            # 2. Already profanity-cleaned (.CLEAN) with NO censored tag:
            #    - If Kometa says Moderate/Severe nudity -> queue BLUR_ONLY (skip profanity!)
            #    - Otherwise -> ALREADY_DEPLOYED (do not reprocess!)
            if _is_clean_only_filename(item.file_path):
                from .auto_analyzer import extract_nudity_from_kometa_labels, normalize_token
                nud = extract_nudity_from_kometa_labels(item.kometa_labels, item.nudity_level)
                nn = normalize_token(nud)
                if nn in {"MODERATE", "SEVERE", "MEDIUM", "STRONG"}:
                    self._insert_job(
                        item=item,
                        display_title=display_title,
                        year=year,
                        series_title=series_title,
                        season_num=season_num,
                        episode_num=episode_num,
                        source_fp=f"pending:{item.media_id}:{item.file_size_bytes}",
                        file_size=item.file_size_bytes,
                        priority=22 if nn in {"SEVERE", "STRONG"} else 27,
                        run_prof=False,
                        run_blur=True,
                        mode="BLUR_ONLY",
                        status="QUEUED",
                        reason=f"Already profanity-cleaned (.CLEAN) but Kometa nudity={nud} -> BLUR_ONLY",
                        now=now,
                    )
                else:
                    self._insert_job(
                        item=item,
                        display_title=display_title,
                        year=year,
                        series_title=series_title,
                        season_num=season_num,
                        episode_num=episode_num,
                        source_fp=f"pending:{item.media_id}:{item.file_size_bytes}",
                        file_size=item.file_size_bytes,
                        priority=99,
                        run_prof=False,
                        run_blur=False,
                        mode=PROCESSING_MODE_SKIP,
                        status="ALREADY_DEPLOYED",
                        reason="Already profanity-cleaned (.CLEAN) and no Moderate/Severe Kometa nudity",
                        now=now,
                    )
                inserted += 1
                continue

            # Ambiguous file checks (existing .CLEAN/censored OR multi-video movie folder)
            if _has_existing_clean_tag(item.file_path) or os.path.normcase(item.file_path) in ambiguous_movie_paths:
                reason = (
                    "Ambiguous source: filename contains .CLEAN/censored/partial tag"
                    if _has_existing_clean_tag(item.file_path)
                    else "Ambiguous source: multiple video files in same movie folder"
                )
                self._insert_job(
                    item=item,
                    display_title=display_title,
                    year=year,
                    series_title=series_title,
                    season_num=season_num,
                    episode_num=episode_num,
                    source_fp=f"pending:{item.media_id}:{item.file_size_bytes}",
                    file_size=item.file_size_bytes,
                    priority=99,
                    run_prof=False,
                    run_blur=False,
                    mode=PROCESSING_MODE_SKIP,
                    status="BLOCKED",
                    reason=reason,
                    now=now,
                )
                _append_jsonl(
                    self.blocked_log_path,
                    {"ts": now, "title": display_title, "file_path": item.file_path, "reason": reason},
                )
                inserted += 1
                continue

            # Fast sidecar subtitle f-word check (< 5 ms CPU, never invokes ffmpeg during queue scan)
            sub_res = scan_subtitles_for_f_words(fpath, check_embedded=False)
            cls = MovieClassification(
                movie_path=str(fpath),
                content_rating=item.content_rating,
                nudity_level=item.nudity_level,
                kometa_labels=tuple(item.kometa_labels),
                title=display_title,
                year=year,
                plex_rating_key=item.plex_rating_key,
                media_type=item.media_type,
                series_title=series_title,
                season_number=season_num,
                episode_number=episode_num,
                cache_db_path=item.cache_db_path,
                has_f_word=sub_res.has_f_word if sub_res.scanned else None,
                f_word_count=sub_res.f_word_count if sub_res.scanned else None,
            )
            dec = evaluate_eligibility(cls, self.policy)
            # Defer 2 MB file fingerprinting to processing time (except already-cached items) to keep queue build < 15s
            if item.analyzed and item.run_id:
                fp, fsz = compute_fast_file_fingerprint(fpath)
            else:
                fp, fsz = f"pending:{item.media_id}:{item.file_size_bytes}", item.file_size_bytes

            # Determine priority:
            # 10 = already has valid SQLite cache (instant render & deploy!)
            # 20 = Kometa Nudity:Severe movies
            # 25 = Kometa Nudity:Moderate movies
            # 30 = PROFANITY_ONLY movies (fast lossless copy)
            # 35 = PROFANITY_ONLY TV episodes (fast lossless copy)
            # 40 = Remaining eligible items
            if not dec.eligible:
                status = "SKIPPED"
                prio = 99
            else:
                status = "QUEUED"
                if item.analyzed and item.run_id:
                    prio = 10
                elif not is_tv and dec.run_nudity_blur and dec.normalized_nudity in {"SEVERE", "STRONG"}:
                    prio = 20
                elif not is_tv and dec.run_nudity_blur:
                    prio = 25
                elif not is_tv:
                    prio = 30
                elif not dec.run_nudity_blur:
                    prio = 35
                else:
                    prio = 40

            self._insert_job(
                item=item,
                display_title=display_title,
                year=year,
                series_title=series_title,
                season_num=season_num,
                episode_num=episode_num,
                source_fp=fp,
                file_size=fsz,
                priority=prio,
                run_prof=dec.run_profanity,
                run_blur=dec.run_nudity_blur,
                mode=dec.processing_mode,
                status=status,
                reason="; ".join(dec.reasons),
                now=now,
            )
            inserted += 1

        counts = self._counts()
        self.emit_dashboard(
            state="RUNNING",
            stage="Queue Built — Ready for Execution",
            current_item="Starting priority processing queue",
            current_item_pct=100.0,
            latest_action=f"Queue ready: {counts['QUEUED']} queued, {counts['SKIPPED']} skipped, {counts['BLOCKED']} blocked, {counts['ALREADY_DEPLOYED']} already deployed",
        )
        return counts

    def _insert_job(
        self,
        *,
        item: MovieItem | TVEpisodeItem,
        display_title: str,
        year: str,
        series_title: str,
        season_num: int | None,
        episode_num: int | None,
        source_fp: str,
        file_size: int,
        priority: int,
        run_prof: bool,
        run_blur: bool,
        mode: str,
        status: str,
        reason: str,
        now: str,
    ) -> None:
        with self._conn:
            self._conn.execute(
                """
                INSERT OR IGNORE INTO full_library_jobs (
                    media_id, media_type, priority, title, year, series_title,
                    season_number, episode_number, file_path, file_size_bytes,
                    source_fingerprint, cache_db_path, existing_run_id, plex_rating_key,
                    content_rating, nudity_level, kometa_labels_json,
                    run_profanity, run_nudity_blur, processing_mode,
                    status, reason, created_utc, updated_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    item.media_id,
                    item.media_type,
                    priority,
                    display_title,
                    year,
                    series_title,
                    season_num,
                    episode_num,
                    item.file_path,
                    file_size,
                    source_fp,
                    item.cache_db_path,
                    item.run_id if item.analyzed else None,
                    item.plex_rating_key,
                    item.content_rating,
                    item.nudity_level,
                    json.dumps(item.kometa_labels),
                    1 if run_prof else 0,
                    1 if run_blur else 0,
                    mode,
                    status,
                    reason,
                    now,
                    now,
                ),
            )

    def _find_reusable_cache(self, cache_db_path: Path, source_fp: str, file_size: int) -> tuple[Path, str] | None:
        """Check if a valid COMPLETE SQLite cache already exists for this exact source file."""
        candidates = [cache_db_path] + [p for p in EXISTING_QUAL_CACHES if p.is_file()]
        for db in candidates:
            if not db.is_file():
                continue
            try:
                with SafeVisionMetadataCache.open_readonly(db) as c:
                    conn = sqlite3.connect(f"file:///{db.as_posix().lstrip('/')}?mode=ro", uri=True)
                    conn.row_factory = sqlite3.Row
                    try:
                        row = conn.execute(
                            """
                            SELECT r.run_id FROM analysis_runs r
                            JOIN movies m ON m.source_fingerprint = r.source_fingerprint
                            WHERE r.source_fingerprint = ? AND m.file_size_bytes = ? AND r.status = 'COMPLETE'
                            ORDER BY r.completed_utc DESC LIMIT 1
                            """,
                            (source_fp, file_size),
                        ).fetchone()
                        if row is not None:
                            return db, str(row["run_id"])
                    finally:
                        conn.close()
            except Exception:
                continue
        return None

    def process_one_job(self, row: sqlite3.Row) -> None:
        job_id = int(row["job_id"])
        title = str(row["title"])
        media_type = str(row["media_type"])
        file_path = Path(str(row["file_path"]))
        cache_db_path = Path(str(row["cache_db_path"]))
        run_prof = bool(row["run_profanity"])
        run_blur = bool(row["run_nudity_blur"])
        source_fp = str(row["source_fingerprint"])
        file_size = int(row["file_size_bytes"])
        plex_rkey = row["plex_rating_key"]
        year = str(row["year"] or "")
        mode = str(row["processing_mode"])

        t_job = time.perf_counter()
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE full_library_jobs SET status = 'RUNNING', updated_utc = ? WHERE job_id = ?",
                (utc_now_iso(), job_id),
            )

        render_out = self.render_tmp_dir / f"job_{job_id}_{file_path.stem[:48]}{file_path.suffix}"
        handed_off_to_bg = False
        prefetched_wav: Path | None = None
        try:
            if not file_path.is_file():
                raise FileNotFoundError(f"Source file no longer exists: {file_path}")
            if _is_already_censored_filename(str(file_path)):
                with self._lock, self._conn:
                    self._conn.execute(
                        "UPDATE full_library_jobs SET status='ALREADY_DEPLOYED', reason='Already processed (censored filename)', updated_utc=? WHERE job_id=?",
                        (utc_now_iso(), job_id),
                    )
                return

            # Resolve real fast file fingerprint right before processing if deferred during queue build
            if source_fp.startswith("pending:"):
                source_fp, file_size = compute_fast_file_fingerprint(file_path)
                with self._lock, self._conn:
                    self._conn.execute(
                        "UPDATE full_library_jobs SET source_fingerprint=?, file_size_bytes=?, updated_utc=? WHERE job_id=?",
                        (source_fp, file_size, utc_now_iso(), job_id),
                    )

            # 0. Respect active Plex playback BEFORE starting GPU work
            self.wait_for_plex_idle(title, "Analysis")
            prefetched_wav = self._consume_prefetched_wav(job_id) if run_prof else None
            # Start extracting WAV for the NEXT queued Whisper item on CPU while GPU runs this item!
            self._maybe_prefetch_next_wav(job_id)

            # 1. Reuse existing valid SQLite analysis cache if present!
            reused = self._find_reusable_cache(cache_db_path, source_fp, file_size)
            if reused is not None:
                active_cache_db, run_id = reused
                self.emit_dashboard(
                    state="RUNNING",
                    stage=f"Reusing Validated SQLite Cache ({mode})",
                    current_item=title,
                    current_item_pct=35.0,
                    latest_action=f"Reused existing cache run {run_id[:10]} for {title}",
                )
            else:
                # 2. Check embedded subtitles for PROFANITY_ONLY candidates before spinning up Whisper
                if run_prof and not run_blur:
                    self.emit_dashboard(
                        state="RUNNING",
                        stage="Pre-Checking Embedded Subtitles for F-Words",
                        current_item=title,
                        current_item_pct=5.0,
                        latest_action=f"Scanning embedded subtitles on {title}",
                    )
                    emb_sub = scan_subtitles_for_f_words(file_path, check_embedded=True)
                    if emb_sub.scanned and emb_sub.f_word_count == 0:
                        # Double check: only trust embedded subtitles for clean skip on non-R/non-TV-MA items
                        # (for R / TV-MA, let faster-whisper verify audio directly so censored subtitles never slip past!)
                        norm_r = str(row["content_rating"]).upper().replace("-", "").strip()
                        if norm_r not in {"R", "NC17", "TVMA"}:
                            with self._lock, self._conn:
                                self._conn.execute(
                                    "UPDATE full_library_jobs SET status='SKIPPED', reason=?, elapsed_seconds=?, updated_utc=? WHERE job_id=?",
                                    (
                                        f"Embedded subtitle verified 0 f-words ({emb_sub.source}) and no Moderate/Severe nudity",
                                        round(time.perf_counter() - t_job, 2),
                                        utc_now_iso(),
                                        job_id,
                                    ),
                                )
                            self.emit_dashboard(
                                state="RUNNING",
                                stage="Skipped (0 F-Words)",
                                current_item=title,
                                current_item_pct=100.0,
                                latest_action=f"Skipped {title}: 0 f-words in {emb_sub.source}",
                            )
                            return

                # 3. Run C4_fp_filtered Analyze-Once in PRODUCTION mode!
                qual_dir = cache_db_path.parent
                self.emit_dashboard(
                    state="RUNNING",
                    stage=f"Analyzing ({mode} · C4_fp_filtered)",
                    current_item=title,
                    current_item_pct=10.0,
                    latest_action=f"Starting {mode} analysis for {title}",
                )
                def _on_analysis_status(stg: str, pct: float, detail: str) -> None:
                    self.emit_dashboard(
                        state="RUNNING",
                        stage=f"Analyzing ({mode}): {stg}",
                        current_item=title,
                        current_item_pct=5.0 + 0.35 * pct,
                        latest_action=detail,
                    )

                # Manage persistent Whisper VRAM safely: keep hot across consecutive PROFANITY_ONLY items,
                # release 100% of VRAM before any nudity-blur job!
                active_whisper: PersistentWhisperClient | None = None
                if run_prof and not run_blur:
                    if self._persistent_whisper is None:
                        self._persistent_whisper = PersistentWhisperClient(
                            model=DEFAULT_WHISPER_MODEL,
                            batch_size=DEFAULT_WHISPER_BATCH_SIZE,
                            beam_size=DEFAULT_WHISPER_BEAM_SIZE,
                        )
                    active_whisper = self._persistent_whisper
                else:
                    self._shutdown_persistent_whisper()

                analysis_res = run_full_movie_qualification(
                    movie_path=file_path,
                    qual_dir=qual_dir,
                    enable_clip_male_veto=True,
                    enable_clip_screen_recovery=True,
                    run_profanity=run_prof,
                    run_nudity_blur=run_blur,
                    skip_if_no_hits=True,
                    skip_streaming_validation=True,
                    status_callback=_on_analysis_status,
                    whisper_model=DEFAULT_WHISPER_MODEL,
                    whisper_batch_size=DEFAULT_WHISPER_BATCH_SIZE,
                    whisper_beam_size=DEFAULT_WHISPER_BEAM_SIZE,
                    persistent_whisper=active_whisper,
                    prefetched_wav_path=prefetched_wav,
                )
                if analysis_res.get("qualification_status") == "SKIPPED_NO_CONTENT" or not analysis_res.get("processed", True):
                    elapsed = round(time.perf_counter() - t_job, 2)
                    with self._lock, self._conn:
                        self._conn.execute(
                            "UPDATE full_library_jobs SET status='SKIPPED', reason=?, elapsed_seconds=?, updated_utc=? WHERE job_id=?",
                            (
                                str(analysis_res.get("reason") or "0 f-words and 0 nudity hits"),
                                elapsed,
                                utc_now_iso(),
                                job_id,
                            ),
                        )
                    self.emit_dashboard(
                        state="RUNNING",
                        stage="Skipped (No Content to Filter)",
                        current_item=title,
                        current_item_pct=100.0,
                        latest_action=f"Skipped {title}: 0 f-words & 0 nudity hits ({elapsed:.1f}s)",
                    )
                    return

                active_cache_db = Path(str(analysis_res["sqlite_cache_path"]))
                run_id = str(analysis_res["sqlite_cache_run_id"])

            # 4-5. GPU render for blur items on main lane; pure-CPU PROFANITY_ONLY lossless mux + 14-step deploy
            #      runs asynchronously on the serialized background CPU/Disk lane so RTX 5070 NEVER sits idle!
            pre_rendered_res: dict[str, Any] | None = None
            if run_blur:
                self.wait_for_plex_idle(title, "NVENC Render")

                def _on_render_progress(pct: float, detail: str) -> None:
                    self.emit_dashboard(
                        state="RUNNING",
                        stage="Rendering Complete Edited Output (GPU/NVENC)",
                        current_item=title,
                        current_item_pct=40.0 + 0.40 * pct,
                        latest_action=detail,
                    )

                pre_rendered_res = render_full_edited_media(
                    movie_path=file_path,
                    cache_db_path=active_cache_db,
                    run_id=run_id,
                    output_path=render_out,
                    prefer_nvdec=True,
                    prefer_nvenc=True,
                    progress_cb=_on_render_progress,
                )

            # Drain any previous background deploy (at most 1 in-flight deploy for clean HDD/USB I/O)
            self._await_pending_deploy()
            self._bg_deploy_title = title

            def _bg_finish_and_deploy() -> None:
                try:
                    render_res = pre_rendered_res
                    if render_res is None:
                        render_res = render_full_edited_media(
                            movie_path=file_path,
                            cache_db_path=active_cache_db,
                            run_id=run_id,
                            output_path=render_out,
                            prefer_nvdec=False,
                            prefer_nvenc=False,
                            progress_cb=None,
                        )
                    deploy_res = deploy_edited_item(
                        original_path=file_path,
                        rendered_edited_path=render_out,
                        expected_source_fingerprint=source_fp,
                        expected_source_size=file_size,
                        media_type=media_type,
                        plex_base_url=self.lib_cfg.plex_base_url,
                        plex_token=self.plex_token,
                        plex_rating_key=plex_rkey,
                        title=title.split(" - ", 1)[-1] if media_type == "tv" and " - " in title else title,
                        year=year,
                        movie_root=self.movie_root,
                        tv_root=self.tv_root,
                        movie_backup_root=self.movie_backup_root,
                        tv_backup_root=self.tv_backup_root,
                        deployment_journal_path=self.deploy_journal_path,
                        update_plex=self.update_plex,
                        progress_cb=None,
                    )
                    elapsed = round(time.perf_counter() - t_job, 2)
                    plex_new_title = str((deploy_res.get("plex") or {}).get("new_title") or "")
                    with self._lock:
                        self.completed_durations.append(elapsed)
                        with self._conn:
                            self._conn.execute(
                                """
                                UPDATE full_library_jobs
                                SET status='COMPLETE', existing_run_id=?, deployed_path=?, backup_path=?,
                                    plex_new_title=?, elapsed_seconds=?, error_message=NULL, updated_utc=?
                                WHERE job_id=?
                                """,
                                (
                                    run_id,
                                    deploy_res["deployed_library_path"],
                                    deploy_res["backup_path"],
                                    plex_new_title,
                                    elapsed,
                                    utc_now_iso(),
                                    job_id,
                                ),
                            )
                    # Write human-readable blur timestamps report for quick spot-checking
                    try:
                        ts_dir = self.reports_dir / "blur-timestamps"
                        ts_dir.mkdir(parents=True, exist_ok=True)
                        safe_title = re.sub(r'[<>:"/\\|?*]+', "_", f"{title} ({year})" if year else title).strip()
                        rep_json = active_cache_db.parent / "full-movie-qualification-report.json"
                        evs: list[dict[str, Any]] = []
                        tot_blur_f = 0
                        tot_prof = 0
                        if rep_json.is_file():
                            rj = json.loads(rep_json.read_text(encoding="utf-8"))
                            evs = list((rj.get("validation") or {}).get("blur_events") or [])
                            tot_blur_f = int(rj.get("total_blurred_frames") or 0)
                            tot_prof = int(rj.get("total_profanity_events") or 0)
                        lines = [
                            f"Movie: {title} ({year})",
                            f"Mode: {mode} | Total time: {elapsed / 60.0:.2f} min ({elapsed:.0f}s)",
                            f"Deployed: {deploy_res['deployed_library_path']}",
                            f"Backup: {deploy_res['backup_path']}",
                            f"Profanity mutes: {tot_prof} | Blur events: {len(evs)} ({tot_blur_f} frames)",
                            "",
                        ]
                        for idx_e, ev in enumerate(evs, 1):
                            s_i, e_i = int(round(float(ev["start_sec"]))), int(round(float(ev["end_sec"])))
                            lines.append(
                                f"  {idx_e:2d}. {s_i // 3600:02d}:{(s_i % 3600) // 60:02d}:{s_i % 60:02d} - "
                                f"{e_i // 3600:02d}:{(e_i % 3600) // 60:02d}:{e_i % 60:02d} ({ev['frames']} frames)"
                            )
                        report_text = "\n".join(lines) + "\n"
                        (ts_dir / f"{safe_title}.txt").write_text(report_text, encoding="utf-8")
                        deployed_p = Path(str(deploy_res["deployed_library_path"]))
                        if deployed_p.parent.is_dir():
                            (deployed_p.parent / f"{safe_title} - Blur Timestamps.txt").write_text(
                                report_text, encoding="utf-8"
                            )
                    except Exception:
                        pass
                except BackupConflictError as exc:
                    msg = str(exc)
                    with self._lock:
                        self.warnings.append(f"BLOCKED {title}: {msg}")
                        with self._conn:
                            self._conn.execute(
                                "UPDATE full_library_jobs SET status='BLOCKED', error_message=?, elapsed_seconds=?, updated_utc=? WHERE job_id=?",
                                (msg, round(time.perf_counter() - t_job, 2), utc_now_iso(), job_id),
                            )
                        _append_jsonl(self.blocked_log_path, {"ts": utc_now_iso(), "title": title, "file_path": str(file_path), "error": msg})
                except InsufficientDiskSpaceError as exc:
                    msg = str(exc)
                    with self._lock:
                        self.errors.append(f"DISK SPACE SAFETY STOP: {msg}")
                        with self._conn:
                            self._conn.execute(
                                "UPDATE full_library_jobs SET status='QUEUED', error_message=?, updated_utc=? WHERE job_id=?",
                                (msg, utc_now_iso(), job_id),
                            )
                    self._fatal_disk_error = exc
                except Exception as exc:
                    msg = f"{type(exc).__name__}: {exc}"
                    with self._lock:
                        self.errors.append(f"FAILED {title}: {msg}")
                        with self._conn:
                            self._conn.execute(
                                "UPDATE full_library_jobs SET status='FAILED', error_message=?, elapsed_seconds=?, updated_utc=? WHERE job_id=?",
                                (msg, round(time.perf_counter() - t_job, 2), utc_now_iso(), job_id),
                            )
                        _append_jsonl(
                            self.failed_log_path,
                            {
                                "ts": utc_now_iso(),
                                "title": title,
                                "file_path": str(file_path),
                                "error": msg,
                                "traceback": traceback.format_exc()[-1500:],
                            },
                        )
                finally:
                    try:
                        render_out.unlink(missing_ok=True)
                    except OSError:
                        pass
                    self._bg_deploy_title = ""

            self._pending_deploy_fut = self._deploy_pool.submit(_bg_finish_and_deploy)
            handed_off_to_bg = True
            self.emit_dashboard(
                state="RUNNING",
                stage="Handed Off to Background CPU/Disk Deployer",
                current_item=title,
                current_item_pct=90.0,
                latest_action=f"GPU done for {title} -> deploying in background while GPU starts next item",
            )

        except BackupConflictError as exc:
            msg = str(exc)
            with self._lock:
                self.warnings.append(f"BLOCKED {title}: {msg}")
                with self._conn:
                    self._conn.execute(
                        "UPDATE full_library_jobs SET status='BLOCKED', error_message=?, elapsed_seconds=?, updated_utc=? WHERE job_id=?",
                        (msg, round(time.perf_counter() - t_job, 2), utc_now_iso(), job_id),
                    )
                _append_jsonl(self.blocked_log_path, {"ts": utc_now_iso(), "title": title, "file_path": str(file_path), "error": msg})
        except InsufficientDiskSpaceError as exc:
            msg = str(exc)
            with self._lock:
                self.errors.append(f"DISK SPACE SAFETY STOP: {msg}")
                with self._conn:
                    self._conn.execute(
                        "UPDATE full_library_jobs SET status='QUEUED', error_message=?, updated_utc=? WHERE job_id=?",
                        (msg, utc_now_iso(), job_id),
                    )
            raise
        except Exception as exc:
            msg = f"{type(exc).__name__}: {exc}"
            with self._lock:
                self.errors.append(f"FAILED {title}: {msg}")
                with self._conn:
                    self._conn.execute(
                        "UPDATE full_library_jobs SET status='FAILED', error_message=?, elapsed_seconds=?, updated_utc=? WHERE job_id=?",
                        (msg, round(time.perf_counter() - t_job, 2), utc_now_iso(), job_id),
                    )
                _append_jsonl(
                    self.failed_log_path,
                    {
                        "ts": utc_now_iso(),
                        "title": title,
                        "file_path": str(file_path),
                        "error": msg,
                        "traceback": traceback.format_exc()[-1500:],
                    },
                )
        finally:
            if prefetched_wav is not None:
                try:
                    prefetched_wav.unlink(missing_ok=True)
                except OSError:
                    pass
            if not handed_off_to_bg:
                try:
                    render_out.unlink(missing_ok=True)
                except OSError:
                    pass
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def run_all(self, *, max_items: int | None = None) -> dict[str, Any]:
        self.build_or_resume_queue()
        processed_count = 0
        while True:
            if max_items is not None and processed_count >= max_items:
                break
            with self._lock:
                row = self._conn.execute(
                    "SELECT * FROM full_library_jobs WHERE status = 'QUEUED' ORDER BY priority ASC, job_id ASC LIMIT 1"
                ).fetchone()
            if row is None:
                break
            self.process_one_job(row)
            processed_count += 1

        # Wait for the final background CPU/Disk deploy to finish cleanly before writing final summary!
        self._await_pending_deploy()
        self._cancel_or_cleanup_prefetched_wav()

        counts = self._counts()
        summary = {
            "completed_utc": utc_now_iso(),
            "configuration": "C4_fp_filtered_analyze_once_nvof_fs20",
            "elapsed_seconds": round(time.perf_counter() - self.wall_t0, 2),
            "counts": counts,
            "warnings_count": len(self.warnings),
            "errors_count": len(self.errors),
            "queue_db": str(self.queue_db_path),
            "deployment_journal": str(self.deploy_journal_path),
            "failed_log": str(self.failed_log_path),
            "blocked_log": str(self.blocked_log_path),
        }
        self.summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        self.emit_dashboard(
            state="COMPLETE",
            stage="Full Library Processing Complete",
            current_item="All eligible items processed",
            current_item_pct=100.0,
            latest_action=f"DONE: {counts['COMPLETE']} completed, {counts['ALREADY_DEPLOYED']} already deployed, {counts['SKIPPED']} skipped, {counts['FAILED']} failed, {counts['BLOCKED']} blocked",
        )
        return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="SafeVision 2.0 Full-Library Unattended Processor & Deployer")
    parser.add_argument("--queue-db", type=Path, default=DEFAULT_QUEUE_DB)
    parser.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS_DIR)
    parser.add_argument("--max-items", type=int, default=None, help="Optional cap for staged verification")
    parser.add_argument("--build-queue-only", action="store_true", help="Build/refresh queue without executing jobs")
    parser.add_argument("--pause-for-plex", action="store_true", help="Pause GPU processing during active Plex playback")
    args = parser.parse_args()

    orch = FullLibraryOrchestrator(
        queue_db_path=args.queue_db,
        reports_dir=args.reports_dir,
        pause_for_plex_playback=bool(args.pause_for_plex),
    )
    try:
        if args.build_queue_only:
            counts = orch.build_or_resume_queue()
            print(json.dumps({"status": "QUEUE_BUILT", "counts": counts}, indent=2))
        else:
            summary = orch.run_all(max_items=args.max_items)
            print(json.dumps(summary, indent=2))
    finally:
        orch.close()


if __name__ == "__main__":
    main()
