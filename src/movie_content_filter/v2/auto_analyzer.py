"""Automatic background analysis scheduler & Plex/Kometa library watcher for SafeVision 2.0.

Workflow:
1. Scan allowlisted movie library roots (or Plex REST API library entries).
2. Wait until newly added files are stable (not mid-copy) and ignore temp/output files.
3. Evaluate configurable rating & Kometa nudity eligibility rules:
   - PG-13 and above (plus Unrated/NR/Not Rated): profanity analysis
   - Medium-to-strong nudity (plus Unrated when configured): nudity blur analysis
4. Check the versioned SQLite cache; skip movies that already have valid metadata.
5. Enqueue eligible movies into a durable SQLite job queue (never duplicates jobs).
6. Run at most ONE GPU analysis worker at a time (optionally yielding to active
   live streaming sessions) and publish completed metadata so the movie becomes
   immediately available for ORIGINAL vs SAFEVISION EDITED playback.
"""

from __future__ import annotations

import json
import re
import sqlite3
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

from .cache import (
    CURRENT_SCHEMA_VERSION,
    SafeVisionMetadataCache,
    compute_config_fingerprint,
    compute_fast_file_fingerprint,
    utc_now_iso,
)
from .extractors import APPROVED_MODELS, APPROVED_PROFANITY_PARAMS, APPROVED_RENDERER_PARAMS
from .reporting import DashboardTelemetryWriter, ReportingMode

DEFAULT_MOVIE_MUTE_RATINGS = [
    "PG-13",
    "R",
    "NC-17",
    "Unrated",
    "NR",
    "Not Rated",
]

DEFAULT_TV_MUTE_RATINGS = [
    "TV-14",
    "TV-MA",
    "TV-NR",
    "Unrated",
    "NR",
    "Not Rated",
]

# Legacy combined default retained for backward compatibility with existing configs/tests
DEFAULT_MUTE_RATINGS = [
    "PG-13",
    "R",
    "NC-17",
    "TV-14",
    "TV-MA",
    "Unrated",
    "NR",
    "Not Rated",
]

DEFAULT_BLUR_NUDITY_LEVELS = [
    "Moderate",
    "Severe",
    "Medium",
    "Strong",
]

UNRATED_CANONICAL = {"UNRATED", "NR", "NOTRATED", "TVNR"}
EXPLICIT_LOW_NUDITY_CANONICAL = {"NONE", "MILD", "LOW", "MINIMAL"}
KIDS_ONLY_TV_RATINGS = {"TVY", "TVY7", "TVY7FV", "TVG"}

# Exact approved f-word regex & innocent list matching profanity_analyze_worker.py
F_WORD_PATTERN = re.compile(
    r"^(?:(?:mother|mutha)?(?:f+[u|a|o|e|i|*#@\-]*c*k+|ph+[u|a|e|o|*#@\-]*c*k+|f+c+k+|f+k+|effing))"
    r"(?:er|ers|ed|ing|ings|in|en|ery|s)?$",
    re.I,
)
INNOCENT_WORDS = {
    "big", "your", "the", "cannot", "am", "a", "is", "our", "will", "this",
    "dont", "should", "im", "really", "you", "whos", "go", "so", "that", "to",
    "youre", "of", "whole", "hi", "some", "they", "sleep", "as", "fear",
    "great", "thank",
}
SUBTITLE_EXTENSIONS = (".srt", ".vtt", ".ass", ".ssa")
TEXT_SUBTITLE_CODECS = {"subrip", "srt", "ass", "ssa", "webvtt", "mov_text", "text"}

PROCESSING_MODE_BOTH = "BOTH"
PROCESSING_MODE_PROFANITY_ONLY = "PROFANITY_ONLY"
PROCESSING_MODE_BLUR_ONLY = "BLUR_ONLY"
PROCESSING_MODE_SKIP = "SKIP"


def is_f_word(text: str) -> bool:
    """Exact approved f-word detector (matches profanity_analyze_worker.py)."""
    cleaned = re.sub(r"[^a-z*#@\-]", "", text.lower().strip()) if text else ""
    return bool(
        cleaned
        and cleaned not in INNOCENT_WORDS
        and (
            F_WORD_PATTERN.match(cleaned)
            or F_WORD_PATTERN.match(re.sub(r"(.)\1+", r"\1", cleaned))
        )
    )


def find_f_words_in_text(text: str) -> list[str]:
    """Scan subtitle or transcript text and return all matched f-word tokens."""
    if not text:
        return []
    # Strip ASS/SSA override tags ({\i1}) and HTML tags (<i>, </font>)
    cleaned_text = re.sub(r"\{[^}]*\}", " ", text)
    cleaned_text = re.sub(r"<[^>]+>", " ", cleaned_text)
    raw_tokens = re.findall(r"[A-Za-z*#@\-']+", cleaned_text)
    matches: list[str] = []
    i = 0
    while i < len(raw_tokens):
        tok = raw_tokens[i].replace("'", "")
        if is_f_word(tok):
            matches.append(raw_tokens[i])
            i += 1
            continue
        if i + 1 < len(raw_tokens):
            pfx = re.sub(r"[^a-z]", "", tok.lower())
            if pfx in {"f", "fu", "fuc", "moth", "mother"}:
                joined = tok + raw_tokens[i + 1].replace("'", "")
                if is_f_word(joined):
                    matches.append(f"{raw_tokens[i]} {raw_tokens[i + 1]}")
                    i += 2
                    continue
        i += 1
    return matches


@dataclass(frozen=True)
class SubtitleFWordScanResult:
    scanned: bool
    source: str
    f_word_count: int
    sample_matches: tuple[str, ...] = ()

    @property
    def has_f_word(self) -> bool | None:
        if not self.scanned:
            return None
        return self.f_word_count > 0


def _find_sidecar_subtitles(media_path: Path) -> list[Path]:
    parent = media_path.parent
    if not parent.is_dir():
        return []
    stem_lower = media_path.stem.lower()
    found: list[Path] = []
    for child in sorted(parent.iterdir()):
        if not child.is_file():
            continue
        if child.suffix.lower() not in SUBTITLE_EXTENSIONS:
            continue
        c_stem = child.stem.lower()
        if c_stem == stem_lower or c_stem.startswith(stem_lower + "."):
            found.append(child)
    return found


def scan_subtitles_for_f_words(
    media_path: str | Path,
    *,
    check_embedded: bool = True,
    ffprobe_bin: str = "ffprobe",
    ffmpeg_bin: str = "ffmpeg",
) -> SubtitleFWordScanResult:
    """Fast CPU pre-check for f-words using sidecar (.srt/.vtt/.ass) or embedded text subtitles."""
    path = Path(media_path)
    # 1. Check sidecar subtitle files first (< 5 ms)
    for sub_file in _find_sidecar_subtitles(path):
        try:
            raw_text = sub_file.read_text(encoding="utf-8-sig", errors="replace")
        except OSError:
            continue
        matches = find_f_words_in_text(raw_text)
        return SubtitleFWordScanResult(
            scanned=True,
            source=f"sidecar:{sub_file.name}",
            f_word_count=len(matches),
            sample_matches=tuple(matches[:5]),
        )

    # 2. Optionally check first English (or first available) embedded text subtitle stream
    if check_embedded and path.is_file():
        try:
            probe_out = subprocess.check_output(
                [
                    ffprobe_bin,
                    "-v",
                    "error",
                    "-select_streams",
                    "s",
                    "-show_entries",
                    "stream=index,codec_name:stream_tags=language",
                    "-of",
                    "json",
                    str(path),
                ],
                text=True,
                timeout=10.0,
            )
            streams = json.loads(probe_out).get("streams", [])
            text_streams = [
                s for s in streams if str(s.get("codec_name", "")).lower() in TEXT_SUBTITLE_CODECS
            ]
            if text_streams:
                chosen = next(
                    (
                        s
                        for s in text_streams
                        if str((s.get("tags") or {}).get("language", "")).lower() in {"eng", "en", "english"}
                    ),
                    text_streams[0],
                )
                s_idx = int(chosen["index"])
                sub_text = subprocess.check_output(
                    [
                        ffmpeg_bin,
                        "-hide_banner",
                        "-loglevel",
                        "error",
                        "-i",
                        str(path),
                        "-map",
                        f"0:{s_idx}",
                        "-f",
                        "srt",
                        "pipe:1",
                    ],
                    text=True,
                    errors="replace",
                    timeout=20.0,
                )
                matches = find_f_words_in_text(sub_text)
                return SubtitleFWordScanResult(
                    scanned=True,
                    source=f"embedded:stream_{s_idx}",
                    f_word_count=len(matches),
                    sample_matches=tuple(matches[:5]),
                )
        except Exception:
            pass

    return SubtitleFWordScanResult(scanned=False, source="none", f_word_count=0, sample_matches=())
IGNORED_DISCOVERY_DIRS = {
    ".grab",
    ".trash",
    "$recycle.bin",
    "featurettes",
    "extras",
    "screens",
    "sample",
    "samples",
    "trailers",
    "behind the scenes",
    "deleted scenes",
}


def normalize_token(value: str | None) -> str:
    if not value:
        return ""
    return re.sub(r"[^A-Z0-9]", "", value.strip().upper())


@dataclass
class EligibilityPolicy:
    """Configurable rating and Kometa nudity eligibility rules (separate schemas for Movies vs TV Shows)."""

    # Movie rules: blur STRICTLY where nudity is Moderate or Severe (no automatic Unrated blur)
    mute_ratings: list[str] = field(default_factory=lambda: list(DEFAULT_MUTE_RATINGS))
    blur_nudity_levels: list[str] = field(default_factory=lambda: list(DEFAULT_BLUR_NUDITY_LEVELS))
    include_unrated_for_profanity: bool = True
    include_unrated_for_blur: bool = False

    # Separate TV Show rating & Kometa classification rules
    tv_mute_ratings: list[str] = field(default_factory=lambda: list(DEFAULT_TV_MUTE_RATINGS))
    tv_blur_nudity_levels: list[str] = field(default_factory=lambda: list(DEFAULT_BLUR_NUDITY_LEVELS))
    tv_include_unrated_for_profanity: bool = True
    tv_include_unrated_for_blur: bool = False
    # Any TV show/episode with any f-word must be processed for profanity (even if rated TV-PG/Unknown)
    check_all_tv_for_f_words: bool = True

    video_extensions: list[str] = field(default_factory=lambda: [".mkv", ".mp4", ".m4v", ".avi", ".mov", ".ts"])
    ignore_filename_substrings: list[str] = field(
        default_factory=lambda: ["_censored", ".profanity-muted", ".partial", "_CLEAN"]
    )
    quiet_file_age_seconds: float = 30.0
    reporting_mode: str = ReportingMode.PRODUCTION.value
    yield_to_active_streams: bool = True
    # Safety lock: unattended background processing remains DISABLED until explicitly approved by user
    unattended_processing_enabled: bool = False

    @classmethod
    def from_bryan_profile(cls, profile_path: str | Path) -> "EligibilityPolicy":
        data = json.loads(Path(profile_path).read_text(encoding="utf-8-sig"))
        auto = data.get("automaticPolicy", {})
        mute = list(auto.get("muteRatings", DEFAULT_MUTE_RATINGS))
        blur = list(auto.get("blurNudity", ["Medium", "Strong"]))
        # Preserve Kometa Moderate/Severe aliases alongside Medium/Strong
        for alias in ("Moderate", "Severe"):
            if alias not in blur and any(normalize_token(x) in {"MEDIUM", "STRONG"} for x in blur):
                blur.append(alias)
        return cls(mute_ratings=mute, blur_nudity_levels=blur)

    @classmethod
    def from_json(cls, path: str | Path) -> "EligibilityPolicy":
        data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        return cls(**data)

    def to_json(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
        return out


@dataclass(frozen=True)
class MovieClassification:
    """Classification metadata for either a Movie or an individual TV Show episode."""

    movie_path: str
    content_rating: str = "Unknown"
    nudity_level: str = "Unknown"
    kometa_labels: tuple[str, ...] = ()
    title: str = ""
    year: str = ""
    plex_rating_key: str | None = None
    media_type: str = "movie"  # "movie" | "tv"
    series_title: str = ""
    season_number: int | None = None
    episode_number: int | None = None
    series_content_rating: str = ""
    series_kometa_labels: tuple[str, ...] = ()
    cache_db_path: str | None = None
    has_f_word: bool | None = None
    f_word_count: int | None = None


MediaClassification = MovieClassification


@dataclass(frozen=True)
class EligibilityDecision:
    eligible: bool
    run_profanity: bool
    run_nudity_blur: bool
    normalized_rating: str
    normalized_nudity: str
    reasons: tuple[str, ...]
    processing_mode: str = PROCESSING_MODE_SKIP  # BOTH | PROFANITY_ONLY | BLUR_ONLY | SKIP
    needs_audio_f_word_check: bool = False


def extract_profanity_from_kometa_labels(labels: Sequence[str]) -> str:
    """Resolve profanity severity from Kometa/Plex labels (e.g. Profanity:Severe / Profanity:Moderate)."""
    for raw in labels:
        text = str(raw).strip()
        upper = text.upper()
        if "PROFANITY" in upper or "LANGUAGE" in upper:
            for level in ("SEVERE", "STRONG", "MODERATE", "MEDIUM", "MILD", "NONE"):
                if level in upper:
                    return level.title()
    return "Unknown"


def extract_nudity_from_kometa_labels(labels: Sequence[str], explicit_nudity: str = "") -> str:
    """Resolve nudity severity from explicit field or Kometa/Plex label conventions.

    Strictly distinguishes Moderate/Severe (or Medium/Strong / Nudity Auto-Scan) from
    Mild/None/bare 'Scan Me' labels.
    """
    if explicit_nudity and normalize_token(explicit_nudity) not in {"", "UNKNOWN"}:
        return explicit_nudity.strip()
    for raw in labels:
        text = str(raw).strip()
        upper = text.upper()
        if any(k in upper for k in ("NUDITY", "SEX", "CSM")):
            for level in ("SEVERE", "STRONG", "MODERATE", "MEDIUM", "MILD", "NONE"):
                if level in upper:
                    return level.title()
            if "NUDITY" in upper and any(tok in upper for tok in ("AUTO-SCAN", "AUTOSCAN")):
                return "Moderate"
        if normalize_token(text) in {"STRONG", "SEVERE", "MEDIUM", "MODERATE", "MILD", "NONE"}:
            return text
    return "Unknown"


def resolve_processing_mode(run_profanity: bool, run_nudity_blur: bool) -> str:
    if run_profanity and run_nudity_blur:
        return PROCESSING_MODE_BOTH
    if run_profanity:
        return PROCESSING_MODE_PROFANITY_ONLY
    if run_nudity_blur:
        return PROCESSING_MODE_BLUR_ONLY
    return PROCESSING_MODE_SKIP


def evaluate_eligibility(
    classification: MovieClassification,
    policy: EligibilityPolicy,
) -> EligibilityDecision:
    """Apply selective 4-mode eligibility rules (BOTH / PROFANITY_ONLY / BLUR_ONLY / SKIP).

    - Nudity blur runs ONLY where nudity is Moderate or Severe (no automatic blur for Unrated/Mild/None).
    - Profanity runs whenever ANY f-word is present (for BOTH Movies and TV Shows, regardless of rating).
      * If ``has_f_word`` / ``f_word_count`` is explicitly known (from subtitle or audio scan):
        - True (>= 1 f-word) -> ``run_profanity = True``
        - False (0 f-words)  -> ``run_profanity = False``
      * If ``has_f_word`` is None (not yet pre-checked):
        - Uses rating/Kometa profanity hints (plus non-kids TV check when ``check_all_tv_for_f_words=True``)
          and sets ``needs_audio_f_word_check = True`` so Stage 1 verifies before creating any cache.
    - If neither profanity nor Moderate/Severe nudity applies -> ``processing_mode = SKIP`` (do not process).
    """
    is_tv = str(classification.media_type).strip().lower() == "tv"

    # For TV episodes, allow episode-level rating/Kometa override with series-level fallback
    effective_rating = classification.content_rating
    if is_tv and normalize_token(effective_rating) in {"", "UNKNOWN"} and classification.series_content_rating:
        effective_rating = classification.series_content_rating

    combined_labels: tuple[str, ...] = tuple(classification.kometa_labels)
    if is_tv and classification.series_kometa_labels:
        combined_labels = tuple(dict.fromkeys((*classification.kometa_labels, *classification.series_kometa_labels)))

    norm_rating = normalize_token(effective_rating)
    resolved_nudity = extract_nudity_from_kometa_labels(combined_labels, classification.nudity_level)
    norm_nudity = normalize_token(resolved_nudity)
    resolved_profanity = extract_profanity_from_kometa_labels(combined_labels)
    norm_profanity = normalize_token(resolved_profanity)

    if is_tv:
        allowed_mute = {normalize_token(r) for r in policy.tv_mute_ratings}
        allowed_blur = {normalize_token(n) for n in policy.tv_blur_nudity_levels}
        inc_unrated_prof = policy.tv_include_unrated_for_profanity
        inc_unrated_blur = policy.tv_include_unrated_for_blur
        kind_label = "TV episode"
    else:
        allowed_mute = {normalize_token(r) for r in policy.mute_ratings}
        allowed_blur = {normalize_token(n) for n in policy.blur_nudity_levels}
        inc_unrated_prof = policy.include_unrated_for_profanity
        inc_unrated_blur = policy.include_unrated_for_blur
        kind_label = "movie"

    is_unrated = norm_rating in UNRATED_CANONICAL

    # Resolve explicit f-word detection state if provided
    known_f_word: bool | None = classification.has_f_word
    if known_f_word is None and classification.f_word_count is not None:
        known_f_word = classification.f_word_count > 0

    reasons: list[str] = []
    run_profanity = False
    needs_audio_f_word_check = False

    if known_f_word is True:
        run_profanity = True
        cnt_txt = f" ({classification.f_word_count} matches)" if classification.f_word_count else ""
        reasons.append(f"profanity ({kind_label}): f-word detected{cnt_txt}")
    elif known_f_word is False:
        run_profanity = False
        reasons.append(f"profanity skipped ({kind_label}): verified 0 f-words")
    else:
        # Unknown f-word status -> use Kometa profanity label / rating hints and flag audio verification
        if norm_profanity in {"MODERATE", "SEVERE", "MEDIUM", "STRONG"}:
            run_profanity = True
            needs_audio_f_word_check = True
            reasons.append(f"profanity ({kind_label}): Kometa Profanity:{resolved_profanity} (verify f-words)")
        elif norm_rating in allowed_mute:
            run_profanity = True
            needs_audio_f_word_check = True
            reasons.append(f"profanity ({kind_label}): rating '{effective_rating}' (verify f-words)")
        elif is_unrated and inc_unrated_prof:
            run_profanity = True
            needs_audio_f_word_check = True
            reasons.append(f"profanity ({kind_label}): Unrated item (verify f-words)")
        elif is_tv and policy.check_all_tv_for_f_words and norm_rating not in KIDS_ONLY_TV_RATINGS and norm_rating not in {"TVPG", "G", "PG"}:
            # Unknown TV rating -> check for f-words (TV-PG/TV-G/TV-Y still trigger immediately whenever has_f_word=True!)
            run_profanity = True
            needs_audio_f_word_check = True
            reasons.append(f"profanity ({kind_label}): TV f-word check enabled (rating '{effective_rating}')")

    run_blur = False
    if norm_nudity in allowed_blur:
        run_blur = True
        reasons.append(f"blur ({kind_label}): nudity '{resolved_nudity}' matches Moderate/Severe policy")
    elif (
        is_unrated
        and inc_unrated_blur
        and norm_nudity not in EXPLICIT_LOW_NUDITY_CANONICAL
    ):
        run_blur = True
        reasons.append(f"blur ({kind_label}): Unrated item explicitly included by policy")

    mode = resolve_processing_mode(run_profanity, run_blur)
    if mode == PROCESSING_MODE_SKIP:
        reasons.append(
            f"skip ({kind_label}, rating='{effective_rating}', nudity='{resolved_nudity}', has_f_word={known_f_word})"
        )

    return EligibilityDecision(
        eligible=(mode != PROCESSING_MODE_SKIP),
        run_profanity=run_profanity,
        run_nudity_blur=run_blur,
        normalized_rating=norm_rating or "UNKNOWN",
        normalized_nudity=norm_nudity or "UNKNOWN",
        reasons=tuple(reasons),
        processing_mode=mode,
        needs_audio_f_word_check=needs_audio_f_word_check,
    )


_QUEUE_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS auto_analysis_queue (
    job_id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_fingerprint TEXT NOT NULL,
    config_fingerprint TEXT NOT NULL,
    movie_path TEXT NOT NULL,
    media_type TEXT NOT NULL DEFAULT 'movie',
    series_title TEXT NOT NULL DEFAULT '',
    season_number INTEGER,
    episode_number INTEGER,
    cache_db_path TEXT,
    title TEXT NOT NULL DEFAULT '',
    content_rating TEXT NOT NULL DEFAULT 'Unknown',
    nudity_level TEXT NOT NULL DEFAULT 'Unknown',
    run_profanity INTEGER NOT NULL,
    run_nudity_blur INTEGER NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('QUEUED', 'RUNNING', 'COMPLETE', 'SKIPPED', 'FAILED', 'PAUSED')),
    reason TEXT NOT NULL DEFAULT '',
    run_id TEXT,
    error_message TEXT,
    created_utc TEXT NOT NULL,
    updated_utc TEXT NOT NULL,
    UNIQUE (source_fingerprint, config_fingerprint)
);

CREATE INDEX IF NOT EXISTS idx_auto_queue_status
    ON auto_analysis_queue (status, job_id);
"""


@dataclass(frozen=True)
class QueuedAnalysisJob:
    job_id: int
    source_fingerprint: str
    config_fingerprint: str
    movie_path: str
    title: str
    content_rating: str
    nudity_level: str
    run_profanity: bool
    run_nudity_blur: bool
    status: str
    reason: str
    run_id: str | None
    error_message: str | None
    created_utc: str
    updated_utc: str
    media_type: str = "movie"
    series_title: str = ""
    season_number: int | None = None
    episode_number: int | None = None
    cache_db_path: str | None = None
    processing_mode: str = PROCESSING_MODE_SKIP


class AutoAnalysisScheduler:
    """Durable, single-GPU background movie analyzer and library scanner."""

    def __init__(
        self,
        cache_db_path: str | Path,
        policy: EligibilityPolicy | None = None,
        *,
        models: dict[str, Any] | None = None,
        renderer_params: dict[str, Any] | None = None,
        profanity_params: dict[str, Any] | None = None,
        telemetry_dir: str | Path | None = None,
    ) -> None:
        self.cache_db_path = Path(cache_db_path).resolve()
        self.policy = policy or EligibilityPolicy()
        self.models = models or dict(APPROVED_MODELS)
        self.renderer_params = renderer_params or dict(APPROVED_RENDERER_PARAMS)
        self.profanity_params = profanity_params or dict(APPROVED_PROFANITY_PARAMS)
        self.config_fingerprint = compute_config_fingerprint(
            self.models, self.renderer_params, self.profanity_params, CURRENT_SCHEMA_VERSION
        )
        self.telemetry = DashboardTelemetryWriter(telemetry_dir) if telemetry_dir else None
        # Ensure base cache schema and queue table exist
        with SafeVisionMetadataCache(self.cache_db_path):
            pass
        self._conn = sqlite3.connect(str(self.cache_db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode = WAL;")
        with self._conn:
            self._conn.executescript(_QUEUE_SCHEMA_SQL)
            existing_cols = {
                str(r["name"]) for r in self._conn.execute("PRAGMA table_info(auto_analysis_queue)").fetchall()
            }
            for col_name, col_def in (
                ("media_type", "TEXT NOT NULL DEFAULT 'movie'"),
                ("series_title", "TEXT NOT NULL DEFAULT ''"),
                ("season_number", "INTEGER"),
                ("episode_number", "INTEGER"),
                ("cache_db_path", "TEXT"),
            ):
                if col_name not in existing_cols:
                    self._conn.execute(f"ALTER TABLE auto_analysis_queue ADD COLUMN {col_name} {col_def}")

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "AutoAnalysisScheduler":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def is_candidate_movie_file(self, path: Path, *, now_epoch: float | None = None) -> bool:
        if not path.is_file():
            return False
        ext = path.suffix.lower()
        if ext not in {e.lower() for e in self.policy.video_extensions}:
            return False
        name_lower = path.name.lower()
        for pat in self.policy.ignore_filename_substrings:
            if pat.lower() in name_lower:
                return False
        if self.policy.quiet_file_age_seconds > 0:
            now = time.time() if now_epoch is None else now_epoch
            age = now - path.stat().st_mtime
            if age < self.policy.quiet_file_age_seconds:
                return False
        return True

    def discover_library_files(
        self, library_roots: Sequence[str | Path], *, now_epoch: float | None = None
    ) -> list[Path]:
        discovered: list[Path] = []
        for root in library_roots:
            root_path = Path(root)
            if not root_path.exists():
                continue
            for item in sorted(root_path.rglob("*")):
                if any(part.lower() in IGNORED_DISCOVERY_DIRS or part.startswith(".") for part in item.relative_to(root_path).parts[:-1]):
                    continue
                if self.is_candidate_movie_file(item, now_epoch=now_epoch):
                    discovered.append(item.resolve())
        return discovered

    def evaluate_and_enqueue(
        self,
        classification: MovieClassification,
        *,
        scan_subtitles: bool = False,
        check_embedded_subtitles: bool = True,
    ) -> QueuedAnalysisJob:
        """Evaluate a movie or TV episode and enqueue it if eligible and not already cached or queued.

        When ``scan_subtitles=True`` and ``classification.has_f_word is None``, performs a fast
        CPU subtitle f-word pre-scan (.srt/.vtt/.ass or embedded text subtitles) first so items
        with any f-word trigger profanity processing (even on TV-PG/PG/Unknown) and items with
        0 f-words & no Moderate/Severe nudity are skipped immediately.
        """
        movie_path = Path(classification.movie_path).resolve()
        if scan_subtitles and classification.has_f_word is None and classification.f_word_count is None:
            sub_res = scan_subtitles_for_f_words(movie_path, check_embedded=check_embedded_subtitles)
            if sub_res.scanned:
                classification = MovieClassification(
                    **{
                        **asdict(classification),
                        "has_f_word": sub_res.has_f_word,
                        "f_word_count": sub_res.f_word_count,
                    }
                )
        source_fp, file_size = compute_fast_file_fingerprint(movie_path)
        decision = evaluate_eligibility(classification, self.policy)

        existing = self._conn.execute(
            """
            SELECT * FROM auto_analysis_queue
            WHERE source_fingerprint = ? AND config_fingerprint = ?
            """,
            (source_fp, self.config_fingerprint),
        ).fetchone()
        if existing is not None:
            return self._row_to_job(existing)

        now = utc_now_iso()
        target_cache_db = Path(classification.cache_db_path).resolve() if classification.cache_db_path else self.cache_db_path
        valid_run = None
        if target_cache_db.is_file():
            with SafeVisionMetadataCache.open_readonly(target_cache_db) as cache:
                valid_run = cache.find_valid_run(
                    source_fp, self.config_fingerprint, expected_file_size=file_size
                )

        if valid_run is not None:
            status = "COMPLETE"
            reason = "Valid cached metadata already available"
            run_id = valid_run.run_id
        elif not decision.eligible:
            status = "SKIPPED"
            reason = "; ".join(decision.reasons)
            run_id = None
        else:
            status = "QUEUED"
            reason = "; ".join(decision.reasons)
            run_id = None

        with self._conn:
            self._conn.execute(
                """
                INSERT INTO auto_analysis_queue (
                    source_fingerprint, config_fingerprint, movie_path,
                    media_type, series_title, season_number, episode_number, cache_db_path,
                    title, content_rating, nudity_level, run_profanity, run_nudity_blur,
                    status, reason, run_id, error_message, created_utc, updated_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?)
                """,
                (
                    source_fp,
                    self.config_fingerprint,
                    str(movie_path),
                    str(classification.media_type or "movie").lower(),
                    classification.series_title,
                    classification.season_number,
                    classification.episode_number,
                    str(target_cache_db),
                    classification.title or movie_path.stem,
                    classification.content_rating,
                    decision.normalized_nudity,
                    1 if decision.run_profanity else 0,
                    1 if decision.run_nudity_blur else 0,
                    status,
                    reason,
                    run_id,
                    now,
                    now,
                ),
            )
        row = self._conn.execute(
            "SELECT * FROM auto_analysis_queue WHERE source_fingerprint = ? AND config_fingerprint = ?",
            (source_fp, self.config_fingerprint),
        ).fetchone()
        job = self._row_to_job(row)
        self._emit_telemetry(f"enqueued:{job.status}")
        return job

    def list_jobs(self, status: str | None = None) -> list[QueuedAnalysisJob]:
        if status is None:
            rows = self._conn.execute("SELECT * FROM auto_analysis_queue ORDER BY job_id ASC").fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM auto_analysis_queue WHERE status = ? ORDER BY job_id ASC",
                (status.upper(),),
            ).fetchall()
        return [self._row_to_job(r) for r in rows]

    def process_next_job(
        self,
        analyzer_fn: Callable[[QueuedAnalysisJob], str],
        *,
        active_stream_count: int = 0,
    ) -> QueuedAnalysisJob | None:
        """Execute at most ONE queued background analysis job safely.

        Never starts a second job while another is ``RUNNING`` and yields when
        ``active_stream_count > 0`` if ``yield_to_active_streams`` is enabled.
        """
        if self.policy.yield_to_active_streams and active_stream_count > 0:
            self._emit_telemetry("yielded_to_active_stream")
            return None

        running = self._conn.execute(
            "SELECT COUNT(*) AS cnt FROM auto_analysis_queue WHERE status = 'RUNNING'"
        ).fetchone()["cnt"]
        if running:
            return None

        row = self._conn.execute(
            "SELECT * FROM auto_analysis_queue WHERE status = 'QUEUED' ORDER BY job_id ASC LIMIT 1"
        ).fetchone()
        if row is None:
            return None

        job = self._row_to_job(row)
        with self._conn:
            self._conn.execute(
                "UPDATE auto_analysis_queue SET status = 'RUNNING', updated_utc = ? WHERE job_id = ?",
                (utc_now_iso(), job.job_id),
            )
        self._emit_telemetry("running_job", current_job=job.title)

        try:
            completed_run_id = analyzer_fn(job)
            with self._conn:
                self._conn.execute(
                    """
                    UPDATE auto_analysis_queue
                    SET status = 'COMPLETE', run_id = ?, error_message = NULL, updated_utc = ?
                    WHERE job_id = ?
                    """,
                    (completed_run_id, utc_now_iso(), job.job_id),
                )
        except Exception as exc:
            with self._conn:
                self._conn.execute(
                    """
                    UPDATE auto_analysis_queue
                    SET status = 'FAILED', error_message = ?, updated_utc = ?
                    WHERE job_id = ?
                    """,
                    (str(exc), utc_now_iso(), job.job_id),
                )
        updated = self._conn.execute(
            "SELECT * FROM auto_analysis_queue WHERE job_id = ?",
            (job.job_id,),
        ).fetchone()
        result = self._row_to_job(updated)
        self._emit_telemetry(f"finished:{result.status}", current_job=result.title)
        return result

    def run_unattended_tick(
        self,
        analyzer_fn: Callable[[QueuedAnalysisJob], str],
        *,
        active_stream_count: int = 0,
    ) -> QueuedAnalysisJob | None:
        """Unattended scheduler entrypoint — strictly blocked until unattended_processing_enabled=True."""
        if not self.policy.unattended_processing_enabled:
            self._emit_telemetry("unattended_disabled")
            return None
        return self.process_next_job(analyzer_fn, active_stream_count=active_stream_count)

    def queue_summary(self) -> dict[str, Any]:
        rows = self._conn.execute(
            "SELECT status, COUNT(*) AS cnt FROM auto_analysis_queue GROUP BY status"
        ).fetchall()
        counts = {str(r["status"]): int(r["cnt"]) for r in rows}
        by_type_rows = self._conn.execute(
            "SELECT media_type, COUNT(*) AS cnt FROM auto_analysis_queue GROUP BY media_type"
        ).fetchall()
        by_type = {str(r["media_type"]): int(r["cnt"]) for r in by_type_rows}
        return {
            "counts": counts,
            "by_media_type": by_type,
            "total": sum(counts.values()),
            "reporting_mode": self.policy.reporting_mode,
            "yield_to_active_streams": self.policy.yield_to_active_streams,
            "unattended_processing_enabled": self.policy.unattended_processing_enabled,
        }

    def _emit_telemetry(self, phase: str, current_job: str = "") -> None:
        if self.telemetry is None:
            return
        summary = self.queue_summary()
        done = summary["counts"].get("COMPLETE", 0) + summary["counts"].get("SKIPPED", 0)
        total = summary["total"]
        pct = round(100.0 * done / total, 1) if total else 100.0
        self.telemetry.write(
            {
                "operation": "AUTO_BACKGROUND_ANALYSIS",
                "state": "RUNNING" if summary["counts"].get("RUNNING", 0) else "IDLE",
                "phase": phase,
                "current": current_job,
                "completed": done,
                "total": total,
                "percent": pct,
                "queue_counts": summary["counts"],
            }
        )

    @staticmethod
    def _row_to_job(row: sqlite3.Row) -> QueuedAnalysisJob:
        keys = row.keys()
        return QueuedAnalysisJob(
            job_id=int(row["job_id"]),
            source_fingerprint=str(row["source_fingerprint"]),
            config_fingerprint=str(row["config_fingerprint"]),
            movie_path=str(row["movie_path"]),
            title=str(row["title"]),
            content_rating=str(row["content_rating"]),
            nudity_level=str(row["nudity_level"]),
            run_profanity=bool(row["run_profanity"]),
            run_nudity_blur=bool(row["run_nudity_blur"]),
            status=str(row["status"]),
            reason=str(row["reason"]),
            run_id=None if row["run_id"] is None else str(row["run_id"]),
            error_message=None if row["error_message"] is None else str(row["error_message"]),
            created_utc=str(row["created_utc"]),
            updated_utc=str(row["updated_utc"]),
            media_type=str(row["media_type"]) if "media_type" in keys and row["media_type"] else "movie",
            series_title=str(row["series_title"]) if "series_title" in keys and row["series_title"] else "",
            season_number=None if ("season_number" not in keys or row["season_number"] is None) else int(row["season_number"]),
            episode_number=None if ("episode_number" not in keys or row["episode_number"] is None) else int(row["episode_number"]),
            cache_db_path=None if ("cache_db_path" not in keys or row["cache_db_path"] is None) else str(row["cache_db_path"]),
            processing_mode=resolve_processing_mode(bool(row["run_profanity"]), bool(row["run_nudity_blur"])),
        )
