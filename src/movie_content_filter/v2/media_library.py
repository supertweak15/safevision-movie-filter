"""Multi-library read-only media discovery, TV Show hierarchy, per-item SQLite caches, and Plex/Kometa bridge.

Requirements satisfied:
- Supports both Movies (default: D:\\Movies) and TV Shows (default: E:\\TV SHOWS) plus arbitrary
  additional configurable library folders stored in JSON for both the Companion Player and the
  eventual SafeVision 2.0 Windows application.
- Strictly read-only against original media directories: never modifies, renames, moves, or
  deletes any movie or TV episode file and preserves original directory structure.
- Organizes TV Shows cleanly by Series -> Season -> Episode (handling standard folders, flat
  season folders, root-level per-season packs like 'Bluey (2018) Season 1 S01 ...', multi-season
  packs, single-episode folders, Specials/Season 0, and Plex DVR .ts recordings while skipping
  .grab/Featurettes/Extras/Screens/Sample folders).
- Assigns every movie and every individual TV episode its own independent source identity,
  canonical path, and dedicated SQLite metadata cache path.
- Integrates read-only with Plex Media Server (official REST API on 127.0.0.1:32400) for both
  Movies and TV Shows, retrieving movie posters, TV series artwork, season posters, episode
  thumbnails, content ratings, and Kometa labels/collections.
- Keeps unattended background auto-processing strictly disabled by default.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

DEFAULT_MOVIE_LIBRARY_PATH = Path(r"D:\Movies")
DEFAULT_TV_LIBRARY_PATH = Path(r"E:\TV SHOWS")
DEFAULT_LIBRARY_CONFIG_PATH = Path(r"E:\movie-content-filter\config\safevision-v2-libraries.json")
DEFAULT_METADATA_CACHE_ROOT = Path(r"E:\movie-content-filter\cache\v2-metadata")

VIDEO_EXTENSIONS: frozenset[str] = frozenset({".mp4", ".mkv", ".m4v", ".avi", ".mov", ".ts"})

IGNORED_DIR_NAMES: frozenset[str] = frozenset(
    {
        ".grab",
        ".trash",
        "$recycle.bin",
        "system volume information",
        "featurettes",
        "extras",
        "extra",
        "screens",
        "screenshots",
        "sample",
        "samples",
        "trailers",
        "trailer",
        "behind the scenes",
        "deleted scenes",
        "special features",
        "subtitles",
        "subs",
    }
)

IGNORED_FILENAME_SUBSTRINGS: tuple[str, ...] = (
    "_censored",
    ".profanity-muted",
    ".partial",
    ".tmp",
)

_SXXEXX_RE = re.compile(r"(?:^|[\s._\-\(\[])[Ss](\d{1,2})[Ee](\d{1,3})(?:[-Ee](\d{1,3}))?(?:$|[\s._\-\)\]])")
_X_EP_RE = re.compile(r"(?:^|[\s._\-\(\[])(\d{1,2})[xX](\d{1,3})(?:$|[\s._\-\)\]])")
_SEASON_DIR_RE = re.compile(r"(?:^|[\s._\-\(\[])(?:season|series)[\s._\-]*(\d{1,2})(?:$|[\s._\-\)\]])", re.IGNORECASE)
_YEAR_RE = re.compile(r"\((19\d{2}|20\d{2})\)")
_PACK_STRIP_RE = re.compile(
    r"(?:\s+season\s+\d+(?:\s*-\s*\d+)?|\s+s\d{1,2}(?:\s*-\s*s?\d{1,2})?(?:e\d{1,3})?|\s+\d{4}\s*-\s*\d{4}|\s*\(complete\b.*|\s*\[.*|\s*\((?:1080p|2160p|720p|480p|4k|bluray|web-dl|webrip|dsnp|x264|x265|hevc).*).*$",
    re.IGNORECASE,
)


def _slugify(text: str, max_len: int = 48) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9]+", "_", text.strip()).strip("_").lower()
    return (cleaned or "media")[:max_len]


def _path_key(path: str | Path) -> str:
    return os.path.normcase(str(Path(path).resolve()))


def _media_id(media_type: str, resolved_path: Path) -> str:
    digest = hashlib.sha1(_path_key(resolved_path).encode("utf-8")).hexdigest()[:12]
    prefix = "tv" if media_type == "tv" else "movie"
    return f"{prefix}_{digest}"


def clean_movie_title_and_year(name: str) -> tuple[str, str]:
    year_m = _YEAR_RE.search(name)
    year = year_m.group(1) if year_m else ""
    title = re.sub(r"\[[^\]]*\]", " ", name)
    title = re.sub(r"\((?:19\d{2}|20\d{2})\)", " ", title)
    title = re.sub(r"(?:1080p|2160p|720p|480p|4k|bluray|web-dl|webrip|x264|x265|hevc|yts(?:\.[a-z]+)?).*$", "", title, flags=re.IGNORECASE)
    title = re.sub(r"[._]+", " ", title)
    title = re.sub(r"\s+", " ", title).strip(" -_")
    return (title or name), year


def clean_series_title_and_year(folder_name: str) -> tuple[str, str]:
    raw = folder_name.strip()
    # Handle dot-separated single-episode release folders like 1923.S02E02.1080p.HEVC...
    ep_m = _SXXEXX_RE.search(raw)
    if ep_m and "." in raw[: ep_m.start() + 1] and " " not in raw[: ep_m.start() + 1]:
        prefix = raw[: ep_m.start()].replace(".", " ").strip(" -_")
        if prefix:
            return prefix, ""
    year_m = _YEAR_RE.search(raw)
    year = year_m.group(1) if year_m else ""
    base = _PACK_STRIP_RE.sub("", raw)
    base = re.sub(r"\[[^\]]*\]", " ", base)
    base = re.sub(r"\((?:19\d{2}|20\d{2})\)", " ", base)
    base = re.sub(r"\s+", " ", base).strip(" -_.")
    return (base or raw), year


def parse_season_episode(path: Path) -> tuple[int, int, str]:
    """Parse (season_number, episode_number, episode_title) from filename & parent folder."""
    stem = path.stem
    season_num: int | None = None
    episode_num = 0
    ep_title = ""

    m = _SXXEXX_RE.search(stem)
    if m:
        season_num = int(m.group(1))
        episode_num = int(m.group(2))
        after = stem[m.end() :].strip(" -_.")
        ep_title = after
    else:
        mx = _X_EP_RE.search(stem)
        if mx:
            season_num = int(mx.group(1))
            episode_num = int(mx.group(2))
            ep_title = stem[mx.end() :].strip(" -_.")

    if season_num is None:
        for part in reversed(path.parents):
            sm = _SEASON_DIR_RE.search(part.name)
            if sm:
                season_num = int(sm.group(1))
                break
            if part.name.strip().lower() == "specials":
                season_num = 0
                break
    if season_num is None:
        season_num = 1

    # Strip release tags from episode title
    if ep_title:
        ep_title = re.sub(r"\.CLEAN$", "", ep_title, flags=re.IGNORECASE)
        ep_title = re.sub(r"\s*\((?:1080p|2160p|720p|web-dl|bluray|hevc|x265|x264).*$", "", ep_title, flags=re.IGNORECASE)
        ep_title = re.sub(r"\b(?:1080p|2160p|720p|web-dl|webrip|bluray|hevc|x265|x264|aac|eac3).*$", "", ep_title, flags=re.IGNORECASE)
        ep_title = re.sub(r"[._]+", " ", ep_title) if " " not in ep_title else ep_title
        ep_title = re.sub(r"\s+", " ", ep_title).strip(" -_.")
    if not ep_title:
        ep_title = f"Episode {episode_num:02d}" if episode_num > 0 else stem
    return season_num, episode_num, ep_title


def per_item_cache_path(
    cache_root: Path,
    media_type: str,
    file_path: Path,
    *,
    series_title: str = "",
    season_number: int = 1,
) -> Path:
    """Return the dedicated, isolated per-movie or per-TV-episode SQLite cache path."""
    resolved = file_path.resolve()
    digest = hashlib.sha1(_path_key(resolved).encode("utf-8")).hexdigest()[:10]
    if media_type == "tv":
        s_slug = _slugify(series_title or resolved.parent.name, 40)
        ep_slug = _slugify(resolved.stem, 48)
        return (
            cache_root
            / "tv"
            / s_slug
            / f"Season_{int(season_number):02d}"
            / f"{ep_slug}_{digest}"
            / "safevision-v2-metadata.sqlite"
        )
    m_slug = _slugify(resolved.stem, 56)
    return cache_root / "movies" / f"{m_slug}_{digest}" / "safevision-v2-metadata.sqlite"


@dataclass
class LibraryFolder:
    id: str
    name: str
    media_type: str  # "movie" | "tv"
    path: str
    enabled: bool = True

    def resolved_path(self) -> Path:
        return Path(self.path).resolve()


@dataclass
class LibraryConfig:
    """Configurable SafeVision 2.0 library roots shared by Companion Player & Windows app."""

    folders: list[LibraryFolder] = field(
        default_factory=lambda: [
            LibraryFolder(
                id="default-movies",
                name="Movies",
                media_type="movie",
                path=str(DEFAULT_MOVIE_LIBRARY_PATH),
                enabled=True,
            ),
            LibraryFolder(
                id="default-tv",
                name="TV Shows",
                media_type="tv",
                path=str(DEFAULT_TV_LIBRARY_PATH),
                enabled=True,
            ),
        ]
    )
    cache_root: str = str(DEFAULT_METADATA_CACHE_ROOT)
    unattended_auto_processing_enabled: bool = False
    plex_base_url: str = "http://127.0.0.1:32400"

    def enabled_folders(self, media_type: str | None = None) -> list[LibraryFolder]:
        out = [f for f in self.folders if f.enabled]
        if media_type is not None:
            out = [f for f in out if f.media_type == media_type]
        return out

    def all_allowed_roots(self) -> list[Path]:
        roots: list[Path] = []
        seen: set[str] = set()
        for f in self.enabled_folders():
            p = Path(f.path)
            k = os.path.normcase(str(p))
            if k not in seen:
                seen.add(k)
                roots.append(p)
        return roots

    def add_folder(self, *, name: str, media_type: str, path: str) -> LibraryFolder:
        mtype = media_type.strip().lower()
        if mtype not in ("movie", "tv"):
            raise ValueError("media_type must be 'movie' or 'tv'")
        norm_new = os.path.normcase(str(Path(path)))
        for existing in self.folders:
            if os.path.normcase(str(Path(existing.path))) == norm_new and existing.media_type == mtype:
                existing.enabled = True
                if name.strip():
                    existing.name = name.strip()
                return existing
        fid = f"{mtype}-{hashlib.sha1(norm_new.encode('utf-8')).hexdigest()[:8]}"
        folder = LibraryFolder(id=fid, name=name.strip() or Path(path).name, media_type=mtype, path=str(Path(path)), enabled=True)
        self.folders.append(folder)
        return folder

    def save(self, path: str | Path = DEFAULT_LIBRARY_CONFIG_PATH) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
        return out

    @classmethod
    def load(cls, path: str | Path = DEFAULT_LIBRARY_CONFIG_PATH) -> "LibraryConfig":
        p = Path(path)
        if not p.is_file():
            return cls()
        data = json.loads(p.read_text(encoding="utf-8-sig"))
        folders = [LibraryFolder(**f) for f in data.get("folders", [])]
        cfg = cls(
            folders=folders or cls().folders,
            cache_root=str(data.get("cache_root", DEFAULT_METADATA_CACHE_ROOT)),
            unattended_auto_processing_enabled=bool(data.get("unattended_auto_processing_enabled", False)),
            plex_base_url=str(data.get("plex_base_url", "http://127.0.0.1:32400")),
        )
        return cfg


@dataclass
class CachedRunSummary:
    cache_db_path: str
    run_id: str
    source_path: str
    duration_seconds: float
    profanity_count: int
    blur_frame_count: int
    track_count: int
    status: str


@dataclass
class MovieItem:
    media_id: str
    media_type: str
    library_id: str
    title: str
    year: str
    file_path: str
    file_size_bytes: int
    cache_db_path: str
    analyzed: bool = False
    run_id: str | None = None
    duration_seconds: float | None = None
    profanity_count: int = 0
    blur_frame_count: int = 0
    content_rating: str = "Unknown"
    nudity_level: str = "Unknown"
    kometa_labels: list[str] = field(default_factory=list)
    plex_rating_key: str | None = None
    poster_thumb_path: str | None = None
    art_path: str | None = None


@dataclass
class TVEpisodeItem:
    media_id: str
    media_type: str
    library_id: str
    series_id: str
    series_title: str
    season_number: int
    episode_number: int
    episode_code: str
    title: str
    file_path: str
    file_size_bytes: int
    cache_db_path: str
    analyzed: bool = False
    run_id: str | None = None
    duration_seconds: float | None = None
    profanity_count: int = 0
    blur_frame_count: int = 0
    content_rating: str = "Unknown"
    nudity_level: str = "Unknown"
    kometa_labels: list[str] = field(default_factory=list)
    plex_rating_key: str | None = None
    thumb_path: str | None = None


@dataclass
class TVSeasonItem:
    season_number: int
    title: str
    poster_thumb_path: str | None = None
    episodes: list[TVEpisodeItem] = field(default_factory=list)


@dataclass
class TVSeriesItem:
    series_id: str
    library_id: str
    title: str
    year: str
    content_rating: str = "Unknown"
    nudity_level: str = "Unknown"
    kometa_labels: list[str] = field(default_factory=list)
    plex_rating_key: str | None = None
    poster_thumb_path: str | None = None
    art_path: str | None = None
    seasons: list[TVSeasonItem] = field(default_factory=list)

    @property
    def episode_count(self) -> int:
        return sum(len(s.episodes) for s in self.seasons)

    @property
    def analyzed_episode_count(self) -> int:
        return sum(1 for s in self.seasons for e in s.episodes if e.analyzed)


def inspect_cache_db_runs_readonly(db_path: Path) -> list[CachedRunSummary]:
    """Read COMPLETE analysis runs from an existing SQLite metadata cache in strict read-only mode."""
    if not db_path.is_file():
        return []
    out: list[CachedRunSummary] = []
    try:
        uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=2.0)
        conn.row_factory = sqlite3.Row
        try:
            rows = conn.execute(
                """
                SELECT r.run_id, r.status, m.source_path, m.duration_seconds,
                       (SELECT COUNT(*) FROM profanity_events p WHERE p.run_id = r.run_id) AS prof_cnt,
                       (SELECT COUNT(*) FROM frame_masks f WHERE f.run_id = r.run_id) AS mask_cnt,
                       (SELECT COUNT(*) FROM nudity_tracks t WHERE t.run_id = r.run_id) AS trk_cnt
                FROM analysis_runs r
                JOIN movies m ON m.source_fingerprint = r.source_fingerprint
                WHERE r.status = 'COMPLETE'
                ORDER BY r.completed_utc DESC
                """
            ).fetchall()
            for row in rows:
                out.append(
                    CachedRunSummary(
                        cache_db_path=str(db_path.resolve()),
                        run_id=str(row["run_id"]),
                        source_path=str(row["source_path"]),
                        duration_seconds=float(row["duration_seconds"] or 0.0),
                        profanity_count=int(row["prof_cnt"] or 0),
                        blur_frame_count=int(row["mask_cnt"] or 0),
                        track_count=int(row["trk_cnt"] or 0),
                        status=str(row["status"]),
                    )
                )
        finally:
            conn.close()
    except sqlite3.Error:
        return []
    return out


def _is_ignored_dir(name: str) -> bool:
    low = name.strip().lower()
    return low.startswith(".") or low in IGNORED_DIR_NAMES


def _is_video_file(name: str) -> bool:
    low = name.lower()
    ext = os.path.splitext(low)[1]
    if ext not in VIDEO_EXTENSIONS:
        return False
    return not any(sub in low for sub in IGNORED_FILENAME_SUBSTRINGS)


def _walk_videos_readonly(root: Path, max_depth: int = 4) -> list[tuple[Path, int]]:
    """Fast read-only os.scandir traversal skipping hidden/extras directories."""
    results: list[tuple[Path, int]] = []
    if not root.exists() or not root.is_dir():
        return results

    def _scan(cur: Path, depth: int) -> None:
        if depth > max_depth:
            return
        try:
            with os.scandir(cur) as it:
                entries = list(it)
        except OSError:
            return
        entries.sort(key=lambda e: e.name.lower())
        for entry in entries:
            try:
                if entry.is_dir(follow_symlinks=False):
                    if _is_ignored_dir(entry.name):
                        continue
                    _scan(Path(entry.path), depth + 1)
                elif entry.is_file(follow_symlinks=False):
                    if _is_video_file(entry.name):
                        st = entry.stat(follow_symlinks=False)
                        results.append((Path(entry.path), int(st.st_size)))
            except OSError:
                continue

    _scan(root, 0)
    return results


def query_plex_libraries_readonly(
    plex_base_url: str,
    plex_token: str,
    timeout_sec: float = 8.0,
) -> dict[str, Any]:
    """Read-only official Plex REST API query for BOTH Movies and TV Shows (artwork, ratings, Kometa labels)."""
    base = plex_base_url.rstrip("/")
    headers = {"X-Plex-Token": plex_token, "Accept": "application/xml"}

    def _get_xml(url: str) -> ET.Element:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            return ET.fromstring(resp.read())

    sections_xml = _get_xml(f"{base}/library/sections")
    movies_by_path: dict[str, dict[str, Any]] = {}
    series_by_key: dict[str, dict[str, Any]] = {}
    series_by_norm_title: dict[str, dict[str, Any]] = {}
    episodes_by_path: dict[str, dict[str, Any]] = {}
    sections_summary: list[dict[str, Any]] = []

    def _fetch_section_labels_by_rating_key(
        sec_key: str, *, item_type: int | None = None
    ) -> dict[str, list[str]]:
        """Query Plex's /label endpoint because /all omits <Label> XML tags in bulk responses."""
        labels_by_key: dict[str, list[str]] = {}
        try:
            lbl_url = f"{base}/library/sections/{sec_key}/label"
            if item_type is not None:
                lbl_url += f"?type={item_type}"
            lbl_root = _get_xml(lbl_url)
        except Exception:
            return labels_by_key
        for lbl_dir in lbl_root.findall(".//Directory"):
            lbl_id = lbl_dir.attrib.get("key", "").strip()
            lbl_title = lbl_dir.attrib.get("title", "").strip()
            if not lbl_id or not lbl_title:
                continue
            low_lbl = lbl_title.lower()
            if not any(tok in low_lbl for tok in ("nudity", "profanity", "language", "sex", "csm", "scan", "safevision")):
                continue
            try:
                q_url = f"{base}/library/sections/{sec_key}/all?label={lbl_id}"
                if item_type is not None:
                    q_url += f"&type={item_type}"
                items_root = _get_xml(q_url)
            except Exception:
                continue
            for node in list(items_root.findall(".//Video")) + list(items_root.findall(".//Directory")):
                rk = node.attrib.get("ratingKey", "")
                if rk:
                    bucket = labels_by_key.setdefault(rk, [])
                    if lbl_title not in bucket:
                        bucket.append(lbl_title)
        return labels_by_key

    for directory in sections_xml.findall(".//Directory"):
        sec_type = directory.attrib.get("type", "")
        sec_key = directory.attrib.get("key", "")
        sec_title = directory.attrib.get("title", "")
        if not sec_key or sec_type not in ("movie", "show"):
            continue
        sections_summary.append({"key": sec_key, "title": sec_title, "type": sec_type})

        if sec_type == "movie":
            label_map = _fetch_section_labels_by_rating_key(sec_key)
            sroot = _get_xml(f"{base}/library/sections/{sec_key}/all")
            for video in sroot.findall(".//Video"):
                rkey = video.attrib.get("ratingKey", "")
                inline_labels = [el.attrib.get("tag", "") for el in video.findall("./Label") if el.attrib.get("tag")]
                queried_labels = label_map.get(rkey, [])
                collections = [el.attrib.get("tag", "") for el in video.findall("./Collection") if el.attrib.get("tag")]
                merged_labels = list(dict.fromkeys(inline_labels + queried_labels + collections))
                meta = {
                    "rating_key": rkey or None,
                    "title": video.attrib.get("title", ""),
                    "year": video.attrib.get("year", ""),
                    "content_rating": video.attrib.get("contentRating", "Unknown"),
                    "thumb": video.attrib.get("thumb"),
                    "art": video.attrib.get("art"),
                    "kometa_labels": merged_labels,
                }
                for part in video.findall(".//Part"):
                    fp = part.attrib.get("file")
                    if fp:
                        movies_by_path[os.path.normcase(fp)] = meta

        elif sec_type == "show":
            show_label_map = _fetch_section_labels_by_rating_key(sec_key)
            ep_label_map = _fetch_section_labels_by_rating_key(sec_key, item_type=4)
            shows_xml = _get_xml(f"{base}/library/sections/{sec_key}/all")
            for show in shows_xml.findall(".//Directory"):
                rkey = show.attrib.get("ratingKey", "")
                title = show.attrib.get("title", "")
                inline_labels = [el.attrib.get("tag", "") for el in show.findall("./Label") if el.attrib.get("tag")]
                queried_labels = show_label_map.get(rkey, [])
                collections = [el.attrib.get("tag", "") for el in show.findall("./Collection") if el.attrib.get("tag")]
                merged_show_labels = list(dict.fromkeys(inline_labels + queried_labels + collections))
                smeta = {
                    "rating_key": rkey,
                    "title": title,
                    "year": show.attrib.get("year", ""),
                    "content_rating": show.attrib.get("contentRating", "Unknown"),
                    "thumb": show.attrib.get("thumb"),
                    "art": show.attrib.get("art"),
                    "kometa_labels": merged_show_labels,
                }
                if rkey:
                    series_by_key[rkey] = smeta
                if title:
                    series_by_norm_title[re.sub(r"[^a-z0-9]+", "", title.lower())] = smeta

            # Single batch query for all episodes in this TV section (type=4)
            eps_xml = _get_xml(f"{base}/library/sections/{sec_key}/all?type=4")
            for ep in eps_xml.findall(".//Video"):
                ep_rkey = ep.attrib.get("ratingKey", "")
                gp_key = ep.attrib.get("grandparentRatingKey", "")
                parent_show = series_by_key.get(gp_key, {})
                inline_ep_labels = [el.attrib.get("tag", "") for el in ep.findall("./Label") if el.attrib.get("tag")]
                queried_ep_labels = ep_label_map.get(ep_rkey, [])
                merged_labels = list(
                    dict.fromkeys(inline_ep_labels + queried_ep_labels + list(parent_show.get("kometa_labels", [])))
                )
                emeta = {
                    "rating_key": ep_rkey or None,
                    "series_rating_key": gp_key or None,
                    "series_title": ep.attrib.get("grandparentTitle") or parent_show.get("title", ""),
                    "season_number": int(ep.attrib.get("parentIndex") or 1),
                    "episode_number": int(ep.attrib.get("index") or 0),
                    "title": ep.attrib.get("title", ""),
                    "content_rating": ep.attrib.get("contentRating") or parent_show.get("content_rating", "Unknown"),
                    "thumb": ep.attrib.get("thumb"),
                    "series_thumb": ep.attrib.get("grandparentThumb") or parent_show.get("thumb"),
                    "series_art": ep.attrib.get("grandparentArt") or parent_show.get("art"),
                    "season_thumb": ep.attrib.get("parentThumb"),
                    "kometa_labels": merged_labels,
                }
                for part in ep.findall(".//Part"):
                    fp = part.attrib.get("file")
                    if fp:
                        episodes_by_path[os.path.normcase(fp)] = emeta

    return {
        "sections": sections_summary,
        "movies_by_path": movies_by_path,
        "series_by_norm_title": series_by_norm_title,
        "episodes_by_path": episodes_by_path,
    }


class MediaCatalog:
    """Unified read-only Movies + TV Shows catalog with per-item SQLite caches and optional Plex enrichment."""

    def __init__(
        self,
        library_config: LibraryConfig,
        *,
        extra_cache_dbs: Sequence[Path] = (),
        plex_token: str | None = None,
    ) -> None:
        self.library_config = library_config
        self.extra_cache_dbs = [Path(p) for p in extra_cache_dbs if p]
        self.plex_token = plex_token
        self.movies: list[MovieItem] = []
        self.series: list[TVSeriesItem] = []
        self._items_by_id: dict[str, MovieItem | TVEpisodeItem] = {}
        self._series_by_id: dict[str, TVSeriesItem] = {}
        self.plex_sections: list[dict[str, Any]] = []
        self.plex_connected: bool = False
        self.plex_error: str | None = None

    def _index_existing_caches(self) -> dict[str, CachedRunSummary]:
        """Index COMPLETE SQLite caches from extra_cache_dbs and cache_root (strictly read-only)."""
        by_path: dict[str, CachedRunSummary] = {}
        candidate_dbs: list[Path] = list(self.extra_cache_dbs)
        cache_root = Path(self.library_config.cache_root)
        if cache_root.is_dir():
            for db_file in cache_root.rglob("*.sqlite"):
                candidate_dbs.append(db_file)
        seen_dbs: set[str] = set()
        for db in candidate_dbs:
            if not db.is_file():
                continue
            k = _path_key(db)
            if k in seen_dbs:
                continue
            seen_dbs.add(k)
            for run in inspect_cache_db_runs_readonly(db):
                if not run.source_path:
                    continue
                pk = os.path.normcase(run.source_path)
                if pk not in by_path:
                    by_path[pk] = run
        return by_path

    def refresh(self, *, query_plex: bool = True) -> dict[str, Any]:
        cached_by_path = self._index_existing_caches()
        cache_root = Path(self.library_config.cache_root)

        plex_data: dict[str, Any] = {
            "sections": [],
            "movies_by_path": {},
            "series_by_norm_title": {},
            "episodes_by_path": {},
        }
        self.plex_connected = False
        self.plex_error = None
        if query_plex and self.plex_token and self.library_config.plex_base_url:
            try:
                plex_data = query_plex_libraries_readonly(
                    self.library_config.plex_base_url, self.plex_token
                )
                self.plex_connected = True
                self.plex_sections = plex_data["sections"]
            except Exception as exc:
                self.plex_error = f"{type(exc).__name__}: {exc}"

        movies_out: list[MovieItem] = []
        items_by_id: dict[str, MovieItem | TVEpisodeItem] = {}

        # 1. Discover Movies across all enabled movie library roots
        for folder in self.library_config.enabled_folders("movie"):
            root = Path(folder.path)
            if not root.is_dir():
                continue
            for vpath, fsize in _walk_videos_readonly(root, max_depth=3):
                resolved = vpath.resolve()
                pkey = _path_key(resolved)
                mid = _media_id("movie", resolved)
                # Prefer parent folder name when movie sits in its own folder under D:\Movies
                rel_parts = resolved.relative_to(root.resolve()).parts
                raw_name = rel_parts[0] if len(rel_parts) >= 2 else resolved.stem
                title, year = clean_movie_title_and_year(raw_name)
                default_cache = per_item_cache_path(cache_root, "movie", resolved)
                cached = cached_by_path.get(pkey)
                pmeta = plex_data["movies_by_path"].get(pkey, {})

                kometa_labels = list(pmeta.get("kometa_labels") or [])
                from .auto_analyzer import extract_nudity_from_kometa_labels

                item = MovieItem(
                    media_id=mid,
                    media_type="movie",
                    library_id=folder.id,
                    title=str(pmeta.get("title") or title),
                    year=str(pmeta.get("year") or year),
                    file_path=str(resolved),
                    file_size_bytes=fsize,
                    cache_db_path=cached.cache_db_path if cached else str(default_cache),
                    analyzed=cached is not None,
                    run_id=cached.run_id if cached else None,
                    duration_seconds=cached.duration_seconds if cached else None,
                    profanity_count=cached.profanity_count if cached else 0,
                    blur_frame_count=cached.blur_frame_count if cached else 0,
                    content_rating=str(pmeta.get("content_rating") or "Unknown"),
                    nudity_level=extract_nudity_from_kometa_labels(kometa_labels),
                    kometa_labels=kometa_labels,
                    plex_rating_key=pmeta.get("rating_key"),
                    poster_thumb_path=pmeta.get("thumb"),
                    art_path=pmeta.get("art"),
                )
                movies_out.append(item)
                items_by_id[mid] = item

        movies_out.sort(key=lambda m: (not m.analyzed, m.title.lower(), m.year))

        # 2. Discover TV Shows across all enabled tv library roots (Series -> Season -> Episode)
        series_map: dict[str, TVSeriesItem] = {}
        seasons_map: dict[tuple[str, int], TVSeasonItem] = {}

        for folder in self.library_config.enabled_folders("tv"):
            root = Path(folder.path)
            if not root.is_dir():
                continue
            root_resolved = root.resolve()
            for vpath, fsize in _walk_videos_readonly(root, max_depth=4):
                resolved = vpath.resolve()
                pkey = _path_key(resolved)
                rel_parts = resolved.relative_to(root_resolved).parts
                top_name = rel_parts[0] if rel_parts else resolved.parent.name
                raw_series_title, series_year = clean_series_title_and_year(top_name)
                season_num, ep_num, ep_title = parse_season_episode(resolved)

                pmeta = plex_data["episodes_by_path"].get(pkey, {})
                series_title = str(pmeta.get("series_title") or raw_series_title)
                if pmeta.get("season_number") is not None:
                    season_num = int(pmeta["season_number"])
                if pmeta.get("episode_number"):
                    ep_num = int(pmeta["episode_number"])
                if pmeta.get("title"):
                    ep_title = str(pmeta["title"])

                norm_series_key = re.sub(r"[^a-z0-9]+", "", series_title.lower()) or _slugify(series_title)
                series_id = f"series_{hashlib.sha1(norm_series_key.encode('utf-8')).hexdigest()[:10]}"
                smeta = plex_data["series_by_norm_title"].get(norm_series_key, {})

                if series_id not in series_map:
                    series_map[series_id] = TVSeriesItem(
                        series_id=series_id,
                        library_id=folder.id,
                        title=str(smeta.get("title") or series_title),
                        year=str(smeta.get("year") or series_year),
                        content_rating=str(smeta.get("content_rating") or pmeta.get("content_rating") or "Unknown"),
                        kometa_labels=list(smeta.get("kometa_labels") or []),
                        plex_rating_key=smeta.get("rating_key") or pmeta.get("series_rating_key"),
                        poster_thumb_path=smeta.get("thumb") or pmeta.get("series_thumb"),
                        art_path=smeta.get("art") or pmeta.get("series_art"),
                    )
                ser_obj = series_map[series_id]
                if not ser_obj.poster_thumb_path and pmeta.get("series_thumb"):
                    ser_obj.poster_thumb_path = pmeta["series_thumb"]
                if not ser_obj.year and series_year:
                    ser_obj.year = series_year

                sk = (series_id, season_num)
                if sk not in seasons_map:
                    seasons_map[sk] = TVSeasonItem(
                        season_number=season_num,
                        title="Specials" if season_num == 0 else f"Season {season_num}",
                        poster_thumb_path=pmeta.get("season_thumb"),
                    )
                season_obj = seasons_map[sk]
                if not season_obj.poster_thumb_path and pmeta.get("season_thumb"):
                    season_obj.poster_thumb_path = pmeta["season_thumb"]

                ep_id = _media_id("tv", resolved)
                ep_code = f"S{season_num:02d}E{ep_num:02d}" if ep_num > 0 else f"S{season_num:02d}"
                default_cache = per_item_cache_path(
                    cache_root,
                    "tv",
                    resolved,
                    series_title=ser_obj.title,
                    season_number=season_num,
                )
                cached = cached_by_path.get(pkey)

                ep_kometa_labels = list(pmeta.get("kometa_labels") or ser_obj.kometa_labels or [])
                from .auto_analyzer import extract_nudity_from_kometa_labels

                ep_item = TVEpisodeItem(
                    media_id=ep_id,
                    media_type="tv",
                    library_id=folder.id,
                    series_id=series_id,
                    series_title=ser_obj.title,
                    season_number=season_num,
                    episode_number=ep_num,
                    episode_code=ep_code,
                    title=ep_title,
                    file_path=str(resolved),
                    file_size_bytes=fsize,
                    cache_db_path=cached.cache_db_path if cached else str(default_cache),
                    analyzed=cached is not None,
                    run_id=cached.run_id if cached else None,
                    duration_seconds=cached.duration_seconds if cached else None,
                    profanity_count=cached.profanity_count if cached else 0,
                    blur_frame_count=cached.blur_frame_count if cached else 0,
                    content_rating=str(pmeta.get("content_rating") or ser_obj.content_rating or "Unknown"),
                    nudity_level=extract_nudity_from_kometa_labels(ep_kometa_labels),
                    kometa_labels=ep_kometa_labels,
                    plex_rating_key=pmeta.get("rating_key"),
                    thumb_path=pmeta.get("thumb"),
                )
                season_obj.episodes.append(ep_item)
                items_by_id[ep_id] = ep_item

        # Attach sorted seasons & sorted episodes to each series
        for (sid, _), season_obj in seasons_map.items():
            season_obj.episodes.sort(key=lambda e: (e.episode_number, e.title.lower(), e.file_path.lower()))
            series_map[sid].seasons.append(season_obj)
        for ser in series_map.values():
            ser.seasons.sort(key=lambda s: s.season_number)

        series_out = sorted(
            series_map.values(),
            key=lambda s: (s.analyzed_episode_count == 0, s.title.lower()),
        )

        self.movies = movies_out
        self.series = series_out
        self._items_by_id = items_by_id
        self._series_by_id = series_map
        return self.summary()

    def summary(self) -> dict[str, Any]:
        total_eps = sum(s.episode_count for s in self.series)
        analyzed_movies = sum(1 for m in self.movies if m.analyzed)
        analyzed_eps = sum(s.analyzed_episode_count for s in self.series)
        return {
            "movies_count": len(self.movies),
            "analyzed_movies_count": analyzed_movies,
            "tv_series_count": len(self.series),
            "tv_episodes_count": total_eps,
            "analyzed_tv_episodes_count": analyzed_eps,
            "plex_connected": self.plex_connected,
            "plex_sections": self.plex_sections,
            "plex_error": self.plex_error,
            "unattended_auto_processing_enabled": self.library_config.unattended_auto_processing_enabled,
        }

    def get_item(self, media_id: str) -> MovieItem | TVEpisodeItem | None:
        return self._items_by_id.get(media_id)

    def get_series(self, series_id: str) -> TVSeriesItem | None:
        return self._series_by_id.get(series_id)

    def search(self, query: str, *, media_type: str = "all", limit: int = 100) -> dict[str, Any]:
        q = query.strip().lower()
        tokens = [t for t in re.split(r"\s+", q) if t]

        def _matches(haystack: str) -> bool:
            if not tokens:
                return True
            low = haystack.lower()
            return all(tok in low for tok in tokens)

        matched_movies: list[dict[str, Any]] = []
        matched_series: list[dict[str, Any]] = []
        matched_episodes: list[dict[str, Any]] = []

        if media_type in ("all", "movie"):
            for m in self.movies:
                hay = f"{m.title} {m.year} {m.content_rating} {' '.join(m.kometa_labels)} {Path(m.file_path).name}"
                if _matches(hay):
                    matched_movies.append(asdict(m))
                    if len(matched_movies) >= limit:
                        break

        if media_type in ("all", "tv"):
            for s in self.series:
                s_hay = f"{s.title} {s.year} {s.content_rating} {' '.join(s.kometa_labels)}"
                series_hit = _matches(s_hay)
                ep_hits_here: list[dict[str, Any]] = []
                for season in s.seasons:
                    for ep in season.episodes:
                        e_hay = f"{s.title} {ep.episode_code} season {ep.season_number} {ep.title} {ep.content_rating} {' '.join(ep.kometa_labels)} {Path(ep.file_path).name}"
                        if _matches(e_hay):
                            ep_hits_here.append(asdict(ep))
                if series_hit or ep_hits_here:
                    if len(matched_series) < limit:
                        matched_series.append(
                            {
                                "series_id": s.series_id,
                                "library_id": s.library_id,
                                "title": s.title,
                                "year": s.year,
                                "content_rating": s.content_rating,
                                "kometa_labels": s.kometa_labels,
                                "poster_thumb_path": s.poster_thumb_path,
                                "art_path": s.art_path,
                                "season_count": len(s.seasons),
                                "episode_count": s.episode_count,
                                "analyzed_episode_count": s.analyzed_episode_count,
                            }
                        )
                    if tokens:
                        for eh in ep_hits_here:
                            if len(matched_episodes) < limit:
                                matched_episodes.append(eh)

        return {
            "query": query,
            "media_type": media_type,
            "movies": matched_movies,
            "tv_series": matched_series,
            "tv_episodes": matched_episodes,
        }
