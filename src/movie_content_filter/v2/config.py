"""SafeVision portable configuration loader.

Resolves all paths relative to the repository root (zero hardcoded drive letters) and loads
user settings from ``safevision.config.json`` (or ``SAFEVISION_CONFIG``) plus ``.env`` secrets.
Supports three library modes:
  - ``folder``:      Plain local movie/TV folders (no Plex or Kometa required)
  - ``plex``:        Plex server integration (metadata sync + post-deploy refresh)
  - ``plex+kometa``: Runs Kometa first to refresh Plex nudity labels, then processes via Plex
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "safevision.config.json"
LEGACY_LIBRARIES_CONFIG = PROJECT_ROOT / "config" / "safevision-v2-libraries.json"


def load_dotenv_into_environ(env_path: Path | None = None) -> dict[str, str]:
    """Minimal zero-dependency .env loader (does not overwrite already-set env vars)."""
    path = env_path or (PROJECT_ROOT / ".env")
    loaded: dict[str, str] = {}
    if not path.is_file():
        return loaded
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        key = k.strip()
        val = v.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val
            loaded[key] = val
    return loaded


@dataclass(frozen=True)
class LibraryPathsConfig:
    movies_dir: Path | None = None
    movies_backup_dir: Path | None = None
    tv_dir: Path | None = None
    tv_backup_dir: Path | None = None
    temp_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "tmp")
    cache_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "cache" / "v2-metadata")
    reports_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "reports" / "v2-full-library")
    models_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "models")


@dataclass(frozen=True)
class PlexIntegrationConfig:
    url: str = "http://127.0.0.1:32400"
    token: str = ""
    movies_section: str = "Movies"
    tv_section: str = "TV Shows"
    pause_for_playback: bool = False


@dataclass(frozen=True)
class KometaConfig:
    enabled: bool = False
    kometa_dir: Path | None = None
    config_file: str = "config/config.yml"
    python_exe: str = "python"


@dataclass(frozen=True)
class SafeVisionConfig:
    library_mode: str = "folder"  # "folder" | "plex" | "plex+kometa"
    paths: LibraryPathsConfig = field(default_factory=LibraryPathsConfig)
    plex: PlexIntegrationConfig = field(default_factory=PlexIntegrationConfig)
    kometa: KometaConfig = field(default_factory=KometaConfig)
    default_run_profanity: bool = True
    default_run_nudity_blur: bool = True

    @property
    def trt_dir(self) -> Path:
        return self.paths.models_dir / "trt"

    @property
    def erax_trt_engine(self) -> Path:
        return self.trt_dir / "erax_nsfw_yolo11m_fp16_s512_b32.engine"

    @property
    def yolo26_trt_engine(self) -> Path:
        return self.trt_dir / "yolo26s-nsfw_v2_fp16_s640_b32.engine"

    @property
    def nudenet_640m_trt_engine(self) -> Path:
        return self.trt_dir / "nudenet_640m_fp16_s640_b32.engine"


def _opt_path(val: Any) -> Path | None:
    if not val:
        return None
    p = Path(str(val))
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def load_safevision_config(config_path: str | Path | None = None) -> SafeVisionConfig:
    """Load SafeVisionConfig from safevision.config.json (falling back cleanly to legacy config or defaults)."""
    load_dotenv_into_environ()

    env_cfg = os.environ.get("SAFEVISION_CONFIG", "").strip()
    cfg_file = Path(config_path) if config_path else (Path(env_cfg) if env_cfg else DEFAULT_CONFIG_PATH)

    raw: dict[str, Any] = {}
    if cfg_file.is_file():
        raw = json.loads(cfg_file.read_text(encoding="utf-8"))
    elif LEGACY_LIBRARIES_CONFIG.is_file():
        leg = json.loads(LEGACY_LIBRARIES_CONFIG.read_text(encoding="utf-8"))
        raw = {
            "library_mode": "plex+kometa",
            "paths": {
                "movies_dir": leg.get("movies_library_root"),
                "movies_backup_dir": leg.get("movies_backup_root"),
                "tv_dir": leg.get("tv_library_root"),
                "tv_backup_dir": leg.get("tv_backup_root"),
                "temp_dir": leg.get("temp_root") or str(PROJECT_ROOT / "tmp"),
            },
            "plex": {
                "url": leg.get("plex_base_url", "http://127.0.0.1:32400"),
                "movies_section": leg.get("plex_movies_section", "Movies"),
                "tv_section": leg.get("plex_tv_section", "TV Shows"),
            },
        }

    p_raw = raw.get("paths") or {}
    paths = LibraryPathsConfig(
        movies_dir=_opt_path(p_raw.get("movies_dir")),
        movies_backup_dir=_opt_path(p_raw.get("movies_backup_dir")),
        tv_dir=_opt_path(p_raw.get("tv_dir")),
        tv_backup_dir=_opt_path(p_raw.get("tv_backup_dir")),
        temp_dir=_opt_path(p_raw.get("temp_dir")) or (PROJECT_ROOT / "tmp"),
        cache_dir=_opt_path(p_raw.get("cache_dir")) or (PROJECT_ROOT / "cache" / "v2-metadata"),
        reports_dir=_opt_path(p_raw.get("reports_dir")) or (PROJECT_ROOT / "reports" / "v2-full-library"),
        models_dir=_opt_path(p_raw.get("models_dir")) or (PROJECT_ROOT / "models"),
    )

    px_raw = raw.get("plex") or {}
    env_pause = os.environ.get("SAFEVISION_PAUSE_FOR_PLEX", "").strip().lower() in ("1", "true", "yes")
    plex = PlexIntegrationConfig(
        url=os.environ.get("SAFEVISION_PLEX_URL") or str(px_raw.get("url") or "http://127.0.0.1:32400"),
        token=os.environ.get("SAFEVISION_PLEX_TOKEN") or str(px_raw.get("token") or ""),
        movies_section=str(px_raw.get("movies_section") or "Movies"),
        tv_section=str(px_raw.get("tv_section") or "TV Shows"),
        pause_for_playback=bool(px_raw.get("pause_for_playback", False)) or env_pause,
    )

    k_raw = raw.get("kometa") or {}
    mode = str(raw.get("library_mode") or "folder").strip().lower()
    if mode not in ("folder", "plex", "plex+kometa"):
        mode = "folder"
    kometa = KometaConfig(
        enabled=bool(k_raw.get("enabled", mode == "plex+kometa")),
        kometa_dir=_opt_path(k_raw.get("kometa_dir")),
        config_file=str(k_raw.get("config_file") or "config/config.yml"),
        python_exe=str(k_raw.get("python_exe") or "python"),
    )

    return SafeVisionConfig(
        library_mode=mode,
        paths=paths,
        plex=plex,
        kometa=kometa,
        default_run_profanity=bool(raw.get("default_run_profanity", True)),
        default_run_nudity_blur=bool(raw.get("default_run_nudity_blur", True)),
    )
