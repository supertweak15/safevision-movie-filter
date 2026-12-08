"""Unit tests for SafeVision 2.3 portable config loader and cross-platform CLI."""

from __future__ import annotations

import json
import os
from pathlib import Path

from movie_content_filter.v2 import cli
from movie_content_filter.v2.config import load_dotenv_into_environ, load_safevision_config


def test_portable_config_loads_folder_mode_and_relative_paths(tmp_path: Path, monkeypatch) -> None:
    cfg_file = tmp_path / "safevision.config.json"
    cfg_file.write_text(
        json.dumps(
            {
                "library_mode": "folder",
                "paths": {
                    "movies_dir": str(tmp_path / "Movies"),
                    "movies_backup_dir": str(tmp_path / "Backups"),
                    "temp_dir": str(tmp_path / "Temp"),
                },
                "plex": {"url": "http://127.0.0.1:32400", "pause_for_playback": False},
                "kometa": {"enabled": False},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.delenv("SAFEVISION_PLEX_TOKEN", raising=False)
    monkeypatch.delenv("SAFEVISION_PAUSE_FOR_PLEX", raising=False)

    cfg = load_safevision_config(cfg_file)
    assert cfg.library_mode == "folder"
    assert cfg.paths.movies_dir == tmp_path / "Movies"
    assert cfg.paths.movies_backup_dir == tmp_path / "Backups"
    assert cfg.kometa.enabled is False
    assert cfg.plex.pause_for_playback is False
    assert cfg.nudenet_640m_trt_engine.name == "nudenet_640m_fp16_s640_b32.engine"


def test_dotenv_loader_respects_existing_env(tmp_path: Path, monkeypatch) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("SAFEVISION_TEST_A=from_file\nSAFEVISION_TEST_B=from_file\n", encoding="utf-8")
    monkeypatch.delenv("SAFEVISION_TEST_A", raising=False)
    monkeypatch.setenv("SAFEVISION_TEST_B", "already_set")

    loaded = load_dotenv_into_environ(env_file)
    assert loaded == {"SAFEVISION_TEST_A": "from_file"}
    assert os.environ["SAFEVISION_TEST_A"] == "from_file"
    assert os.environ["SAFEVISION_TEST_B"] == "already_set"


def test_cli_status_reads_telemetry_json(tmp_path: Path, capsys) -> None:
    rep_dir = tmp_path / "reports"
    rep_dir.mkdir(parents=True)
    (rep_dir / "dashboard-telemetry.json").write_text(
        json.dumps(
            {
                "state": "RUNNING",
                "stage": "Stage 3/5",
                "current_item": "Test Movie",
                "current_item_percent": 42.5,
                "newly_completed_items": 3,
                "already_deployed_items": 10,
                "remaining_items": 7,
                "failed_items": 0,
                "latest_action": "Scanning chunks",
            }
        ),
        encoding="utf-8",
    )
    cfg_file = tmp_path / "safevision.config.json"
    cfg_file.write_text(json.dumps({"library_mode": "folder", "paths": {"reports_dir": str(rep_dir)}}), encoding="utf-8")

    rc = cli.main(["--config", str(cfg_file), "status"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Test Movie" in out
    assert "42.5%" in out
