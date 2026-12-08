"""Unit tests for SafeVision 2.0 14-step atomic deployment, backup conflict protection, and Plex title formatting."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from movie_content_filter.v2.cache import compute_fast_file_fingerprint
from movie_content_filter.v2.library_deployer import (
    BackupConflictError,
    compute_sha256_file,
    deploy_edited_item,
    format_plex_edited_title,
    resolve_backup_destination,
)


def test_format_plex_edited_title_movies_and_tv() -> None:
    assert format_plex_edited_title(media_type="movie", title="Mulholland Drive", year="2001") == "Mulholland Drive (2001) [SafeVision Edited]"
    assert format_plex_edited_title(media_type="movie", title="American Pie 2 (2001)", year="2001") == "American Pie 2 (2001) [SafeVision Edited]"
    assert format_plex_edited_title(media_type="movie", title="American Pie 2 (2001) [SafeVision Edited]", year="2001") == "American Pie 2 (2001) [SafeVision Edited]"
    assert format_plex_edited_title(media_type="tv", title="Pilot", year="2008") == "Pilot [SafeVision Edited]"
    assert format_plex_edited_title(media_type="tv", title="Pilot [SafeVision Edited]", year="2008") == "Pilot [SafeVision Edited]"


def test_deploy_preserves_original_backup_never_overwrites_and_replaces_atomically(tmp_path: Path) -> None:
    movie_root = tmp_path / "Movies"
    backup_root = tmp_path / "Unedited Movies"
    tv_root = tmp_path / "TV SHOWS"
    tv_backup = tmp_path / "Unedited TV Shows"

    m_dir = movie_root / "Test Movie (2020)"
    m_dir.mkdir(parents=True)
    orig = m_dir / "Test.Movie.2020.mp4"
    orig_bytes = b"ORIGINAL_MOVIE_BYTES_" * 6000
    orig.write_bytes(orig_bytes)

    rendered = tmp_path / "render_tmp" / "Test.Movie.2020.mp4"
    rendered.parent.mkdir(parents=True)
    edited_bytes = b"EDITED_SAFEVISION_BYTES_" * 6000
    rendered.write_bytes(edited_bytes)

    fp, sz = compute_fast_file_fingerprint(orig)
    orig_sha = compute_sha256_file(orig)
    edited_sha = compute_sha256_file(rendered)
    journal = tmp_path / "deploy.jsonl"

    fake_val = {
        "valid": True,
        "original_duration": 6000.0,
        "edited_duration": 6000.1,
        "duration_diff_sec": 0.1,
        "width": 1920,
        "height": 1080,
        "audio_streams": 1,
        "subtitle_streams": 0,
        "edited_size_bytes": len(edited_bytes),
        "spot_checks_passed": [0.0],
    }

    with patch("movie_content_filter.v2.library_deployer.validate_edited_media", return_value=fake_val), patch(
        "movie_content_filter.v2.library_deployer.ffprobe_media", return_value={"video": {"width": 1920, "height": 1080}}
    ), patch("movie_content_filter.v2.library_deployer.MIN_FREE_DISK_BYTES", 1024):
        rec = deploy_edited_item(
            original_path=orig,
            rendered_edited_path=rendered,
            expected_source_fingerprint=fp,
            expected_source_size=sz,
            media_type="movie",
            plex_base_url="",
            plex_token="",
            plex_rating_key=None,
            title="Test Movie",
            year="2020",
            movie_root=movie_root,
            tv_root=tv_root,
            movie_backup_root=backup_root,
            tv_backup_root=tv_backup,
            deployment_journal_path=journal,
            update_plex=False,
        )

    expected_backup = resolve_backup_destination(
        orig, media_type="movie", movie_root=movie_root, movie_backup_root=backup_root
    )
    expected_censored = m_dir / "Test.Movie.2020_censored.mp4"
    assert expected_backup.is_file()
    assert compute_sha256_file(expected_backup) == orig_sha
    assert not orig.exists()
    assert expected_censored.is_file()
    assert compute_sha256_file(expected_censored) == edited_sha
    assert not rendered.exists()
    # ONLY the single validated _censored file remains in the Plex library folder
    assert [p.name for p in m_dir.iterdir()] == ["Test.Movie.2020_censored.mp4"]
    assert rec["backup_status"] == "CREATED_AND_VERIFIED"
    assert rec["deployed_library_path"] == str(expected_censored.resolve())
    assert journal.is_file()

    # Now verify BackupConflictError prevents EVER overwriting a conflicting backup!
    # Re-create a different file at orig path to simulate a backup conflict
    orig.write_bytes(b"DIFFERENT_ORIGINAL_BYTES_" * 6000)
    rendered2 = tmp_path / "render_tmp" / "Test.Movie.2020_v2.mp4"
    rendered2.write_bytes(b"ANOTHER_EDIT_" * 6000)
    fp2, sz2 = compute_fast_file_fingerprint(orig)
    with patch("movie_content_filter.v2.library_deployer.validate_edited_media", return_value=fake_val), patch(
        "movie_content_filter.v2.library_deployer.MIN_FREE_DISK_BYTES", 1024
    ):
        with pytest.raises(BackupConflictError):
            deploy_edited_item(
                original_path=orig,
                rendered_edited_path=rendered2,
                expected_source_fingerprint=fp2,
                expected_source_size=sz2,
                media_type="movie",
                plex_base_url="",
                plex_token="",
                plex_rating_key=None,
                title="Test Movie",
                year="2020",
                movie_root=movie_root,
                tv_root=tv_root,
                movie_backup_root=backup_root,
                tv_backup_root=tv_backup,
                update_plex=False,
            )
    # Original backup MUST remain completely untouched!
    assert compute_sha256_file(expected_backup) == orig_sha
