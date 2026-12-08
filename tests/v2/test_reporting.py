"""Automated tests for SafeVision 2.0 reporting modes and non-negotiable blur quality rules."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from movie_content_filter.v2.cache import (
    FrameMaskRecord,
    MovieIdentity,
    SafeVisionMetadataCache,
    encode_mask_zlib_bits,
)
from movie_content_filter.v2.reporting import (
    BlurDiffClassification,
    DashboardTelemetryWriter,
    ReportingMode,
    classify_blur_difference,
    compare_run_masks,
    policy_for_mode,
)


def test_three_reporting_mode_policies() -> None:
    prod = policy_for_mode(ReportingMode.PRODUCTION)
    assert prod.auto_screenshots is False
    assert prod.auto_review_clips is False
    assert prod.auto_blur_log_export is False
    assert prod.verbose_frame_logging is False
    assert prod.keep_intermediate_clips is False
    assert prod.write_metadata_cache is True
    assert prod.write_durable_checkpoints is True
    assert prod.verify_source_integrity is True

    review = policy_for_mode("REVIEW")
    assert review.auto_screenshots is True
    assert review.auto_review_clips is True
    assert review.verbose_frame_logging is False

    debug = policy_for_mode("debug")
    assert debug.verbose_frame_logging is True
    assert debug.keep_intermediate_clips is True


def test_fewer_blur_hits_are_never_auto_rejected(tmp_path: Path) -> None:
    db_path = tmp_path / "diff.sqlite"
    movie = MovieIdentity("FP1", str(tmp_path / "m.mp4"), 1000, 120.0, 24, 1, 1920, 1080)
    with SafeVisionMetadataCache(db_path) as cache:
        prod_run = cache.create_or_resume_run(movie, {"m": "v1"}, {"k": 401}, {"lead": 20}, run_id="prod")
        cand_run = cache.create_or_resume_run(movie, {"m": "v2"}, {"k": 401}, {"lead": 20}, run_id="cand")

        mask = np.zeros((108, 192), dtype=np.bool_)
        mask[30:60, 40:80] = True
        blob, w, h, bbox = encode_mask_zlib_bits(mask)

        # Production blurs 10 frames; faster candidate blurs only 4 frames
        cache.upsert_frame_masks(
            "prod",
            [
                FrameMaskRecord(i, i * 42, i / 24.0, w, h, blob, *bbox)
                for i in range(10, 20)
            ],
        )
        cache.upsert_frame_masks(
            "cand",
            [
                FrameMaskRecord(i, i * 42, i / 24.0, w, h, blob, *bbox)
                for i in range(10, 14)
            ],
        )
        cache.finalize_run("prod")
        cache.finalize_run("cand")

        summary = compare_run_masks(cache, "prod", "cand")
        assert summary.production_blurred_frames == 10
        assert summary.candidate_blurred_frames == 4
        assert summary.only_production_frames == 6
        # Non-negotiable rule: fewer blur hits NEVER auto-reject a candidate
        assert summary.auto_rejected is False
        assert summary.human_visual_approval_required is True


def test_blur_diff_classification_suggestions() -> None:
    cls1, _ = classify_blur_difference(
        in_production=True,
        in_candidate=False,
        mask_iou=0.0,
        production_area_px=500,
        candidate_area_px=0,
        centroid_shift_px=0.0,
        production_confidence=0.25,
        duration_frames=2,
    )
    assert cls1 == BlurDiffClassification.POTENTIAL_IMPROVEMENT

    cls2, _ = classify_blur_difference(
        in_production=True,
        in_candidate=False,
        mask_iou=0.0,
        production_area_px=2000,
        candidate_area_px=0,
        centroid_shift_px=0.0,
        production_confidence=0.88,
        duration_frames=12,
    )
    assert cls2 == BlurDiffClassification.POTENTIAL_REGRESSION


def test_atomic_dashboard_telemetry_writer(tmp_path: Path) -> None:
    writer = DashboardTelemetryWriter(tmp_path)
    writer.write({"state": "RUNNING", "completed": 10, "total": 100})
    status = json.loads((tmp_path / "status.json").read_text(encoding="utf-8"))
    hb = json.loads((tmp_path / "heartbeat.json").read_text(encoding="utf-8"))
    assert status["state"] == "RUNNING"
    assert hb["completed"] == 10
    assert "timestamp" in hb
