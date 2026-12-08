"""Three reporting modes (PRODUCTION, REVIEW, DEBUG), atomic telemetry, and on-demand blur diff review.

Non-negotiable blur quality rule:
- Fewer blur hits NEVER cause automatic rejection.
- Classifications (POTENTIAL_IMPROVEMENT, POTENTIAL_REGRESSION, UNCERTAIN) are
  suggestions only; human visual approval is always required.
"""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np

from .cache import FrameMaskRecord, SafeVisionMetadataCache


class ReportingMode(str, Enum):
    PRODUCTION = "PRODUCTION"
    REVIEW = "REVIEW"
    DEBUG = "DEBUG"


@dataclass(frozen=True)
class ReportingPolicy:
    mode: ReportingMode
    auto_screenshots: bool
    auto_review_clips: bool
    auto_blur_log_export: bool
    verbose_frame_logging: bool
    verbose_console_output: bool
    keep_intermediate_clips: bool
    write_metadata_cache: bool = True
    write_durable_checkpoints: bool = True
    write_error_logs: bool = True
    write_lightweight_telemetry: bool = True
    verify_source_integrity: bool = True


_POLICIES: dict[ReportingMode, ReportingPolicy] = {
    ReportingMode.PRODUCTION: ReportingPolicy(
        mode=ReportingMode.PRODUCTION,
        auto_screenshots=False,
        auto_review_clips=False,
        auto_blur_log_export=False,
        verbose_frame_logging=False,
        verbose_console_output=False,
        keep_intermediate_clips=False,
    ),
    ReportingMode.REVIEW: ReportingPolicy(
        mode=ReportingMode.REVIEW,
        auto_screenshots=True,
        auto_review_clips=True,
        auto_blur_log_export=True,
        verbose_frame_logging=False,
        verbose_console_output=False,
        keep_intermediate_clips=False,
    ),
    ReportingMode.DEBUG: ReportingPolicy(
        mode=ReportingMode.DEBUG,
        auto_screenshots=True,
        auto_review_clips=False,
        auto_blur_log_export=True,
        verbose_frame_logging=True,
        verbose_console_output=True,
        keep_intermediate_clips=True,
    ),
}


def policy_for_mode(mode: ReportingMode | str = ReportingMode.PRODUCTION) -> ReportingPolicy:
    if isinstance(mode, str):
        mode = ReportingMode(mode.strip().upper())
    return _POLICIES[mode]


class BlurDiffClassification(str, Enum):
    POTENTIAL_IMPROVEMENT = "POTENTIAL_IMPROVEMENT"
    POTENTIAL_REGRESSION = "POTENTIAL_REGRESSION"
    UNCERTAIN = "UNCERTAIN"


@dataclass(frozen=True)
class FrameDifferenceItem:
    frame_index: int
    timestamp_sec: float
    category: str
    mask_iou: float
    production_area_px: int
    candidate_area_px: int
    centroid_shift_px: float
    suggestion: BlurDiffClassification
    rationale: str


@dataclass(frozen=True)
class BlurDiffSummary:
    production_run_id: str
    candidate_run_id: str
    production_blurred_frames: int
    candidate_blurred_frames: int
    only_production_frames: int
    only_candidate_frames: int
    both_blurred_frames: int
    mean_iou_overlap: float
    auto_rejected: bool
    human_visual_approval_required: bool
    differences: list[FrameDifferenceItem]


def _mask_area_and_centroid(mask: np.ndarray | None) -> tuple[int, tuple[float, float] | None]:
    if mask is None:
        return 0, None
    ys, xs = np.nonzero(mask)
    area = int(len(xs))
    if area == 0:
        return 0, None
    return area, (float(xs.mean()), float(ys.mean()))


def classify_blur_difference(
    *,
    in_production: bool,
    in_candidate: bool,
    mask_iou: float,
    production_area_px: int,
    candidate_area_px: int,
    centroid_shift_px: float,
    production_confidence: float | None = None,
    candidate_confidence: float | None = None,
    duration_frames: int = 1,
) -> tuple[BlurDiffClassification, str]:
    """Produce a non-binding suggestion for human visual review.

    Fewer blur hits are NEVER treated as an automatic failure: transient or
    low-confidence drops are flagged as POTENTIAL_IMPROVEMENT while sustained
    high-confidence drops are flagged as POTENTIAL_REGRESSION for human inspection.
    """
    if in_production and not in_candidate:
        if duration_frames <= 3 and (production_confidence is None or production_confidence < 0.50):
            return (
                BlurDiffClassification.POTENTIAL_IMPROVEMENT,
                "Brief low-confidence production blur absent in candidate (possible false-positive reduction)",
            )
        if production_confidence is not None and production_confidence >= 0.70 and duration_frames >= 6:
            return (
                BlurDiffClassification.POTENTIAL_REGRESSION,
                "Sustained high-confidence production blur absent in candidate (verify for missed detection)",
            )
        return (
            BlurDiffClassification.UNCERTAIN,
            "Production blurred but candidate did not (requires human visual review)",
        )
    if in_candidate and not in_production:
        if candidate_confidence is not None and candidate_confidence >= 0.70:
            return (
                BlurDiffClassification.POTENTIAL_IMPROVEMENT,
                "High-confidence blur added by candidate (verify whether true detection or false positive)",
            )
        return (
            BlurDiffClassification.UNCERTAIN,
            "Candidate blurred where production did not (requires human visual review)",
        )
    # Both blurred — check location/size shift
    if mask_iou < 0.50 or centroid_shift_px > 25.0:
        return (
            BlurDiffClassification.UNCERTAIN,
            f"Blur geometry changed (IoU={mask_iou:.2f}, shift={centroid_shift_px:.1f}px)",
        )
    return (
        BlurDiffClassification.POTENTIAL_IMPROVEMENT,
        f"Closely aligned blur geometry (IoU={mask_iou:.2f})",
    )


def compare_run_masks(
    cache: SafeVisionMetadataCache,
    production_run_id: str,
    candidate_run_id: str,
    *,
    max_diff_items: int = 500,
    iou_threshold: float = 0.80,
) -> BlurDiffSummary:
    """Compare cached masks between a production run and a candidate run.

    Always sets ``auto_rejected=False`` and requires human visual approval when
    any meaningful blur differences exist.
    """
    prod_indices = set(cache.get_all_blurred_frame_indices(production_run_id))
    cand_indices = set(cache.get_all_blurred_frame_indices(candidate_run_id))
    all_indices = sorted(prod_indices | cand_indices)

    only_prod = sorted(prod_indices - cand_indices)
    only_cand = sorted(cand_indices - prod_indices)
    both = sorted(prod_indices & cand_indices)

    prod_masks = cache.get_frame_masks_range(
        production_run_id, all_indices[0], all_indices[-1]
    ) if all_indices else {}
    cand_masks = cache.get_frame_masks_range(
        candidate_run_id, all_indices[0], all_indices[-1]
    ) if all_indices else {}

    ious: list[float] = []
    diffs: list[FrameDifferenceItem] = []

    def _run_length(idx: int, index_set: set[int]) -> int:
        length = 1
        cur = idx - 1
        while cur in index_set:
            length += 1
            cur -= 1
        cur = idx + 1
        while cur in index_set:
            length += 1
            cur += 1
        return length

    for idx in all_indices:
        pm: FrameMaskRecord | None = prod_masks.get(idx)
        cm: FrameMaskRecord | None = cand_masks.get(idx)
        in_p = pm is not None
        in_c = cm is not None
        ts = pm.timestamp_sec if pm is not None else cm.timestamp_sec  # type: ignore[union-attr]

        p_arr = pm.decode_mask() if pm is not None else None
        c_arr = cm.decode_mask() if cm is not None else None
        p_area, p_cent = _mask_area_and_centroid(p_arr)
        c_area, c_cent = _mask_area_and_centroid(c_arr)

        if p_arr is not None and c_arr is not None:
            if p_arr.shape != c_arr.shape:
                import cv2
                c_arr = cv2.resize(
                    c_arr.astype(np.uint8),
                    (p_arr.shape[1], p_arr.shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                ) > 0
            inter = int(np.logical_and(p_arr, c_arr).sum())
            union = int(np.logical_or(p_arr, c_arr).sum())
            iou = float(inter / union) if union > 0 else 1.0
            ious.append(iou)
            shift = 0.0
            if p_cent and c_cent:
                shift = float(((p_cent[0] - c_cent[0]) ** 2 + (p_cent[1] - c_cent[1]) ** 2) ** 0.5)
            if iou >= iou_threshold and shift <= 15.0:
                continue
            category = "geometry_change"
            dur = 1
        elif in_p and not in_c:
            iou = 0.0
            shift = 0.0
            category = "production_only"
            dur = _run_length(idx, prod_indices)
        else:
            iou = 0.0
            shift = 0.0
            category = "candidate_only"
            dur = _run_length(idx, cand_indices)

        suggestion, rationale = classify_blur_difference(
            in_production=in_p,
            in_candidate=in_c,
            mask_iou=iou,
            production_area_px=p_area,
            candidate_area_px=c_area,
            centroid_shift_px=shift,
            duration_frames=dur,
        )
        if len(diffs) < max_diff_items:
            diffs.append(
                FrameDifferenceItem(
                    frame_index=idx,
                    timestamp_sec=ts,
                    category=category,
                    mask_iou=round(iou, 4),
                    production_area_px=p_area,
                    candidate_area_px=c_area,
                    centroid_shift_px=round(shift, 2),
                    suggestion=suggestion,
                    rationale=rationale,
                )
            )

    mean_iou = float(sum(ious) / len(ious)) if ious else (1.0 if not all_indices else 0.0)
    needs_review = bool(only_prod or only_cand or diffs)
    return BlurDiffSummary(
        production_run_id=production_run_id,
        candidate_run_id=candidate_run_id,
        production_blurred_frames=len(prod_indices),
        candidate_blurred_frames=len(cand_indices),
        only_production_frames=len(only_prod),
        only_candidate_frames=len(only_cand),
        both_blurred_frames=len(both),
        mean_iou_overlap=round(mean_iou, 4),
        auto_rejected=False,
        human_visual_approval_required=needs_review,
        differences=diffs,
    )


class DashboardTelemetryWriter:
    """Atomic writer for lightweight status.json and heartbeat.json snapshots."""

    def __init__(self, run_dir: str | Path) -> None:
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.status_path = self.run_dir / "status.json"
        self.heartbeat_path = self.run_dir / "heartbeat.json"

    def write(self, payload: dict[str, Any]) -> None:
        snapshot = dict(payload)
        snapshot.setdefault("timestamp", datetime.now(timezone.utc).isoformat())
        encoded = json.dumps(snapshot, indent=2)
        for target in (self.status_path, self.heartbeat_path):
            tmp = target.with_suffix(".json.tmp")
            for attempt in range(5):
                try:
                    tmp.write_text(encoded, encoding="utf-8")
                    os.replace(tmp, target)
                    break
                except OSError:
                    if attempt < 4:
                        import time as _t
                        _t.sleep(0.02 * (attempt + 1))


def generate_side_by_side_review_clip(
    production_video: str | Path,
    candidate_video: str | Path,
    start_sec: float,
    duration_sec: float,
    output_path: str | Path,
    ffmpeg_bin: str = "ffmpeg",
) -> Path:
    """Generate an on-demand side-by-side comparison clip for human visual review."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-ss",
        f"{max(0.0, start_sec):.3f}",
        "-t",
        f"{max(0.5, duration_sec):.3f}",
        "-i",
        str(production_video),
        "-ss",
        f"{max(0.0, start_sec):.3f}",
        "-t",
        f"{max(0.5, duration_sec):.3f}",
        "-i",
        str(candidate_video),
        "-filter_complex",
        "[0:v]scale=960:-2[left];[1:v]scale=960:-2[right];[left][right]hstack=inputs=2[v]",
        "-map",
        "[v]",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "20",
        str(out),
    ]
    subprocess.run(cmd, check=True)
    return out


def export_diff_report(summary: BlurDiffSummary, output_json: str | Path) -> Path:
    out = Path(output_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    data = asdict(summary)
    for item in data["differences"]:
        if isinstance(item["suggestion"], BlurDiffClassification):
            item["suggestion"] = item["suggestion"].value
    out.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return out
