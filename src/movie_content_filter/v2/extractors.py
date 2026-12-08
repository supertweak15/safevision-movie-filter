"""Reusable metadata extraction & RC1 ingestion adapters for SafeVision 2.0.

Allows:
1. Importing an existing validated RC1 combined run (profanity-report.json +
   dense-merged-*.json + optional mask propagation) into the versioned SQLite
   cache without modifying any original movie or production file.
2. Probing source movie stream identity read-only via ffprobe.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from .cache import (
    FrameMaskRecord,
    MovieIdentity,
    NudityDetectionRecord,
    ProfanityEventRecord,
    SafeVisionMetadataCache,
    compute_fast_file_fingerprint,
    encode_mask_zlib_bits,
)

APPROVED_PROFANITY_PARAMS: dict[str, Any] = {
    "lead_ms": 20,
    "tail_ms": 60,
    "max_interval_ms": 1200,
    "dedupe_ms": 80,
}

APPROVED_RENDERER_PARAMS: dict[str, Any] = {
    "blur_kernel": 401,
    "safety_dilation": 18,
    "feather": 12,
    "flow_scale": 0.25,
    "max_flow_seconds": 0.5,
    "nipple_max_flow_seconds": 1.5,
}

APPROVED_MODELS: dict[str, Any] = {
    "profanity": "faster-whisper:large-v3:float16",
    "coarse_dense": "erax_nsfw_yolo11m.pt",
    "supplemental": "yolo26s-nsfw_v2.pt",
    "segmentation": "sam2.1_t.pt",
}


def _parse_rational(rate: str) -> tuple[int, int]:
    if "/" in rate:
        num, den = rate.split("/", 1)
        return int(num), max(1, int(den))
    val = float(rate)
    return int(round(val * 1000)), 1000


def probe_movie_identity(
    movie_path: str | Path,
    *,
    ffprobe_bin: str = "ffprobe",
    sha256_full: str | None = None,
) -> MovieIdentity:
    """Read-only ffprobe + fast fingerprint inspection of an original movie."""
    path = Path(movie_path).resolve()
    fingerprint, size = compute_fast_file_fingerprint(path)
    raw = subprocess.check_output(
        [
            ffprobe_bin,
            "-v",
            "error",
            "-show_format",
            "-show_streams",
            "-of",
            "json",
            str(path),
        ],
        text=True,
    )
    info = json.loads(raw)
    streams = info.get("streams", [])
    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    if v_stream is None:
        raise ValueError(f"No video stream found in {path}")
    fps_num, fps_den = _parse_rational(str(v_stream.get("avg_frame_rate") or v_stream.get("r_frame_rate") or "24000/1001"))
    duration = float(info.get("format", {}).get("duration") or v_stream.get("duration") or 0.0)
    return MovieIdentity(
        source_fingerprint=fingerprint,
        source_path=str(path),
        file_size_bytes=size,
        duration_seconds=duration,
        fps_num=fps_num,
        fps_den=fps_den,
        width=int(v_stream["width"]),
        height=int(v_stream["height"]),
        video_stream={
            "index": v_stream.get("index"),
            "codec_name": v_stream.get("codec_name"),
            "pix_fmt": v_stream.get("pix_fmt"),
            "width": v_stream.get("width"),
            "height": v_stream.get("height"),
            "avg_frame_rate": v_stream.get("avg_frame_rate"),
        },
        audio_stream={
            "index": a_stream.get("index") if a_stream else None,
            "codec_name": a_stream.get("codec_name") if a_stream else None,
            "channels": a_stream.get("channels") if a_stream else None,
            "sample_rate": a_stream.get("sample_rate") if a_stream else None,
        },
        sha256_full=sha256_full,
    )


def import_profanity_report_events(
    profanity_report_path: str | Path,
    *,
    lead_sec: float = 0.02,
    tail_sec: float = 0.06,
    max_interval_sec: float = 1.20,
) -> tuple[list[ProfanityEventRecord], str | None]:
    """Convert an RC1 profanity-report.json into versioned ProfanityEventRecords."""
    data = json.loads(Path(profanity_report_path).read_text(encoding="utf-8-sig"))
    audio_pos = int(data.get("audio_stream_position", 0))
    source_hash = data.get("source_hash")
    events: list[ProfanityEventRecord] = []
    for match in data.get("matches", []):
        st = float(match["start"])
        en = float(match["end"])
        mute_st = max(0.0, st - lead_sec)
        mute_en = min(en + tail_sec, mute_st + max_interval_sec)
        events.append(
            ProfanityEventRecord(
                audio_stream_index=audio_pos,
                word=str(match.get("word", "")).strip(),
                word_start_sec=st,
                word_end_sec=en,
                mute_start_sec=round(mute_st, 6),
                mute_end_sec=round(mute_en, 6),
                confidence=match.get("confidence"),
                model_version=APPROVED_MODELS["profanity"],
            )
        )
    return events, source_hash


def import_rc1_run_to_cache(
    rc1_run_root: str | Path,
    cache_db_path: str | Path,
    *,
    ffprobe_bin: str = "ffprobe",
    reporting_mode: str = "PRODUCTION",
    flow_scale: float = 0.25,
    synthesize_box_masks: bool = True,
) -> dict[str, Any]:
    """Import a completed RC1 combined run into the v2 SQLite metadata cache.

    Reads the original movie strictly read-only for stream identity & fast
    fingerprint, imports all profanity mute intervals (20ms lead / 60ms tail)
    and all merged spatial detections from ``02-nudity-blur/work/dense-merged-*.json``.
    When ``synthesize_box_masks=True``, builds compact bitpacked ``frame_masks``
    at ``flow_scale`` resolution from spatial boxes so streaming playback can be
    exercised immediately without re-running AI inference.
    """
    root = Path(rc1_run_root).resolve()
    combined_manifest = json.loads((root / "combined-manifest.json").read_text(encoding="utf-8-sig"))
    movie_path = Path(combined_manifest["original"])
    profanity_report_path = root / "01-profanity" / "profanity-report.json"
    work_dir = root / "02-nudity-blur" / "work"

    prof_events, source_hash = import_profanity_report_events(profanity_report_path)
    identity = probe_movie_identity(movie_path, ffprobe_bin=ffprobe_bin, sha256_full=source_hash)
    fps = identity.fps
    mask_w = max(1, round(identity.width * flow_scale))
    mask_h = max(1, round(identity.height * flow_scale))
    sx = mask_w / float(identity.width)
    sy = mask_h / float(identity.height)

    detections: list[NudityDetectionRecord] = []
    frame_boxes: dict[int, tuple[float, list[tuple[int, int, int, int]]]] = {}

    for merged_path in sorted(work_dir.glob("dense-merged-*.json")):
        payload = json.loads(merged_path.read_text(encoding="utf-8-sig"))
        for det in payload.get("detections", []):
            if not det.get("spatial_candidate", True):
                continue
            box = det.get("box")
            if not box or len(box) != 4:
                continue
            movie_sec = float(det.get("movie_seconds", det.get("clip_seconds", 0.0)))
            frame_idx = int(round(movie_sec * fps))
            x0, y0, x1, y1 = [float(v) for v in box]
            detections.append(
                NudityDetectionRecord(
                    frame_index=frame_idx,
                    timestamp_sec=movie_sec,
                    detector=",".join(det.get("variants", [])) or str(det.get("source", "erax_yolo26")),
                    class_name=str(det.get("normalized_class", det.get("source_class", "EXPOSED"))),
                    confidence=float(det.get("confidence", 0.0)),
                    x0=x0,
                    y0=y0,
                    x1=x1,
                    y1=y1,
                    is_keyframe=True,
                )
            )
            if synthesize_box_masks:
                mx0 = max(0, min(mask_w - 1, int(round(x0 * sx))))
                my0 = max(0, min(mask_h - 1, int(round(y0 * sy))))
                mx1 = max(mx0 + 1, min(mask_w, int(round(x1 * sx))))
                my1 = max(my0 + 1, min(mask_h, int(round(y1 * sy))))
                entry = frame_boxes.get(frame_idx)
                if entry is None:
                    frame_boxes[frame_idx] = (movie_sec, [(mx0, my0, mx1, my1)])
                else:
                    entry[1].append((mx0, my0, mx1, my1))

    mask_records: list[FrameMaskRecord] = []
    if synthesize_box_masks:
        for frame_idx in sorted(frame_boxes):
            movie_sec, boxes = frame_boxes[frame_idx]
            canvas = np.zeros((mask_h, mask_w), dtype=np.bool_)
            for mx0, my0, mx1, my1 in boxes:
                canvas[my0:my1, mx0:mx1] = True
            blob, w, h, bbox = encode_mask_zlib_bits(canvas)
            mask_records.append(
                FrameMaskRecord(
                    frame_index=frame_idx,
                    pts_ms=int(round(movie_sec * 1000.0)),
                    timestamp_sec=movie_sec,
                    mask_width=w,
                    mask_height=h,
                    mask_zlib_bits=blob,
                    union_x0=bbox[0],
                    union_y0=bbox[1],
                    union_x1=bbox[2],
                    union_y1=bbox[3],
                    blur_kernel=APPROVED_RENDERER_PARAMS["blur_kernel"],
                    safety_dilation=APPROVED_RENDERER_PARAMS["safety_dilation"],
                    feather=APPROVED_RENDERER_PARAMS["feather"],
                )
            )

    with SafeVisionMetadataCache(cache_db_path) as cache:
        run = cache.create_or_resume_run(
            movie=identity,
            models=APPROVED_MODELS,
            renderer_params=APPROVED_RENDERER_PARAMS,
            profanity_params=APPROVED_PROFANITY_PARAMS,
            reporting_mode=reporting_mode,
        )
        cache.replace_profanity_events(run.run_id, prof_events)
        cache.record_checkpoint(run.run_id, "profanity", 0, "COMPLETE")
        cache.add_nudity_detections(run.run_id, detections)
        cache.upsert_frame_masks(run.run_id, mask_records)
        cache.record_checkpoint(run.run_id, "nudity_masks", 0, "COMPLETE")
        final = cache.finalize_run(run.run_id)
        summary = cache.get_run_summary(run.run_id)
    return {"finalization": final, "summary": summary}
