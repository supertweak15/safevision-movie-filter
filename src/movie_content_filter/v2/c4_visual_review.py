"""Task 2 vector-stability diagnostics and Task 3 C4 Visual Review Package generator.

Generates frame-exact side-by-side comparison videos (LEFT: Approved Production C0,
RIGHT: C4 Repaired NVOF or best smoothed C4 variant) across all 5 representative
American Pie 2 scenes, plus a small curated set of timestamped difference screenshots
for meaningful visual differences only (never thousands of images).
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from ..rendering.erax_production_renderer import precompute_flows
from .cache import FrameMaskRecord, PTSMaskIndex, SafeVisionMetadataCache
from .gpu_compositor import PTSDecoderStream, apply_approved_gpu_blur
from .sam_streaming_parity import backfill_exact_source_pts_in_cache_copy
from .tournament import DEFAULT_WINDOWS, HardwareNvofEngine

SCENE_DESCRIPTIONS: dict[str, str] = {
    "W1_act1_mixed": "W1 Low/Mid-Motion + Scene Cut",
    "W2_lowlight_multi": "W2 Low-Light Multi-Class",
    "W3_high_nipple": "W3 High-Nipple Tracking",
    "W4_window79_heavy": "W4 Heavy Nudity + High-Motion",
    "W5_late_multi": "W5 Late Multi-Class + Transitions",
}


def _fmt_ts(sec: float) -> str:
    total_ms = int(round(sec * 1000.0))
    s, ms = divmod(total_ms, 1000)
    m, s = divmod(s, 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"


def measure_nvof_vector_stability(
    movie_path: Path,
    *,
    start_sec: float = 3910.0,
    end_sec: float = 3940.0,
) -> dict[str, Any]:
    """Compare flow vector magnitude stability and throughput across Farneback and NVOF smoothing modes on W4."""
    cap = cv2.VideoCapture(str(movie_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 23.976
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    fb = width * height * 3
    stream = PTSDecoderStream("ffmpeg", movie_path, start_sec, end_sec - start_sec, fb, use_nvdec=True)
    frames: list[np.ndarray] = []
    while True:
        chunk, _ = stream.read_frame()
        if len(chunk) < fb:
            break
        frames.append(np.frombuffer(chunk, dtype=np.uint8).reshape((height, width, 3)).copy())
    stream.close()

    # 1. CPU Farneback baseline at 0.25 scale
    f_fwd, _, f_cuts, f_sec = precompute_flows(frames, fps, 0.25, 12)
    f_mags = [float(np.mean(np.hypot(fl[:, :, 0].astype(np.float32), fl[:, :, 1].astype(np.float32)))) for fl in f_fwd]
    f_p95s = [float(np.percentile(np.hypot(fl[:, :, 0].astype(np.float32), fl[:, :, 1].astype(np.float32)), 95)) for fl in f_fwd]
    f_mean = float(np.mean(f_mags)) if f_mags else 0.0
    out: dict[str, Any] = {
        "window": f"{start_sec:.1f}s-{end_sec:.1f}s",
        "frame_count": len(frames),
        "cpu_farneback_0.25": {
            "elapsed_sec": round(f_sec, 3),
            "flow_fps": round(len(f_fwd) / max(f_sec, 1e-6), 2),
            "scene_cuts_detected": int(sum(1 for c in f_cuts if c)),
            "mean_flow_mag_px": round(f_mean, 4),
            "p95_flow_mag_px": round(float(np.mean(f_p95s)), 4),
            "temporal_mag_jitter_px": round(float(np.mean(np.abs(np.diff(f_mags)))), 4),
            "ratio_vs_farneback": 1.0,
        },
    }

    target_w = max(32, (round(width * 0.20) // 16) * 16)
    target_h = max(32, (round(height * 0.20) // 16) * 16)
    for mode in ("none", "median5", "gaussian5"):
        eng = HardwareNvofEngine(target_w, target_h, smoothing=mode)
        try:
            fwd, _, cuts, sec = eng.compute_sequence(frames)
            st = dict(eng.last_sequence_stats)
        finally:
            eng.close()
        out[f"nvof_0.20_{mode}"] = {
            "elapsed_sec": round(sec, 3),
            "flow_fps": round(len(fwd) / max(sec, 1e-6), 2),
            "scene_cuts_detected": int(sum(1 for c in cuts if c)),
            "mean_flow_mag_px": st["mean_flow_mag_px"],
            "p95_flow_mag_px": st["p95_flow_mag_px"],
            "temporal_mag_jitter_px": st["temporal_mag_jitter_px"],
            "ratio_vs_farneback": round(float(st["mean_flow_mag_px"]) / max(f_mean, 1e-6), 3),
        }
    return out


def _draw_panel_banner(
    img: np.ndarray,
    title: str,
    subtitle: str,
    *,
    title_bgr: tuple[int, int, int],
    badge_text: str | None = None,
    badge_bgr: tuple[int, int, int] = (40, 180, 40),
) -> np.ndarray:
    out = img.copy()
    h, w = out.shape[:2]
    # Translucent dark header bar
    overlay = out.copy()
    cv2.rectangle(overlay, (0, 0), (w, 52), (16, 16, 16), -1)
    cv2.addWeighted(overlay, 0.65, out, 0.35, 0, out)
    cv2.putText(out, title, (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.62, title_bgr, 2, cv2.LINE_AA)
    cv2.putText(out, subtitle, (12, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (235, 235, 235), 1, cv2.LINE_AA)
    if badge_text:
        (tw, th), _ = cv2.getTextSize(badge_text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        bx1 = max(10, w - tw - 24)
        cv2.rectangle(out, (bx1, 10), (w - 10, 40), badge_bgr, -1)
        cv2.putText(out, badge_text, (bx1 + 8, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def _open_c0_clip_reader(clip_path: Path, width: int, height: int) -> subprocess.Popen[bytes]:
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(clip_path),
        "-an",
        "-sn",
        "-fps_mode",
        "passthrough",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "pipe:1",
    ]
    return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def _detect_blur_active_mask(orig_small: np.ndarray, rendered_small: np.ndarray, thresh: int = 12) -> tuple[bool, int, np.ndarray]:
    g_o = cv2.cvtColor(orig_small, cv2.COLOR_BGR2GRAY)
    g_r = cv2.cvtColor(rendered_small, cv2.COLOR_BGR2GRAY)
    kernel = np.ones((5, 5), np.uint8)
    m = cv2.morphologyEx((cv2.absdiff(g_r, g_o) > thresh).astype(np.uint8), cv2.MORPH_OPEN, kernel) > 0
    px = int(m.sum())
    return px > 120, px, m


def build_c0_vs_candidate_review_video(
    *,
    movie_path: Path,
    cache_db: Path,
    candidate_run_id: str,
    candidate_label: str,
    c0_clips: dict[str, str],
    output_mp4: Path,
    screenshots_dir: Path | None = None,
    fps_num: int = 24000,
    fps_den: int = 1001,
    panel_w: int = 960,
    panel_h: int = 520,
) -> dict[str, Any]:
    """Render a single frame-exact 5-scene side-by-side comparison MP4 (LEFT: C0, RIGHT: C4 from cache)
    plus selective high-signal timestamped difference screenshots.
    """
    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    fps = fps_num / fps_den
    half_frame_ms = max(1, int(round(500.0 / fps)))
    device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")

    cap = cv2.VideoCapture(str(movie_path))
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    frame_bytes = src_w * src_h * 3

    out_w = panel_w * 2
    out_h = panel_h
    enc_cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{out_w}x{out_h}",
        "-r",
        f"{fps_num}/{fps_den}",
        "-i",
        "pipe:0",
        "-c:v",
        "h264_nvenc",
        "-preset",
        "p4",
        "-cq",
        "20",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output_mp4),
    ]
    encoder = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    # Track frame-by-frame C0 vs C4 comparison across all 5 scenes
    frame_events: list[dict[str, Any]] = []
    # Keep candidate frames in memory ONLY for sparse meaningful difference candidates (bounded)
    diff_candidates: dict[str, list[tuple[float, dict[str, Any], np.ndarray]]] = {
        "potential_fp_reduction": [],
        "potential_missed_detection": [],
        "candidate_only_blur": [],
        "tracking_or_geometry_diff": [],
    }
    total_frames = 0
    c0_blur_frames = 0
    cand_blur_frames = 0
    t0 = time.perf_counter()

    with SafeVisionMetadataCache.open_readonly(cache_db) as cache:
        try:
            for w_name, start_s, end_s in DEFAULT_WINDOWS:
                dur = end_s - start_s
                c0_clip = Path(c0_clips[w_name])
                pts_recs = cache.get_frame_masks_pts_range(
                    candidate_run_id,
                    int(round(start_s * 1000.0)) - 500,
                    int(round(end_s * 1000.0)) + 500,
                )
                pts_index = PTSMaskIndex(pts_recs)

                orig_stream = PTSDecoderStream("ffmpeg", movie_path, start_s, dur, frame_bytes, use_nvdec=True)
                c0_proc = _open_c0_clip_reader(c0_clip, src_w, src_h)

                # Track contiguous C0-only runs inside this window to separate brief FP vs sustained miss
                window_records: list[dict[str, Any]] = []
                window_panels: dict[int, np.ndarray] = {}
                local_idx = 0
                try:
                    while True:
                        orig_raw, pts_ms = orig_stream.read_frame()
                        c0_raw = c0_proc.stdout.read(frame_bytes) if c0_proc.stdout else b""
                        if len(orig_raw) < frame_bytes or len(c0_raw) < frame_bytes:
                            break
                        orig_f = np.frombuffer(orig_raw, dtype=np.uint8).reshape((src_h, src_w, 3))
                        c0_f = np.frombuffer(c0_raw, dtype=np.uint8).reshape((src_h, src_w, 3))

                        rec: FrameMaskRecord | None = None
                        if pts_ms is not None:
                            rec, _ = pts_index.lookup(pts_ms, max_delta_ms=half_frame_ms)
                        ts_s = (pts_ms / 1000.0) if pts_ms is not None else (start_s + local_idx / fps)

                        if rec is not None:
                            cand_f = apply_approved_gpu_blur(
                                orig_f,
                                rec.decode_mask(),
                                kernel=rec.blur_kernel,
                                feather=rec.feather,
                                dilation=rec.safety_dilation,
                                device=device,
                            )
                            cand_has_mask = True
                        else:
                            cand_f = orig_f
                            cand_has_mask = False

                        # Fast downscaled diff check against original to measure C0 blur presence & geometry IoU
                        orig_sm = cv2.resize(orig_f, (480, 260), interpolation=cv2.INTER_AREA)
                        c0_sm = cv2.resize(c0_f, (480, 260), interpolation=cv2.INTER_AREA)
                        cand_sm = cv2.resize(cand_f, (480, 260), interpolation=cv2.INTER_AREA)
                        c0_active, c0_px, c0_m = _detect_blur_active_mask(orig_sm, c0_sm)
                        cand_active, cand_px, cand_m = _detect_blur_active_mask(orig_sm, cand_sm)
                        cand_flag = cand_has_mask or cand_active

                        if c0_active:
                            c0_blur_frames += 1
                        if cand_flag:
                            cand_blur_frames += 1

                        if c0_active and cand_flag:
                            inter = int((c0_m & cand_m).sum())
                            union = int((c0_m | cand_m).sum())
                            vis_iou = round(inter / union, 4) if union > 0 else 1.0
                        else:
                            vis_iou = 0.0 if (c0_active != cand_flag) else 1.0

                        left_panel = cv2.resize(c0_f, (panel_w, panel_h), interpolation=cv2.INTER_AREA)
                        right_panel = cv2.resize(cand_f, (panel_w, panel_h), interpolation=cv2.INTER_AREA)
                        scene_tag = SCENE_DESCRIPTIONS.get(w_name, w_name)
                        ts_str = _fmt_ts(ts_s)

                        left_labeled = _draw_panel_banner(
                            left_panel,
                            "LEFT: C0 Approved Production",
                            f"{scene_tag}  |  t={ts_str} ({ts_s:.2f}s)",
                            title_bgr=(0, 255, 255),
                            badge_text="BLUR ON" if c0_active else "CLEAR",
                            badge_bgr=(0, 140, 255) if c0_active else (70, 70, 70),
                        )
                        right_labeled = _draw_panel_banner(
                            right_panel,
                            f"RIGHT: {candidate_label}",
                            f"{scene_tag}  |  t={ts_str} ({ts_s:.2f}s)",
                            title_bgr=(80, 255, 80),
                            badge_text="BLUR ON" if cand_flag else "CLEAR",
                            badge_bgr=(0, 170, 60) if cand_flag else (70, 70, 70),
                        )
                        combined = np.hstack([left_labeled, right_labeled])
                        assert encoder.stdin is not None
                        encoder.stdin.write(np.ascontiguousarray(combined).tobytes())

                        ev = {
                            "window": w_name,
                            "local_idx": local_idx,
                            "pts_ms": pts_ms,
                            "timestamp_sec": round(ts_s, 3),
                            "c0_blurred": c0_active,
                            "cand_blurred": cand_flag,
                            "c0_changed_px": c0_px,
                            "cand_changed_px": cand_px,
                            "visual_blur_iou": vis_iou,
                        }
                        window_records.append(ev)
                        # Keep downsampled snapshot only when meaningful difference occurs (every >= 8 frames)
                        if screenshots_dir is not None and (c0_active != cand_flag or (c0_active and cand_flag and vis_iou < 0.45)):
                            if local_idx % 8 == 0 or (local_idx > 0 and window_records[-2]["c0_blurred"] != c0_active):
                                window_panels[local_idx] = cv2.resize(combined, (1440, 390), interpolation=cv2.INTER_AREA)

                        local_idx += 1
                        total_frames += 1
                finally:
                    orig_stream.close()
                    if c0_proc.stdout:
                        c0_proc.stdout.close()
                    c0_proc.wait()

                # Classify C0-only runs by contiguous run duration (brief <= 6 frames vs sustained >= 8 frames)
                n_w = len(window_records)
                i = 0
                while i < n_w:
                    rec_w = window_records[i]
                    if rec_w["c0_blurred"] and not rec_w["cand_blurred"]:
                        j = i
                        while j < n_w and window_records[j]["c0_blurred"] and not window_records[j]["cand_blurred"]:
                            j += 1
                        run_len = j - i
                        for k in range(i, j):
                            window_records[k]["c0_only_run_len"] = run_len
                            window_records[k]["diff_category"] = (
                                "potential_missed_detection" if run_len >= 8 else "potential_fp_reduction"
                            )
                        mid = i + run_len // 2
                        # Pick closest saved snapshot inside [i, j)
                        snap_key = min(
                            (idx for idx in range(i, j) if idx in window_panels),
                            key=lambda idx: abs(idx - mid),
                            default=None,
                        )
                        if snap_key is not None:
                            cat = window_records[snap_key]["diff_category"]
                            score = float(run_len * 1000 + window_records[snap_key]["c0_changed_px"]) if cat == "potential_missed_detection" else float(window_records[snap_key]["c0_changed_px"])
                            diff_candidates[cat].append((score, window_records[snap_key], window_panels[snap_key]))
                        i = j
                    else:
                        if rec_w["cand_blurred"] and not rec_w["c0_blurred"]:
                            rec_w["diff_category"] = "candidate_only_blur"
                            if i in window_panels:
                                diff_candidates["candidate_only_blur"].append((float(rec_w["cand_changed_px"]), rec_w, window_panels[i]))
                        elif rec_w["c0_blurred"] and rec_w["cand_blurred"] and rec_w["visual_blur_iou"] < 0.45:
                            rec_w["diff_category"] = "tracking_or_geometry_diff"
                            if i in window_panels:
                                diff_candidates["tracking_or_geometry_diff"].append((1.0 - float(rec_w["visual_blur_iou"]), rec_w, window_panels[i]))
                        else:
                            rec_w["diff_category"] = "match"
                        i += 1

                frame_events.extend(window_records)
        finally:
            if encoder.stdin:
                encoder.stdin.close()
            err = encoder.stderr.read().decode("utf-8", errors="replace") if encoder.stderr else ""
            rc = encoder.wait()
            if rc != 0:
                raise RuntimeError(f"Review video encode failed rc={rc}: {err}")

    # Save a small curated set of meaningful difference screenshots (max 4 per category, spaced >= 2s apart)
    saved_screenshots: list[dict[str, Any]] = []
    if screenshots_dir is not None:
        screenshots_dir.mkdir(parents=True, exist_ok=True)
        limits = {
            "potential_missed_detection": 5,
            "potential_fp_reduction": 4,
            "candidate_only_blur": 3,
            "tracking_or_geometry_diff": 4,
        }
        for cat, items in diff_candidates.items():
            items.sort(key=lambda x: x[0], reverse=True)
            chosen_ts: list[float] = []
            saved_n = 0
            for _, ev, img in items:
                if saved_n >= limits[cat]:
                    break
                ts_s = float(ev["timestamp_sec"])
                if any(abs(ts_s - prev) < 2.5 for prev in chosen_ts):
                    continue
                chosen_ts.append(ts_s)
                saved_n += 1
                shot_name = f"{cat}_{saved_n:02d}_{ev['window']}_t{ts_s:.2f}s.jpg"
                shot_path = screenshots_dir / shot_name
                bar_img = img.copy()
                footer = (
                    f"{cat.upper()} | {ev['window']} t={_fmt_ts(ts_s)} | "
                    f"C0_blur={ev['c0_blurred']} ({ev['c0_changed_px']}px) | "
                    f"{candidate_label}_blur={ev['cand_blurred']} ({ev['cand_changed_px']}px) | "
                    f"visIoU={ev['visual_blur_iou']}"
                )
                cv2.rectangle(bar_img, (0, bar_img.shape[0] - 28), (bar_img.shape[1], bar_img.shape[0]), (15, 15, 15), -1)
                cv2.putText(bar_img, footer, (10, bar_img.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
                cv2.imwrite(str(shot_path), bar_img, [cv2.IMWRITE_JPEG_QUALITY, 92])
                saved_screenshots.append({"category": cat, "window": ev["window"], "timestamp_sec": ts_s, "path": str(shot_path)})

    # Summarize contiguous diff spans (human-readable breakdown of FP reductions vs missed detections)
    cat_counts: dict[str, int] = {}
    for ev in frame_events:
        c = ev["diff_category"]
        cat_counts[c] = cat_counts.get(c, 0) + 1

    # Count distinct contiguous spans of C0-only (brief vs sustained) and candidate-only
    brief_fp_spans: list[dict[str, Any]] = []
    sustained_miss_spans: list[dict[str, Any]] = []
    cand_only_spans: list[dict[str, Any]] = []
    i = 0
    while i < len(frame_events):
        cat = frame_events[i]["diff_category"]
        if cat in ("potential_fp_reduction", "potential_missed_detection", "candidate_only_blur"):
            j = i
            while j < len(frame_events) and frame_events[j]["diff_category"] == cat and frame_events[j]["window"] == frame_events[i]["window"]:
                j += 1
            span = {
                "window": frame_events[i]["window"],
                "start_sec": frame_events[i]["timestamp_sec"],
                "end_sec": frame_events[j - 1]["timestamp_sec"],
                "frames": j - i,
            }
            if cat == "potential_fp_reduction":
                brief_fp_spans.append(span)
            elif cat == "potential_missed_detection":
                sustained_miss_spans.append(span)
            else:
                cand_only_spans.append(span)
            i = j
        else:
            i += 1

    return {
        "video_path": str(output_mp4),
        "candidate_label": candidate_label,
        "encode_seconds": round(time.perf_counter() - t0, 2),
        "total_frames": total_frames,
        "c0_detected_blurred_frames": c0_blur_frames,
        "candidate_blurred_frames": cand_blur_frames,
        "category_frame_counts": cat_counts,
        "brief_c0_only_spans_potential_fp_reduction": {
            "span_count": len(brief_fp_spans),
            "total_frames": sum(s["frames"] for s in brief_fp_spans),
            "spans": brief_fp_spans,
        },
        "sustained_c0_only_spans_potential_missed_detection": {
            "span_count": len(sustained_miss_spans),
            "total_frames": sum(s["frames"] for s in sustained_miss_spans),
            "spans": sustained_miss_spans,
        },
        "candidate_only_spans": {
            "span_count": len(cand_only_spans),
            "total_frames": sum(s["frames"] for s in cand_only_spans),
            "spans": cand_only_spans,
        },
        "screenshots_saved": len(saved_screenshots),
        "screenshots": saved_screenshots,
    }


def generate_full_c4_visual_review_package(
    *,
    movie_path: Path,
    tournament_dir: Path,
) -> dict[str, Any]:
    """Generate the complete Task 2 vector-stability report + Task 3 C4 Visual Review Package."""
    review_root = tournament_dir / "c4-visual-review"
    review_root.mkdir(parents=True, exist_ok=True)

    tourn = json.loads((tournament_dir / "tournament-results.json").read_text(encoding="utf-8"))
    by_id = {c["candidate_id"]: c for c in tourn["candidates"]}
    c0_clips = by_id["C0_baseline_production"]["rendered_clips"]

    # 1. Measure NVOF vector stability across Farneback, unsmoothed NVOF, 5x5 median, 5x5 Gaussian on W4
    vector_stability = measure_nvof_vector_stability(movie_path, start_sec=3910.0, end_sec=3940.0)

    # 2. Build a PTS-aligned working copy of tournament-masks.sqlite (backfilling legacy C4_repaired pts_ms;
    #    new C4_repaired_nvof_median5 and C4_repaired_nvof_gauss5 ALREADY store native demuxed source pts_ms!)
    c4_base = by_id["C4_repaired_analyze_once_nvof_fs20"]
    c4_med = by_id.get("C4_repaired_nvof_median5")
    c4_gau = by_id.get("C4_repaired_nvof_gauss5")

    pts_db = review_root / "c4-review-pts-cache.sqlite"
    backfill_exact_source_pts_in_cache_copy(
        movie_path=movie_path,
        src_db=tournament_dir / "tournament-masks.sqlite",
        dst_db=pts_db,
        run_ids=[c4_base["cache_run_id"]],
        windows=DEFAULT_WINDOWS,
        fps=24000.0 / 1001.0,
    )

    # 3. Main C4 Repaired NVOF 5-scene side-by-side comparison video + selective diff screenshots
    main_video = review_root / "C0_vs_C4_repaired_ALL_5_SCENES_side_by_side.mp4"
    c4_base_report = build_c0_vs_candidate_review_video(
        movie_path=movie_path,
        cache_db=pts_db,
        candidate_run_id=c4_base["cache_run_id"],
        candidate_label="C4 Repaired NVOF (Unsmoothed)",
        c0_clips=c0_clips,
        output_mp4=main_video,
        screenshots_dir=review_root / "screenshots_C4_repaired",
    )

    # 4. Select best smoothed C4 variant (highest mask IoU vs C1, with runtime as tiebreaker)
    smoothed_candidates = [c for c in (c4_med, c4_gau) if c and c.get("status") == "PASS" and c.get("cache_run_id")]
    best_smoothed = None
    if smoothed_candidates:
        best_smoothed = max(
            smoothed_candidates,
            key=lambda c: (
                float((c.get("visual_review_package") or {}).get("mean_iou_overlap", 0.0)),
                -float(c.get("wall_seconds", 9999.0)),
            ),
        )

    smoothed_reports: dict[str, Any] = {}
    for sc in smoothed_candidates:
        cid = sc["candidate_id"]
        short = "C4_median5" if "median5" in cid else "C4_gauss5"
        label = "C4 NVOF 5x5 Median" if "median5" in cid else "C4 NVOF 5x5 Gaussian"
        vid_path = review_root / f"C0_vs_{short}_ALL_5_SCENES_side_by_side.mp4"
        shots_dir = (review_root / f"screenshots_{short}") if (best_smoothed and cid == best_smoothed["candidate_id"]) else None
        smoothed_reports[cid] = build_c0_vs_candidate_review_video(
            movie_path=movie_path,
            cache_db=pts_db,
            candidate_run_id=sc["cache_run_id"],
            candidate_label=label,
            c0_clips=c0_clips,
            output_mp4=vid_path,
            screenshots_dir=shots_dir,
        )

    summary = {
        "review_folder": str(review_root),
        "main_c4_video": str(main_video),
        "best_smoothed_candidate_id": best_smoothed["candidate_id"] if best_smoothed else None,
        "best_smoothed_video": (
            smoothed_reports[best_smoothed["candidate_id"]]["video_path"]
            if best_smoothed and best_smoothed["candidate_id"] in smoothed_reports
            else None
        ),
        "vector_stability_w4": vector_stability,
        "c4_repaired_review": c4_base_report,
        "smoothed_reviews": smoothed_reports,
        "promotion_status": "AWAITING_EXPLICIT_HUMAN_VISUAL_DECISION",
    }
    (review_root / "c4-visual-review-summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    res = generate_full_c4_visual_review_package(
        movie_path=Path(r"D:\Movies\American Pie 2 (2001) [1080p] [YTS.AG]\American.Pie.2.2001.1080p.BluRay.x264-[YTS.AG].mp4"),
        tournament_dir=Path(r"E:\movie-content-filter\reports\v2-tournament\american-pie-2_phase2"),
    )
    print(json.dumps({
        "review_folder": res["review_folder"],
        "main_c4_video": res["main_c4_video"],
        "best_smoothed_candidate_id": res["best_smoothed_candidate_id"],
        "best_smoothed_video": res["best_smoothed_video"],
        "vector_stability_w4": res["vector_stability_w4"],
        "c4_repaired_screenshots": res["c4_repaired_review"]["screenshots_saved"],
    }, indent=2))
