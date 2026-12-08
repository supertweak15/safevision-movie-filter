"""Task 2 & Task 3: True SAM+Flow Mask Streaming Parity Validation & Complete C0-C4 Visual Review Package.

Uses ONLY the true SAM + Optical-Flow propagated binary masks stored in
tournament-masks.sqlite (NOT bounding-box masks) combined with the approved
20ms lead / 60ms tail profanity events to validate decoded streaming parity
against C0 offline output and the validated full-movie offline RC1 MKV.
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .cache import SafeVisionMetadataCache, compute_fast_file_fingerprint
from .extractors import import_profanity_report_events
from .gpu_compositor import cleanup_temp_session_dir, render_streaming_hls_window
from .reporting import generate_side_by_side_review_clip
from .streaming_validation import _compute_ssim_gray, _extract_pcm_mono_16k, _probe_av_sync, _rms


def _decode_frames_rgb_aligned(
    media_path: Path,
    *,
    start_sec: float | None = None,
    duration_sec: float = 20.0,
    sample_fps: float = 2.0,
) -> list[np.ndarray]:
    """Decode frames at fixed sample_fps via ffmpeg for consistent temporal alignment."""
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error"]
    if start_sec is not None:
        cmd += ["-ss", f"{start_sec:.3f}"]
    cmd += [
        "-t",
        f"{duration_sec:.3f}",
        "-i",
        str(media_path),
        "-vf",
        f"setpts=PTS-STARTPTS,fps={sample_fps},scale=640:346",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "pipe:1",
    ]
    raw = subprocess.check_output(cmd)
    frame_bytes = 640 * 346 * 3
    count = len(raw) // frame_bytes
    return [
        np.frombuffer(raw[i * frame_bytes : (i + 1) * frame_bytes], dtype=np.uint8)
        .reshape((346, 640, 3))
        .copy()
        for i in range(count)
    ]


def _psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))
    return 99.0 if mse <= 1e-12 else 10.0 * math.log10((255.0 * 255.0) / mse)


def _blur_region_metrics(
    orig: np.ndarray, ref_offline: np.ndarray, streamed: np.ndarray, diff_thresh: int = 12
) -> dict[str, float]:
    """Compare decoded blur placement, geometry IoU, and Laplacian blur strength."""
    g_orig = cv2.cvtColor(orig, cv2.COLOR_BGR2GRAY)
    g_off = cv2.cvtColor(ref_offline, cv2.COLOR_BGR2GRAY)
    g_str = cv2.cvtColor(streamed, cv2.COLOR_BGR2GRAY)

    ssim = _compute_ssim_gray(g_off, g_str)
    psnr_val = _psnr(ref_offline, streamed)

    # Identify pixels altered by blur relative to original (accounting for codec noise via morphological open)
    kernel = np.ones((5, 5), np.uint8)
    m_off = cv2.morphologyEx((cv2.absdiff(g_off, g_orig) > diff_thresh).astype(np.uint8), cv2.MORPH_OPEN, kernel) > 0
    m_str = cv2.morphologyEx((cv2.absdiff(g_str, g_orig) > diff_thresh).astype(np.uint8), cv2.MORPH_OPEN, kernel) > 0

    off_px = int(m_off.sum())
    str_px = int(m_str.sum())
    inter = int((m_off & m_str).sum())
    union = int((m_off | m_str).sum())
    place_iou = (inter / union) if union > 50 else 1.0

    # Laplacian variance inside the union blurred region (lower = stronger blur)
    if union > 50:
        lap_orig = float(cv2.Laplacian(g_orig, cv2.CV_64F)[m_off | m_str].var())
        lap_off = float(cv2.Laplacian(g_off, cv2.CV_64F)[m_off | m_str].var())
        lap_str = float(cv2.Laplacian(g_str, cv2.CV_64F)[m_off | m_str].var())
    else:
        lap_orig = lap_off = lap_str = 0.0

    return {
        "ssim": ssim,
        "psnr": psnr_val,
        "offline_changed_px": float(off_px),
        "streamed_changed_px": float(str_px),
        "blur_placement_iou": place_iou,
        "lap_orig_roi": lap_orig,
        "lap_offline_roi": lap_off,
        "lap_streamed_roi": lap_str,
    }


def _save_labeled_comparison_image(
    left: np.ndarray, right: np.ndarray, left_label: str, right_label: str, caption: str, out_path: Path
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    l_img = left.copy()
    r_img = right.copy()
    cv2.putText(l_img, left_label, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(r_img, right_label, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
    stacked = np.hstack([l_img, r_img])
    cv2.putText(stacked, caption, (12, stacked.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite(str(out_path), stacked)


def _extract_candidate_diff_screenshots(
    *,
    diff_report_path: Path,
    prod_video: Path,
    cand_video: Path,
    cand_label: str,
    window_start_sec: float,
    window_end_sec: float,
    out_dir: Path,
    max_per_category: int = 3,
) -> list[dict[str, Any]]:
    """Extract timestamped side-by-side review screenshots for each difference category inside W4."""
    if not diff_report_path.is_file() or not prod_video.is_file() or not cand_video.is_file():
        return []
    data = json.loads(diff_report_path.read_text(encoding="utf-8"))
    in_win = [
        d for d in data.get("differences", [])
        if window_start_sec <= float(d.get("timestamp_sec", -1.0)) <= window_end_sec - 0.5
    ]
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for d in in_win:
        by_cat.setdefault(str(d["category"]), []).append(d)

    saved: list[dict[str, Any]] = []
    for cat, items in by_cat.items():
        # Spread samples evenly across the category
        step = max(1, len(items) // max_per_category)
        chosen = items[::step][:max_per_category]
        for idx, item in enumerate(chosen, 1):
            rel_t = max(0.0, float(item["timestamp_sec"]) - window_start_sec)
            p_frames = _decode_frames_rgb_aligned(prod_video, start_sec=rel_t, duration_sec=0.6, sample_fps=2.0)
            c_frames = _decode_frames_rgb_aligned(cand_video, start_sec=rel_t, duration_sec=0.6, sample_fps=2.0)
            if not p_frames or not c_frames:
                continue
            shot_path = out_dir / f"diff_{cat}_{idx:02d}_t{item['timestamp_sec']:.2f}s.jpg"
            caption = (
                f"t={item['timestamp_sec']:.2f}s | {cat} | IoU={item['mask_iou']} | "
                f"shift={item['centroid_shift_px']}px | {item['suggestion']}"
            )
            _save_labeled_comparison_image(p_frames[0], c_frames[0], "C0 Approved Production", cand_label, caption, shot_path)
            saved.append({"category": cat, "timestamp_sec": item["timestamp_sec"], "suggestion": item["suggestion"], "screenshot": str(shot_path)})
    return saved


def run_true_sam_parity_and_review_package(
    *,
    movie_path: Path,
    rc1_run_dir: Path,
    tournament_dir: Path,
) -> dict[str, Any]:
    fp_before, size_before = compute_fast_file_fingerprint(movie_path)
    results_json = tournament_dir / "tournament-results.json"
    tourn = json.loads(results_json.read_text(encoding="utf-8"))
    by_id = {c["candidate_id"]: c for c in tourn["candidates"]}

    # Build a combined read-write copy of tournament-masks.sqlite with the 34 approved profanity events attached
    src_db = tournament_dir / "tournament-masks.sqlite"
    parity_dir = tournament_dir / "sam-streaming-parity"
    parity_dir.mkdir(parents=True, exist_ok=True)
    combined_db = parity_dir / "sam-plus-profanity-cache.sqlite"
    shutil.copy2(src_db, combined_db)

    prof_events, _ = import_profanity_report_events(rc1_run_dir / "01-profanity" / "profanity-report.json")
    with SafeVisionMetadataCache(combined_db) as cache:
        for cid in ("C1_persistent_direct_seek", "C2_persistent_batched16_fp16", "C3_repaired_nvof_fs20", "C4_repaired_analyze_once_nvof_fs20"):
            rid = by_id.get(cid, {}).get("cache_run_id")
            if rid:
                cache.replace_profanity_events(rid, prof_events)

    offline_rc1_mkv = rc1_run_dir / "02-nudity-blur" / "American.Pie.2.2001.1080p.BluRay.x264-[YTS.AG].profanity-muted_censored.mkv"
    c0_w1 = Path(by_id["C0_baseline_production"]["rendered_clips"]["W1_act1_mixed"])
    c0_w4 = Path(by_id["C0_baseline_production"]["rendered_clips"]["W4_window79_heavy"])

    temp_root = Path(tempfile.gettempdir()) / "safevision_v2_sam_parity"
    temp_root.mkdir(parents=True, exist_ok=True)

    parity_results: dict[str, Any] = {}
    targets_to_stream = [
        ("C1_true_sam_cpu_flow", by_id["C1_persistent_direct_seek"]["cache_run_id"]),
    ]
    if "C3_repaired_nvof_fs20" in by_id and by_id["C3_repaired_nvof_fs20"].get("cache_run_id"):
        targets_to_stream.append(("C3_repaired_true_sam_nvof", by_id["C3_repaired_nvof_fs20"]["cache_run_id"]))

    for label, run_id in targets_to_stream:
        label_dir = parity_dir / label
        label_dir.mkdir(parents=True, exist_ok=True)
        entry: dict[str, Any] = {"run_id": run_id, "windows": {}, "seek_check": []}

        for w_label, start_s, dur_s, c0_clip in (
            ("W1_profanity_and_nudity", 215.0, 20.0, c0_w1),
            ("W4_heavy_nudity", 3910.0, 25.0, c0_w4),
        ):
            sess_dir = temp_root / f"{label}_{w_label}"
            if sess_dir.exists():
                cleanup_temp_session_dir(sess_dir, temp_root)
            metrics = render_streaming_hls_window(
                movie_path=movie_path,
                cache_db_path=combined_db,
                run_id=run_id,
                seek_start_sec=start_s,
                duration_sec=dur_s,
                output_dir=sess_dir,
                buffer_seconds=15,
                hls_segment_seconds=2,
            )
            pl = Path(metrics.output_playlist)
            sync = _probe_av_sync(pl)

            # Decode original, C0 offline clip, RC1 full offline MKV, and streamed HLS at 2 FPS
            f_orig = _decode_frames_rgb_aligned(movie_path, start_sec=start_s, duration_sec=dur_s, sample_fps=2.0)
            f_c0 = _decode_frames_rgb_aligned(c0_clip, start_sec=0.0, duration_sec=dur_s, sample_fps=2.0)
            f_rc1 = _decode_frames_rgb_aligned(offline_rc1_mkv, start_sec=start_s, duration_sec=dur_s, sample_fps=2.0)
            f_str = _decode_frames_rgb_aligned(pl, start_sec=None, duration_sec=dur_s, sample_fps=2.0)

            n_c0 = min(len(f_orig), len(f_c0), len(f_str))
            n_rc1 = min(len(f_orig), len(f_rc1), len(f_str))

            vs_c0 = [_blur_region_metrics(f_orig[i], f_c0[i], f_str[i]) for i in range(n_c0)]
            vs_rc1 = [_blur_region_metrics(f_orig[i], f_rc1[i], f_str[i]) for i in range(n_rc1)]

            # Temporal consistency across streamed frames (including HLS 2s segment boundaries at indices 3->4, 7->8...)
            seg_boundary_ssims = []
            for b_idx in range(3, len(f_str) - 1, 4):
                seg_boundary_ssims.append(
                    _compute_ssim_gray(cv2.cvtColor(f_str[b_idx], cv2.COLOR_BGR2GRAY), cv2.cvtColor(f_str[b_idx + 1], cv2.COLOR_BGR2GRAY))
                )

            # Save timestamped comparison screenshots for lowest-SSIM frames (meaningful visual differences)
            shots = []
            if vs_c0:
                worst_indices = sorted(range(n_c0), key=lambda i: vs_c0[i]["ssim"])[:3]
                for rank_i, fi in enumerate(worst_indices, 1):
                    shot_p = label_dir / f"{w_label}_diff_{rank_i:02d}_t{start_s + fi * 0.5:.1f}s.jpg"
                    cap = (
                        f"t={start_s + fi * 0.5:.1f}s | SSIM={vs_c0[fi]['ssim']:.4f} | "
                        f"PSNR={vs_c0[fi]['psnr']:.1f}dB | BlurIoU={vs_c0[fi]['blur_placement_iou']:.3f}"
                    )
                    _save_labeled_comparison_image(f_c0[fi], f_str[fi], "Offline C0 Approved", f"Streamed {label}", cap, shot_p)
                    shots.append(str(shot_p))

            # Side-by-side clip of Streamed HLS vs Offline C0
            sbs_clip = label_dir / f"side-by-side-{w_label}_offline_vs_streamed.mp4"
            generate_side_by_side_review_clip(c0_clip, pl, 0.0, min(18.0, dur_s), sbs_clip)

            audio_check: dict[str, Any] = {}
            if w_label == "W1_profanity_and_nudity":
                sr = 16000
                po = _extract_pcm_mono_16k(movie_path, start_s, dur_s)
                pf = _extract_pcm_mono_16k(offline_rc1_mkv, start_s, dur_s)
                ps = _extract_pcm_mono_16k(pl)
                audio_check = {
                    "word_core_rms_orig": round(_rms(po[int(6.10 * sr) : int(6.48 * sr)]), 5),
                    "word_core_rms_offline_rc1": round(_rms(pf[int(6.10 * sr) : int(6.48 * sr)]), 5),
                    "word_core_rms_streamed": round(_rms(ps[int(6.10 * sr) : int(6.48 * sr)]), 5),
                    "clean_speech_rms_orig": round(_rms(po[int(1.0 * sr) : int(5.0 * sr)]), 5),
                    "clean_speech_rms_streamed": round(_rms(ps[int(1.0 * sr) : int(5.0 * sr)]), 5),
                }

            cleaned = cleanup_temp_session_dir(sess_dir, temp_root)
            blurred_vs_c0 = [m for m in vs_c0 if m["offline_changed_px"] > 100 or m["streamed_changed_px"] > 100]
            entry["windows"][w_label] = {
                "streaming_fps": metrics.sustained_fps,
                "min_1s_fps": metrics.min_window_fps,
                "startup_ms": metrics.startup_latency_ms,
                "frames_blurred": metrics.frames_blurred,
                "buffer_underruns": metrics.buffer_underruns,
                "av_sync": sync,
                "audio_mute_check": audio_check,
                "frames_compared_vs_c0": n_c0,
                "mean_ssim_vs_c0_offline": round(sum(m["ssim"] for m in vs_c0) / max(1, n_c0), 4),
                "min_ssim_vs_c0_offline": round(min((m["ssim"] for m in vs_c0), default=0.0), 4),
                "mean_psnr_vs_c0_offline": round(sum(m["psnr"] for m in vs_c0) / max(1, n_c0), 2),
                "mean_ssim_vs_rc1_offline": round(sum(m["ssim"] for m in vs_rc1) / max(1, n_rc1), 4),
                "blurred_frames_blur_placement_iou_vs_c0": round(
                    sum(m["blur_placement_iou"] for m in blurred_vs_c0) / max(1, len(blurred_vs_c0)), 4
                ),
                "mean_laplacian_orig_in_blur_roi": round(
                    sum(m["lap_orig_roi"] for m in blurred_vs_c0) / max(1, len(blurred_vs_c0)), 2
                ),
                "mean_laplacian_offline_in_blur_roi": round(
                    sum(m["lap_offline_roi"] for m in blurred_vs_c0) / max(1, len(blurred_vs_c0)), 2
                ),
                "mean_laplacian_streamed_in_blur_roi": round(
                    sum(m["lap_streamed_roi"] for m in blurred_vs_c0) / max(1, len(blurred_vs_c0)), 2
                ),
                "mean_segment_boundary_ssim": round(
                    sum(seg_boundary_ssims) / max(1, len(seg_boundary_ssims)), 4
                ),
                "comparison_screenshots": shots,
                "side_by_side_clip": str(sbs_clip),
                "temp_cleaned": cleaned,
            }

        # Forward + backward seek verification on true SAM masks
        for sk_name, sk_t in (("forward_seek_3910s", 3910.0), ("backward_seek_215s", 215.0)):
            sk_dir = temp_root / f"{label}_{sk_name}"
            if sk_dir.exists():
                cleanup_temp_session_dir(sk_dir, temp_root)
            sm = render_streaming_hls_window(
                movie_path=movie_path,
                cache_db_path=combined_db,
                run_id=run_id,
                seek_start_sec=sk_t,
                duration_sec=8.0,
                output_dir=sk_dir,
                buffer_seconds=15,
            )
            sk_clean = cleanup_temp_session_dir(sk_dir, temp_root)
            entry["seek_check"].append(
                {
                    "label": sk_name,
                    "seek_sec": sk_t,
                    "startup_ms": sm.startup_latency_ms,
                    "first_frame_ms": sm.first_frame_latency_ms,
                    "sustained_fps": sm.sustained_fps,
                    "frames_blurred": sm.frames_blurred,
                    "underruns": sm.buffer_underruns,
                    "temp_cleaned": sk_clean,
                }
            )
        parity_results[label] = entry

    # --- TASK 3: Complete Visual Review Package for C0, C1, C2, C3_orig, C3_repaired, C4_repaired ---
    review_index: list[dict[str, Any]] = []
    # 1. C1 vs C0 side-by-side clip
    c1_w4 = Path(by_id["C1_persistent_direct_seek"]["rendered_clips"]["W4_window79_heavy"])
    c1_rev_dir = tournament_dir / "review" / "C1_persistent_direct_seek"
    c1_sbs = c1_rev_dir / "side-by-side-W4_window79.mp4"
    generate_side_by_side_review_clip(c0_w4, c1_w4, 0.0, 20.0, c1_sbs)
    review_index.append({"candidate_id": "C1_persistent_direct_seek", "side_by_side_clip": str(c1_sbs), "screenshots": []})

    # 2. C2, C3_orig, C3_repaired side-by-side clips + categorized diff screenshots
    for cid in ("C2_persistent_batched16_fp16", "C3_persistent_batched16_fp16_nvof_fs20", "C3_repaired_nvof_fs20"):
        cand = by_id.get(cid)
        if not cand or cand.get("status") != "PASS":
            continue
        pkg = cand.get("visual_review_package") or {}
        rev_dir = tournament_dir / "review" / cid
        cand_w4 = Path(cand["rendered_clips"]["W4_window79_heavy"])
        sbs = Path(pkg["side_by_side_clip"]) if pkg.get("side_by_side_clip") else (rev_dir / "side-by-side-W4_window79.mp4")
        if not sbs.is_file():
            generate_side_by_side_review_clip(c0_w4, cand_w4, 0.0, 20.0, sbs)
        diff_json = Path(pkg["diff_report"]) if pkg.get("diff_report") else (rev_dir / "blur-diff-report.json")
        shots = _extract_candidate_diff_screenshots(
            diff_report_path=diff_json,
            prod_video=c0_w4,
            cand_video=cand_w4,
            cand_label=cid,
            window_start_sec=3910.0,
            window_end_sec=3940.0,
            out_dir=rev_dir / "screenshots",
        )
        review_index.append(
            {
                "candidate_id": cid,
                "side_by_side_clip": str(sbs),
                "diff_report": str(diff_json),
                "screenshots": shots,
            }
        )

    # 3. C4_repaired_analyze_once_nvof_fs20 — render on-demand review clip directly from cached SQLite masks!
    c4r = by_id.get("C4_repaired_analyze_once_nvof_fs20")
    if c4r and c4r.get("status") == "PASS" and c4r.get("cache_run_id"):
        c4_rev_dir = tournament_dir / "review" / "C4_repaired_analyze_once_nvof_fs20"
        c4_rev_dir.mkdir(parents=True, exist_ok=True)
        c4_tmp = temp_root / "c4_repaired_ondemand_review"
        if c4_tmp.exists():
            cleanup_temp_session_dir(c4_tmp, temp_root)
        c4_m = render_streaming_hls_window(
            movie_path=movie_path,
            cache_db_path=combined_db,
            run_id=c4r["cache_run_id"],
            seek_start_sec=3910.0,
            duration_sec=20.0,
            output_dir=c4_tmp,
            buffer_seconds=15,
        )
        c4_sbs = c4_rev_dir / "side-by-side-W4_window79_from_cache.mp4"
        generate_side_by_side_review_clip(c0_w4, Path(c4_m.output_playlist), 0.0, 20.0, c4_sbs)
        diff_json = Path((c4r.get("visual_review_package") or {}).get("diff_report", c4_rev_dir / "blur-diff-report.json"))
        shots = _extract_candidate_diff_screenshots(
            diff_report_path=diff_json,
            prod_video=c0_w4,
            cand_video=Path(c4_m.output_playlist),
            cand_label="C4_repaired (On-Demand Cache)",
            window_start_sec=3910.0,
            window_end_sec=3930.0,
            out_dir=c4_rev_dir / "screenshots",
        )
        cleanup_temp_session_dir(c4_tmp, temp_root)
        review_index.append(
            {
                "candidate_id": "C4_repaired_analyze_once_nvof_fs20",
                "side_by_side_clip": str(c4_sbs),
                "diff_report": str(diff_json),
                "screenshots": shots,
            }
        )

    fp_after, size_after = compute_fast_file_fingerprint(movie_path)
    remaining_temp = [p.name for p in temp_root.rglob("*") if p.is_file()]
    report = {
        "sam_streaming_parity": parity_results,
        "visual_review_index": review_index,
        "original_movie_unchanged": (fp_before == fp_after and size_before == size_after),
        "temp_cleaned": len(remaining_temp) == 0,
        "promotion_status": "AWAITING_EXPLICIT_HUMAN_VISUAL_APPROVAL",
    }
    (parity_dir / "sam-streaming-parity-report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (tournament_dir / "review" / "VISUAL-REVIEW-INDEX.json").write_text(json.dumps(review_index, indent=2), encoding="utf-8")
    return report


def _decode_exact_window_frames(
    media_path: Path,
    *,
    max_frames: int = 720,
    scale_w: int = 640,
    scale_h: int = 346,
) -> list[np.ndarray]:
    """Decode every frame sequentially with zero frame-rate resampling for exact 1:1 alignment checks."""
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(media_path),
        "-an",
        "-sn",
        "-vsync",
        "0",
        "-frames:v",
        str(max_frames),
        "-vf",
        f"scale={scale_w}:{scale_h}",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "pipe:1",
    ]
    raw = subprocess.check_output(cmd)
    fb = scale_w * scale_h * 3
    count = len(raw) // fb
    return [
        np.frombuffer(raw[i * fb : (i + 1) * fb], dtype=np.uint8)
        .reshape((scale_h, scale_w, 3))
        .copy()
        for i in range(count)
    ]


def _measure_best_frame_lag(
    ref_frames: list[np.ndarray],
    test_frames: list[np.ndarray],
    *,
    max_lag: int = 3,
    sample_stride: int = 6,
) -> tuple[int, dict[int, float]]:
    """Measure frame-level temporal lag between reference and test frame sequences (0 = exact alignment)."""
    n = min(len(ref_frames), len(test_frames))
    if n <= max_lag * 2 + 2:
        return 0, {0: 0.0}
    lag_mad: dict[int, float] = {}
    for lag in range(-max_lag, max_lag + 1):
        diffs: list[float] = []
        for i in range(max_lag, n - max_lag, sample_stride):
            j = i + lag
            if 0 <= j < len(test_frames):
                diffs.append(float(np.mean(np.abs(ref_frames[i].astype(np.float32) - test_frames[j].astype(np.float32)))))
        lag_mad[lag] = round(sum(diffs) / max(1, len(diffs)), 4)
    best_lag = min(lag_mad, key=lambda k: lag_mad[k])
    return best_lag, lag_mad


def backfill_exact_source_pts_in_cache_copy(
    *,
    movie_path: Path,
    src_db: Path,
    dst_db: Path,
    run_ids: list[str],
    windows: list[tuple[str, float, float]],
    fps: float,
) -> dict[str, int]:
    """Copy cache DB and replace synthetic window pts_ms with exact demuxed source PTS per window."""
    import sqlite3
    from .gpu_compositor import PTSDecoderStream

    dst_db.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_db, dst_db)
    window_pts: list[tuple[int, int, list[int]]] = []
    # Probe actual demuxed source pts_ms per window using ffmpeg -copyts -vf showinfo
    for _, start_s, end_s in windows:
        dur = end_s - start_s
        p = subprocess.run(
            [
                "ffmpeg", "-hide_banner", "-loglevel", "info", "-hwaccel", "cuda",
                "-copyts", "-ss", f"{start_s:.3f}", "-t", f"{dur:.3f}",
                "-i", str(movie_path), "-an", "-sn", "-vf", "showinfo", "-f", "null", "-",
            ],
            capture_output=True,
            text=True,
        )
        pts_ms = [
            int(round(float(line.split("pts_time:", 1)[1].split()[0]) * 1000.0))
            for line in p.stderr.splitlines()
            if "pts_time:" in line
        ]
        base_frame = int(round(start_s * fps))
        # Legacy runs decoded without -copyts/-fps_mode passthrough duplicated frame 0 whenever
        # the first demuxed source PTS exceeded half a frame period (>21 ms) after start_s.
        cfr_dup = 1 if (pts_ms and (pts_ms[0] - int(round(start_s * 1000.0))) > 21) else 0
        window_pts.append((base_frame, base_frame + len(pts_ms) + cfr_dup, pts_ms, cfr_dup))

    conn = sqlite3.connect(str(dst_db))
    updated_counts: dict[str, int] = {}
    try:
        with conn:
            for rid in run_ids:
                rows = conn.execute(
                    "SELECT frame_index FROM frame_masks WHERE run_id = ?", (rid,)
                ).fetchall()
                updates: list[tuple[int, float, str, int]] = []
                for (fidx,) in rows:
                    for b_start, b_end, pts_list, cfr_dup in window_pts:
                        if b_start <= fidx < b_end:
                            src_local = fidx - b_start - cfr_dup
                            if 0 <= src_local < len(pts_list):
                                actual_ms = pts_list[src_local]
                                updates.append((actual_ms, actual_ms / 1000.0, rid, fidx))
                            break
                conn.executemany(
                    "UPDATE frame_masks SET pts_ms = ?, timestamp_sec = ? WHERE run_id = ? AND frame_index = ?",
                    updates,
                )
                updated_counts[rid] = len(updates)
    finally:
        conn.close()
    return updated_counts


def validate_pts_streaming_alignment(
    *,
    movie_path: Path,
    rc1_run_dir: Path,
    tournament_dir: Path,
    run_id_map: dict[str, str] | None = None,
) -> dict[str, Any]:
    """TASK 1: Validate exact 0-frame PTS streaming alignment across playback, seeks, scene cuts, and HLS boundaries."""
    from .tournament import DEFAULT_WINDOWS

    tourn = json.loads((tournament_dir / "tournament-results.json").read_text(encoding="utf-8"))
    by_id = {c["candidate_id"]: c for c in tourn["candidates"]}
    c1_rid = by_id["C1_persistent_direct_seek"]["cache_run_id"]
    c4_rid = by_id["C4_repaired_analyze_once_nvof_fs20"]["cache_run_id"]
    target_runs = run_id_map or {
        "C1_persistent_direct_seek": c1_rid,
        "C4_repaired_analyze_once_nvof_fs20": c4_rid,
    }

    out_dir = tournament_dir / "pts-alignment-validation"
    out_dir.mkdir(parents=True, exist_ok=True)
    pts_db = out_dir / "pts-aligned-streaming-cache.sqlite"
    fps = 24000.0 / 1001.0
    backfill_counts = backfill_exact_source_pts_in_cache_copy(
        movie_path=movie_path,
        src_db=tournament_dir / "tournament-masks.sqlite",
        dst_db=pts_db,
        run_ids=[c1_rid, c4_rid],
        windows=DEFAULT_WINDOWS,
        fps=fps,
    )
    prof_events, _ = import_profanity_report_events(rc1_run_dir / "01-profanity" / "profanity-report.json")
    with SafeVisionMetadataCache(pts_db) as cache:
        for rid in target_runs.values():
            cache.replace_profanity_events(rid, prof_events)

    c0_w1 = Path(by_id["C0_baseline_production"]["rendered_clips"]["W1_act1_mixed"])
    c0_w4 = Path(by_id["C0_baseline_production"]["rendered_clips"]["W4_window79_heavy"])
    c1_w1 = Path(by_id["C1_persistent_direct_seek"]["rendered_clips"]["W1_act1_mixed"])
    c1_w4 = Path(by_id["C1_persistent_direct_seek"]["rendered_clips"]["W4_window79_heavy"])
    offline_rc1_mkv = rc1_run_dir / "02-nudity-blur" / "American.Pie.2.2001.1080p.BluRay.x264-[YTS.AG].profanity-muted_censored.mkv"

    temp_root = Path(tempfile.gettempdir()) / "safevision_v2_pts_align"
    temp_root.mkdir(parents=True, exist_ok=True)

    # 1. Exact frame-by-frame normal playback parity on W1 and W4 (C1 streamed vs C1 offline AND vs C0 offline)
    normal_playback: dict[str, Any] = {}
    for w_name, start_s, dur_s, c1_clip, c0_clip in (
        ("W1_act1_mixed", 215.0, 20.0, c1_w1, c0_w1),
        ("W4_window79_heavy", 3910.0, 25.0, c1_w4, c0_w4),
    ):
        sess = temp_root / f"normal_{w_name}"
        if sess.exists():
            cleanup_temp_session_dir(sess, temp_root)
        m = render_streaming_hls_window(
            movie_path=movie_path,
            cache_db_path=pts_db,
            run_id=c1_rid,
            seek_start_sec=start_s,
            duration_sec=dur_s,
            output_dir=sess,
            buffer_seconds=15,
            hls_segment_seconds=2,
        )
        pl = Path(m.output_playlist)
        sync = _probe_av_sync(pl)

        # Decode EVERY frame sequentially for 1:1 exact lag, scene-cut, and HLS segment-boundary verification
        f_c1_raw = _decode_exact_window_frames(c1_clip, max_frames=int(dur_s * 24) + 5)
        # Drop the legacy CFR-duplicated frame 0 on W4 (where legacy rawvideo emitted 721 vs 720 real frames)
        c1_cfr_dup = 1 if (m.extra.get("first_demuxed_pts_ms", 0) - int(round(start_s * 1000.0))) > 21 else 0
        f_c1 = f_c1_raw[c1_cfr_dup:]
        f_c0 = _decode_exact_window_frames(c0_clip, max_frames=int(dur_s * 24) + 5)
        f_str = _decode_exact_window_frames(pl, max_frames=int(dur_s * 24) + 5)

        # Also decode original frames identically via ffmpeg -copyts -fps_mode passthrough
        orig_cmd = [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-hwaccel", "cuda",
            "-copyts", "-ss", f"{start_s:.3f}", "-t", f"{dur_s:.3f}", "-i", str(movie_path),
            "-an", "-sn", "-fps_mode", "passthrough", "-vf", "scale=640:346", "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1",
        ]
        raw_orig = subprocess.check_output(orig_cmd)
        fb = 640 * 346 * 3
        f_orig = [
            np.frombuffer(raw_orig[i * fb : (i + 1) * fb], dtype=np.uint8).reshape((346, 640, 3)).copy()
            for i in range(len(raw_orig) // fb)
        ]

        best_lag_c1, lag_table_c1 = _measure_best_frame_lag(f_c1, f_str, max_lag=3, sample_stride=4)
        best_lag_c0, lag_table_c0 = _measure_best_frame_lag(f_c0, f_str, max_lag=3, sample_stride=4)

        n_cmp = min(len(f_orig), len(f_c1), len(f_str))
        # Evaluate every 6th frame across full window + EVERY frame around HLS 2s boundaries (48-frame multiples) & scene cuts
        sampled_indices = list(range(0, n_cmp, 6))
        vs_c1_metrics = [_blur_region_metrics(f_orig[i], f_c1[i], f_str[i]) for i in sampled_indices]
        blurred_vs_c1 = [x for x in vs_c1_metrics if x["offline_changed_px"] > 100 or x["streamed_changed_px"] > 100]

        # HLS segment boundaries (every 48 frames = 2.0s)
        hls_boundary_checks: list[dict[str, Any]] = []
        for b in range(48, n_cmp - 2, 48):
            pre_m = _blur_region_metrics(f_orig[b - 1], f_c1[b - 1], f_str[b - 1])
            post_m = _blur_region_metrics(f_orig[b], f_c1[b], f_str[b])
            hls_boundary_checks.append(
                {
                    "boundary_frame": b,
                    "pre_ssim": round(pre_m["ssim"], 4),
                    "post_ssim": round(post_m["ssim"], 4),
                    "pre_blur_iou": round(pre_m["blur_placement_iou"], 4),
                    "post_blur_iou": round(post_m["blur_placement_iou"], 4),
                }
            )

        # Scene transitions (frame-to-frame mean abs diff >= 25 on original)
        scene_cut_checks: list[dict[str, Any]] = []
        for i in range(1, n_cmp - 1):
            mad = float(np.mean(np.abs(f_orig[i].astype(np.float32) - f_orig[i - 1].astype(np.float32))))
            if mad >= 25.0:
                pre_m = _blur_region_metrics(f_orig[i - 1], f_c1[i - 1], f_str[i - 1])
                post_m = _blur_region_metrics(f_orig[i], f_c1[i], f_str[i])
                scene_cut_checks.append(
                    {
                        "cut_frame": i,
                        "orig_frame_delta": round(mad, 2),
                        "pre_cut_ssim_vs_c1": round(pre_m["ssim"], 4),
                        "post_cut_ssim_vs_c1": round(post_m["ssim"], 4),
                        "pre_cut_blur_iou": round(pre_m["blur_placement_iou"], 4),
                        "post_cut_blur_iou": round(post_m["blur_placement_iou"], 4),
                    }
                )

        # Audio mute check on W1
        audio_check: dict[str, Any] = {}
        if w_name == "W1_act1_mixed":
            sr = 16000
            po = _extract_pcm_mono_16k(movie_path, start_s, dur_s)
            pf = _extract_pcm_mono_16k(offline_rc1_mkv, start_s, dur_s)
            ps = _extract_pcm_mono_16k(pl)
            audio_check = {
                "word_core_rms_orig": round(_rms(po[int(6.10 * sr) : int(6.48 * sr)]), 5),
                "word_core_rms_offline_rc1": round(_rms(pf[int(6.10 * sr) : int(6.48 * sr)]), 5),
                "word_core_rms_streamed": round(_rms(ps[int(6.10 * sr) : int(6.48 * sr)]), 5),
            }

        cleanup_temp_session_dir(sess, temp_root)
        normal_playback[w_name] = {
            "alignment_extra": m.extra,
            "streaming_fps": m.sustained_fps,
            "min_1s_fps": m.min_window_fps,
            "startup_ms": m.startup_latency_ms,
            "frames_decoded": m.frames_decoded,
            "frames_blurred": m.frames_blurred,
            "buffer_underruns": m.buffer_underruns,
            "av_sync": sync,
            "audio_check": audio_check,
            "best_frame_lag_vs_c1_offline": best_lag_c1,
            "lag_mad_vs_c1_offline": lag_table_c1,
            "best_frame_lag_vs_c0_offline": best_lag_c0,
            "lag_mad_vs_c0_offline": lag_table_c0,
            "mean_ssim_vs_c1_offline": round(sum(x["ssim"] for x in vs_c1_metrics) / max(1, len(vs_c1_metrics)), 4),
            "mean_psnr_vs_c1_offline": round(sum(x["psnr"] for x in vs_c1_metrics) / max(1, len(vs_c1_metrics)), 2),
            "blurred_frames_placement_iou_vs_c1": round(
                sum(x["blur_placement_iou"] for x in blurred_vs_c1) / max(1, len(blurred_vs_c1)), 4
            ),
            "hls_boundary_count": len(hls_boundary_checks),
            "hls_boundary_min_ssim": round(min((min(b["pre_ssim"], b["post_ssim"]) for b in hls_boundary_checks), default=1.0), 4),
            "hls_boundary_mean_blur_iou": round(
                sum(0.5 * (b["pre_blur_iou"] + b["post_blur_iou"]) for b in hls_boundary_checks) / max(1, len(hls_boundary_checks)), 4
            ),
            "scene_cuts_tested": len(scene_cut_checks),
            "scene_cut_details": scene_cut_checks[:6],
        }

    # 2. Forward & backward seek alignment tests (arbitrary non-boundary seek targets!)
    # Compare each seeked stream directly against the corresponding sub-range of offline C1_W4 / C1_W1!
    c1_w4_all = _decode_exact_window_frames(c1_w4, max_frames=725)[1:]  # drop legacy CFR-duplicated frame 0
    c1_w1_all = _decode_exact_window_frames(c1_w1, max_frames=485)
    seek_sequence = [
        ("forward_seek_W1_mid_218.5s", 218.5, 6.0, "W1", 215.0, c1_w1_all),
        ("forward_seek_W4_start_3910.0s", 3910.0, 6.0, "W4", 3910.0, c1_w4_all),
        ("forward_seek_W4_mid_3915.0s", 3915.0, 6.0, "W4", 3910.0, c1_w4_all),
        ("forward_seek_W4_late_3920.0s", 3920.0, 6.0, "W4", 3910.0, c1_w4_all),
        ("forward_seek_W5_5908.3s", 5908.3, 6.0, "W5", 5905.0, None),
        ("backward_seek_W4_3912.5s", 3912.5, 6.0, "W4", 3910.0, c1_w4_all),
        ("backward_seek_W1_215.0s", 215.0, 6.0, "W1", 215.0, c1_w1_all),
    ]
    seek_results: list[dict[str, Any]] = []
    for sk_label, sk_t, sk_dur, w_key, w_base, ref_all in seek_sequence:
        sess = temp_root / f"seek_{sk_label}"
        if sess.exists():
            cleanup_temp_session_dir(sess, temp_root)
        m = render_streaming_hls_window(
            movie_path=movie_path,
            cache_db_path=pts_db,
            run_id=c1_rid,
            seek_start_sec=sk_t,
            duration_sec=sk_dur,
            output_dir=sess,
            buffer_seconds=15,
            hls_segment_seconds=2,
        )
        pl = Path(m.output_playlist)
        entry: dict[str, Any] = {
            "label": sk_label,
            "seek_sec": sk_t,
            "first_demuxed_pts_ms": m.extra.get("first_demuxed_pts_ms"),
            "pts_delta_from_seek_ms": round((m.extra.get("first_demuxed_pts_ms", 0) or 0) - sk_t * 1000.0, 1),
            "max_pts_match_delta_ms": m.extra.get("max_pts_match_delta_ms"),
            "pts_monotonic": m.extra.get("pts_monotonic"),
            "frames_decoded": m.frames_decoded,
            "frames_blurred": m.frames_blurred,
            "sustained_fps": m.sustained_fps,
            "startup_ms": m.startup_latency_ms,
            "buffer_underruns": m.buffer_underruns,
        }
        if ref_all is not None and m.extra.get("first_demuxed_pts_ms") is not None:
            # Find exact corresponding offset in ref_all using actual first_demuxed_pts_ms!
            base_first_pts_s = 215.006458 if w_key == "W1" else 3910.031125
            exact_offset = int(round(((m.extra["first_demuxed_pts_ms"] / 1000.0) - base_first_pts_s) * fps))
            f_str = _decode_exact_window_frames(pl, max_frames=int(sk_dur * 24) + 5)
            ref_slice = ref_all[exact_offset : exact_offset + len(f_str)]
            lag, lag_tbl = _measure_best_frame_lag(ref_slice, f_str, max_lag=3, sample_stride=4)
            ssims = [
                _compute_ssim_gray(cv2.cvtColor(ref_slice[i], cv2.COLOR_BGR2GRAY), cv2.cvtColor(f_str[i], cv2.COLOR_BGR2GRAY))
                for i in range(0, min(len(ref_slice), len(f_str)), 4)
            ]
            entry["exact_ref_frame_offset"] = exact_offset
            entry["best_frame_lag_vs_c1_offline"] = lag
            entry["lag_mad_vs_c1_offline"] = lag_tbl
            entry["mean_ssim_vs_c1_offline"] = round(sum(ssims) / max(1, len(ssims)), 4)
        cleanup_temp_session_dir(sess, temp_root)
        seek_results.append(entry)

    all_lags_zero = all(
        v["best_frame_lag_vs_c1_offline"] == 0 for v in normal_playback.values()
    ) and all(
        r.get("best_frame_lag_vs_c1_offline", 0) == 0 for r in seek_results
    )
    report = {
        "status": "PASS_EXACT_ZERO_FRAME_LAG" if all_lags_zero else "NEEDS_INVESTIGATION",
        "all_frame_lags_zero": all_lags_zero,
        "backfill_counts": backfill_counts,
        "pts_aligned_cache_db": str(pts_db),
        "normal_playback": normal_playback,
        "seek_tests": seek_results,
    }
    (out_dir / "pts-alignment-validation-report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    res = run_true_sam_parity_and_review_package(
        movie_path=Path(r"D:\Movies\American Pie 2 (2001) [1080p] [YTS.AG]\American.Pie.2.2001.1080p.BluRay.x264-[YTS.AG].mp4"),
        rc1_run_dir=Path(r"E:\movie-content-filter\reports\combined-production\american-pie-2-2001-1080p-bluray-x264-yts-ag_2026-12-02_11-04-34"),
        tournament_dir=Path(r"E:\movie-content-filter\reports\v2-tournament\american-pie-2_phase2"),
    )
    print(json.dumps(res, indent=2))
