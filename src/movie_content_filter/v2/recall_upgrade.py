"""SafeVision 2.2 recall upgrade: batched 1:1 native-resolution tiled dark-scene pass + wide-context OpenCLIP rescues.

Why: at 1080p the full-frame EraX (512 px) / YOLO26 (640 px) / NudeNet (640 px) passes shrink small or dark
subjects (surveillance footage, mirror reflections, dim closets) below detectability, while monochrome or
second-breast shots can be caught by full-frame 640m even when EraX/YOLO26 miss them. This module:
  1. Batches NudeNet 640m on CUDA (batch_size=32) for 4-6x faster dark-frame tiled + full-frame scanning.
  2. Guards every rescue with a wide upper-body/head OpenCLIP check + FACE_MALE + FEMALE_BREAST_COVERED
     vetoes so muscular shirtless men (300) and clothed/edge objects never slip through.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any

import cv2
import numpy as np

from ..detection.erax_progressive_scanner_v2 import VariantDetection
from .clip_verifier import enhance_dark_bgr
from .fp_filter import (
    FPFilterConfig,
    YOLO26_EXPOSED_CLASS_MAP,
    _group_detections_into_tracks,
    _is_below_face,
    _nearest_context_frame,
    box_center_distance,
    box_containment,
    box_iou,
)

TILE_W = 640
TILE_H = 520
TILED_STRIDE = 8
_ERAX_NORM = {
    "nipple": "NIPPLE_EXPOSED",
    "vagina": "FEMALE_GENITALIA_EXPOSED",
    "penis": "MALE_GENITALIA_EXPOSED",
    "anus": "ANUS_EXPOSED",
}
_CONTEXT_CLASSES = ("FACE_FEMALE", "FACE_MALE", "FEMALE_BREAST_EXPOSED", "FEMALE_GENITALIA_EXPOSED", "MALE_BREAST_EXPOSED")


def make_640m_tiles(frame: np.ndarray) -> list[tuple[int, int, np.ndarray]]:
    """3x2 overlapping near-1:1 tiles (720x540 -> 120px horizontal seam overlap so subjects at x=640/1280 are never sliced)."""
    h, w = frame.shape[:2]
    tw = min(w, 720)
    th = min(h, max(520, int(round(h * 0.56))))
    xs = [0, (w - tw) // 2, max(0, w - tw)] if w > tw + 64 else [0]
    ys = [0, max(0, h - th)] if h > th + 32 else [0]
    return [(x1, y1, frame[y1 : y1 + th, x1 : x1 + tw]) for y1 in ys for x1 in xs]


def _wide_upper_body_box(frame_shape: tuple[int, ...], bx: list[float]) -> list[float]:
    """Expand a candidate chest box to include head/face/shoulders/arms so OpenCLIP sees male vs female context."""
    h, w = int(frame_shape[0]), int(frame_shape[1])
    bw = max(40.0, float(bx[2]) - float(bx[0]))
    bh = max(40.0, float(bx[3]) - float(bx[1]))
    cx = 0.5 * (float(bx[0]) + float(bx[2]))
    cy = 0.5 * (float(bx[1]) + float(bx[3]))
    return [
        max(0.0, cx - 2.2 * bw),
        max(0.0, cy - 3.2 * bh),
        min(float(w), cx + 2.2 * bw),
        min(float(h), cy + 1.5 * bh),
    ]


def _run_640m_batch(verifier_640m: Any, imgs: list[np.ndarray], batch_size: int = 32) -> list[list[tuple[str, float, list[float]]]]:
    """Use batched CUDA ONNX inference when available, falling back to detect_frame for test doubles."""
    if not imgs:
        return []
    batch_fn = getattr(verifier_640m, "detect_batch", None)
    if callable(batch_fn):
        return batch_fn(imgs, batch_size=batch_size)
    return [verifier_640m.detect_frame(im) for im in imgs]


def run_tiled_pass(
    *,
    frames: list[np.ndarray],
    frame_pts_ms: list[int],
    fps: float,
    erax_model: Any,
    yolo26_model: Any,
    enhanced_per_frame: dict[int, list[VariantDetection]],
    y26_dets: list[dict[str, Any]],
    y26_context_by_frame: dict[int, list[tuple[str, float, list[float]]]],
    verifier_640m: Any | None = None,
    batch_size: int = 32,
    stride: int = TILED_STRIDE,
    nudenet_stride: int = 8,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Run the tiled pass in place on the caller's detection containers; return (male_candidates, tiled_640m_candidates)."""
    erax_names = erax_model.names
    y26_names = yolo26_model.names
    idxs = list(range(0, len(frames), stride))
    if not idxs:
        return [], []
    with ThreadPoolExecutor(max_workers=8) as pool:
        enh_frames = list(pool.map(lambda i: enhance_dark_bgr(frames[i]), idxs))
    enh_by_fi = dict(zip(idxs, enh_frames))
    crops: list[np.ndarray] = []
    meta: list[tuple[int, int, int]] = []
    ff_640m_imgs: list[np.ndarray] = []
    ff_640m_fns: list[int] = []
    tile_640m_imgs: list[np.ndarray] = []
    tile_640m_meta: list[tuple[int, int, int]] = []
    tiled_640m_candidates: list[dict[str, Any]] = []
    h0, w0 = frames[0].shape[:2]
    frame_area = float(max(1, h0 * w0))

    # 3x2 tiles at stride=8 (3 FPS) for 640m on dark frames — reuse already-enhanced frames (zero duplicate CLAHE!)
    idxs_640m = set(range(0, len(frames), max(1, int(nudenet_stride))))
    for fi, efr in zip(idxs, enh_frames):
        if verifier_640m is not None and (fi % 16 == 0):
            ff_640m_imgs.append(frames[fi])
            ff_640m_fns.append(fi)
        is_dark_640m = (
            verifier_640m is not None
            and fi in idxs_640m
            and float(np.mean(frames[fi][::8, ::8])) < 85.0
        )
        is_bright_640m = (
            verifier_640m is not None
            and not is_dark_640m
            and fi in idxs_640m
        )
        for x1, y1, crop in make_640m_tiles(efr):
            crops.append(crop)
            meta.append((fi, x1, y1))
            if is_dark_640m:
                tile_640m_imgs.append(crop)
                tile_640m_meta.append((fi, x1, y1))
        if is_bright_640m:
            for x1, y1, crop_raw in make_640m_tiles(frames[fi]):
                tile_640m_imgs.append(crop_raw)
                tile_640m_meta.append((fi, x1, y1))

    if verifier_640m is not None:
        extra_dark_idxs = [fi for fi in sorted(idxs_640m) if fi not in enh_by_fi and float(np.mean(frames[fi][::8, ::8])) < 85.0]
        if extra_dark_idxs:
            with ThreadPoolExecutor(max_workers=8) as pool:
                extra_enh = list(pool.map(lambda i: enhance_dark_bgr(frames[i]), extra_dark_idxs))
            for fi, efr in zip(extra_dark_idxs, extra_enh):
                for x1, y1, crop in make_640m_tiles(efr):
                    tile_640m_imgs.append(crop)
                    tile_640m_meta.append((fi, x1, y1))

    if verifier_640m is not None and ff_640m_imgs:
        for fi, dets_640 in zip(ff_640m_fns, _run_640m_batch(verifier_640m, ff_640m_imgs, batch_size=32)):
            for hc, hs, hb in dets_640:
                fb = [round(hb[0]), round(hb[1]), round(hb[2]), round(hb[3])]
                if hc in ("FEMALE_BREAST_COVERED", "FACE_MALE", "FACE_FEMALE") and hs >= 0.35:
                    y26_context_by_frame.setdefault(fi, []).append((hc, float(hs), [float(v) for v in fb]))
                if hc == "FEMALE_BREAST_EXPOSED" and hs >= 0.42:
                    norm_c = "NIPPLE_EXPOSED"
                elif hc == "FEMALE_GENITALIA_EXPOSED" and hs >= 0.45:
                    norm_c = "FEMALE_GENITALIA_EXPOSED"
                else:
                    continue
                bw, bh = fb[2] - fb[0], fb[3] - fb[1]
                if (bw * bh) / frame_area > (0.06 if norm_c != "NIPPLE_EXPOSED" else 0.10):
                    continue
                tiled_640m_candidates.append(
                    {
                        "frame_number": fi,
                        "clip_seconds": round(fi / fps, 3),
                        "movie_seconds": round(frame_pts_ms[fi] / 1000.0, 3),
                        "source_class": f"FF_640M_{hc}",
                        "normalized_class": norm_c,
                        "confidence": round(float(hs), 4),
                        "box": fb,
                        "variants": ["ff_640m_raw"],
                        "variant_count": 2,
                        "spatial_candidate": True,
                    }
                )

    if verifier_640m is not None and tile_640m_imgs:
        th_t, tw_t = tile_640m_imgs[0].shape[:2]
        for (fi, x1, y1), dets_640 in zip(tile_640m_meta, _run_640m_batch(verifier_640m, tile_640m_imgs, batch_size=32)):
            is_bright_tile = float(np.mean(frames[fi][::8, ::8])) >= 85.0
            min_breast_tile_conf = 0.42 if is_bright_tile else 0.28
            for hc, hs, hb in dets_640:
                if hc == "FEMALE_BREAST_EXPOSED" and hs >= min_breast_tile_conf:
                    norm_c = "NIPPLE_EXPOSED"
                elif hc == "FEMALE_GENITALIA_EXPOSED" and hs >= 0.35:
                    norm_c = "FEMALE_GENITALIA_EXPOSED"
                else:
                    continue
                fb = [round(hb[0] + x1), round(hb[1] + y1), round(hb[2] + x1), round(hb[3] + y1)]
                # Skip detections sliced against an internal tile seam (the overlapping neighbor tile sees the full box)
                if (x1 > 0 and hb[0] <= 3) or (x1 + tw_t < w0 and hb[2] >= tw_t - 3):
                    continue
                if (y1 > 0 and hb[1] <= 3) or (y1 + th_t < h0 and hb[3] >= th_t - 3):
                    continue
                bw, bh = fb[2] - fb[0], fb[3] - fb[1]
                if (bw * bh) / frame_area > (0.06 if norm_c != "NIPPLE_EXPOSED" else 0.10):
                    continue
                tiled_640m_candidates.append(
                    {
                        "frame_number": fi,
                        "clip_seconds": round(fi / fps, 3),
                        "movie_seconds": round(frame_pts_ms[fi] / 1000.0, 3),
                        "source_class": f"TILED_640M_{hc}",
                        "normalized_class": norm_c,
                        "confidence": round(float(hs), 4),
                        "box": fb,
                        "variants": ["tiled_640m_enh"],
                        "variant_count": 2,
                        "spatial_candidate": True,
                    }
                )

    male_candidates: list[dict[str, Any]] = []
    for b0 in range(0, len(crops), batch_size):
        b_crops = crops[b0 : b0 + batch_size]
        b_meta = meta[b0 : b0 + batch_size]
        e_res = erax_model.predict(source=b_crops, imgsz=512, conf=0.15, device=0, half=True, verbose=False, save=False)
        y_res = yolo26_model.predict(source=b_crops, imgsz=640, conf=0.18, device=0, half=True, verbose=False, save=False)
        for (fi, x1, y1), er, yr in zip(b_meta, e_res, y_res):
            if er.boxes is not None:
                for bx, cf, ci in zip(er.boxes.xyxy.cpu().tolist(), er.boxes.conf.cpu().tolist(), er.boxes.cls.cpu().tolist()):
                    sc = str(erax_names[int(ci)]).lower()
                    if sc not in _ERAX_NORM:
                        continue
                    enhanced_per_frame.setdefault(fi, []).append(
                        VariantDetection(
                            frame_number=fi,
                            clip_seconds=fi / fps,
                            movie_seconds=frame_pts_ms[fi] / 1000.0,
                            source_class=sc,
                            normalized_class=_ERAX_NORM[sc],
                            confidence=float(cf),
                            box=[int(round(bx[0] + x1)), int(round(bx[1] + y1)), int(round(bx[2] + x1)), int(round(bx[3] + y1))],
                            variant="tiled_enh",
                            spatial_candidate=True,
                        )
                    )
            if yr.boxes is None:
                continue
            for bx, cf, ci in zip(yr.boxes.xyxy.cpu().tolist(), yr.boxes.conf.cpu().tolist(), yr.boxes.cls.cpu().tolist()):
                cn = str(y26_names[int(ci)])
                fbox = [float(bx[0] + x1), float(bx[1] + y1), float(bx[2] + x1), float(bx[3] + y1)]
                if cn in _CONTEXT_CLASSES:
                    y26_context_by_frame.setdefault(fi, []).append((cn, float(cf), fbox))
                if cn in YOLO26_EXPOSED_CLASS_MAP:
                    y26_dets.append(
                        {
                            "frame_number": fi,
                            "clip_seconds": round(fi / fps, 3),
                            "movie_seconds": round(frame_pts_ms[fi] / 1000.0, 3),
                            "source_class": cn,
                            "normalized_class": YOLO26_EXPOSED_CLASS_MAP[cn],
                            "confidence": round(float(cf), 4),
                            "box": [round(v) for v in fbox],
                            "variants": ["yolo26_tiled"],
                            "variant_count": 1,
                            "spatial_candidate": True,
                        }
                    )
                elif cn == "MALE_BREAST_EXPOSED" and float(cf) >= 0.18 and max(fbox[2] - fbox[0], fbox[3] - fbox[1]) <= 300.0:
                    male_candidates.append(
                        {
                            "frame_number": fi,
                            "clip_seconds": round(fi / fps, 3),
                            "movie_seconds": round(frame_pts_ms[fi] / 1000.0, 3),
                            "source_class": "MALE_BREAST_EXPOSED_CLIP_CHECK",
                            "normalized_class": "NIPPLE_EXPOSED",
                            "confidence": round(float(cf), 4),
                            "box": [round(v) for v in fbox],
                            "variants": ["yolo26_tiled_mislabeled"],
                            "variant_count": 1,
                            "spatial_candidate": True,
                        }
                    )
    return male_candidates, tiled_640m_candidates


def _dedupe_frame_boxes(dets: list[dict[str, Any]], iou_thr: float = 0.35) -> list[dict[str, Any]]:
    """Keep all distinct non-overlapping detections per frame (so both breasts & multiple reflections survive)."""
    ordered = sorted(dets, key=lambda d: -float(d["confidence"]))
    kept: list[dict[str, Any]] = []
    for d in ordered:
        if not any(box_iou(d["box"], k["box"]) >= iou_thr for k in kept):
            kept.append(d)
    return kept


def _context_blocks_breast(
    bx: list[float],
    ctx: list[tuple[str, float, list[float]]],
) -> bool:
    """Return True if box is inside a FACE (eye/lip FP), below FACE_MALE, or overlaps FEMALE_BREAST_COVERED."""
    # Never blur inside a detected face (prevents close-up eye/areola FPs like Mulholland Drive 00:24:48 / 01:04:29 / 01:51:07)
    if any(c in ("FACE_FEMALE", "FACE_MALE") and s >= 0.35 and box_containment(bx, cb) >= 0.45 for c, s, cb in ctx):
        return True
    has_female_face_above = any(c == "FACE_FEMALE" and s >= 0.35 and _is_below_face(bx, cb) for c, s, cb in ctx)
    if not has_female_face_above:
        if any(c == "FACE_MALE" and s >= 0.45 and _is_below_face(bx, cb) for c, s, cb in ctx):
            return True
    has_same_exposed = any(c == "FEMALE_BREAST_EXPOSED" and s >= 0.35 and box_iou(bx, cb) >= 0.15 for c, s, cb in ctx)
    if not has_same_exposed:
        has_covered_breast = any(c == "FEMALE_BREAST_COVERED" and s >= 0.40 for c, s, cb in ctx)
        if any(
            c == "FEMALE_BREAST_COVERED" and s >= 0.40 and (box_iou(bx, cb) >= 0.08 or box_center_distance(bx, cb) <= 320.0)
            for c, s, cb in ctx
        ):
            return True
        if has_covered_breast and any(
            c == "ARMPITS_EXPOSED" and s >= 0.45 and box_iou(bx, cb) >= 0.25
            for c, s, cb in ctx
        ):
            return True
    if any(c == "FEMALE_BREAST_COVERED" and s >= 0.35 and box_iou(bx, cb) >= 0.20 for c, s, cb in ctx):
        return True
    return False


def run_rescues(
    *,
    frames: list[np.ndarray],
    frame_pts_ms: list[int],
    fps: float,
    filtered: list[dict[str, Any]],
    merged: list[dict[str, Any]],
    y26_context_by_frame: dict[int, list[tuple[str, float, list[float]]]],
    male_candidates: list[dict[str, Any]],
    tiled_640m_candidates: list[dict[str, Any]] | None = None,
    verifier_640m: Any,
    clip_verifier: Any,
) -> list[dict[str, Any]]:
    """Rescue A (breasts above genitalia) + Rescue B (CLIP-verified dark/mislabeled) + Rescue C (batched 640m)."""
    if not frames:
        return []
    h, w = frames[0].shape[:2]
    max_breast_dim = 0.32 * min(h, w)
    rescued: list[dict[str, Any]] = []

    gen_by_frame: dict[int, list[dict[str, Any]]] = {}
    nip_by_frame: dict[int, list[dict[str, Any]]] = {}
    for d in filtered:
        fn = int(d["frame_number"])
        if d["normalized_class"] == "FEMALE_GENITALIA_EXPOSED":
            gen_by_frame.setdefault(fn, []).append(d)
        elif d["normalized_class"] == "NIPPLE_EXPOSED":
            nip_by_frame.setdefault(fn, []).append(d)

    # Rescue A: zoomed 1:1 640m directly above a confirmed genitalia box that has no chest blur above it
    for fn in sorted(gen_by_frame)[::2]:
        for gd in gen_by_frame[fn]:
            gb = gd["box"]
            gx, gy = 0.5 * (gb[0] + gb[2]), 0.5 * (gb[1] + gb[3])
            if any(
                abs(0.5 * (nd["box"][0] + nd["box"][2]) - gx) <= 180 and 30 <= gy - 0.5 * (nd["box"][1] + nd["box"][3]) <= 320
                for nd in nip_by_frame.get(fn, [])
            ):
                continue
            x1, x2 = max(0, int(gx - 220)), min(w, int(gx + 220))
            y1, y2 = max(0, int(gy - 340)), min(h, int(gy + 120))
            if (x2 - x1) < 96 or (y2 - y1) < 96:
                continue
            region = frames[fn][y1:y2, x1:x2]
            for crop_img in (region, enhance_dark_bgr(region)):
                found = False
                for hc, hs, hb in verifier_640m.detect_frame(crop_img):
                    if hc != "FEMALE_BREAST_EXPOSED" or hs < 0.30:
                        continue
                    fb = [round(hb[0] + x1), round(hb[1] + y1), round(hb[2] + x1), round(hb[3] + y1)]
                    if fb[3] > gy + 20 or max(fb[2] - fb[0], fb[3] - fb[1]) > max_breast_dim:
                        continue
                    rescued.append(
                        {
                            "frame_number": fn,
                            "clip_seconds": round(fn / fps, 3),
                            "movie_seconds": round(frame_pts_ms[fn] / 1000.0, 3),
                            "source_class": "GENITALIA_ZOOM640M_BREAST",
                            "normalized_class": "NIPPLE_EXPOSED",
                            "confidence": round(float(hs), 4),
                            "box": fb,
                            "variants": ["genitalia_upper_zoom640m"],
                            "variant_count": 2,
                            "spatial_candidate": True,
                        }
                    )
                    found = True
                if found:
                    break

    # Rescue B: tiled EraX/YOLO26 breast hits + mislabeled male chests, gated by dark-frame/conf floor,
    # wide upper-body OpenCLIP anti-male check, FACE_MALE, and FEMALE_BREAST_COVERED context.
    pool: list[dict[str, Any]] = list(male_candidates)
    for d in merged:
        if d.get("normalized_class") == "NIPPLE_EXPOSED":
            v = d.get("variants") or []
            if "tiled_enh" in v or "yolo26_tiled" in v:
                pool.append(d)
    pool = [d for d in pool if max(d["box"][2] - d["box"][0], d["box"][3] - d["box"][1]) <= max_breast_dim]
    cand_tracks = _group_detections_into_tracks(
        pool, FPFilterConfig(track_max_frame_gap=24, track_min_iou=0.05, track_max_center_dist_px=180.0)
    )
    for tr in cand_tracks:
        by_f: dict[int, dict[str, Any]] = {}
        for d in tr:
            fn = int(d["frame_number"])
            if fn not in by_f or float(d["confidence"]) > float(by_f[fn]["confidence"]):
                by_f[fn] = d
        fns = sorted(by_f)
        if len(fns) < 2:
            continue
        covered = sum(
            1
            for fn in fns
            if any(box_center_distance(by_f[fn]["box"], nd["box"]) <= 120.0 for nd in nip_by_frame.get(fn, []))
        )
        if covered >= 0.7 * len(fns):
            continue
        max_conf = max(float(by_f[fn]["confidence"]) for fn in fns)
        # v2.2: On bright daylight frames (luma >= 90), don't accept weak low-conf (<0.30) tiled hits
        mid_fn = fns[len(fns) // 2]
        mid_luma = float(np.mean(frames[mid_fn][::8, ::8]))
        if mid_luma >= 90.0 and max_conf < 0.30:
            continue
        # Reject tiny out-of-focus background specs (< 40px max dim) with weak confidence
        max_box_dim = max(max(by_f[fn]["box"][2] - by_f[fn]["box"][0], by_f[fn]["box"][3] - by_f[fn]["box"][1]) for fn in fns)
        if max_box_dim < 40.0 and max_conf < 0.55:
            continue

        s_idx = [0, len(fns) // 2, len(fns) - 1] if len(fns) >= 3 else list(range(len(fns)))
        s_fns = sorted({fns[i] for i in s_idx})
        fem_ok = 0
        vetoed = False
        is_large_mislabeled = any(
            by_f[fn].get("source_class") == "MALE_BREAST_EXPOSED_CLIP_CHECK"
            and max(by_f[fn]["box"][2] - by_f[fn]["box"][0], by_f[fn]["box"][3] - by_f[fn]["box"][1]) > 135.0
            for fn in fns
        )
        for fn in s_fns:
            bx = by_f[fn]["box"]
            ctx = _nearest_context_frame(y26_context_by_frame, fn)
            if _context_blocks_breast(bx, ctx):
                vetoed = True
                break
            raw = clip_verifier.verify_chest_region(frames[fn], bx)
            enh = clip_verifier.verify_chest_region(enhance_dark_bgr(frames[fn]), bx)
            wide = clip_verifier.verify_chest_region(frames[fn], _wide_upper_body_box(frames[fn].shape, bx))
            # v2.2 Wide upper-body anti-male guard (kills muscular Spartans, long-haired Stelios, edge sleeves)
            if wide.male_prob >= 0.55 and wide.female_breast_prob < 0.35:
                vetoed = True
                break
            if is_large_mislabeled and wide.male_prob >= 0.20:
                vetoed = True
                break
            if raw.male_prob >= 0.20 and enh.male_prob >= 0.15:
                vetoed = True
                break
            min_f_raw = 0.90 if is_large_mislabeled else 0.85
            min_f_enh = 0.90 if is_large_mislabeled else 0.88
            raw_pass = raw.female_breast_prob >= min_f_raw and raw.male_prob <= 0.10 and raw.clothed_other_prob <= 0.15
            enh_pass = enh.female_breast_prob >= min_f_enh and enh.male_prob <= 0.08 and enh.clothed_other_prob <= 0.12
            if raw_pass or enh_pass:
                fem_ok += 1
        if not vetoed and fem_ok >= min(2, len(s_fns)):
            by_f_all: dict[int, list[dict[str, Any]]] = {}
            for d in tr:
                by_f_all.setdefault(int(d["frame_number"]), []).append(d)
            for fn in fns:
                rescued.extend(_dedupe_frame_boxes(by_f_all[fn]))

    # Rescue C: persistent batched 640m CUDA tracks (full-frame raw >=0.42 + dark-frame 1:1 tiled >=0.28)
    if tiled_640m_candidates:
        t640_tracks = _group_detections_into_tracks(
            tiled_640m_candidates,
            FPFilterConfig(track_max_frame_gap=24, track_min_iou=0.05, track_max_center_dist_px=160.0),
        )
        for tr in t640_tracks:
            cls_c = str(tr[0]["normalized_class"])
            by_f_all: dict[int, list[dict[str, Any]]] = {}
            for d in tr:
                by_f_all.setdefault(int(d["frame_number"]), []).append(d)
            fns = sorted(by_f_all)
            is_strong_ff = any(
                "ff_640m_raw" in (d.get("variants") or []) and float(d["confidence"]) >= 0.72 for d in tr
            )
            if len(fns) < 2 and not is_strong_ff:
                continue
            s_idx = [0, len(fns) // 2, len(fns) - 1] if len(fns) >= 3 else list(range(len(fns)))
            s_fns = sorted({fns[i] for i in s_idx})
            veto_votes = 0
            for fn in s_fns:
                best_d = max(by_f_all[fn], key=lambda x: float(x["confidence"]))
                bx = best_d["box"]
                conf_d = float(best_d["confidence"])
                if cls_c == "NIPPLE_EXPOSED":
                    ctx = _nearest_context_frame(y26_context_by_frame, fn)
                    if _context_blocks_breast(bx, ctx):
                        veto_votes += 1
                        continue
                    raw = clip_verifier.verify_chest_region(frames[fn], bx)
                    enh = clip_verifier.verify_chest_region(enhance_dark_bgr(frames[fn]), bx)
                    wide = clip_verifier.verify_chest_region(frames[fn], _wide_upper_body_box(frames[fn].shape, bx))
                    # v2.2 Wide upper-body anti-male guard (kills 300 Spartans, battle smoke, ExM edge/sleeve),
                    # unless BOTH 640m (>=0.42) AND brightened OpenCLIP (f>=0.70, m<=0.20) strongly confirm a dark female breast
                    # (e.g. 300 00:17:31 Oracle floating in dark blue smoke).
                    has_fem_face_above = any(
                        c == "FACE_FEMALE" and s >= 0.45 and _is_below_face(bx, cb) for c, s, cb in ctx
                    ) and not any(c == "FACE_MALE" and s >= 0.45 and _is_below_face(bx, cb) for c, s, cb in ctx)
                    strong_dark_female = (
                        (
                            conf_d >= 0.42
                            and enh.female_breast_prob >= 0.70
                            and enh.male_prob <= 0.20
                            and float(np.mean(frames[fn][::8, ::8])) < 65.0
                        )
                        or (raw.female_breast_prob >= 0.80 and raw.male_prob <= 0.15)
                        or (has_fem_face_above and conf_d >= 0.60)
                    )
                    if (not strong_dark_female) and wide.male_prob >= 0.55 and wide.female_breast_prob < 0.35:
                        veto_votes += 1
                        continue
                    is_male = (raw.male_prob >= 0.65 and raw.female_breast_prob < 0.25) and (enh.male_prob >= 0.45)
                    is_clothed = (
                        (raw.clothed_other_prob >= 0.70 and raw.female_breast_prob < 0.25)
                        or (wide.clothed_other_prob >= 0.65 and wide.female_breast_prob < 0.25)
                        or (enh.clothed_other_prob >= 0.45 and enh.female_breast_prob < 0.30 and conf_d < 0.45)
                    )
                    # Low-conf (<0.45) tiled 640m needs positive OpenCLIP female signal (kills ExM 01:03:29 & smoke)
                    weak_unconfirmed = (
                        conf_d < 0.45
                        and raw.female_breast_prob < 0.40
                        and enh.female_breast_prob < 0.50
                    )
                    # Tiny (<45px) or frame-edge low-conf detections need strong wide female context
                    touches_edge = bx[0] <= 4 or bx[2] >= (w - 4) or bx[1] <= 4 or bx[3] >= (h - 4)
                    edge_non_skin_bokeh = False
                    if touches_edge and conf_d < 0.60:
                        ix1, iy1 = max(0, int(bx[0])), max(0, int(bx[1]))
                        ix2, iy2 = min(w, int(bx[2])), min(h, int(bx[3]))
                        crop_c = frames[fn][iy1:iy2, ix1:ix2]
                        if crop_c.size > 0:
                            mean_b = float(np.mean(crop_c[:, :, 0]))
                            mean_g = float(np.mean(crop_c[:, :, 1]))
                            mean_r = float(np.mean(crop_c[:, :, 2]))
                            mean_cr = float(np.mean(cv2.cvtColor(crop_c, cv2.COLOR_BGR2YCrCb)[:, :, 1]))
                            # Cool blue-gray night fog or green foliage bokeh on frame edge (zero warm skin chroma)
                            if (mean_cr < 124.0 and (mean_r - mean_g) < -8.0) or (
                                mean_cr < 127.0 and (mean_r - mean_b) < -2.0 and float(np.std(crop_c)) < 25.0
                            ):
                                edge_non_skin_bokeh = True
                    b_max_dim = max(bx[2] - bx[0], bx[3] - bx[1])
                    tiny_or_edge_fp = (
                        ((b_max_dim < 45.0 or touches_edge) and conf_d < 0.60 and wide.female_breast_prob < 0.50)
                        or (b_max_dim < 38.0 and wide.clothed_other_prob >= 0.30)
                        or edge_non_skin_bokeh
                    )
                    if is_male or is_clothed or weak_unconfirmed or tiny_or_edge_fp:
                        veto_votes += 1
                        continue
                elif cls_c in ("FEMALE_GENITALIA_EXPOSED", "MALE_GENITALIA_EXPOSED", "ANUS_EXPOSED"):
                    gx, gy = 0.5 * (bx[0] + bx[2]), 0.5 * (bx[1] + bx[3])
                    upper_box = [max(0.0, gx - 80.0), max(0.0, gy - 240.0), gx + 80.0, max(10.0, gy - 80.0)]
                    cs_up = clip_verifier.verify_chest_region(frames[fn], upper_box)
                    if cs_up.clothed_other_prob >= 0.85 and cs_up.female_breast_prob < 0.15:
                        veto_votes += 1
                        continue
                    vgen = getattr(clip_verifier, "verify_genitalia_region", None)
                    if vgen is not None:
                        gs_t = vgen(frames[fn], bx)
                        bw_g = max(40.0, float(bx[2]) - float(bx[0]))
                        bh_g = max(40.0, float(bx[3]) - float(bx[1]))
                        pbox_g = [
                            max(0.0, gx - 3.5 * bw_g),
                            max(0.0, gy - 6.0 * bh_g),
                            min(float(w), gx + 3.5 * bw_g),
                            min(float(h), gy + 3.0 * bh_g),
                        ]
                        gs_w = vgen(frames[fn], pbox_g)
                        if gs_t.non_nude_prob >= 0.92 or gs_w.non_nude_prob >= 0.95:
                            veto_votes += 1
                            continue
            vetoed = veto_votes * 2 >= len(s_fns)
            if not vetoed:
                for fn in fns:
                    existing = nip_by_frame.get(fn, []) if cls_c == "NIPPLE_EXPOSED" else gen_by_frame.get(fn, [])
                    for d_keep in _dedupe_frame_boxes(by_f_all[fn]):
                        # Skip boxes already covered by Layer 3 filtered detections (prevents duplicate SAM keyframes!)
                        if any(box_iou(d_keep["box"], ex["box"]) >= 0.25 for ex in existing):
                            continue
                        rescued.append(d_keep)

    return rescued
