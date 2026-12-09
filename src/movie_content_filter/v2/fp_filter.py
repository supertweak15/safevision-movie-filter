"""3-Layer False-Positive Suppression Filter for SafeVision 2.0 (Isolated Experimental Module).

Eliminates common non-nude false positives (male chests, arms/armpits, hands, faces,
stomachs, covered breasts/dresses, and clothed shorts/groin) without sacrificing recall
on genuine exposed nudity.

Layers:
  1. Zero-Cost All-Class YOLO26 Veto: reads all 19 anatomy classes from yolo26s-nsfw_v2.pt
     in the same single forward pass and vetoes boxes overlapped/contained by male-chest
     or non-nude anatomy/clothing classes, plus male-torso context directly under FACE_MALE.
  2. Per-Class Confidence Floors & Pre-SAM Spatial Track Persistence: drops low-confidence
     single-pass noise (e.g. 0.12 shorts/hands glitches) and 1-frame isolated blips before
     SAM 2.1 or optical-flow propagation runs.
  3. Fast Keyframe-Only NudeNet 640m.onnx Track Verifier: runs models/640m.onnx ONLY on
     1-3 representative frames per surviving candidate spatial track to reject male chests
     and non-nude regions while confirming genuine exposed nudity (with a dual-detector
     low-light safety net).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from .clip_verifier import (
    ChestClipScore,
    ClipSemanticVerifier,
    ScreenNudityClipScore,
    enhance_dark_bgr,
    is_illuminated_screen_frame,
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
NUDENET_640M_MODEL = PROJECT_ROOT / "models" / "640m.onnx"

# YOLO26s-nsfw_v2 all-class taxonomy
YOLO26_EXPOSED_CLASS_MAP: dict[str, str] = {
    "FEMALE_BREAST_EXPOSED": "NIPPLE_EXPOSED",
    "FEMALE_GENITALIA_EXPOSED": "FEMALE_GENITALIA_EXPOSED",
    "MALE_GENITALIA_EXPOSED": "MALE_GENITALIA_EXPOSED",
    "ANUS_EXPOSED": "ANUS_EXPOSED",
}

YOLO26_NON_NUDE_VETO_CLASSES: set[str] = {
    "HAND",
    "FACE_MALE",
    "FACE_FEMALE",
    "BELLY_EXPOSED",
    "BELLY_COVERED",
    "ARMPITS_EXPOSED",
    "ARMPITS_COVERED",
    "FEET_EXPOSED",
    "FEET_COVERED",
    "FEMALE_BREAST_COVERED",
    "FEMALE_GENITALIA_COVERED",
    "BUTTOCKS_COVERED",
    "ANUS_COVERED",
}

NUDENET_640M_EXPOSED_MAP: dict[str, str] = {
    "FEMALE_BREAST_EXPOSED": "NIPPLE_EXPOSED",
    "FEMALE_GENITALIA_EXPOSED": "FEMALE_GENITALIA_EXPOSED",
    "MALE_GENITALIA_EXPOSED": "MALE_GENITALIA_EXPOSED",
    "ANUS_EXPOSED": "ANUS_EXPOSED",
    "BUTTOCKS_EXPOSED": "BUTTOCKS_EXPOSED",
}

NUDENET_640M_NON_NUDE_VETO_CLASSES: set[str] = {
    "ARMPITS_EXPOSED",
    "ARMPITS_COVERED",
    "BELLY_EXPOSED",
    "BELLY_COVERED",
    "FACE_FEMALE",
    "FACE_MALE",
    "FEET_EXPOSED",
    "FEET_COVERED",
    "FEMALE_BREAST_COVERED",
    "FEMALE_GENITALIA_COVERED",
    "BUTTOCKS_COVERED",
    "ANUS_COVERED",
}


@dataclass(frozen=True)
class FPFilterConfig:
    """Tunable parameters for the 3-layer false-positive suppression filter."""

    # Layer 1: YOLO26 all-class veto
    yolo26_breast_min_conf: float = 0.28
    yolo26_genitalia_min_conf: float = 0.30
    male_breast_veto_min_conf: float = 0.22
    male_breast_veto_ratio: float = 0.45
    non_nude_veto_min_conf: float = 0.25
    non_nude_veto_ratio: float = 0.70
    male_face_min_conf: float = 0.45
    female_face_min_conf: float = 0.45
    male_torso_override_breast_conf: float = 0.80

    # Layer 2: EraX per-class confidence floors & track persistence
    erax_nipple_min_conf: float = 0.20
    erax_genitalia_min_conf: float = 0.30
    erax_genitalia_multivariant_min_conf: float = 0.22
    track_max_frame_gap: int = 12
    track_min_iou: float = 0.10
    track_max_center_dist_px: float = 220.0
    min_track_detections: int = 2
    single_frame_high_conf_override: float = 0.72

    # Layer 3: Keyframe-only 640m.onnx track verification
    enable_640m_verifier: bool = True
    nudenet_640m_exposed_min_conf: float = 0.30
    nudenet_640m_male_breast_veto_conf: float = 0.26
    nudenet_640m_male_face_veto_conf: float = 0.50
    nudenet_640m_female_face_min_conf: float = 0.45
    nudenet_640m_non_nude_veto_conf: float = 0.35
    same_torso_male_pec_dist_px: float = 185.0
    max_verify_frames_per_track: int = 5
    # Low-light / partial-view safety net (when 640m misses dark frames but both EraX & YOLO26 strongly agree)
    dual_detector_erax_min_conf: float = 0.30
    dual_detector_yolo26_min_conf: float = 0.62
    dual_detector_min_frames: int = 4
    erax_strong_genitalia_min_conf: float = 0.45
    erax_strong_genitalia_min_frames: int = 3

    # Wide-shot / distant small-breast zoomed 640m rescue (when 1080p->640p downscale hides <115px breasts)
    enable_small_box_zoom_640m: bool = True
    small_box_max_dim_px: float = 115.0
    small_box_zoom_640m_min_conf: float = 0.30
    small_box_yolo_min_conf: float = 0.45

    # Fix #1: OpenCLIP person-crop shirtless-male veto (runs ONLY on surviving NIPPLE_EXPOSED tracks)
    enable_clip_male_veto: bool = False
    clip_male_min_prob: float = 0.65
    clip_male_max_female_prob: float = 0.25
    clip_female_confirm_min_prob: float = 0.35

    # Fix #2: OpenCLIP dual-view degraded/TV-screen female nudity recovery (gated on EraX make_love)
    enable_clip_screen_recovery: bool = False
    clip_screen_erax_min_conf: float = 0.14
    clip_screen_sample_stride: int = 4
    clip_screen_full_min_prob: float = 0.85
    clip_screen_crop_min_prob: float = 0.85
    clip_screen_min_confirmed_frames: int = 4
    clip_screen_max_frame_gap: int = 24
    clip_screen_existing_margin_frames: int = 12
    clip_screen_chunk_sweep_stride: int = 24
    clip_screen_refine_radius_frames: int = 24

    # v2.1 precision upgrades (Ex Machina review: robot mesh, bottles, food, huge boxes, shirtless-man screen FPs)
    genitalia_max_dim_px: float = 450.0
    genitalia_max_area_frac: float = 0.06
    nipple_max_area_frac: float = 0.10
    nudenet_640m_genitalia_min_conf: float = 0.33
    clip_clothed_veto_min: float = 0.90
    clip_clothed_veto_max_female: float = 0.10
    clip_safety_female_min: float = 0.70
    clip_genitalia_nonnude_veto: float = 0.92
    clip_genitalia_wide_nonnude_veto: float = 0.95
    # v2.4 Recall-First Global Rules (Master Blur Audit): protect all true blurs from OpenCLIP male-chest over-veto
    # and allow strong EraX / YOLO26 tracks when 640m misses without explicit veto.
    recall_first_mode: bool = False
    recall_first_erax_min_conf: float = 0.30
    recall_first_erax_min_frames: int = 2
    recall_first_dual_erax_min_conf: float = 0.22
    recall_first_dual_yolo26_min_conf: float = 0.30
    recall_first_yolo26_min_conf: float = 0.65
    recall_first_yolo26_min_frames: int = 2
    screen_recovery_male_guard_conf: float = 0.25


@dataclass
class FPFilterStats:
    input_detections: int = 0
    dropped_layer2_floor: int = 0
    dropped_layer1_male_breast_veto: int = 0
    dropped_layer1_male_torso_context: int = 0
    dropped_layer1_non_nude_veto: int = 0
    dropped_layer2_short_track: int = 0
    tracks_evaluated_640m: int = 0
    unique_frames_verified_640m: int = 0
    tracks_kept_640m_confirmed: int = 0
    tracks_kept_dual_detector_safety: int = 0
    tracks_rejected_640m_male_breast: int = 0
    tracks_rejected_640m_non_nude: int = 0
    tracks_rejected_640m_unconfirmed: int = 0
    tracks_rejected_clip_male_chest: int = 0
    unique_crops_verified_clip: int = 0
    screen_recovery_candidates_checked: int = 0
    screen_recovery_detections_added: int = 0
    output_detections: int = 0
    verifier_elapsed_sec: float = 0.0
    clip_elapsed_sec: float = 0.0
    veto_reason_counts: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_detections": self.input_detections,
            "dropped_layer2_floor": self.dropped_layer2_floor,
            "dropped_layer1_male_breast_veto": self.dropped_layer1_male_breast_veto,
            "dropped_layer1_male_torso_context": self.dropped_layer1_male_torso_context,
            "dropped_layer1_non_nude_veto": self.dropped_layer1_non_nude_veto,
            "dropped_layer2_short_track": self.dropped_layer2_short_track,
            "tracks_evaluated_640m": self.tracks_evaluated_640m,
            "unique_frames_verified_640m": self.unique_frames_verified_640m,
            "tracks_kept_640m_confirmed": self.tracks_kept_640m_confirmed,
            "tracks_kept_dual_detector_safety": self.tracks_kept_dual_detector_safety,
            "tracks_rejected_640m_male_breast": self.tracks_rejected_640m_male_breast,
            "tracks_rejected_640m_non_nude": self.tracks_rejected_640m_non_nude,
            "tracks_rejected_640m_unconfirmed": self.tracks_rejected_640m_unconfirmed,
            "tracks_rejected_clip_male_chest": self.tracks_rejected_clip_male_chest,
            "unique_crops_verified_clip": self.unique_crops_verified_clip,
            "screen_recovery_candidates_checked": self.screen_recovery_candidates_checked,
            "screen_recovery_detections_added": self.screen_recovery_detections_added,
            "output_detections": self.output_detections,
            "verifier_elapsed_sec": round(self.verifier_elapsed_sec, 3),
            "clip_elapsed_sec": round(self.clip_elapsed_sec, 3),
            "veto_reason_counts": dict(sorted(self.veto_reason_counts.items(), key=lambda x: -x[1])),
        }


def box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix1, iy1 = max(float(a[0]), float(b[0])), max(float(a[1]), float(b[1]))
    ix2, iy2 = min(float(a[2]), float(b[2])), min(float(a[3]), float(b[3]))
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, float(a[2]) - float(a[0])) * max(0.0, float(a[3]) - float(a[1]))
    area_b = max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))
    return inter / max(area_a + area_b - inter, 1e-9)


def box_containment(inner: Sequence[float], outer: Sequence[float]) -> float:
    """Fraction of ``inner`` area contained inside ``outer``."""
    ix1, iy1 = max(float(inner[0]), float(outer[0])), max(float(inner[1]), float(outer[1]))
    ix2, iy2 = min(float(inner[2]), float(outer[2])), min(float(inner[3]), float(outer[3]))
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_inner = max(1.0, (float(inner[2]) - float(inner[0])) * (float(inner[3]) - float(inner[1])))
    return inter / area_inner


def box_center_distance(a: Sequence[float], b: Sequence[float]) -> float:
    ax, ay = 0.5 * (float(a[0]) + float(a[2])), 0.5 * (float(a[1]) + float(a[3]))
    bx, by = 0.5 * (float(b[0]) + float(b[2])), 0.5 * (float(b[1]) + float(b[3]))
    return math.hypot(ax - bx, ay - by)


def _is_below_face(box: Sequence[float], face_box: Sequence[float]) -> bool:
    """Return True if ``box`` lies in the torso zone directly below ``face_box``."""
    fx1, fy1, fx2, fy2 = [float(v) for v in face_box]
    fw = max(1.0, fx2 - fx1)
    fh = max(1.0, fy2 - fy1)
    fcx = 0.5 * (fx1 + fx2)
    bcx = 0.5 * (float(box[0]) + float(box[2]))
    bcy = 0.5 * (float(box[1]) + float(box[3]))
    dy = bcy - fy2
    return (0.15 * fh <= dy <= 4.5 * fh) and (abs(bcx - fcx) <= 2.2 * fw)


def _nearest_context_frame(
    context_by_frame: dict[int, list[tuple[str, float, list[float]]]],
    frame_number: int,
) -> list[tuple[str, float, list[float]]]:
    """Lookup YOLO26 all-class context on exact frame or nearest ±1/±2 frame (since YOLO26 runs step=2)."""
    for delta in (0, -1, 1, -2, 2):
        hits = context_by_frame.get(frame_number + delta)
        if hits is not None:
            return hits
    return []


def _group_detections_into_tracks(
    detections: list[dict[str, Any]],
    cfg: FPFilterConfig,
) -> list[list[dict[str, Any]]]:
    """Group frame-level candidate detections into spatiotemporal tracks before SAM 2.1."""
    ordered = sorted(detections, key=lambda d: (int(d["frame_number"]), -float(d["confidence"])))
    tracks: list[list[dict[str, Any]]] = []
    for det in ordered:
        f_num = int(det["frame_number"])
        cls_name = str(det["normalized_class"])
        box = det["box"]
        best_track: list[dict[str, Any]] | None = None
        best_score: tuple[float, float] | None = None
        for tr in tracks:
            prev = tr[-1]
            if str(prev["normalized_class"]) != cls_name:
                continue
            gap = f_num - int(prev["frame_number"])
            if gap < 0 or gap > cfg.track_max_frame_gap:
                continue
            ov = box_iou(prev["box"], box)
            dist = box_center_distance(prev["box"], box)
            if ov >= cfg.track_min_iou or dist <= cfg.track_max_center_dist_px:
                score = (ov, -dist)
                if best_score is None or score > best_score:
                    best_score = score
                    best_track = tr
        if best_track is not None:
            best_track.append(det)
        else:
            tracks.append([det])
    return tracks


NUDENET_640M_TRT_ENGINE = PROJECT_ROOT / "models" / "trt" / "nudenet_640m_fp16_s640_b32.engine"
_NUDENET_LABELS = (
    "FEMALE_GENITALIA_COVERED",
    "FACE_FEMALE",
    "BUTTOCKS_EXPOSED",
    "FEMALE_BREAST_EXPOSED",
    "FEMALE_GENITALIA_EXPOSED",
    "MALE_BREAST_EXPOSED",
    "ANUS_EXPOSED",
    "FEET_EXPOSED",
    "BELLY_COVERED",
    "FEET_COVERED",
    "ARMPITS_COVERED",
    "ARMPITS_EXPOSED",
    "FACE_MALE",
    "BELLY_EXPOSED",
    "MALE_GENITALIA_EXPOSED",
    "ANUS_COVERED",
    "FEMALE_BREAST_COVERED",
    "BUTTOCKS_COVERED",
)


class NudeNet640mVerifier:
    """Lazy-loaded NudeNet 640m verifier returning normalized ``(class_name, score, [x1, y1, x2, y2])``.

    Uses compiled TensorRT 11.5 dynamic-batch (1..32) engine + GPU-vectorized postprocessing when available
    (10-20x faster than nudenet's pure-Python loop), with automatic fallback to ONNX Runtime CUDA.
    """

    def __init__(
        self,
        model_path: Path = NUDENET_640M_MODEL,
        trt_engine_path: Path = NUDENET_640M_TRT_ENGINE,
    ) -> None:
        self.model_path = Path(model_path)
        self.trt_engine_path = Path(trt_engine_path)
        self._detector: Any = None
        self._trt_runtime: Any = None
        self._trt_engine: Any = None
        self._trt_context: Any = None
        self._trt_in_name: str = ""
        self._trt_out_name: str = ""

    def _ensure_loaded(self) -> None:
        if self._trt_context is not None or self._detector is not None:
            return
        if self.trt_engine_path.is_file():
            try:
                import tensorrt as trt
                import torch

                if torch.cuda.is_available():
                    logger = trt.Logger(trt.Logger.ERROR)
                    self._trt_runtime = trt.Runtime(logger)
                    self._trt_engine = self._trt_runtime.deserialize_cuda_engine(self.trt_engine_path.read_bytes())
                    if self._trt_engine is not None:
                        self._trt_context = self._trt_engine.create_execution_context()
                        for i in range(self._trt_engine.num_io_tensors):
                            tname = self._trt_engine.get_tensor_name(i)
                            if self._trt_engine.get_tensor_mode(tname) == trt.TensorIOMode.INPUT:
                                self._trt_in_name = tname
                            else:
                                self._trt_out_name = tname
                        return
            except Exception:
                self._trt_context = None
                self._trt_engine = None
                self._trt_runtime = None

        import onnxruntime as ort
        from nudenet import NudeDetector

        self._detector = NudeDetector(
            model_path=str(self.model_path),
            inference_resolution=640,
        )
        # NudeNet's __init__ leaves `providers=` commented out and silently defaults to CPU!
        # Explicitly bind CUDAExecutionProvider when available (measured 5.9x faster on RTX 5070).
        avail = ort.get_available_providers()
        if "CUDAExecutionProvider" in avail:
            try:
                self._detector.onnx_session = ort.InferenceSession(
                    str(self.model_path),
                    providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
                )
            except Exception:
                pass

    def _detect_batch_trt(
        self, frames_bgr: Sequence[np.ndarray], batch_size: int = 32
    ) -> list[list[tuple[str, float, list[float]]]]:
        import cv2
        import torch

        results: list[list[tuple[str, float, list[float]]]] = []
        bs_max = max(1, min(32, int(batch_size)))
        stream = torch.cuda.current_stream()

        for b0 in range(0, len(frames_bgr), bs_max):
            chunk = frames_bgr[b0 : b0 + bs_max]
            b_n = len(chunk)
            # Fast GPU-batched pad + resize when all frames in batch share identical (H, W) (100% of tiled & FF batches!)
            sh0 = chunk[0].shape[:2]
            if all(m.shape[:2] == sh0 for m in chunk):
                ih, iw = sh0
                max_sz = max(ih, iw)
                scale = max_sz / 640.0
                metas = [(iw, ih, scale)] * b_n
                stacked = np.stack(chunk, axis=0)  # (B, H, W, 3) uint8
                t_gpu = (
                    torch.from_numpy(stacked)
                    .to(device="cuda", non_blocking=True)[:, :, :, [2, 1, 0]]
                    .permute(0, 3, 1, 2)
                    .float()
                    .mul_(1.0 / 255.0)
                )
                if ih != max_sz or iw != max_sz:
                    t_gpu = torch.nn.functional.pad(t_gpu, (0, max_sz - iw, 0, max_sz - ih), mode="constant", value=0.0)
                inp_t = (
                    torch.nn.functional.interpolate(t_gpu, size=(640, 640), mode="bilinear", align_corners=False)
                    .contiguous()
                )
            else:
                batch_u8 = np.empty((b_n, 640, 640, 3), dtype=np.uint8)
                metas = []
                for j, mat in enumerate(chunk):
                    ih, iw = mat.shape[:2]
                    max_sz = max(ih, iw)
                    sq = mat if (ih == max_sz and iw == max_sz) else cv2.copyMakeBorder(mat, 0, max_sz - ih, 0, max_sz - iw, cv2.BORDER_CONSTANT)
                    cv2.resize(sq, (640, 640), dst=batch_u8[j], interpolation=cv2.INTER_LINEAR)
                    metas.append((iw, ih, max_sz / 640.0))
                inp_t = (
                    torch.from_numpy(batch_u8)
                    .to(device="cuda", non_blocking=True)[:, :, :, [2, 1, 0]]
                    .permute(0, 3, 1, 2)
                    .contiguous()
                    .float()
                    .mul_(1.0 / 255.0)
                )
            self._trt_context.set_input_shape(self._trt_in_name, tuple(inp_t.shape))
            out_shape = tuple(self._trt_context.get_tensor_shape(self._trt_out_name))
            out_t = torch.empty(out_shape, dtype=torch.float32, device="cuda")
            self._trt_context.set_tensor_address(self._trt_in_name, int(inp_t.data_ptr()))
            self._trt_context.set_tensor_address(self._trt_out_name, int(out_t.data_ptr()))
            self._trt_context.execute_async_v3(int(stream.cuda_stream))

            # GPU-vectorized thresholding (replaces nudenet's 8,400-iter Python loop!)
            scores_all = out_t[:, 4:, :]
            max_scores, class_ids = scores_all.max(dim=1)  # (B, 8400)
            keep_mask = max_scores >= 0.20

            for j, (iw, ih, scale) in enumerate(metas):
                idx = torch.nonzero(keep_mask[j], as_tuple=False).squeeze(1)
                if idx.numel() == 0:
                    results.append([])
                    continue
                sc_np = max_scores[j, idx].cpu().numpy()
                cid_np = class_ids[j, idx].cpu().numpy()
                xywh = out_t[j, :4, idx].transpose(0, 1).cpu().numpy()  # (K, 4)

                cx, cy, bw, bh = xywh[:, 0], xywh[:, 1], xywh[:, 2], xywh[:, 3]
                x = np.clip((cx - 0.5 * bw) * scale, 0.0, float(iw))
                y = np.clip((cy - 0.5 * bh) * scale, 0.0, float(ih))
                w_box = np.minimum(bw * scale, float(iw) - x)
                h_box = np.minimum(bh * scale, float(ih) - y)

                boxes_list = np.stack([x, y, w_box, h_box], axis=1).tolist()
                scores_list = sc_np.astype(float).tolist()
                nms_idx = cv2.dnn.NMSBoxes(boxes_list, scores_list, 0.25, 0.45)
                out_j: list[tuple[str, float, list[float]]] = []
                if len(nms_idx) > 0:
                    for ni in np.asarray(nms_idx).ravel().tolist():
                        bx_x, bx_y, bx_w, bx_h = boxes_list[ni]
                        cid = int(cid_np[ni])
                        if 0 <= cid < len(_NUDENET_LABELS):
                            out_j.append(
                                (
                                    _NUDENET_LABELS[cid],
                                    float(scores_list[ni]),
                                    [float(int(bx_x)), float(int(bx_y)), float(int(bx_x) + int(bx_w)), float(int(bx_y) + int(bx_h))],
                                )
                            )
                results.append(out_j)
        return results

    def detect_frame(self, frame_bgr: np.ndarray) -> list[tuple[str, float, list[float]]]:
        self._ensure_loaded()
        if self._trt_context is not None:
            return self._detect_batch_trt([frame_bgr], batch_size=1)[0]
        raw = self._detector.detect(frame_bgr)
        out: list[tuple[str, float, list[float]]] = []
        for item in raw:
            # NudeNet returns box as [x, y, w, h] -> convert to [x1, y1, x2, y2]
            x, y, w, h = item["box"]
            out.append((str(item["class"]), float(item["score"]), [float(x), float(y), float(x + w), float(y + h)]))
        return out

    def detect_batch(
        self, frames_bgr: Sequence[np.ndarray], batch_size: int = 32
    ) -> list[list[tuple[str, float, list[float]]]]:
        """v2.2: Batched TensorRT 11.5 CUDA inference (or ONNX fallback)."""
        if not frames_bgr:
            return []
        self._ensure_loaded()
        if self._trt_context is not None:
            return self._detect_batch_trt(frames_bgr, batch_size=batch_size)
        raw_batch = self._detector.detect_batch(list(frames_bgr), batch_size=max(1, int(batch_size)))
        results: list[list[tuple[str, float, list[float]]]] = []
        for raw in raw_batch:
            out: list[tuple[str, float, list[float]]] = []
            for item in raw:
                x, y, w, h = item["box"]
                out.append((str(item["class"]), float(item["score"]), [float(x), float(y), float(x + w), float(y + h)]))
            results.append(out)
        return results


def recover_degraded_screen_detections(
    *,
    frames: Sequence[np.ndarray],
    erax_context_frames: dict[int, float],
    existing_detections: Sequence[dict[str, Any]],
    clip_verifier: Any,
    cfg: FPFilterConfig,
    fps: float = 23.976,
    window_start_sec: float = 0.0,
    yolo26_context_by_frame: dict[int, list[tuple[str, float, list[float]]]] | None = None,
    verifier_640m_fn: Callable[[int], list[tuple[str, float, list[float]]]] | None = None,
) -> tuple[list[dict[str, Any]], int, float]:
    """Fix #2: Strictly gated dual-view OpenCLIP recovery for degraded/TV-screen female nudity.

    Runs ONLY on frames where EraX emitted ``SEXUAL_ACTIVITY_EVIDENCE`` (``make_love``)
    at or above ``cfg.clip_screen_erax_min_conf`` AND no verified spatial nudity detection
    already covers the frame within ``cfg.clip_screen_existing_margin_frames``.
    Requires dual-view confirmation (full frame + center crop >= 0.85) across at least
    ``cfg.clip_screen_min_confirmed_frames`` frames within ``cfg.clip_screen_max_frame_gap``
    to prevent single-frame flickers or clothed-scene false positives.
    """
    t0 = time.perf_counter()
    if not erax_context_frames or not frames:
        return [], 0, 0.0

    existing_frames = {int(d["frame_number"]) for d in existing_detections}
    margin = max(0, int(cfg.clip_screen_existing_margin_frames))
    has_active_make_love = any(
        0 <= int(fn) < len(frames) and float(conf) >= cfg.clip_screen_erax_min_conf
        for fn, conf in erax_context_frames.items()
    )
    if not has_active_make_love:
        return [], 0, 0.0

    def _is_uncovered(fn: int) -> bool:
        return not any(abs(fn - ef) <= margin for ef in existing_frames)

    candidate_frames = sorted(
        fn
        for fn, conf in erax_context_frames.items()
        if 0 <= int(fn) < len(frames)
        and float(conf) >= cfg.clip_screen_erax_min_conf
        and _is_uncovered(int(fn))
        and is_illuminated_screen_frame(frames[int(fn)])
    )

    stride = max(1, int(cfg.clip_screen_sample_stride))
    sampled_set: set[int] = set()
    last_fn = -10**9
    for fn in candidate_frames:
        if fn - last_fn >= stride:
            sampled_set.add(fn)
            last_fn = fn

    # Also run a sparse ~1 FPS sweep across uncovered gaps of this active make_love chunk,
    # STRICTLY gated to physically illuminated TV/monitor-in-dark-room frames so non-TV room
    # scenes (clothed bedroom/kissing) NEVER trigger false positives.
    sweep_stride = max(stride, int(cfg.clip_screen_chunk_sweep_stride))
    gap_sweep_frames: set[int] = set()
    for fn in range(0, len(frames), sweep_stride):
        if fn not in sampled_set and _is_uncovered(fn) and is_illuminated_screen_frame(frames[fn]):
            sampled_set.add(fn)
            gap_sweep_frames.add(fn)

    if not sampled_set:
        return [], 0, 0.0

    score_cache: dict[int, ScreenNudityClipScore] = {}

    def _check_frame(fn: int) -> ScreenNudityClipScore:
        if fn not in score_cache:
            score_cache[fn] = clip_verifier.verify_degraded_screen_nudity(frames[fn])
        return score_cache[fn]

    def _male_guard_blocks(fn: int) -> bool:
        """Shirtless-man frames (YOLO26 male chest / male face with no female cue) must never trigger TV recovery."""
        if not yolo26_context_by_frame:
            return False
        ctx = _nearest_context_frame(yolo26_context_by_frame, fn)
        male_chest = any(c == "MALE_BREAST_EXPOSED" and s >= cfg.screen_recovery_male_guard_conf for c, s, _ in ctx)
        male_face = any(c == "FACE_MALE" and s >= 0.45 for c, s, _ in ctx)
        female_cue = any(
            (c == "FACE_FEMALE" and s >= 0.35) or (c == "FEMALE_BREAST_EXPOSED" and s >= 0.35)
            for c, s, _ in ctx
        )
        return (male_chest or male_face) and not female_cue

    def _is_confirmed(fn: int, sc: ScreenNudityClipScore) -> bool:
        if _male_guard_blocks(fn):
            return False
        if fn in gap_sweep_frames:
            ok = (
                sc.full_pos_prob >= max(cfg.clip_screen_full_min_prob, 0.92)
                and sc.crop_pos_prob >= max(cfg.clip_screen_crop_min_prob, 0.92)
            )
        else:
            ok = (
                sc.full_pos_prob >= cfg.clip_screen_full_min_prob
                and sc.crop_pos_prob >= cfg.clip_screen_crop_min_prob
            )
        if not ok:
            return False
        # v2.3.4: Veto clothed/lingerie women in dimly lit rooms (e.g. 300 00:35:55, AP2 00:46:23 / 00:47:47)
        # when 640m or YOLO26 sees covered breasts/buttocks/genitalia without exposed breasts.
        covered_labels = ("FEMALE_BREAST_COVERED", "BUTTOCKS_COVERED", "FEMALE_GENITALIA_COVERED")
        if yolo26_context_by_frame:
            yctx = _nearest_context_frame(yolo26_context_by_frame, fn)
            if any(c in covered_labels and s >= 0.30 for c, s, _ in yctx) and not any(
                c == "FEMALE_BREAST_EXPOSED" and s >= 0.35 for c, s, _ in yctx
            ):
                return False
        if verifier_640m_fn is not None:
            dets_640 = verifier_640m_fn(fn)
            has_covered = any(c in covered_labels and s >= 0.25 for c, s, _ in dets_640)
            has_exposed = any(c == "FEMALE_BREAST_EXPOSED" and s >= 0.35 for c, s, _ in dets_640)
            if has_covered and not has_exposed:
                return False
            # Veto clothed TV news / uniformed-men broadcasts when 640m sees FACE_MALE with zero exposed nudity
            has_male_face = any(c == "FACE_MALE" and s >= 0.45 for c, s, _ in dets_640)
            if has_male_face and not has_exposed:
                return False
        # Also confirm via chest semantic verifier that the illuminated region is not clothed/male
        if hasattr(clip_verifier, "verify_chest_region"):
            fh, fw = frames[fn].shape[:2]
            cbox = [0.20 * fw, 0.15 * fh, 0.80 * fw, 0.85 * fh]
            cs_scr = clip_verifier.verify_chest_region(frames[fn], cbox)
            if cs_scr.clothed_other_prob >= 0.35 or cs_scr.male_prob >= 0.35:
                return False
        return True

    initial_confirmed: list[int] = []
    for fn in sorted(sampled_set):
        if _is_confirmed(fn, _check_frame(fn)):
            initial_confirmed.append(fn)

    # Local stride-4 refinement around every confirmed probe so shot boundaries are crisp
    refine_radius = max(0, int(cfg.clip_screen_refine_radius_frames))
    if initial_confirmed and refine_radius > 0:
        for center_fn in initial_confirmed:
            lo = max(0, center_fn - refine_radius)
            hi = min(len(frames) - 1, center_fn + refine_radius)
            for fn in range(lo, hi + 1, stride):
                if _is_uncovered(fn):
                    if fn not in erax_context_frames:
                        if not is_illuminated_screen_frame(frames[fn]):
                            continue
                        gap_sweep_frames.add(fn)
                    _check_frame(fn)

    confirmed_hits: list[tuple[int, ScreenNudityClipScore]] = [
        (fn, sc) for fn, sc in sorted(score_cache.items()) if _is_confirmed(fn, sc)
    ]

    if not confirmed_hits:
        return [], len(score_cache), time.perf_counter() - t0

    # Group temporally contiguous confirmed hits and enforce minimum cluster persistence
    clusters: list[list[tuple[int, ScreenNudityClipScore]]] = []
    for item in confirmed_hits:
        if not clusters or (item[0] - clusters[-1][-1][0]) > cfg.clip_screen_max_frame_gap:
            clusters.append([item])
        else:
            clusters[-1].append(item)

    recovered: list[dict[str, Any]] = []
    for cluster in clusters:
        if len(cluster) < cfg.clip_screen_min_confirmed_frames:
            continue
        for fn, score in cluster:
            conf_val = round(min(float(score.full_pos_prob), float(score.crop_pos_prob)), 4)
            recovered.append(
                {
                    "frame_number": int(fn),
                    "clip_seconds": round(fn / max(fps, 1.0), 3),
                    "movie_seconds": round(window_start_sec + fn / max(fps, 1.0), 3),
                    "source_class": "CLIP_DEGRADED_SCREEN_FEMALE_BREAST",
                    "normalized_class": "NIPPLE_EXPOSED",
                    "confidence": conf_val,
                    "box": [int(x) for x in score.tv_box],
                    "variants": ["erax_make_love", "clip_dual_view"],
                    "variant_count": 2,
                    "spatial_candidate": True,
                    "detection_source": "clip_degraded_screen_recovery",
                }
            )
    return recovered, len(score_cache), time.perf_counter() - t0


def filter_window_detections(
    *,
    detections: list[dict[str, Any]],
    yolo26_context_by_frame: dict[int, list[tuple[str, float, list[float]]]],
    frames: Sequence[np.ndarray] | None = None,
    verifier_fn: Callable[[np.ndarray], list[tuple[str, float, list[float]]]] | None = None,
    clip_verifier: Any | None = None,
    erax_context_frames: dict[int, float] | None = None,
    fps: float = 23.976,
    window_start_sec: float = 0.0,
    cfg: FPFilterConfig | None = None,
) -> tuple[list[dict[str, Any]], FPFilterStats]:
    """Apply the 3-layer false-positive suppression filter to one window's merged detections.

    Parameters
    ----------
    detections:
        Combined EraX + YOLO26 spatial candidate detections for one window.
    yolo26_context_by_frame:
        Mapping ``frame_number -> [(class_name, confidence, [x1, y1, x2, y2]), ...]`` from
        the all-19-class YOLO26 pass.
    frames:
        Optional window BGR frames (required when Layer 3 ``640m.onnx`` verification runs).
    verifier_fn:
        Optional callable ``frame_bgr -> [(class_name, score, [x1, y1, x2, y2])]`` (defaults
        to ``NudeNet640mVerifier`` when ``cfg.enable_640m_verifier`` is True and ``frames`` is provided).
    cfg:
        ``FPFilterConfig`` thresholds.
    """
    config = cfg or FPFilterConfig()
    stats = FPFilterStats(input_detections=len(detections))
    can_recover_screen = (
        config.enable_clip_screen_recovery
        and bool(erax_context_frames)
        and frames is not None
    )

    def _bump_reason(reason: str) -> None:
        stats.veto_reason_counts[reason] = stats.veto_reason_counts.get(reason, 0) + 1

    def _finalize_with_optional_screen_recovery(
        kept_dets: list[dict[str, Any]],
        active_clip: Any | None,
        get_640m_fn: Callable[[int], list[tuple[str, float, list[float]]]] | None = None,
    ) -> tuple[list[dict[str, Any]], FPFilterStats]:
        out = list(kept_dets)
        if can_recover_screen and frames is not None and erax_context_frames:
            cv_obj = active_clip if active_clip is not None else ClipSemanticVerifier()
            v640_cb = get_640m_fn
            if v640_cb is None and config.enable_640m_verifier and verifier_fn is not None:
                _local_640_cache: dict[int, list[tuple[str, float, list[float]]]] = {}

                def _local_get(fi: int) -> list[tuple[str, float, list[float]]]:
                    if fi not in _local_640_cache:
                        _local_640_cache[fi] = verifier_fn(frames[fi]) if 0 <= fi < len(frames) else []
                    return _local_640_cache[fi]

                v640_cb = _local_get
            rec_dets, n_checked, rec_sec = recover_degraded_screen_detections(
                frames=frames,
                erax_context_frames=erax_context_frames,
                existing_detections=out,
                clip_verifier=cv_obj,
                cfg=config,
                fps=fps,
                window_start_sec=window_start_sec,
                yolo26_context_by_frame=yolo26_context_by_frame,
                verifier_640m_fn=v640_cb,
            )
            stats.screen_recovery_candidates_checked += n_checked
            stats.screen_recovery_detections_added += len(rec_dets)
            stats.clip_elapsed_sec += rec_sec
            if rec_dets:
                out.extend(rec_dets)
        out.sort(key=lambda d: (int(d["frame_number"]), -float(d["confidence"])))
        stats.output_detections = len(out)
        return out, stats

    if not detections:
        return _finalize_with_optional_screen_recovery([], clip_verifier)

    # --- Layer 2a (early per-class floor) + Layer 1 (YOLO26 all-class spatial & male-torso veto) ---
    layer1_survivors: list[dict[str, Any]] = []
    if frames is not None and len(frames) > 0:
        frame_area_px = float(frames[0].shape[0] * frames[0].shape[1])
    else:
        frame_area_px = 1920.0 * 1080.0
    for det in detections:
        if not det.get("spatial_candidate", True):
            continue
        conf = float(det.get("confidence", 0.0))
        norm_cls = str(det.get("normalized_class", ""))
        variants = det.get("variants") or []
        is_yolo26 = "yolo26_fullframe" in variants or det.get("detection_source") == "yolo26_female_breast_exposed"
        var_count = int(det.get("variant_count", len(variants) or 1))

        # Per-class confidence floor
        if is_yolo26:
            min_cf = config.yolo26_breast_min_conf if norm_cls == "NIPPLE_EXPOSED" else config.yolo26_genitalia_min_conf
            if conf < min_cf:
                stats.dropped_layer2_floor += 1
                _bump_reason("FLOOR_YOLO26")
                continue
        else:
            if norm_cls == "NIPPLE_EXPOSED":
                erax_nip_floor = 0.15 if config.recall_first_mode else config.erax_nipple_min_conf
                if conf < erax_nip_floor:
                    stats.dropped_layer2_floor += 1
                    _bump_reason("FLOOR_ERAX_NIPPLE")
                    continue
            else:
                if config.recall_first_mode:
                    min_cf = 0.18
                else:
                    min_cf = (
                        config.erax_genitalia_multivariant_min_conf
                        if var_count >= 2
                        else config.erax_genitalia_min_conf
                    )
                if conf < min_cf:
                    stats.dropped_layer2_floor += 1
                    _bump_reason("FLOOR_ERAX_GENITALIA")
                    continue

        f_num = int(det["frame_number"])
        box = det["box"]
        ctx = _nearest_context_frame(yolo26_context_by_frame, f_num)

        # 0. Geometric sanity: real genitalia/anus boxes are small; full-frame/torso-sized boxes (bottles, sushi,
        #    drinks, whole bodies) and giant breast boxes are detector glitches.
        b_w = max(0.0, float(box[2]) - float(box[0]))
        b_h = max(0.0, float(box[3]) - float(box[1]))
        b_area_frac = (b_w * b_h) / max(1.0, frame_area_px)
        if norm_cls in ("FEMALE_GENITALIA_EXPOSED", "MALE_GENITALIA_EXPOSED", "ANUS_EXPOSED"):
            if max(b_w, b_h) > config.genitalia_max_dim_px or b_area_frac > config.genitalia_max_area_frac:
                stats.dropped_layer2_floor += 1
                _bump_reason("OVERSIZED_GENITALIA_BOX")
                continue
        elif norm_cls == "NIPPLE_EXPOSED" and b_area_frac > config.nipple_max_area_frac:
            stats.dropped_layer2_floor += 1
            _bump_reason("OVERSIZED_BREAST_BOX")
            continue

        # 1a. Direct spatial overlap/containment or same-torso proximity with MALE_BREAST_EXPOSED
        male_breast_vetoed = False
        if norm_cls == "NIPPLE_EXPOSED":
            for cname, vconf, vbox in ctx:
                if cname != "MALE_BREAST_EXPOSED" or vconf < config.male_breast_veto_min_conf:
                    continue
                ov = box_iou(box, vbox)
                cont = box_containment(box, vbox)
                dist = box_center_distance(box, vbox)
                if (ov >= 0.15 or cont >= 0.35) and (vconf >= conf * config.male_breast_veto_ratio or vconf >= 0.30):
                    male_breast_vetoed = True
                    break
                # Same shirtless male torso (e.g. far pec adjacent to near pec flagged as MALE_BREAST_EXPOSED)
                if dist <= config.same_torso_male_pec_dist_px and vconf >= 0.45:
                    male_breast_vetoed = True
                    break
        if male_breast_vetoed:
            stats.dropped_layer1_male_breast_veto += 1
            _bump_reason("YOLO26_MALE_BREAST_EXPOSED")
            continue

        # 1b. Direct spatial overlap/containment with non-nude body parts / clothing
        non_nude_reason: str | None = None
        female_faces_ctx = [vbox for cname, vconf, vbox in ctx if cname == "FACE_FEMALE" and vconf >= config.female_face_min_conf]
        for cname, vconf, vbox in ctx:
            if cname not in YOLO26_NON_NUDE_VETO_CLASSES or vconf < config.non_nude_veto_min_conf:
                continue
            ov = box_iou(box, vbox)
            cont = box_containment(box, vbox)
            if ov >= 0.25 or cont >= 0.45:
                # Do not let a nearby HAND veto a strong FEMALE_BREAST_EXPOSED box on a female torso
                if cname == "HAND" and norm_cls == "NIPPLE_EXPOSED" and conf >= 0.50 and any(_is_below_face(box, ff) for ff in female_faces_ctx):
                    continue
                strong_part = cname in ("HAND", "FACE_MALE", "FACE_FEMALE", "BELLY_EXPOSED", "ARMPITS_EXPOSED", "ARMPITS_COVERED")
                if vconf >= conf * config.non_nude_veto_ratio or (strong_part and vconf >= 0.45 and conf < 0.72):
                    non_nude_reason = f"YOLO26_{cname}"
                    break
        if non_nude_reason is not None:
            stats.dropped_layer1_non_nude_veto += 1
            _bump_reason(non_nude_reason)
            continue

        # 1c. Person-level male torso context (nipple/breast box directly under FACE_MALE with no FACE_FEMALE above)
        if norm_cls == "NIPPLE_EXPOSED" and conf < config.male_torso_override_breast_conf:
            male_faces = [vbox for cname, vconf, vbox in ctx if cname == "FACE_MALE" and vconf >= config.male_face_min_conf]
            female_faces = [vbox for cname, vconf, vbox in ctx if cname == "FACE_FEMALE" and vconf >= config.female_face_min_conf]
            under_male = any(_is_below_face(box, mf) for mf in male_faces)
            under_female = any(_is_below_face(box, ff) for ff in female_faces)
            if under_male and not under_female:
                stats.dropped_layer1_male_torso_context += 1
                _bump_reason("YOLO26_UNDER_FACE_MALE")
                continue

        layer1_survivors.append(det)

    if not layer1_survivors:
        return _finalize_with_optional_screen_recovery([], clip_verifier)

    # --- Layer 2b: Pre-SAM spatial track grouping & minimum persistence ---
    tracks = _group_detections_into_tracks(layer1_survivors, config)
    persistent_tracks: list[list[dict[str, Any]]] = []
    for tr in tracks:
        unique_frames = {int(d["frame_number"]) for d in tr}
        max_conf = max(float(d["confidence"]) for d in tr)
        if len(unique_frames) < config.min_track_detections and max_conf < config.single_frame_high_conf_override:
            stats.dropped_layer2_short_track += len(tr)
            _bump_reason("SHORT_ISOLATED_TRACK")
            continue
        persistent_tracks.append(tr)

    if not persistent_tracks:
        return _finalize_with_optional_screen_recovery([], clip_verifier)

    # --- Layer 3: Fast keyframe-only NudeNet 640m.onnx track verifier ---
    if not config.enable_640m_verifier or frames is None:
        kept_all = [d for tr in persistent_tracks for d in tr]
        return _finalize_with_optional_screen_recovery(kept_all, clip_verifier)

    verify_callable = verifier_fn
    if verify_callable is None:
        verify_callable = NudeNet640mVerifier().detect_frame

    t_v0 = time.perf_counter()
    cache_640m: dict[int, list[tuple[str, float, list[float]]]] = {}

    def _get_640m(frame_idx: int) -> list[tuple[str, float, list[float]]]:
        if frame_idx not in cache_640m:
            if 0 <= frame_idx < len(frames):
                cache_640m[frame_idx] = verify_callable(frames[frame_idx])
            else:
                cache_640m[frame_idx] = []
        return cache_640m[frame_idx]

    active_clip_verifier = clip_verifier
    if config.enable_clip_male_veto and active_clip_verifier is None:
        active_clip_verifier = ClipSemanticVerifier()

    def _clip_vetoes_male_chest(
        track_sample_fns: list[int],
        track_by_f_best: dict[int, dict[str, Any]],
    ) -> bool:
        if not config.enable_clip_male_veto or active_clip_verifier is None:
            return False
        t_c0 = time.perf_counter()
        clip_male_votes = 0
        clip_female_votes = 0
        for fn in track_sample_fns:
            if not (0 <= fn < len(frames)):
                continue
            ref_box = track_by_f_best[fn]["box"]
            cscore: ChestClipScore = active_clip_verifier.verify_chest_region(frames[fn], ref_box)
            stats.unique_crops_verified_clip += 1
            if (
                cscore.male_prob >= config.clip_male_min_prob
                and cscore.female_breast_prob < config.clip_male_max_female_prob
            ):
                clip_male_votes += 1
            elif cscore.female_breast_prob >= 0.70 and cscore.male_prob < 0.20:
                clip_female_votes += 1
            elif config.recall_first_mode:
                # v2.4: Never run wide_box male veto in recall_first_mode (it killed 57% of TRUE blurs
                # and 73% of detected MISSED blurs in intimate couple & crowded-room scenes).
                if cscore.female_breast_prob >= config.clip_female_confirm_min_prob:
                    clip_female_votes += 1
            else:
                # Legacy non-recall-first wide upper-body/head context check
                fh, fw = frames[fn].shape[:2]
                bw = max(40.0, float(ref_box[2]) - float(ref_box[0]))
                bh = max(40.0, float(ref_box[3]) - float(ref_box[1]))
                cx = 0.5 * (float(ref_box[0]) + float(ref_box[2]))
                cy = 0.5 * (float(ref_box[1]) + float(ref_box[3]))
                wide_box = [
                    max(0.0, cx - 2.2 * bw),
                    max(0.0, cy - 3.2 * bh),
                    min(float(fw), cx + 2.2 * bw),
                    min(float(fh), cy + 1.5 * bh),
                ]
                wscore: ChestClipScore = active_clip_verifier.verify_chest_region(frames[fn], wide_box)
                if wscore.male_prob >= 0.55 and wscore.female_breast_prob < 0.35:
                    clip_male_votes += 1
                elif cscore.female_breast_prob >= config.clip_female_confirm_min_prob:
                    clip_female_votes += 1
        stats.clip_elapsed_sec += time.perf_counter() - t_c0
        return clip_male_votes > 0 and clip_male_votes > clip_female_votes

    def _clip_vetoes_clothed_or_robot(
        track_sample_fns: list[int],
        track_by_f_best: dict[int, dict[str, Any]],
        *,
        strict_weak: bool = False,
    ) -> bool:
        """v2.1: veto robot mesh bodysuits / clothing / food that detectors call exposed breasts."""
        if not config.enable_clip_male_veto or active_clip_verifier is None:
            return False
        votes = 0
        total = 0
        for fn in track_sample_fns:
            if not (0 <= fn < len(frames)):
                continue
            bx = track_by_f_best[fn]["box"]
            cscore = active_clip_verifier.verify_chest_region(frames[fn], bx)
            total += 1
            if (
                cscore.clothed_other_prob >= config.clip_clothed_veto_min
                and cscore.female_breast_prob < config.clip_clothed_veto_max_female
            ):
                votes += 1
                continue
            if strict_weak and cscore.clothed_other_prob >= 0.50 and cscore.clothed_other_prob > cscore.female_breast_prob:
                votes += 1
                continue
            # v2.3.4: Wide upper-body/background context kills walls/shoulders/furniture (AP2 01:11:17, 01:19:54)
            fh, fw = frames[fn].shape[:2]
            bw = max(40.0, float(bx[2]) - float(bx[0]))
            bh = max(40.0, float(bx[3]) - float(bx[1]))
            cx = 0.5 * (float(bx[0]) + float(bx[2]))
            cy = 0.5 * (float(bx[1]) + float(bx[3]))
            wbox = [
                max(0.0, cx - 2.2 * bw),
                max(0.0, cy - 3.2 * bh),
                min(float(fw), cx + 2.2 * bw),
                min(float(fh), cy + 1.5 * bh),
            ]
            wscore = active_clip_verifier.verify_chest_region(frames[fn], wbox)
            if wscore.clothed_other_prob >= 0.70 and wscore.female_breast_prob < 0.25:
                votes += 1
        return total > 0 and votes * 2 > total

    def _clip_vetoes_clothed_torso_above_genitalia(
        track_sample_fns: list[int],
        track_by_f_best: dict[int, dict[str, Any]],
    ) -> bool:
        """v2.1: veto robot/clothed-pelvis FEMALE_GENITALIA_EXPOSED when 640m sees FEMALE_BREAST_COVERED above it and CLIP confirms clothed/robot."""
        if not config.enable_clip_male_veto or active_clip_verifier is None:
            return False
        for fn in track_sample_fns:
            if not (0 <= fn < len(frames)):
                continue
            gb = track_by_f_best[fn]["box"]
            gx, gy = 0.5 * (float(gb[0]) + float(gb[2])), 0.5 * (float(gb[1]) + float(gb[3]))
            covered_above = False
            for hc, hs, hb in _get_640m(fn):
                if hc == "FEMALE_BREAST_COVERED" and hs >= 0.45:
                    hx, hy = 0.5 * (float(hb[0]) + float(hb[2])), 0.5 * (float(hb[1]) + float(hb[3]))
                    if abs(hx - gx) <= 180.0 and 40.0 <= (gy - hy) <= 340.0:
                        covered_above = True
                        break
            if covered_above:
                upper_box = [max(0.0, gx - 80.0), max(0.0, gy - 240.0), gx + 80.0, max(10.0, gy - 80.0)]
                cs = active_clip_verifier.verify_chest_region(frames[fn], upper_box)
                if cs.clothed_other_prob >= 0.85 and cs.female_breast_prob < 0.15:
                    return True
        return False

    def _clip_confirms_female(
        track_sample_fns: list[int],
        track_by_f_best: dict[int, dict[str, Any]],
    ) -> bool:
        """v2.1: weak-path breast tracks (zoom rescue / dual-detector safety net) need OpenCLIP female evidence."""
        if not config.enable_clip_male_veto or active_clip_verifier is None:
            return True
        for fn in track_sample_fns:
            if not (0 <= fn < len(frames)):
                continue
            bx = track_by_f_best[fn]["box"]
            raw = active_clip_verifier.verify_chest_region(frames[fn], bx)
            if raw.female_breast_prob >= config.clip_safety_female_min:
                return True
            enh = active_clip_verifier.verify_chest_region(enhance_dark_bgr(frames[fn]), bx)
            if enh.female_breast_prob >= config.clip_safety_female_min:
                return True
        return False

    def _clip_strongly_confirms_female_chest(
        track_sample_fns: list[int],
        track_by_f_best: dict[int, dict[str, Any]],
    ) -> bool:
        """Override borderline 640m FACE_MALE / MALE_BREAST mislabels on short-haired women when tight OpenCLIP is >=0.80 female."""
        if not config.enable_clip_male_veto or active_clip_verifier is None:
            return False
        votes = 0
        total = 0
        for fn in track_sample_fns:
            if not (0 <= fn < len(frames)):
                continue
            cs = active_clip_verifier.verify_chest_region(frames[fn], track_by_f_best[fn]["box"])
            total += 1
            if cs.female_breast_prob >= 0.80 and cs.male_prob <= 0.15:
                votes += 1
        return total > 0 and votes * 2 >= total

    def _clip_vetoes_nongenital_object(
        track_sample_fns: list[int],
        track_by_f_best: dict[int, dict[str, Any]],
        *,
        strict_confirmed: bool = False,
    ) -> bool:
        """v2.3.4: veto genitalia tracks that OpenCLIP reads as hands/towels/doors/clothed pants."""
        if not config.enable_clip_male_veto or active_clip_verifier is None:
            return False
        fn_ok = getattr(active_clip_verifier, "verify_genitalia_region", None)
        if fn_ok is None:
            return False
        votes = 0
        total = 0
        for fn in track_sample_fns:
            if not (0 <= fn < len(frames)):
                continue
            bx = track_by_f_best[fn]["box"]
            gs = active_clip_verifier.verify_genitalia_region(frames[fn], bx)
            total += 1
            fh, fw = frames[fn].shape[:2]
            bw = max(40.0, float(bx[2]) - float(bx[0]))
            bh = max(40.0, float(bx[3]) - float(bx[1]))
            cx = 0.5 * (float(bx[0]) + float(bx[2]))
            cy = 0.5 * (float(bx[1]) + float(bx[3]))
            pbox = [
                max(0.0, cx - 3.5 * bw),
                max(0.0, cy - 6.0 * bh),
                min(float(fw), cx + 3.5 * bw),
                min(float(fh), cy + 3.0 * bh),
            ]
            gs_w = active_clip_verifier.verify_genitalia_region(frames[fn], pbox)
            if strict_confirmed:
                if gs.non_nude_prob >= 0.97 and gs_w.non_nude_prob >= 0.95:
                    votes += 1
            else:
                if gs.non_nude_prob >= config.clip_genitalia_nonnude_veto or gs_w.non_nude_prob >= config.clip_genitalia_wide_nonnude_veto:
                    votes += 1
        return total > 0 and votes * 2 > total

    final_detections: list[dict[str, Any]] = []
    for tr in persistent_tracks:
        stats.tracks_evaluated_640m += 1
        cls_name = str(tr[0]["normalized_class"])
        # Pick up to max_verify_frames_per_track representative detections: peak confidence + spread across track
        by_f_best: dict[int, dict[str, Any]] = {}
        for d in tr:
            fn = int(d["frame_number"])
            if fn not in by_f_best or float(d["confidence"]) > float(by_f_best[fn]["confidence"]):
                by_f_best[fn] = d
        ordered_frames = sorted(by_f_best.keys())
        peak_fn = max(ordered_frames, key=lambda fn: float(by_f_best[fn]["confidence"]))
        sample_fns = [peak_fn]
        if len(ordered_frames) >= 2 and config.max_verify_frames_per_track >= 2:
            # Evenly spread representative samples across the full track duration
            n_extra = min(config.max_verify_frames_per_track - 1, len(ordered_frames) - 1)
            for k in range(n_extra):
                pos = round(k * (len(ordered_frames) - 1) / max(1, n_extra - 1)) if n_extra > 1 else len(ordered_frames) // 2
                cand_fn = ordered_frames[pos]
                if cand_fn not in sample_fns:
                    sample_fns.append(cand_fn)

        exposed_confirm_votes = 0
        exposed_max_score = 0.0
        male_breast_votes = 0
        male_breast_max_score = 0.0
        male_face_torso_votes = 0
        female_face_torso_votes = 0
        non_nude_veto_votes = 0
        non_nude_veto_label = ""

        for fn in sample_fns:
            ref_box = by_f_best[fn]["box"]
            hits_640 = _get_640m(fn)
            frame_exposed = False
            frame_male = False
            frame_non_nude = False
            # 640m person-level face gender check directly above this chest box
            if cls_name == "NIPPLE_EXPOSED":
                m_faces_640 = [hb for hc, hs, hb in hits_640 if hc == "FACE_MALE" and hs >= config.nudenet_640m_male_face_veto_conf]
                f_faces_640 = [hb for hc, hs, hb in hits_640 if hc == "FACE_FEMALE" and hs >= config.nudenet_640m_female_face_min_conf]
                under_m = any(_is_below_face(ref_box, mf) for mf in m_faces_640)
                under_f = any(_is_below_face(ref_box, ff) for ff in f_faces_640)
                if under_m and not under_f:
                    male_face_torso_votes += 1
                elif under_f:
                    female_face_torso_votes += 1

            for h_cls, h_score, h_box in hits_640:
                ov = box_iou(ref_box, h_box)
                cont_in = box_containment(ref_box, h_box)
                cont_out = box_containment(h_box, ref_box)
                dist = box_center_distance(ref_box, h_box)
                spatial_match = (ov >= 0.12) or (cont_in >= 0.35) or (cont_out >= 0.35) or (dist <= config.same_torso_male_pec_dist_px)
                if not spatial_match:
                    continue
                if h_cls == "MALE_BREAST_EXPOSED" and h_score >= config.nudenet_640m_male_breast_veto_conf:
                    frame_male = True
                    male_breast_max_score = max(male_breast_max_score, h_score)
                elif h_cls in NUDENET_640M_EXPOSED_MAP and h_score >= config.nudenet_640m_exposed_min_conf:
                    mapped = NUDENET_640M_EXPOSED_MAP[h_cls]
                    if mapped != "NIPPLE_EXPOSED" and h_score < config.nudenet_640m_genitalia_min_conf:
                        continue
                    if mapped == cls_name or (cls_name == "NIPPLE_EXPOSED" and mapped == "NIPPLE_EXPOSED"):
                        frame_exposed = True
                        exposed_max_score = max(exposed_max_score, h_score)
                elif h_cls in NUDENET_640M_NON_NUDE_VETO_CLASSES and h_score >= config.nudenet_640m_non_nude_veto_conf:
                    if ov >= 0.20 or cont_in >= 0.40 or (
                        h_cls == "FEMALE_BREAST_COVERED" and cls_name == "NIPPLE_EXPOSED" and h_score >= 0.40 and (ov >= 0.08 or dist <= 320.0)
                    ):
                        frame_non_nude = True
                        non_nude_veto_label = h_cls
            if frame_exposed:
                exposed_confirm_votes += 1
            if frame_male:
                male_breast_votes += 1
            if frame_non_nude and not frame_exposed:
                non_nude_veto_votes += 1

        # Decision for this track:
        # 1a. Explicit 640m male-face torso veto (majority vote: chest directly under FACE_MALE)
        if (
            cls_name == "NIPPLE_EXPOSED"
            and male_face_torso_votes > 0
            and male_face_torso_votes >= female_face_torso_votes
            and not _clip_strongly_confirms_female_chest(sample_fns, by_f_best)
        ):
            stats.tracks_rejected_640m_male_breast += 1
            _bump_reason("640M_UNDER_FACE_MALE_VETO")
            continue

        # 1b. Explicit 640m male-breast veto (male chests NEVER blurred; allow >=0.80 OpenCLIP female override only when 640m male score < 0.65)
        if cls_name == "NIPPLE_EXPOSED" and male_breast_votes > 0 and (
            exposed_confirm_votes == 0
            or male_breast_votes >= exposed_confirm_votes
            or male_breast_max_score >= exposed_max_score
        ):
            if male_breast_max_score < 0.65 and _clip_strongly_confirms_female_chest(sample_fns, by_f_best):
                exposed_confirm_votes = max(exposed_confirm_votes, 1)
            else:
                stats.tracks_rejected_640m_male_breast += 1
                _bump_reason("640M_MALE_BREAST_VETO")
                continue

        # 2. Explicit 640m non-nude veto (armpits, belly, face, covered breast/groin)
        if non_nude_veto_votes > 0 and exposed_confirm_votes == 0:
            stats.tracks_rejected_640m_non_nude += 1
            _bump_reason(f"640M_{non_nude_veto_label or 'NON_NUDE'}_VETO")
            continue

        # 3. Positive 640m exposed confirmation (with optional Fix #1 OpenCLIP person-crop male-chest veto)
        if exposed_confirm_votes > 0:
            # Do not let dark-shadow CLIP male veto override a 640m-confirmed female breast on a
            # small/distant side-profile nude person who also has 640m-confirmed exposed buttocks right below.
            same_person_buttocks = False
            if cls_name == "NIPPLE_EXPOSED" and male_breast_votes == 0 and male_face_torso_votes == 0:
                for fn in sample_fns:
                    rb = by_f_best[fn]["box"]
                    if max(float(rb[2]) - float(rb[0]), float(rb[3]) - float(rb[1])) > config.small_box_max_dim_px:
                        continue
                    rcx = 0.5 * (float(rb[0]) + float(rb[2]))
                    rcy = 0.5 * (float(rb[1]) + float(rb[3]))
                    for hc, hs, hb in _get_640m(fn):
                        if hc == "BUTTOCKS_EXPOSED" and hs >= 0.50:
                            hcx = 0.5 * (float(hb[0]) + float(hb[2]))
                            hcy = 0.5 * (float(hb[1]) + float(hb[3]))
                            if 40.0 <= (hcy - rcy) <= 340.0 and abs(hcx - rcx) <= 220.0:
                                same_person_buttocks = True
                                break
                    if same_person_buttocks:
                        break
            # Never let OpenCLIP male-context override a 640m-confirmed female breast (>=0.60) that sits
            # directly below a 640m-confirmed FACE_FEMALE with zero male cues (prevents intimate couple scenes
            # like American Beauty 01:47:25 where a man's head leans over the woman from triggering male veto).
            confirmed_female_torso = (
                female_face_torso_votes > 0
                and male_face_torso_votes == 0
                and male_breast_votes == 0
                and exposed_max_score >= 0.60
            )
            # v2.4 Recall-First: Never let OpenCLIP male-chest veto override a 640m-confirmed female breast
            # when 640m saw zero MALE_BREAST_EXPOSED (recovers Basic Instinct 00:03:13/01:15:22/01:44:42,
            # 12 Years a Slave 00:29:21/00:29:27, American Beauty 01:47:25, American Pie 2 00:47:36).
            skip_clip_male = (
                same_person_buttocks
                or confirmed_female_torso
                or (config.recall_first_mode and male_breast_votes == 0 and exposed_max_score >= 0.30)
            )
            if cls_name == "NIPPLE_EXPOSED" and not skip_clip_male and _clip_vetoes_male_chest(sample_fns, by_f_best):
                stats.tracks_rejected_clip_male_chest += 1
                _bump_reason("CLIP_SHIRTLESS_MALE_VETO")
                continue
            if cls_name == "NIPPLE_EXPOSED" and _clip_vetoes_clothed_or_robot(
                sample_fns, by_f_best, strict_weak=(exposed_max_score < 0.45)
            ):
                stats.tracks_rejected_clip_male_chest += 1
                _bump_reason("CLIP_CLOTHED_OR_ROBOT_VETO")
                continue
            if cls_name == "FEMALE_GENITALIA_EXPOSED" and _clip_vetoes_clothed_torso_above_genitalia(sample_fns, by_f_best):
                stats.tracks_rejected_640m_non_nude += 1
                _bump_reason("CLIP_CLOTHED_TORSO_ABOVE_GEN_VETO")
                continue
            if cls_name in ("FEMALE_GENITALIA_EXPOSED", "MALE_GENITALIA_EXPOSED", "ANUS_EXPOSED") and _clip_vetoes_nongenital_object(
                sample_fns, by_f_best, strict_confirmed=True
            ):
                stats.tracks_rejected_640m_non_nude += 1
                _bump_reason("CLIP_CONFIRMED_NON_GENITAL_VETO")
                continue
            stats.tracks_kept_640m_confirmed += 1
            final_detections.extend(tr)
            continue

        # 4. Wide-shot / distant small-breast zoomed 640m rescue:
        # When full-frame 640m misses a small (<115px) breast in a wide 1080p shot due to 3x downscale,
        # re-run 640m at native 1:1 resolution on a person-sized crop around the candidate box.
        if (
            cls_name == "NIPPLE_EXPOSED"
            and config.enable_small_box_zoom_640m
            and exposed_confirm_votes == 0
            and male_breast_votes == 0
            and non_nude_veto_votes == 0
        ):
            peak_det = by_f_best[peak_fn]
            pb = peak_det["box"]
            p_w = float(pb[2]) - float(pb[0])
            p_h = float(pb[3]) - float(pb[1])
            peak_conf = float(peak_det["confidence"])
            if max(p_w, p_h) <= config.small_box_max_dim_px and peak_conf >= config.small_box_yolo_min_conf:
                zoom_exposed = 0
                zoom_veto = False
                zoom_buttocks_context = False
                for fn in sample_fns[:3]:
                    if not (0 <= fn < len(frames)):
                        continue
                    fr = frames[fn]
                    fh, fw = fr.shape[:2]
                    rb = by_f_best[fn]["box"]
                    x1 = max(0, int(round(float(rb[0]) - 220)))
                    y1 = max(0, int(round(float(rb[1]) - 260)))
                    x2 = min(fw, int(round(float(rb[2]) + 260)))
                    y2 = min(fh, int(round(float(rb[3]) + 320)))
                    if (x2 - x1) < 96 or (y2 - y1) < 96:
                        continue
                    zhits = verify_callable(fr[y1:y2, x1:x2])
                    # Translate zoomed crop boxes back into full-frame coordinates
                    z_ref_exposed = False
                    for hc, hs, hb in zhits:
                        fb = [hb[0] + x1, hb[1] + y1, hb[2] + x1, hb[3] + y1]
                        ov = box_iou(rb, fb)
                        cont_in = box_containment(rb, fb)
                        cont_out = box_containment(fb, rb)
                        dist = box_center_distance(rb, fb)
                        if hc == "MALE_BREAST_EXPOSED" and hs >= config.nudenet_640m_male_breast_veto_conf:
                            zoom_veto = True
                        elif hc == "FACE_MALE" and hs >= config.nudenet_640m_male_face_veto_conf and _is_below_face(rb, fb):
                            zoom_veto = True
                        elif hc in NUDENET_640M_NON_NUDE_VETO_CLASSES and hs >= config.nudenet_640m_non_nude_veto_conf:
                            if ov >= 0.20 or cont_in >= 0.40:
                                zoom_veto = True
                        elif hc == "FEMALE_BREAST_EXPOSED" and hs >= config.small_box_zoom_640m_min_conf:
                            if ov >= 0.12 or cont_in >= 0.35 or cont_out >= 0.35 or dist <= 120.0:
                                z_ref_exposed = True
                        elif hc == "BUTTOCKS_EXPOSED" and hs >= 0.50:
                            zoom_buttocks_context = True
                    if z_ref_exposed:
                        zoom_exposed += 1
                if zoom_exposed > 0 and not zoom_veto:
                    # If zoomed 640m confirms exposed female breast AND bare buttocks on the same walking
                    # wide-shot person (with zero male cues), do not let dark-shadow CLIP override 640m.
                    if not zoom_buttocks_context and _clip_vetoes_male_chest(sample_fns, by_f_best):
                        stats.tracks_rejected_clip_male_chest += 1
                        _bump_reason("CLIP_SHIRTLESS_MALE_VETO")
                        continue
                    if not _clip_confirms_female(sample_fns, by_f_best) or _clip_vetoes_clothed_or_robot(
                        sample_fns, by_f_best, strict_weak=True
                    ):
                        stats.tracks_rejected_clip_male_chest += 1
                        _bump_reason("CLIP_WEAK_PATH_NOT_FEMALE")
                        continue
                    stats.tracks_kept_640m_confirmed += 1
                    final_detections.extend(tr)
                    continue

        # 5. Low-light / partial-view safety net (no 640m veto AND strong dual-detector agreement)
        erax_frames = {
            int(d["frame_number"])
            for d in tr
            if "yolo26_fullframe" not in (d.get("variants") or [])
            and float(d["confidence"]) >= config.dual_detector_erax_min_conf
            and int(d.get("variant_count", len(d.get("variants") or []))) >= 2
        }
        yolo26_frames = {
            int(d["frame_number"])
            for d in tr
            if "yolo26_fullframe" in (d.get("variants") or [])
            and float(d["confidence"]) >= config.dual_detector_yolo26_min_conf
        }
        # Also ensure no YOLO26 MALE_BREAST_EXPOSED appeared anywhere on this track's frames
        track_has_any_male_breast = any(
            cname == "MALE_BREAST_EXPOSED" and vconf >= 0.25
            for fn in ordered_frames
            for cname, vconf, _ in _nearest_context_frame(yolo26_context_by_frame, fn)
        )
        if (
            cls_name == "NIPPLE_EXPOSED"
            and len(erax_frames) >= config.dual_detector_min_frames
            and len(yolo26_frames) >= config.dual_detector_min_frames
            and not track_has_any_male_breast
        ):
            if _clip_vetoes_male_chest(sample_fns, by_f_best):
                stats.tracks_rejected_clip_male_chest += 1
                _bump_reason("CLIP_SHIRTLESS_MALE_VETO")
                continue
            if not _clip_confirms_female(sample_fns, by_f_best) or _clip_vetoes_clothed_or_robot(
                sample_fns, by_f_best, strict_weak=True
            ):
                stats.tracks_rejected_clip_male_chest += 1
                _bump_reason("CLIP_WEAK_PATH_NOT_FEMALE")
                continue
            stats.tracks_kept_dual_detector_safety += 1
            final_detections.extend(tr)
            continue

        # 5b. v2.4 Recall-First Global Rule: allow strong EraX (>=0.30, 2+ frames — only 12% FP rate!),
        # EraX+YOLO26 dual agreement (>=0.22 + >=0.30, 2+ frames), or strong YOLO26 (>=0.65, 2+ frames)
        # to pass WITHOUT mandatory 640m confirmation when neither 640m nor YOLO26 vetoed it as male/clothed.
        if (
            config.recall_first_mode
            and cls_name == "NIPPLE_EXPOSED"
            and male_breast_votes == 0
            and male_face_torso_votes == 0
            and non_nude_veto_votes == 0
            and not track_has_any_male_breast
        ):
            rf_erax_strong = {
                int(d["frame_number"])
                for d in tr
                if "yolo26_fullframe" not in (d.get("variants") or [])
                and float(d["confidence"]) >= config.recall_first_erax_min_conf
            }
            rf_erax_dual = {
                int(d["frame_number"])
                for d in tr
                if "yolo26_fullframe" not in (d.get("variants") or [])
                and float(d["confidence"]) >= config.recall_first_dual_erax_min_conf
            }
            rf_y26_dual = {
                int(d["frame_number"])
                for d in tr
                if "yolo26_fullframe" in (d.get("variants") or [])
                and float(d["confidence"]) >= config.recall_first_dual_yolo26_min_conf
            }
            rf_y26_strong = {
                int(d["frame_number"])
                for d in tr
                if "yolo26_fullframe" in (d.get("variants") or [])
                and float(d["confidence"]) >= config.recall_first_yolo26_min_conf
            }
            rf_pass = (
                len(rf_erax_strong) >= config.recall_first_erax_min_frames
                or (len(rf_erax_dual) >= 2 and len(rf_y26_dual) >= 2)
                or len(rf_y26_strong) >= config.recall_first_yolo26_min_frames
            )
            if rf_pass and not _clip_vetoes_clothed_or_robot(sample_fns, by_f_best, strict_weak=False):
                stats.tracks_kept_dual_detector_safety += 1
                final_detections.extend(tr)
                continue

        if cls_name in ("FEMALE_GENITALIA_EXPOSED", "MALE_GENITALIA_EXPOSED", "ANUS_EXPOSED"):
            strong_gen_frames = {
                int(d["frame_number"])
                for d in tr
                if float(d["confidence"]) >= config.erax_strong_genitalia_min_conf
                and int(d.get("variant_count", len(d.get("variants") or []))) >= 2
            }
            if len(strong_gen_frames) >= config.erax_strong_genitalia_min_frames:
                if cls_name == "FEMALE_GENITALIA_EXPOSED" and _clip_vetoes_clothed_torso_above_genitalia(sample_fns, by_f_best):
                    stats.tracks_rejected_640m_non_nude += 1
                    _bump_reason("CLIP_CLOTHED_TORSO_ABOVE_GEN_VETO")
                    continue
                if _clip_vetoes_nongenital_object(sample_fns, by_f_best):
                    stats.tracks_rejected_640m_non_nude += 1
                    _bump_reason("CLIP_NON_GENITAL_OBJECT_VETO")
                    continue
                stats.tracks_kept_dual_detector_safety += 1
                final_detections.extend(tr)
                continue

        stats.tracks_rejected_640m_unconfirmed += 1
        _bump_reason("640M_UNCONFIRMED_FP")

    stats.unique_frames_verified_640m = len(cache_640m)
    stats.verifier_elapsed_sec = time.perf_counter() - t_v0
    return _finalize_with_optional_screen_recovery(final_detections, active_clip_verifier, _get_640m)
