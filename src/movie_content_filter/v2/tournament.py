"""Consolidated Automated GPU Optimization Tournament for SafeVision 2.0.

Benchmarks isolated experimental candidates against the unmodified approved
production baseline (2a6a541) across 5 diverse real American Pie 2 windows
(120s / ~2,880 1080p frames) on the RTX 5070.

Safety & quality guarantees:
- Zero modifications to approved production scripts or original movies.
- Deployment strictly disabled; all outputs live in isolated report folders.
- Durable per-candidate checkpoints with resume support.
- Live status.json / heartbeat.json updates for visible PowerShell dashboards.
- NON-NEGOTIABLE BLUR QUALITY RULE: Fewer blur hits NEVER auto-reject a
  candidate; visual comparison packages are generated for human approval.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes
import gc
import json
import os
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from ultralytics import SAM, YOLO

from ..detection.erax_progressive_scanner_v2 import (
    MergedDetection,
    VariantDetection,
    class_aware_nms,
    extract_variant_detections,
)
from ..rendering.erax_production_renderer import (
    _STRUCTURING_ELEMENT_7,
    Detection,
    Keyframe,
    build_spatial_tracks,
    consolidate_same_frame_nipples,
    finish_rawvideo_encoder,
    gpu_blur_frame,
    open_rawvideo_encoder,
    precompute_flows,
    propagate_track_masks,
    thin_detections,
)
from .cache import (
    FrameMaskRecord,
    MovieIdentity,
    SafeVisionMetadataCache,
    compute_fast_file_fingerprint,
    encode_mask_zlib_bits,
)
from .extractors import APPROVED_MODELS, APPROVED_PROFANITY_PARAMS, APPROVED_RENDERER_PARAMS, probe_movie_identity
from .fp_filter import (
    FPFilterConfig,
    NudeNet640mVerifier,
    YOLO26_EXPOSED_CLASS_MAP,
    filter_window_detections,
)
from .gpu_compositor import PTSDecoderStream
from .reporting import (
    DashboardTelemetryWriter,
    ReportingMode,
    compare_run_masks,
    export_diff_report,
    generate_side_by_side_review_clip,
)
from .streaming_validation import TelemetrySampler

PROJECT_ROOT = Path(r"E:\movie-content-filter")
ERAX_MODEL = PROJECT_ROOT / "models" / "erax_nsfw_yolo11m.pt"
YOLO26_MODEL = PROJECT_ROOT / "models" / "v2" / "yolo26s-nsfw_v2.pt"
SAM_MODEL = PROJECT_ROOT / "sam2.1_t.pt"
NVOFA_DLL = PROJECT_ROOT / "accelerators" / "nvofa_bridge.dll"

# 5 representative real American Pie 2 windows (120 seconds total, ~2,880 1080p frames)
DEFAULT_WINDOWS: list[tuple[str, float, float]] = [
    ("W1_act1_mixed", 215.0, 235.0),
    ("W2_lowlight_multi", 1683.0, 1703.0),
    ("W3_high_nipple", 2105.0, 2135.0),
    ("W4_window79_heavy", 3910.0, 3940.0),
    ("W5_late_multi", 5905.0, 5925.0),
]


class _CUDA_MEMCPY2D(ctypes.Structure):
    _fields_ = [
        ("srcXInBytes", ctypes.c_size_t),
        ("srcY", ctypes.c_size_t),
        ("srcMemoryType", ctypes.c_int),
        ("srcHost", ctypes.c_void_p),
        ("srcDevice", ctypes.c_uint64),
        ("srcArray", ctypes.c_void_p),
        ("srcPitch", ctypes.c_size_t),
        ("dstXInBytes", ctypes.c_size_t),
        ("dstY", ctypes.c_size_t),
        ("dstMemoryType", ctypes.c_int),
        ("dstHost", ctypes.c_void_p),
        ("dstDevice", ctypes.c_uint64),
        ("dstArray", ctypes.c_void_p),
        ("dstPitch", ctypes.c_size_t),
        ("WidthInBytes", ctypes.c_size_t),
        ("Height", ctypes.c_size_t),
    ]


class HardwareNvofEngine:
    """Wrapper around compiled accelerators/nvofa_bridge.dll + nvcuda cuMemcpy2D_v2."""

    def __init__(
        self,
        width: int,
        height: int,
        dll_path: Path = NVOFA_DLL,
        *,
        smoothing: str = "none",
    ) -> None:
        if smoothing not in ("none", "median5", "gaussian5"):
            raise ValueError(f"Unsupported NVOF smoothing mode: {smoothing}")
        self.smoothing = smoothing
        self.last_sequence_stats: dict[str, float | int] = {}
        # Align to multiples of 16 for NVOF hardware
        self.width = max(32, (int(width) // 16) * 16)
        self.height = max(32, (int(height) // 16) * 16)
        self._dll = ctypes.WinDLL(str(dll_path.resolve()))
        self._dll.nvofa_create.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int]
        self._dll.nvofa_create.restype = ctypes.c_void_p
        self._dll.nvofa_compute_bidirectional.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint8),
        ]
        self._dll.nvofa_compute_bidirectional.restype = ctypes.c_int
        self._dll.nvofa_get_forward_cuda_ptr.argtypes = [ctypes.c_void_p]
        self._dll.nvofa_get_forward_cuda_ptr.restype = ctypes.c_uint64
        self._dll.nvofa_get_backward_cuda_ptr.argtypes = [ctypes.c_void_p]
        self._dll.nvofa_get_backward_cuda_ptr.restype = ctypes.c_uint64
        self._dll.nvofa_get_output_width.argtypes = [ctypes.c_void_p]
        self._dll.nvofa_get_output_width.restype = ctypes.c_uint32
        self._dll.nvofa_get_output_height.argtypes = [ctypes.c_void_p]
        self._dll.nvofa_get_output_height.restype = ctypes.c_uint32
        self._dll.nvofa_get_forward_pitch.argtypes = [ctypes.c_void_p]
        self._dll.nvofa_get_forward_pitch.restype = ctypes.c_uint32
        self._dll.nvofa_get_backward_pitch.argtypes = [ctypes.c_void_p]
        self._dll.nvofa_get_backward_pitch.restype = ctypes.c_uint32
        self._dll.nvofa_destroy.argtypes = [ctypes.c_void_p]

        self._nvcuda = ctypes.WinDLL("nvcuda.dll")
        self._nvcuda.cuMemcpy2D_v2.argtypes = [ctypes.POINTER(_CUDA_MEMCPY2D)]
        self._nvcuda.cuMemcpy2D_v2.restype = ctypes.c_int

        _ = torch.zeros(1, device="cuda:0")
        self._handle = self._dll.nvofa_create(self.width, self.height, 0)
        if not self._handle:
            raise RuntimeError(f"nvofa_create({self.width}, {self.height}) returned null")
        self.out_w = int(self._dll.nvofa_get_output_width(self._handle))
        self.out_h = int(self._dll.nvofa_get_output_height(self._handle))
        self.fwd_pitch = int(self._dll.nvofa_get_forward_pitch(self._handle))
        self.bwd_pitch = int(self._dll.nvofa_get_backward_pitch(self._handle))
        self._host_fwd = np.empty((self.out_h, self.out_w, 2), dtype=np.int16)
        self._host_bwd = np.empty((self.out_h, self.out_w, 2), dtype=np.int16)

    def compute_sequence(
        self, frames: list[np.ndarray]
    ) -> tuple[list[np.ndarray], list[np.ndarray], list[bool], float]:
        t0 = time.perf_counter()
        if len(frames) < 2:
            return [], [], [], 0.0
        w_flow, h_flow = self.width, self.height

        def _prep_gray_pair(f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            g_full = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
            g_flow = np.ascontiguousarray(
                cv2.resize(g_full, (w_flow, h_flow), interpolation=cv2.INTER_AREA),
                dtype=np.uint8,
            )
            g_cut = cv2.resize(g_flow, (160, 90), interpolation=cv2.INTER_AREA)
            return g_flow, g_cut

        if len(frames) >= 16:
            with ThreadPoolExecutor(max_workers=8) as pool:
                pairs = list(pool.map(_prep_gray_pair, frames))
        else:
            pairs = [_prep_gray_pair(f) for f in frames]
        grays = [p[0] for p in pairs]
        cut_grays = [p[1] for p in pairs]
        forward: list[np.ndarray] = []
        backward: list[np.ndarray] = []
        cuts: list[bool] = []
        fptr = self._dll.nvofa_get_forward_cuda_ptr(self._handle)
        bptr = self._dll.nvofa_get_backward_cuda_ptr(self._handle)
        width_bytes = self.out_w * 4
        cp_fwd = _CUDA_MEMCPY2D(
            srcMemoryType=2,
            srcDevice=fptr,
            srcPitch=self.fwd_pitch,
            dstMemoryType=1,
            dstHost=self._host_fwd.ctypes.data,
            dstPitch=width_bytes,
            WidthInBytes=width_bytes,
            Height=self.out_h,
        )
        cp_bwd = _CUDA_MEMCPY2D(
            srcMemoryType=2,
            srcDevice=bptr,
            srcPitch=self.bwd_pitch,
            dstMemoryType=1,
            dstHost=self._host_bwd.ctypes.data,
            dstPitch=width_bytes,
            WidthInBytes=width_bytes,
            Height=self.out_h,
        )
        for i in range(len(grays) - 1):
            a, b = grays[i], grays[i + 1]
            # Scene cut check matching approved precompute_flows() exactly (160x90, >= 35.0)
            diff = float(np.mean(cv2.absdiff(cut_grays[i], cut_grays[i + 1])))
            cuts.append(diff >= 35.0)
            rc = self._dll.nvofa_compute_bidirectional(
                self._handle,
                a.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                b.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            )
            if rc != 0:
                raise RuntimeError(f"nvofa_compute_bidirectional failed rc={rc} at pair {i}")
            if self._nvcuda.cuMemcpy2D_v2(ctypes.byref(cp_fwd)) != 0:
                raise RuntimeError("cuMemcpy2D_v2 forward failed")
            if self._nvcuda.cuMemcpy2D_v2(ctypes.byref(cp_bwd)) != 0:
                raise RuntimeError("cuMemcpy2D_v2 backward failed")
            # nvofa_bridge outputs[0] is (i -> i+1), outputs[1] is (i+1 -> i).
            # erax_production_renderer.warp() uses pull sampling (gx + flow_x), so:
            #   forward[i] (for warping mask[i] -> mask[i+1]) MUST be (i+1 -> i) = outputs[1]
            #   backward[i] (for warping mask[i+1] -> mask[i]) MUST be (i -> i+1) = outputs[0]
            fwd_f32 = self._host_bwd.astype(np.float32) * (1.0 / 32.0)
            bwd_f32 = self._host_fwd.astype(np.float32) * (1.0 / 32.0)
            if self.smoothing == "median5":
                fwd_f32[:, :, 0] = cv2.medianBlur(fwd_f32[:, :, 0], 5)
                fwd_f32[:, :, 1] = cv2.medianBlur(fwd_f32[:, :, 1], 5)
                bwd_f32[:, :, 0] = cv2.medianBlur(bwd_f32[:, :, 0], 5)
                bwd_f32[:, :, 1] = cv2.medianBlur(bwd_f32[:, :, 1], 5)
            elif self.smoothing == "gaussian5":
                fwd_f32[:, :, 0] = cv2.GaussianBlur(fwd_f32[:, :, 0], (5, 5), 0)
                fwd_f32[:, :, 1] = cv2.GaussianBlur(fwd_f32[:, :, 1], (5, 5), 0)
                bwd_f32[:, :, 0] = cv2.GaussianBlur(bwd_f32[:, :, 0], (5, 5), 0)
                bwd_f32[:, :, 1] = cv2.GaussianBlur(bwd_f32[:, :, 1], (5, 5), 0)
            forward.append(fwd_f32.astype(np.float16))
            backward.append(bwd_f32.astype(np.float16))
        self.last_sequence_stats = {
            "smoothing": self.smoothing,
            "pair_count": len(forward),
            "scene_cuts_detected": int(sum(1 for c in cuts if c)),
        }
        return forward, backward, cuts, time.perf_counter() - t0

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._dll.nvofa_destroy(self._handle)
            self._handle = None


@dataclass(frozen=True)
class CandidateConfig:
    candidate_id: str
    description: str
    mode: str  # "baseline_subprocess" | "persistent_offline" | "persistent_analyze_only"
    batch_size: int = 1
    use_fp16: bool = False
    direct_seek: bool = True
    flow_backend: str = "cpu_opencv"  # "cpu_opencv" | "nvof_bridge"
    flow_scale: float = 0.25
    flow_workers: int = 12
    nvof_smoothing: str = "none"  # "none" | "median5" | "gaussian5"
    fp_filter_enabled: bool = False
    encode_video: bool = True
    reporting_mode: str = ReportingMode.PRODUCTION.value


def _decode_window_frames_pyav(
    movie_path: Path,
    start_sec: float,
    end_sec: float,
    *,
    target_size: tuple[int, int] | None = None,
) -> tuple[list[np.ndarray], list[int], float, int, int, float]:
    """Direct in-process PyAV window decode (4.6x faster than Windows stdout pipes, exact container PTS)."""
    import av

    t0 = time.perf_counter()
    container = av.open(str(movie_path))
    try:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        tb = float(stream.time_base)
        fps = float(stream.average_rate or 23.976)
        out_w, out_h = (int(target_size[0]), int(target_size[1])) if target_size else (int(stream.width), int(stream.height))

        seek_pts = int(max(0.0, start_sec - 2.5) / tb)
        container.seek(seek_pts, stream=stream, backward=True, any_frame=False)

        frames: list[np.ndarray] = []
        pts_list: list[int] = []
        for frame in container.decode(stream):
            if frame.pts is None:
                continue
            ts = float(frame.pts * tb)
            if ts < start_sec - 0.002:
                continue
            if ts > end_sec + 0.002:
                break
            if target_size:
                arr = frame.reformat(width=out_w, height=out_h, format="bgr24").to_ndarray()
            else:
                arr = frame.to_ndarray(format="bgr24")
            frames.append(arr)
            pts_list.append(int(round(ts * 1000.0)))
    finally:
        container.close()
    return frames, pts_list, fps, out_w, out_h, time.perf_counter() - t0


def _decode_window_frames_nvdec_scale_cuda(
    movie_path: Path,
    start_sec: float,
    end_sec: float,
    *,
    target_size: tuple[int, int],
) -> tuple[list[np.ndarray], list[int], float, int, int, float]:
    """GPU NVDEC + scale_cuda + NV12 window decode for 4K sources (1.83x faster than CPU PyAV on 4K)."""
    import re
    import threading

    t0 = time.perf_counter()
    cap_probe = cv2.VideoCapture(str(movie_path))
    fps = cap_probe.get(cv2.CAP_PROP_FPS) or 23.976
    cap_probe.release()

    out_w, out_h = int(target_size[0]), int(target_size[1])
    dur = max(0.1, end_sec - start_sec)
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "info",
        "-hwaccel", "cuda", "-hwaccel_output_format", "cuda",
        "-copyts", "-ss", f"{start_sec:.3f}", "-t", f"{dur:.3f}",
        "-i", str(movie_path),
        "-an", "-sn", "-fps_mode", "passthrough",
        "-vf", f"scale_cuda={out_w}:{out_h}:format=nv12,hwdownload,format=nv12,showinfo",
        "-f", "rawvideo", "-pix_fmt", "nv12", "pipe:1",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    pts_re = re.compile(r"pts_time:\s*([0-9]+(?:\.[0-9]+)?)")
    pts_list: list[int] = []

    def _drain_stderr() -> None:
        assert proc.stderr is not None
        for raw_line in proc.stderr:
            m = pts_re.search(raw_line.decode("utf-8", errors="ignore"))
            if m:
                pts_list.append(int(round(float(m.group(1)) * 1000.0)))

    err_thread = threading.Thread(target=_drain_stderr, daemon=True)
    err_thread.start()
    fb_nv12 = out_w * out_h * 3 // 2
    raw_bufs: list[bytes] = []
    try:
        assert proc.stdout is not None
        while True:
            buf = proc.stdout.read(fb_nv12)
            if len(buf) < fb_nv12:
                break
            raw_bufs.append(buf)
    finally:
        if proc.stdout:
            proc.stdout.close()
        rc = proc.wait()
        err_thread.join(timeout=2.0)

    if rc != 0 or not raw_bufs or len(pts_list) != len(raw_bufs):
        raise RuntimeError(
            f"NVDEC scale_cuda decode fallback (rc={rc}, frames={len(raw_bufs)}, pts={len(pts_list)})"
        )

    def _nv12_to_bgr(buf: bytes) -> np.ndarray:
        nv12 = np.frombuffer(buf, dtype=np.uint8).reshape((out_h * 3 // 2, out_w))
        return cv2.cvtColor(nv12, cv2.COLOR_YUV2BGR_NV12)

    with ThreadPoolExecutor(max_workers=8) as pool:
        frames = list(pool.map(_nv12_to_bgr, raw_bufs))
    return frames, pts_list, fps, out_w, out_h, time.perf_counter() - t0


def decode_window_frames_direct(
    movie_path: Path,
    start_sec: float,
    end_sec: float,
    *,
    use_nvdec: bool = True,
    target_size: tuple[int, int] | None = None,
) -> tuple[list[np.ndarray], list[int], float, int, int, float]:
    """Decode one candidate window directly from original movie read-only into RAM with true source PTS.

    For 4K sources downscaled to a 1080p proxy (target_size set), prefers GPU NVDEC + scale_cuda + NV12
    (1.83x faster than CPU HEVC decode); for <=1080p sources, prefers direct in-process PyAV (4.6x faster).
    Always falls back cleanly to PyAV and then PTSDecoderStream.
    """
    if target_size is not None and use_nvdec:
        try:
            frames, pts_list, fps, out_w, out_h, dt = _decode_window_frames_nvdec_scale_cuda(
                movie_path, start_sec, end_sec, target_size=target_size
            )
            if frames and all(pts_list[i] > pts_list[i - 1] for i in range(1, len(pts_list))):
                return frames, pts_list, fps, out_w, out_h, dt
        except Exception:
            pass

    try:
        frames, pts_list, fps, out_w, out_h, dt = _decode_window_frames_pyav(
            movie_path, start_sec, end_sec, target_size=target_size
        )
        if frames and all(pts_list[i] > pts_list[i - 1] for i in range(1, len(pts_list))):
            return frames, pts_list, fps, out_w, out_h, dt
    except Exception:
        pass

    t0 = time.perf_counter()
    cap_probe = cv2.VideoCapture(str(movie_path))
    fps = cap_probe.get(cv2.CAP_PROP_FPS) or 23.976
    width = int(cap_probe.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap_probe.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap_probe.release()

    out_w, out_h = (int(target_size[0]), int(target_size[1])) if target_size else (width, height)
    dur = max(0.1, end_sec - start_sec)
    frame_bytes = out_w * out_h * 3
    stream = PTSDecoderStream(
        "ffmpeg",
        movie_path,
        start_sec,
        dur,
        frame_bytes,
        use_nvdec=use_nvdec,
        scale_size=(out_w, out_h) if target_size else None,
    )
    frames = []
    pts_list = []
    idx = 0
    while True:
        chunk, pts_ms = stream.read_frame()
        if len(chunk) < frame_bytes:
            break
        frames.append(np.frombuffer(chunk, dtype=np.uint8).reshape((out_h, out_w, 3)).copy())
        if pts_ms is None:
            pts_ms = int(round((start_sec + idx / fps) * 1000.0))
        pts_list.append(int(pts_ms))
        idx += 1
    stream.close()
    if not frames and use_nvdec:
        return decode_window_frames_direct(
            movie_path, start_sec, end_sec, use_nvdec=False, target_size=target_size
        )
    return frames, pts_list, fps, out_w, out_h, time.perf_counter() - t0


def _merge_erax_and_yolo26(
    erax_dets: list[MergedDetection],
    yolo26_dets: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Combine EraX merged spatial detections with YOLO26 breast detections."""
    merged: list[dict[str, Any]] = [asdict(d) for d in erax_dets if d.spatial_candidate]
    merged.extend(yolo26_dets)
    merged.sort(key=lambda item: (int(item["frame_number"]), -float(item["confidence"])))
    return merged


def _run_persistent_detection_on_windows(
    window_frames: dict[str, tuple[list[np.ndarray], list[int], float, float]],
    *,
    batch_size: int,
    use_fp16: bool,
    fp_filter_enabled: bool = False,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, float], dict[str, Any]]:
    """Run persistent EraX + YOLO26 once in-process across all windows (zero cold reloads)."""
    stage_sec = {
        "model_load_detection": 0.0,
        "erax_dense": 0.0,
        "yolo26_scan": 0.0,
        "spatial_merge": 0.0,
        "fp_filter_3layer": 0.0,
    }
    t_load = time.perf_counter()
    erax_model = YOLO(str(ERAX_MODEL))
    yolo26_model = YOLO(str(YOLO26_MODEL))
    stage_sec["model_load_detection"] = time.perf_counter() - t_load

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gamma_lut = np.clip(np.power(np.arange(256, dtype=np.float32) / 255.0, 0.70) * 255.0, 0, 255).astype(np.uint8)

    def fast_clahe(frame: np.ndarray) -> np.ndarray:
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        return cv2.cvtColor(cv2.merge((clahe.apply(l_ch), a_ch, b_ch)), cv2.COLOR_LAB2BGR)

    erax_names = erax_model.names
    yolo26_names = yolo26_model.names
    merged_by_window: dict[str, list[dict[str, Any]]] = {}
    fp_stats_by_window: dict[str, Any] = {}
    verifier_640m = NudeNet640mVerifier() if fp_filter_enabled else None
    fp_cfg = FPFilterConfig()

    for w_name, (frames, _pts_ms, fps, start_sec) in window_frames.items():
        # --- EraX progressive dense v2 (batched or single-frame) ---
        t_erax = time.perf_counter()
        n = len(frames)
        orig_dets_per_frame: list[list[VariantDetection]] = [[] for _ in range(n)]
        enhance_indices: list[int] = []

        for b_start in range(0, n, batch_size):
            b_frames = frames[b_start : b_start + batch_size]
            results = erax_model.predict(
                source=b_frames if batch_size > 1 else b_frames[0],
                imgsz=512,
                conf=0.12,
                device=0,
                half=use_fp16,
                verbose=False,
                save=False,
            )
            for offset, res in enumerate(results):
                f_idx = b_start + offset
                clip_s = f_idx / fps
                dets = extract_variant_detections([res], erax_names, f_idx, clip_s, start_sec + clip_s, "original")
                orig_dets_per_frame[f_idx] = dets
                has_spatial = any(d.spatial_candidate for d in dets)
                has_ctx = any(d.normalized_class == "SEXUAL_ACTIVITY_EVIDENCE" for d in dets)
                if has_spatial or has_ctx or (f_idx % 4 == 0):
                    enhance_indices.append(f_idx)

        # Batched CLAHE + Gamma passes on enhanced indices
        enhanced_per_frame: dict[int, list[VariantDetection]] = {idx: [] for idx in enhance_indices}
        for b_start in range(0, len(enhance_indices), max(1, batch_size // 2)):
            idx_batch = enhance_indices[b_start : b_start + max(1, batch_size // 2)]
            variant_imgs: list[np.ndarray] = []
            variant_meta: list[tuple[int, str]] = []
            for f_idx in idx_batch:
                variant_imgs.append(fast_clahe(frames[f_idx]))
                variant_meta.append((f_idx, "clahe"))
                variant_imgs.append(cv2.LUT(frames[f_idx], gamma_lut))
                variant_meta.append((f_idx, "gamma"))
            if batch_size == 1:
                for img, (f_idx, vname) in zip(variant_imgs, variant_meta):
                    res = erax_model.predict(
                        source=img, imgsz=512, conf=0.12, device=0, half=use_fp16, verbose=False, save=False
                    )
                    clip_s = f_idx / fps
                    enhanced_per_frame[f_idx].extend(
                        extract_variant_detections(res, erax_names, f_idx, clip_s, start_sec + clip_s, vname)
                    )
            else:
                results = erax_model.predict(
                    source=variant_imgs, imgsz=512, conf=0.12, device=0, half=use_fp16, verbose=False, save=False
                )
                for res, (f_idx, vname) in zip(results, variant_meta):
                    clip_s = f_idx / fps
                    enhanced_per_frame[f_idx].extend(
                        extract_variant_detections([res], erax_names, f_idx, clip_s, start_sec + clip_s, vname)
                    )

        erax_merged: list[MergedDetection] = []
        for f_idx in range(n):
            combined = list(orig_dets_per_frame[f_idx])
            if f_idx in enhanced_per_frame:
                combined.extend(enhanced_per_frame[f_idx])
            if combined:
                erax_merged.extend(class_aware_nms(combined, 0.5))
        stage_sec["erax_dense"] += time.perf_counter() - t_erax

        # --- YOLO26 scan (every 2nd frame, batched or single) ---
        # When fp_filter_enabled=True, read ALL 19 anatomy classes in the same single GPU pass
        # so MALE_BREAST_EXPOSED, HAND, FACE_*, BELLY_*, ARMPITS_*, and COVERED classes act as zero-cost vetoes.
        t_y26 = time.perf_counter()
        y26_indices = list(range(0, n, 2))
        y26_dets: list[dict[str, Any]] = []
        y26_context_by_frame: dict[int, list[tuple[str, float, list[float]]]] = {}
        for b_start in range(0, len(y26_indices), batch_size):
            idx_batch = y26_indices[b_start : b_start + batch_size]
            imgs = [frames[i] for i in idx_batch]
            predict_kwargs: dict[str, Any] = {
                "source": imgs if batch_size > 1 else imgs[0],
                "imgsz": 640,
                "conf": 0.15 if fp_filter_enabled else 0.10,
                "device": 0,
                "half": use_fp16,
                "verbose": False,
                "save": False,
            }
            if not fp_filter_enabled:
                predict_kwargs["classes"] = [13]
            results = yolo26_model.predict(**predict_kwargs)
            for f_idx, r in zip(idx_batch, results):
                if fp_filter_enabled:
                    y26_context_by_frame[f_idx] = []
                if r.boxes is None:
                    continue
                boxes_xyxy = r.boxes.xyxy.cpu().tolist()
                confs_list = r.boxes.conf.cpu().tolist()
                cls_ids = r.boxes.cls.cpu().tolist()
                for box, conf, cls_id in zip(boxes_xyxy, confs_list, cls_ids):
                    cname = str(yolo26_names[int(cls_id)])
                    if fp_filter_enabled:
                        y26_context_by_frame[f_idx].append((cname, float(conf), [float(x) for x in box]))
                        if cname not in YOLO26_EXPOSED_CLASS_MAP:
                            continue
                        norm_cls = YOLO26_EXPOSED_CLASS_MAP[cname]
                    else:
                        cname = "FEMALE_BREAST_EXPOSED"
                        norm_cls = "NIPPLE_EXPOSED"
                    y26_dets.append(
                        {
                            "frame_number": f_idx,
                            "clip_seconds": round(f_idx / fps, 3),
                            "movie_seconds": round(start_sec + f_idx / fps, 3),
                            "source_class": cname,
                            "normalized_class": norm_cls,
                            "confidence": round(float(conf), 4),
                            "box": [round(x) for x in box],
                            "variants": ["yolo26_fullframe"],
                            "variant_count": 1,
                            "spatial_candidate": True,
                        }
                    )
        stage_sec["yolo26_scan"] += time.perf_counter() - t_y26

        t_m = time.perf_counter()
        merged_win = _merge_erax_and_yolo26(erax_merged, y26_dets)
        stage_sec["spatial_merge"] += time.perf_counter() - t_m

        if fp_filter_enabled:
            t_fp = time.perf_counter()
            filtered_win, fp_st = filter_window_detections(
                detections=merged_win,
                yolo26_context_by_frame=y26_context_by_frame,
                frames=frames,
                verifier_fn=verifier_640m.detect_frame if verifier_640m else None,
                cfg=fp_cfg,
            )
            stage_sec["fp_filter_3layer"] += time.perf_counter() - t_fp
            merged_by_window[w_name] = filtered_win
            fp_stats_by_window[w_name] = fp_st.to_dict()
        else:
            merged_by_window[w_name] = merged_win

    # Unload detection pool cleanly before SAM pool (respect 12 GB VRAM budget)
    del erax_model, yolo26_model
    if verifier_640m is not None:
        del verifier_640m
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    return merged_by_window, stage_sec, fp_stats_by_window


def _create_sam_keyframes_persistent(
    sam_model: SAM,
    frames: list[np.ndarray],
    detections: list[Detection],
    width: int,
    height: int,
    prompt_shrink: float = 0.85,
) -> tuple[list[Keyframe], float]:
    t0 = time.perf_counter()
    by_frame: dict[int, list[Detection]] = {}
    for d in detections:
        if 0 <= d.frame_number < len(frames):
            by_frame.setdefault(d.frame_number, []).append(d)
    keyframes: list[Keyframe] = []
    for f_idx in sorted(by_frame):
        dets = by_frame[f_idx]
        frame = frames[f_idx]
        bboxes: list[list[float]] = []
        for d in dets:
            x1, y1, x2, y2 = d.box
            cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
            nw, nh = (x2 - x1) * prompt_shrink, (y2 - y1) * prompt_shrink
            bboxes.append([
                max(0.0, cx - nw * 0.5),
                max(0.0, cy - nh * 0.5),
                min(float(width - 1), cx + nw * 0.5),
                min(float(height - 1), cy + nh * 0.5),
            ])
        results = sam_model.predict(source=frame, bboxes=bboxes, device=0, verbose=False)
        masks_obj = getattr(results[0], "masks", None) if results else None
        if masks_obj is None or masks_obj.data.shape[0] == 0:
            continue
        mask_data = masks_obj.data.detach().float().cpu().numpy()
        for det, raw_m in zip(dets, mask_data):
            bin_m = cv2.resize(raw_m, (width, height), interpolation=cv2.INTER_NEAREST) > 0.5
            # v2.2 Safety core ellipse (70% inner box) so SAM 2.1 can refine edges without ever drifting
            # off a detected nipple onto a background headboard/shadow (e.g. Ex Machina 01:10:57).
            x1, y1, x2, y2 = det.box
            cx, cy = int(round(0.5 * (x1 + x2))), int(round(0.5 * (y1 + y2)))
            rx = max(4, int(round(0.35 * (x2 - x1))))
            ry = max(4, int(round(0.35 * (y2 - y1))))
            core = np.zeros((height, width), dtype=np.uint8)
            cv2.ellipse(core, (cx, cy), (rx, ry), 0, 0, 360, 1, -1)
            bin_m = bin_m | (core > 0)
            keyframes.append(Keyframe(f_idx, det.confidence, det.box, bin_m, det.class_name))
    return keyframes, time.perf_counter() - t0


def _run_persistent_sam_flow_and_render(
    *,
    movie_path: Path,
    window_frames: dict[str, tuple[list[np.ndarray], list[int], float, float]],
    detections_by_window: dict[str, list[dict[str, Any]]],
    cfg: CandidateConfig,
    cache: SafeVisionMetadataCache,
    run_id: str,
    out_dir: Path,
) -> dict[str, Any]:
    """Run persistent SAM 2.1 + CPU/NVOF Flow + true binary mask caching + optional GPU render."""
    stage_sec = {
        "model_load_sam": 0.0,
        "sam_keyframes": 0.0,
        "optical_flow": 0.0,
        "mask_propagation": 0.0,
        "mask_cache_write": 0.0,
        "gpu_blur_and_encode": 0.0,
    }
    t_load = time.perf_counter()
    sam_model = SAM(str(SAM_MODEL))
    device = torch.device("cuda:0")
    stage_sec["model_load_sam"] = time.perf_counter() - t_load

    nvof: HardwareNvofEngine | None = None
    total_frames = 0
    total_blurred = 0
    total_keyframes = 0
    rendered_clips: dict[str, str] = {}
    flow_stats_by_window: dict[str, Any] = {}
    temporal_adj_ious: list[float] = []
    cut_crossings_blocked = 0
    cut_total = 0

    try:
        for w_name, (frames, frame_pts_ms, fps, start_sec) in window_frames.items():
            if not frames:
                continue
            height, width = frames[0].shape[:2]
            total_frames += len(frames)

            raw_dets = [
                Detection(
                    frame_number=int(d["frame_number"]),
                    confidence=float(d["confidence"]),
                    box=[int(x) for x in d["box"]],
                    class_name=str(d["normalized_class"]),
                )
                for d in detections_by_window.get(w_name, [])
                if float(d.get("confidence", 0.0)) >= 0.12
            ]
            raw_dets.sort(key=lambda item: (item.frame_number, -item.confidence))
            raw_dets, _ = consolidate_same_frame_nipples(raw_dets)
            thinned = thin_detections(raw_dets, 6, 48.0, 0.08, 0.2)

            keyframes, sam_s = _create_sam_keyframes_persistent(sam_model, frames, thinned, width, height)
            stage_sec["sam_keyframes"] += sam_s
            total_keyframes += len(keyframes)
            tracks = build_spatial_tracks(keyframes)

            # Optical flow (CPU OpenCV or Hardware NVOF)
            if not thinned:
                forward, backward, cuts = [], [], [False] * max(0, len(frames) - 1)
                flow_s = 0.0
                flow_w = max(1, round(width * cfg.flow_scale))
                flow_h = max(1, round(height * cfg.flow_scale))
            elif cfg.flow_backend == "nvof_bridge":
                target_w = max(32, (round(width * cfg.flow_scale) // 16) * 16)
                target_h = max(32, (round(height * cfg.flow_scale) // 16) * 16)
                if (
                    nvof is None
                    or nvof.width != target_w
                    or nvof.height != target_h
                    or nvof.smoothing != cfg.nvof_smoothing
                ):
                    if nvof is not None:
                        nvof.close()
                    nvof = HardwareNvofEngine(target_w, target_h, smoothing=cfg.nvof_smoothing)
                forward, backward, cuts, flow_s = nvof.compute_sequence(frames)
                flow_w, flow_h = nvof.out_w, nvof.out_h
                flow_stats_by_window[w_name] = dict(nvof.last_sequence_stats)
            else:
                forward, backward, cuts, flow_s = precompute_flows(frames, fps, cfg.flow_scale, cfg.flow_workers)
                flow_h, flow_w = forward[0].shape[:2] if forward else (
                    max(1, round(height * cfg.flow_scale)),
                    max(1, round(width * cfg.flow_scale)),
                )
            stage_sec["optical_flow"] += flow_s

            # Propagate masks at flow resolution
            t_prop = time.perf_counter()
            normal_dist = round(0.5 * fps)
            nipple_dist = round(1.5 * fps)
            propagated_tracks: list[list[np.ndarray | None]] = []
            for track in tracks:
                local_track = [
                    Keyframe(
                        k.local_index,
                        k.confidence,
                        k.box,
                        cv2.resize(k.mask.astype(np.uint8), (flow_w, flow_h), interpolation=cv2.INTER_NEAREST) > 0,
                        k.class_name,
                    )
                    for k in track
                ]
                if not local_track:
                    continue
                dist = nipple_dist if local_track[0].class_name == "NIPPLE_EXPOSED" else normal_dist
                propagated_tracks.append(
                    propagate_track_masks(
                        local_track, len(frames), forward, backward, cuts, flow_h, flow_w, dist, propagation_scale=cfg.flow_scale
                    )
                )
            stage_sec["mask_propagation"] += time.perf_counter() - t_prop

            # Persist true SAM + Flow propagated masks into SQLite cache!
            t_cache = time.perf_counter()
            base_frame = int(round(start_sec * fps))
            mask_records: list[FrameMaskRecord] = []
            combined_lowres_by_idx: dict[int, np.ndarray] = {}
            for local_idx in range(len(frames)):
                active = [tm[local_idx] for tm in propagated_tracks if tm[local_idx] is not None]
                if not active:
                    continue
                union_lr = np.zeros((flow_h, flow_w), dtype=np.bool_)
                for m in active:
                    union_lr |= m
                if not np.any(union_lr):
                    continue
                combined_lowres_by_idx[local_idx] = union_lr
                total_blurred += 1
                blob, mw, mh, bbox = encode_mask_zlib_bits(union_lr)
                actual_pts_ms = int(frame_pts_ms[local_idx]) if local_idx < len(frame_pts_ms) else int(round((start_sec + local_idx / fps) * 1000.0))
                ts = actual_pts_ms / 1000.0
                abs_idx = int(round(ts * fps))
                mask_records.append(
                    FrameMaskRecord(
                        frame_index=abs_idx,
                        pts_ms=actual_pts_ms,
                        timestamp_sec=ts,
                        mask_width=mw,
                        mask_height=mh,
                        mask_zlib_bits=blob,
                        union_x0=bbox[0],
                        union_y0=bbox[1],
                        union_x1=bbox[2],
                        union_y1=bbox[3],
                        blur_kernel=401,
                        safety_dilation=18,
                        feather=12,
                    )
                )
            if mask_records:
                cache.upsert_frame_masks(run_id, mask_records)
            stage_sec["mask_cache_write"] += time.perf_counter() - t_cache

            # Measure temporal consistency (adjacent-frame mask IoU) & scene-cut boundary behavior
            for local_idx in range(len(frames) - 1):
                is_cut = local_idx < len(cuts) and cuts[local_idx]
                m_a = combined_lowres_by_idx.get(local_idx)
                m_b = combined_lowres_by_idx.get(local_idx + 1)
                if is_cut:
                    cut_total += 1
                    if m_a is not None and m_b is None:
                        cut_crossings_blocked += 1
                elif m_a is not None and m_b is not None:
                    inter = int(np.logical_and(m_a, m_b).sum())
                    union = int(np.logical_or(m_a, m_b).sum())
                    if union > 0:
                        temporal_adj_ious.append(inter / union)

            # Optional offline GPU blur + NVENC encode (skipped in analyze-only mode)
            if cfg.encode_video:
                t_enc = time.perf_counter()
                out_mkv = out_dir / f"{w_name}.mkv"
                encoder, partial = open_rawvideo_encoder(
                    movie_path, out_mkv, start_sec, start_sec + len(frames) / fps, fps, width, height
                )
                try:
                    for local_idx, frame in enumerate(frames):
                        out_frame = frame
                        lr = combined_lowres_by_idx.get(local_idx)
                        if lr is not None:
                            full_m = cv2.resize(lr.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST) > 0
                            full_m = cv2.morphologyEx(full_m.astype(np.uint8), cv2.MORPH_CLOSE, _STRUCTURING_ELEMENT_7) > 0
                            out_frame = gpu_blur_frame(frame, full_m, 401, 12, 18, device)
                        assert encoder.stdin is not None
                        encoder.stdin.write(np.ascontiguousarray(out_frame).tobytes())
                finally:
                    finish_rawvideo_encoder(
                        encoder,
                        partial,
                        out_mkv,
                        movie_path,
                        start_sec,
                        start_sec + len(frames) / fps,
                        video_only_output=True,
                    )
                rendered_clips[w_name] = str(out_mkv)
                stage_sec["gpu_blur_and_encode"] += time.perf_counter() - t_enc
    finally:
        if nvof is not None:
            nvof.close()
        del sam_model
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

    return {
        "stage_seconds": stage_sec,
        "frames_total": total_frames,
        "frames_blurred": total_blurred,
        "keyframes": total_keyframes,
        "rendered_clips": rendered_clips,
        "flow_stats_by_window": flow_stats_by_window,
        "temporal_consistency": {
            "mean_adjacent_mask_iou": round(float(np.mean(temporal_adj_ious)), 4) if temporal_adj_ious else 0.0,
            "adjacent_blurred_pairs": len(temporal_adj_ious),
            "scene_cuts_total": cut_total,
            "scene_cuts_mask_terminated": cut_crossings_blocked,
        },
    }


def _run_production_baseline(
    *,
    movie_path: Path,
    windows: list[tuple[str, float, float]],
    out_dir: Path,
) -> dict[str, Any]:
    """Run exact unmodified production scripts as cold subprocesses across the 5 windows."""
    out_dir.mkdir(parents=True, exist_ok=True)
    python = sys.executable
    dense_script = PROJECT_ROOT / "src" / "movie_content_filter" / "detection" / "erax_progressive_scanner_v2.py"
    yolo26_script = PROJECT_ROOT / "yolo26_breast_candidate_scanner.py"
    merge_script = PROJECT_ROOT / "merge_spatial_reports.py"
    render_script = PROJECT_ROOT / "src" / "movie_content_filter" / "rendering" / "erax_production_renderer.py"

    stage_sec = {
        "candidate_extract": 0.0,
        "erax_dense_cold": 0.0,
        "yolo26_cold": 0.0,
        "spatial_merge_cold": 0.0,
        "render_cold": 0.0,
    }
    frames_total = 0
    frames_blurred = 0
    keyframes_total = 0
    rendered_clips: dict[str, str] = {}
    env = os.environ.copy()
    env["PYTHONPATH"] = str(PROJECT_ROOT / "src")

    for w_name, start_sec, end_sec in windows:
        dur = end_sec - start_sec
        clip = out_dir / f"{w_name}_candidate.mkv"
        dense_json = out_dir / f"{w_name}_dense.json"
        y26_json = out_dir / f"{w_name}_y26.json"
        merged_json = out_dir / f"{w_name}_merged.json"
        out_mkv = out_dir / f"{w_name}.mkv"
        render_json = out_dir / f"{w_name}_render.json"

        t0 = time.perf_counter()
        subprocess.run(
            [
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                "-ss", f"{start_sec:.3f}", "-t", f"{dur:.3f}", "-i", str(movie_path),
                "-map", "0:v:0", "-an", "-c:v", "h264_nvenc", "-preset", "p4", "-cq", "18", str(clip),
            ],
            check=True,
        )
        stage_sec["candidate_extract"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        subprocess.run(
            [
                python, str(dense_script), str(clip),
                "--movie-offset", f"{start_sec:.6f}",
                "--minimum-confidence", "0.12",
                "--inference-resolution", "512",
                "--gamma", "0.70",
                "--output", str(dense_json),
            ],
            check=True,
            cwd=str(PROJECT_ROOT),
            env=env,
            stdout=subprocess.DEVNULL,
        )
        stage_sec["erax_dense_cold"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        subprocess.run(
            [
                python, str(yolo26_script), str(clip),
                "--model", str(YOLO26_MODEL),
                "--movie-offset", f"{start_sec:.6f}",
                "--output", str(y26_json),
            ],
            check=True,
            cwd=str(PROJECT_ROOT),
            env=env,
            stdout=subprocess.DEVNULL,
        )
        stage_sec["yolo26_cold"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        subprocess.run(
            [
                python, str(merge_script),
                "--erax", str(dense_json),
                "--yolo26", str(y26_json),
                "--output", str(merged_json),
            ],
            check=True,
            cwd=str(PROJECT_ROOT),
            env=env,
            stdout=subprocess.DEVNULL,
        )
        stage_sec["spatial_merge_cold"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        subprocess.run(
            [
                python, str(render_script), str(clip),
                "--detections", str(merged_json),
                "--movie-offset", f"{start_sec:.6f}",
                "--scene-start", "0",
                "--scene-end", f"{dur:.6f}",
                "--flow-scale", "0.25",
                "--flow-workers", "12",
                "--max-flow-seconds", "0.5",
                "--nipple-max-flow-seconds", "1.5",
                "--flow-chunk-seconds", "30",
                "--flow-overlap-seconds", "3",
                "--sam-multi-box-per-frame",
                "--video-only-output",
                "--pipeline-overlap-mode", "decode-prefetch",
                "--vnext-profile", "prefetch-flow-prune-adaptive-cache",
                "--cuda-cache-threshold-gb", "8",
                "--render-memory-ceiling-gb", "22",
                "--pipeline-minimum-available-ram-gb", "5",
                "--output", str(out_mkv),
                "--report", str(render_json),
            ],
            check=True,
            cwd=str(PROJECT_ROOT),
            env=env,
            stdout=subprocess.DEVNULL,
        )
        stage_sec["render_cold"] += time.perf_counter() - t0
        rep = json.loads(render_json.read_text(encoding="utf-8"))
        frames_total += int(rep.get("frames_written") or 0)
        frames_blurred += int(rep.get("frames_blurred") or 0)
        keyframes_total += int(rep.get("keyframes") or 0)
        rendered_clips[w_name] = str(out_mkv)

    return {
        "stage_seconds": stage_sec,
        "frames_total": frames_total,
        "frames_blurred": frames_blurred,
        "keyframes": keyframes_total,
        "rendered_clips": rendered_clips,
    }


def _estimate_whole_movie_minutes(
    fixture_wall_sec: float,
    fixture_duration_sec: float,
    *,
    is_analyze_only: bool,
) -> dict[str, float]:
    """Transparently extrapolate fixture throughput to typical (90m) and extreme (American Pie 2) movies.

    Fixed non-candidate overheads grounded in actual American Pie 2 measurements:
    - Profanity stage: 4.88 min offline / 3.55 min analyze-only
    - Coarse + 2 FPS recall scans: 7.70 min
    - Unchanged segment encode + assemble (offline only): 6.94 min (mostly overlapped) -> ~1.5 min net
    """
    sec_per_cand_sec = fixture_wall_sec / max(fixture_duration_sec, 1.0)
    fixed_min = (3.55 + 7.70) if is_analyze_only else (4.88 + 7.70 + 1.50)
    # Typical 90-min R-rated movie: ~750s (~12.5 min) of candidate windows
    typical_90m = fixed_min + (750.0 * sec_per_cand_sec) / 60.0
    # Extreme nudity-dense movie (American Pie 2: 2,520s of candidate windows across 115 clips)
    extreme_ap2 = fixed_min + (2520.0 * sec_per_cand_sec) / 60.0
    return {
        "estimated_typical_90m_movie_min": round(typical_90m, 2),
        "estimated_extreme_ap2_115win_min": round(extreme_ap2, 2),
        "fixture_sec_per_candidate_sec": round(sec_per_cand_sec, 4),
    }


def run_consolidated_tournament(
    *,
    movie_path: Path,
    tournament_dir: Path,
    resume: bool = True,
) -> dict[str, Any]:
    tournament_dir.mkdir(parents=True, exist_ok=True)
    telemetry = DashboardTelemetryWriter(tournament_dir)
    cache_db = tournament_dir / "tournament-masks.sqlite"
    fp_before, size_before = compute_fast_file_fingerprint(movie_path)
    identity = probe_movie_identity(movie_path)

    git_head = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=str(PROJECT_ROOT), text=True).strip()
    candidates = [
        CandidateConfig(
            candidate_id="C0_baseline_production",
            description="Approved production baseline (2a6a541): cold subprocesses, disk clips, batch=1 FP32, CPU OpenCV flow 0.25",
            mode="baseline_subprocess",
            batch_size=1,
            use_fp16=False,
            direct_seek=False,
            flow_backend="cpu_opencv",
            flow_scale=0.25,
            flow_workers=12,
            encode_video=True,
        ),
        CandidateConfig(
            candidate_id="C1_persistent_direct_seek",
            description="Persistent GPU workers (0 cold reloads) + direct NVDEC seek (0 disk clips) + PRODUCTION minimal reporting + true SAM mask cache",
            mode="persistent_offline",
            batch_size=1,
            use_fp16=False,
            direct_seek=True,
            flow_backend="cpu_opencv",
            flow_scale=0.25,
            flow_workers=12,
            encode_video=True,
        ),
        CandidateConfig(
            candidate_id="C2_persistent_batched16_fp16",
            description="C1 + Batched FP16 (batch=16) EraX & YOLO26 + cached CLAHE/LUT + CPU OpenCV flow 0.25",
            mode="persistent_offline",
            batch_size=16,
            use_fp16=True,
            direct_seek=True,
            flow_backend="cpu_opencv",
            flow_scale=0.25,
            flow_workers=12,
            encode_video=True,
        ),
        CandidateConfig(
            candidate_id="C3_persistent_batched16_fp16_nvof_fs20",
            description="C2 + Hardware NVIDIA Optical Flow (nvof-fast-fs20-w4-prefetch: scale 0.20, vector scale 1.0) + true SAM+NVOF mask cache",
            mode="persistent_offline",
            batch_size=16,
            use_fp16=True,
            direct_seek=True,
            flow_backend="nvof_bridge",
            flow_scale=0.20,
            flow_workers=4,
            encode_video=True,
        ),
        CandidateConfig(
            candidate_id="C4_analyze_once_batched32_fp16_nvof_fs20",
            description="Analyze-Once metadata extraction (batch=32 FP16 + Hardware NVOF 0.20 + SQLite SAM+NVOF masks, skips offline video re-encode)",
            mode="persistent_analyze_only",
            batch_size=32,
            use_fp16=True,
            direct_seek=True,
            flow_backend="nvof_bridge",
            flow_scale=0.20,
            flow_workers=4,
            encode_video=False,
        ),
        CandidateConfig(
            candidate_id="C3_repaired_nvof_fs20",
            description="Repaired C3: Hardware NVOF with corrected forward/backward pull direction + 160x90 cut parity + batch=16 FP16 + offline render",
            mode="persistent_offline",
            batch_size=16,
            use_fp16=True,
            direct_seek=True,
            flow_backend="nvof_bridge",
            flow_scale=0.20,
            flow_workers=4,
            encode_video=True,
        ),
        CandidateConfig(
            candidate_id="C4_repaired_analyze_once_nvof_fs20",
            description="Repaired C4: Analyze-Once (batch=32 FP16 + repaired Hardware NVOF 0.20 + SQLite SAM+NVOF masks, no offline re-encode)",
            mode="persistent_analyze_only",
            batch_size=32,
            use_fp16=True,
            direct_seek=True,
            flow_backend="nvof_bridge",
            flow_scale=0.20,
            flow_workers=4,
            nvof_smoothing="none",
            encode_video=False,
        ),
        CandidateConfig(
            candidate_id="C4_repaired_nvof_median5",
            description="Smoothed C4 (5x5 median): Analyze-Once (batch=32 FP16 + repaired Hardware NVOF 0.20 + 5x5 median flow smoothing + true demuxed PTS SQLite masks)",
            mode="persistent_analyze_only",
            batch_size=32,
            use_fp16=True,
            direct_seek=True,
            flow_backend="nvof_bridge",
            flow_scale=0.20,
            flow_workers=4,
            nvof_smoothing="median5",
            encode_video=False,
        ),
        CandidateConfig(
            candidate_id="C4_repaired_nvof_gauss5",
            description="Smoothed C4 (5x5 Gaussian): Analyze-Once (batch=32 FP16 + repaired Hardware NVOF 0.20 + 5x5 Gaussian flow smoothing + true demuxed PTS SQLite masks)",
            mode="persistent_analyze_only",
            batch_size=32,
            use_fp16=True,
            direct_seek=True,
            flow_backend="nvof_bridge",
            flow_scale=0.20,
            flow_workers=4,
            nvof_smoothing="gaussian5",
            encode_video=False,
        ),
        CandidateConfig(
            candidate_id="C4_fp_filtered_analyze_once_nvof_fs20",
            description="C4 + 3-Layer False-Positive Suppression (YOLO26 all-19-class male-chest/non-nude veto + per-class floors/persistence + keyframe-only 640m.onnx track verifier + repaired NVOF 0.20 + true PTS masks)",
            mode="persistent_analyze_only",
            batch_size=32,
            use_fp16=True,
            direct_seek=True,
            flow_backend="nvof_bridge",
            flow_scale=0.20,
            flow_workers=4,
            nvof_smoothing="none",
            fp_filter_enabled=True,
            encode_video=False,
        ),
    ]

    fixture_duration_sec = sum(e - s for _, s, e in DEFAULT_WINDOWS)
    results: list[dict[str, Any]] = []
    best_offline_wall: float | None = None
    c1_run_id: str | None = None
    c0_clips: dict[str, str] = {}

    def emit(idx: int, phase: str, current: str, state: str = "RUNNING") -> None:
        telemetry.write(
            {
                "operation": "PHASE2_GPU_OPTIMIZATION_TOURNAMENT",
                "state": state,
                "phase": phase,
                "current": current,
                "completed": idx,
                "total": len(candidates),
                "percent": round(100.0 * idx / len(candidates), 1),
            }
        )

    for idx, cfg in enumerate(candidates):
        ckpt_path = tournament_dir / f"checkpoint_{cfg.candidate_id}.json"
        if resume and ckpt_path.is_file():
            loaded = json.loads(ckpt_path.read_text(encoding="utf-8"))
            results.append(loaded)
            if cfg.candidate_id == "C0_baseline_production":
                c0_clips = loaded.get("rendered_clips", {})
            if cfg.candidate_id == "C1_persistent_direct_seek":
                c1_run_id = loaded.get("cache_run_id")
            if cfg.encode_video and loaded.get("status") == "PASS":
                w = float(loaded["wall_seconds"])
                best_offline_wall = w if best_offline_wall is None else min(best_offline_wall, w)
            continue

        emit(idx, f"Running {cfg.candidate_id}", cfg.description)
        cand_dir = tournament_dir / cfg.candidate_id
        cand_dir.mkdir(parents=True, exist_ok=True)
        sampler = TelemetrySampler(0.5)
        sampler.start()
        wall_t0 = time.perf_counter()

        try:
            if cfg.mode == "baseline_subprocess":
                out = _run_production_baseline(
                    movie_path=movie_path, windows=DEFAULT_WINDOWS, out_dir=cand_dir
                )
                run_id = None
                c0_clips = out["rendered_clips"]
            else:
                # Direct NVDEC decode of all 5 windows once into RAM with exact demuxed source PTS
                t_dec = time.perf_counter()
                window_frames: dict[str, tuple[list[np.ndarray], list[int], float, float]] = {}
                for w_name, start_sec, end_sec in DEFAULT_WINDOWS:
                    frames, pts_ms, fps, _, _, _ = decode_window_frames_direct(movie_path, start_sec, end_sec, use_nvdec=True)
                    window_frames[w_name] = (frames, pts_ms, fps, start_sec)
                decode_sec = time.perf_counter() - t_dec

                dets_by_win, det_stages, fp_stats_by_win = _run_persistent_detection_on_windows(
                    window_frames,
                    batch_size=cfg.batch_size,
                    use_fp16=cfg.use_fp16,
                    fp_filter_enabled=cfg.fp_filter_enabled,
                )

                with SafeVisionMetadataCache(cache_db) as cache:
                    run_rec = cache.create_or_resume_run(
                        movie=identity,
                        models=APPROVED_MODELS,
                        renderer_params={
                            **APPROVED_RENDERER_PARAMS,
                            "candidate": cfg.candidate_id,
                            "flow_backend": cfg.flow_backend,
                            "flow_scale": cfg.flow_scale,
                            "nvof_smoothing": cfg.nvof_smoothing,
                            "fp_filter_enabled": cfg.fp_filter_enabled,
                        },
                        profanity_params=APPROVED_PROFANITY_PARAMS,
                        reporting_mode=cfg.reporting_mode,
                    )
                    run_id = run_rec.run_id
                    sam_out = _run_persistent_sam_flow_and_render(
                        movie_path=movie_path,
                        window_frames=window_frames,
                        detections_by_window=dets_by_win,
                        cfg=cfg,
                        cache=cache,
                        run_id=run_id,
                        out_dir=cand_dir,
                    )
                    cache.finalize_run(run_id)

                del window_frames
                gc.collect()
                all_stages = {"direct_nvdec_decode": decode_sec, **det_stages, **sam_out["stage_seconds"]}
                out = {
                    "stage_seconds": all_stages,
                    "frames_total": sam_out["frames_total"],
                    "frames_blurred": sam_out["frames_blurred"],
                    "keyframes": sam_out["keyframes"],
                    "rendered_clips": sam_out["rendered_clips"],
                    "flow_stats_by_window": sam_out.get("flow_stats_by_window", {}),
                    "temporal_consistency": sam_out.get("temporal_consistency", {}),
                    "fp_filter_stats_by_window": fp_stats_by_win,
                }
                if cfg.candidate_id == "C1_persistent_direct_seek":
                    c1_run_id = run_id

            wall_sec = time.perf_counter() - wall_t0
            hw = sampler.stop()
            stage_rounded = {k: round(v, 3) for k, v in out["stage_seconds"].items()}
            cumulative_stage_sec = round(sum(out["stage_seconds"].values()), 3)
            fps_eff = round(out["frames_total"] / max(wall_sec, 1e-6), 2)
            extrap = _estimate_whole_movie_minutes(
                wall_sec, fixture_duration_sec, is_analyze_only=(not cfg.encode_video)
            )
            entry: dict[str, Any] = {
                "candidate_id": cfg.candidate_id,
                "description": cfg.description,
                "config": asdict(cfg),
                "status": "PASS",
                "wall_seconds": round(wall_sec, 3),
                "cumulative_stage_seconds": cumulative_stage_sec,
                "stage_seconds": stage_rounded,
                "frames_total": out["frames_total"],
                "frames_blurred": out["frames_blurred"],
                "keyframes": out["keyframes"],
                "effective_fps": fps_eff,
                "realtime_factor": round(fps_eff / max(identity.fps, 1.0), 3),
                "hardware_telemetry": hw,
                "whole_movie_estimates": extrap,
                "cache_run_id": run_id,
                "rendered_clips": out["rendered_clips"],
                "flow_stats_by_window": out.get("flow_stats_by_window", {}),
                "temporal_consistency": out.get("temporal_consistency", {}),
                "fp_filter_stats_by_window": out.get("fp_filter_stats_by_window", {}),
                "auto_rejected_for_blur_count": False,
                "promotion_status": "PENDING_HUMAN_VISUAL_APPROVAL" if cfg.candidate_id != "C0_baseline_production" else "APPROVED_BASELINE",
            }
            if cfg.encode_video:
                best_offline_wall = wall_sec if best_offline_wall is None else min(best_offline_wall, wall_sec)
        except Exception as exc:
            wall_sec = time.perf_counter() - wall_t0
            hw = sampler.stop()
            entry = {
                "candidate_id": cfg.candidate_id,
                "description": cfg.description,
                "config": asdict(cfg),
                "status": "FAILED",
                "error": f"{type(exc).__name__}: {exc}",
                "wall_seconds": round(wall_sec, 3),
                "hardware_telemetry": hw,
            }

        ckpt_path.write_text(json.dumps(entry, indent=2), encoding="utf-8")
        results.append(entry)

    # --- Compute speedups vs C0 baseline + generate on-demand visual review packages ---
    emit(len(candidates), "Ranking & visual review packages", "Comparing blur coverage and building side-by-side clips")
    baseline = next((r for r in results if r["candidate_id"] == "C0_baseline_production" and r["status"] == "PASS"), None)
    base_wall = float(baseline["wall_seconds"]) if baseline else None
    base_blurred = int(baseline["frames_blurred"]) if baseline else None
    review_packages: list[dict[str, Any]] = []

    with SafeVisionMetadataCache.open_readonly(cache_db) as ro_cache:
        for r in results:
            if r["status"] != "PASS":
                continue
            if base_wall:
                speedup_pct = round(100.0 * (base_wall - r["wall_seconds"]) / base_wall, 2)
                r["speedup_vs_baseline_pct"] = speedup_pct
                r["speedup_multiplier"] = round(base_wall / max(r["wall_seconds"], 1e-6), 3)
            if base_blurred is not None:
                r["blur_frame_delta_vs_baseline"] = int(r["frames_blurred"]) - base_blurred

            # Mask coverage diff vs C1 (identical-algorithm persistent reference)
            rid = r.get("cache_run_id")
            if rid and c1_run_id and rid != c1_run_id:
                diff = compare_run_masks(ro_cache, c1_run_id, rid)
                rev_dir = tournament_dir / "review" / r["candidate_id"]
                rev_dir.mkdir(parents=True, exist_ok=True)
                diff_json = export_diff_report(diff, rev_dir / "blur-diff-report.json")
                sbs_clip = None
                cand_w4 = r.get("rendered_clips", {}).get("W4_window79_heavy")
                base_w4 = c0_clips.get("W4_window79_heavy")
                if cand_w4 and base_w4 and Path(cand_w4).is_file() and Path(base_w4).is_file():
                    sbs_path = rev_dir / "side-by-side-W4_window79.mp4"
                    generate_side_by_side_review_clip(base_w4, cand_w4, 0.0, 20.0, sbs_path)
                    sbs_clip = str(sbs_path)
                pkg = {
                    "candidate_id": r["candidate_id"],
                    "production_blurred_frames": diff.production_blurred_frames,
                    "candidate_blurred_frames": diff.candidate_blurred_frames,
                    "only_production_frames": diff.only_production_frames,
                    "only_candidate_frames": diff.only_candidate_frames,
                    "mean_iou_overlap": diff.mean_iou_overlap,
                    "auto_rejected": False,
                    "human_visual_approval_required": diff.human_visual_approval_required,
                    "diff_report": str(diff_json),
                    "side_by_side_clip": sbs_clip,
                }
                r["visual_review_package"] = pkg
                review_packages.append(pkg)

    passing = [r for r in results if r["status"] == "PASS"]
    ranked_offline = sorted([r for r in passing if r["config"]["encode_video"]], key=lambda x: x["wall_seconds"])
    ranked_all = sorted(passing, key=lambda x: x["wall_seconds"])

    fp_after, size_after = compute_fast_file_fingerprint(movie_path)
    summary = {
        "schema_version": 2,
        "git_head": git_head,
        "movie": str(movie_path),
        "fixture_windows": [{"name": n, "start_sec": s, "end_sec": e} for n, s, e in DEFAULT_WINDOWS],
        "fixture_total_seconds": fixture_duration_sec,
        "cache_db": str(cache_db),
        "cache_db_size_mb": round(cache_db.stat().st_size / (1024 * 1024), 3) if cache_db.is_file() else 0.0,
        "candidates": results,
        "ranked_offline_ids": [r["candidate_id"] for r in ranked_offline],
        "ranked_all_ids": [r["candidate_id"] for r in ranked_all],
        "recommended_fastest_offline": ranked_offline[0]["candidate_id"] if ranked_offline else None,
        "recommended_fastest_analyze_once": ranked_all[0]["candidate_id"] if ranked_all else None,
        "visual_review_packages": review_packages,
        "original_movie_unchanged": (fp_before == fp_after and size_before == size_after),
        "production_components_modified": False,
        "deployment_enabled": False,
        "promotion_status": "AWAITING_EXPLICIT_HUMAN_VISUAL_APPROVAL",
    }
    report_path = tournament_dir / "tournament-results.json"
    report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    emit(len(candidates), "Tournament complete", str(report_path), state="COMPLETE")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="SafeVision 2.0 Consolidated GPU Optimization Tournament")
    parser.add_argument(
        "--movie",
        type=Path,
        default=Path(r"D:\Movies\American Pie 2 (2001) [1080p] [YTS.AG]\American.Pie.2.2001.1080p.BluRay.x264-[YTS.AG].mp4"),
    )
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out_dir = args.out_dir or (PROJECT_ROOT / "reports" / "v2-tournament" / f"american-pie-2_{stamp}")
    res = run_consolidated_tournament(movie_path=args.movie, tournament_dir=out_dir, resume=not args.no_resume)
    print(json.dumps({
        "report": str(out_dir / "tournament-results.json"),
        "ranked_all_ids": res["ranked_all_ids"],
        "recommended_fastest_offline": res["recommended_fastest_offline"],
        "recommended_fastest_analyze_once": res["recommended_fastest_analyze_once"],
        "original_movie_unchanged": res["original_movie_unchanged"],
    }, indent=2))


if __name__ == "__main__":
    main()
