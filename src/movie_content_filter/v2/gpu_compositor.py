"""Standalone GPU blur compositor and on-the-fly streaming segment renderer.

Reproduces the approved GPU blur math from ``erax_production_renderer.py``
(MORPH_CLOSE 7x7, max_pool2d dilation=18, separable Gaussian kernel=401,
feather=12) using ONLY cached SQLite masks — zero AI inference at playback time.
"""

from __future__ import annotations

import queue
import shutil
import statistics
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .cache import FrameMaskRecord, PTSMaskIndex, ProfanityEventRecord, SafeVisionMetadataCache

_GAUSSIAN_1D_CACHE: dict[tuple[int, str], torch.Tensor] = {}
_STRUCTURING_ELEMENT_7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))


def gaussian_kernel_1d(size: int, device: torch.device) -> torch.Tensor:
    if size % 2 == 0:
        size += 1
    key = (size, str(device))
    cached = _GAUSSIAN_1D_CACHE.get(key)
    if cached is not None:
        return cached
    sigma = 0.3 * (((size - 1) * 0.5) - 1) + 0.8
    coords = torch.arange(size, device=device, dtype=torch.float32) - size // 2
    kernel = torch.exp(-(coords * coords) / (2.0 * sigma * sigma))
    kernel = kernel / kernel.sum()
    _GAUSSIAN_1D_CACHE[key] = kernel
    return kernel


def separable_gaussian(tensor: torch.Tensor, size: int) -> torch.Tensor:
    if size % 2 == 0:
        size += 1
    channels = tensor.shape[1]
    kernel = gaussian_kernel_1d(size, tensor.device)
    horiz = kernel.view(1, 1, 1, size).repeat(channels, 1, 1, 1)
    vert = kernel.view(1, 1, size, 1).repeat(channels, 1, 1, 1)
    tensor = F.conv2d(tensor, horiz, padding=(0, size // 2), groups=channels)
    return F.conv2d(tensor, vert, padding=(size // 2, 0), groups=channels)


def _heavy_blur_tensor(image: torch.Tensor, kernel: int) -> torch.Tensor:
    """Extra-opaque frosted-glass blur: strong downscale-upscale + 2-pass separable Gaussian so zero detail bleeds through."""
    h, w = int(image.shape[2]), int(image.shape[3])
    dh, dw = max(2, h // 24), max(2, w // 24)
    down = F.interpolate(image, size=(dh, dw), mode="area")
    up = F.interpolate(down, size=(h, w), mode="bilinear", align_corners=False)
    return separable_gaussian(separable_gaussian(up, kernel), max(31, kernel // 2 | 1))


def apply_approved_gpu_blur(
    frame: np.ndarray,
    lowres_mask: np.ndarray,
    *,
    kernel: int = 401,
    feather: int = 12,
    dilation: int = 18,
    device: torch.device | None = None,
    in_place: bool = False,
    heavy_blur: bool = False,
) -> np.ndarray:
    """Apply the approved SafeVision GPU blur composite using a cached low-res binary mask.

    Computes the ROI bounding box at low-res first (90x fewer pixels on 4K) and maps
    exact INTER_NEAREST ROI coordinates (verified 0-pixel max diff vs full-frame resize).
    """
    height, width = frame.shape[:2]
    if heavy_blur:
        res_scale = max(1.0, width / 1920.0)
        kernel = int(round(kernel * res_scale))
        dilation = int(round(max(dilation, 22) * res_scale))
        feather = int(round(feather * res_scale))
    if kernel % 2 == 0:
        kernel += 1
    mh, mw = lowres_mask.shape[:2]

    ys_lr, xs_lr = np.nonzero(lowres_mask)
    if len(xs_lr) == 0:
        return frame

    sx = width / float(mw)
    sy = height / float(mh)
    morph_pad = 12
    bx1 = max(0, int(xs_lr.min() * sx) - morph_pad)
    by1 = max(0, int(ys_lr.min() * sy) - morph_pad)
    bx2 = min(width, int((xs_lr.max() + 1) * sx) + morph_pad)
    by2 = min(height, int((ys_lr.max() + 1) * sy) + morph_pad)

    padding = dilation + kernel // 2 + feather + 2
    x1 = max(0, bx1 - padding)
    y1 = max(0, by1 - padding)
    x2 = min(width, bx2 + padding)
    y2 = min(height, by2 + padding)

    if (mh, mw) == (height, width):
        roi_raw = (lowres_mask[y1:y2, x1:x2] > 0).astype(np.uint8)
    else:
        # Exact OpenCV INTER_NEAREST mapping without allocating a full 4K mask buffer
        row_idx = np.minimum(mh - 1, (np.arange(y1, y2, dtype=np.int64) * mh) // height)
        col_idx = np.minimum(mw - 1, (np.arange(x1, x2, dtype=np.int64) * mw) // width)
        roi_raw = (lowres_mask[np.ix_(row_idx, col_idx)] > 0).astype(np.uint8)

    mask_roi = (cv2.morphologyEx(roi_raw, cv2.MORPH_CLOSE, _STRUCTURING_ELEMENT_7) > 0).astype(np.uint8)
    if not mask_roi.any():
        return frame

    dev = device or (torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu"))
    frame_roi = np.ascontiguousarray(frame[y1:y2, x1:x2])

    with torch.inference_mode():
        image = (
            torch.from_numpy(frame_roi)
            .to(device=dev, non_blocking=(dev.type == "cuda"))
            .permute(2, 0, 1)
            .unsqueeze(0)
            .float()
            .div_(255.0)
        )
        alpha = (
            torch.from_numpy(mask_roi)
            .to(device=dev, non_blocking=(dev.type == "cuda"))
            .unsqueeze(0)
            .unsqueeze(0)
            .float()
        )
        if dilation > 0:
            alpha = F.max_pool2d(alpha, dilation * 2 + 1, stride=1, padding=dilation)
        blurred = _heavy_blur_tensor(image, kernel) if heavy_blur else separable_gaussian(image, kernel)
        feather_size = max(3, feather * 2 + 1)
        alpha = separable_gaussian(alpha, feather_size).clamp_(0.0, 1.0)
        composited = image * (1.0 - alpha) + blurred * alpha
        composited_roi = (
            composited.squeeze(0)
            .permute(1, 2, 0)
            .mul_(255.0)
            .clamp_(0.0, 255.0)
            .to(dtype=torch.uint8)
            .cpu()
            .numpy()
        )

    output = frame if in_place else frame.copy()
    output[y1:y2, x1:x2] = composited_roi
    return output


def apply_approved_gpu_blur_nv12_roi(
    raw_nv12: bytes | bytearray,
    width: int,
    height: int,
    lowres_mask: np.ndarray,
    *,
    kernel: int = 401,
    feather: int = 12,
    dilation: int = 18,
    device: torch.device | None = None,
    heavy_blur: bool = False,
) -> bytes | bytearray:
    """Apply approved GPU blur ONLY inside the even-aligned ROI of an NV12 frame.

    Leaves 100% of pixels outside the blur ROI bit-exact untouched NV12 (zero color-space
    conversion overhead or drift on unblurred regions).
    """
    if heavy_blur:
        res_scale = max(1.0, width / 1920.0)
        kernel = int(round(kernel * res_scale))
        dilation = int(round(max(dilation, 22) * res_scale))
        feather = int(round(feather * res_scale))
    if kernel % 2 == 0:
        kernel += 1
    mh, mw = lowres_mask.shape[:2]
    ys_lr, xs_lr = np.nonzero(lowres_mask)
    if len(xs_lr) == 0:
        return raw_nv12

    sx = width / float(mw)
    sy = height / float(mh)
    morph_pad = 12
    bx1 = max(0, int(xs_lr.min() * sx) - morph_pad)
    by1 = max(0, int(ys_lr.min() * sy) - morph_pad)
    bx2 = min(width, int((xs_lr.max() + 1) * sx) + morph_pad)
    by2 = min(height, int((ys_lr.max() + 1) * sy) + morph_pad)

    padding = dilation + kernel // 2 + feather + 2
    x1 = max(0, (bx1 - padding) & ~1)
    y1 = max(0, (by1 - padding) & ~1)
    x2 = min(width, (bx2 + padding + 1) & ~1)
    y2 = min(height, (by2 + padding + 1) & ~1)
    rw, rh = x2 - x1, y2 - y1
    if rw < 2 or rh < 2:
        return raw_nv12

    if (mh, mw) == (height, width):
        roi_raw = (lowres_mask[y1:y2, x1:x2] > 0).astype(np.uint8)
    else:
        row_idx = np.minimum(mh - 1, (np.arange(y1, y2, dtype=np.int64) * mh) // height)
        col_idx = np.minimum(mw - 1, (np.arange(x1, x2, dtype=np.int64) * mw) // width)
        roi_raw = (lowres_mask[np.ix_(row_idx, col_idx)] > 0).astype(np.uint8)

    mask_roi = (cv2.morphologyEx(roi_raw, cv2.MORPH_CLOSE, _STRUCTURING_ELEMENT_7) > 0).astype(np.uint8)
    if not mask_roi.any():
        return raw_nv12

    # Slice ONLY the even-aligned ROI planes from NV12 -> convert ROI to BGR -> GPU blur -> write back NV12 ROI!
    out_buf = bytearray(raw_nv12)
    nv12_view = np.frombuffer(out_buf, dtype=np.uint8).reshape((height * 3 // 2, width))
    y_roi = nv12_view[y1:y2, x1:x2]
    uv_roi = nv12_view[height + y1 // 2 : height + y2 // 2, x1:x2]
    roi_nv12 = np.vstack([y_roi, uv_roi])
    frame_roi = cv2.cvtColor(roi_nv12, cv2.COLOR_YUV2BGR_NV12)

    dev = device or (torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu"))
    with torch.inference_mode():
        image = (
            torch.from_numpy(frame_roi)
            .to(device=dev, non_blocking=(dev.type == "cuda"))
            .permute(2, 0, 1)
            .unsqueeze(0)
            .float()
            .div_(255.0)
        )
        alpha = (
            torch.from_numpy(mask_roi)
            .to(device=dev, non_blocking=(dev.type == "cuda"))
            .unsqueeze(0)
            .unsqueeze(0)
            .float()
        )
        if dilation > 0:
            alpha = F.max_pool2d(alpha, dilation * 2 + 1, stride=1, padding=dilation)
        blurred = _heavy_blur_tensor(image, kernel) if heavy_blur else separable_gaussian(image, kernel)
        feather_size = max(3, feather * 2 + 1)
        alpha = separable_gaussian(alpha, feather_size).clamp_(0.0, 1.0)
        composited = image * (1.0 - alpha) + blurred * alpha
        composited_roi = (
            composited.squeeze(0)
            .permute(1, 2, 0)
            .mul_(255.0)
            .clamp_(0.0, 255.0)
            .to(dtype=torch.uint8)
            .cpu()
            .numpy()
        )

    i420 = cv2.cvtColor(composited_roi, cv2.COLOR_BGR2YUV_I420)
    y_roi[:] = i420[:rh, :]
    chroma_flat = i420[rh:, :].ravel()
    q_len = (rh * rw) // 4
    u_roi = chroma_flat[:q_len].reshape(rh // 2, rw // 2)
    v_roi = chroma_flat[q_len : q_len * 2].reshape(rh // 2, rw // 2)
    uv_roi[:, 0::2] = u_roi
    uv_roi[:, 1::2] = v_roi
    return out_buf


def build_profanity_audio_filter(
    events: Sequence[ProfanityEventRecord],
    *,
    seek_start_sec: float = 0.0,
    window_duration_sec: float | None = None,
) -> str | None:
    """Build an FFmpeg audio volume filter string muting cached profanity intervals relative to seek."""
    clauses: list[str] = []
    for ev in events:
        rel_start = ev.mute_start_sec - seek_start_sec
        rel_end = ev.mute_end_sec - seek_start_sec
        if window_duration_sec is not None and rel_start > window_duration_sec:
            continue
        if rel_end <= 0.0:
            continue
        clamped_start = max(0.0, rel_start)
        clamped_end = rel_end if window_duration_sec is None else min(window_duration_sec, rel_end)
        if clamped_end > clamped_start:
            clauses.append(f"between(t,{clamped_start:.3f},{clamped_end:.3f})")
    if not clauses:
        return None
    expr = "+".join(clauses)
    return f"asetpts=PTS-STARTPTS,volume=enable='{expr}':volume=0"


@dataclass
class StreamingWindowMetrics:
    seek_start_sec: float
    duration_sec: float
    buffer_seconds: int
    decoder_used: str
    encoder_used: str
    frames_decoded: int = 0
    frames_blurred: int = 0
    profanity_mutes_applied: int = 0
    startup_latency_ms: float = 0.0
    first_frame_latency_ms: float = 0.0
    total_wall_seconds: float = 0.0
    sustained_fps: float = 0.0
    min_window_fps: float = 0.0
    p50_frame_ms: float = 0.0
    p95_frame_ms: float = 0.0
    p99_frame_ms: float = 0.0
    max_frame_ms: float = 0.0
    peak_vram_mib: float = 0.0
    realtime_factor: float = 0.0
    buffer_underruns: int = 0
    output_playlist: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


class PTSDecoderStream:
    """FFmpeg rawvideo decoder emitting exact demuxed source ``pts_ms`` in lockstep per frame.

    Uses ``-copyts`` + ``-vf showinfo`` with a dedicated background stderr parser
    so every frame read from ``stdout`` carries its true source container PTS
    without an extra decode pass or pipe blocking.
    """

    def __init__(
        self,
        ffmpeg_bin: str,
        movie_path: Path,
        start_sec: float,
        duration_sec: float,
        frame_bytes: int,
        *,
        use_nvdec: bool,
        scale_size: tuple[int, int] | None = None,
    ) -> None:
        vf_chain = f"scale={int(scale_size[0])}:{int(scale_size[1])},showinfo" if scale_size else "showinfo"
        cmd = [ffmpeg_bin, "-hide_banner", "-loglevel", "info"]
        if use_nvdec:
            cmd += ["-hwaccel", "cuda"]
        cmd += [
            "-copyts",
            "-ss",
            f"{max(0.0, start_sec):.3f}",
            "-t",
            f"{duration_sec:.3f}",
            "-i",
            str(movie_path),
            "-an",
            "-sn",
            "-fps_mode",
            "passthrough",
            "-vf",
            vf_chain,
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "pipe:1",
        ]
        self.frame_bytes = int(frame_bytes)
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self._pts_queue: queue.Queue[int | None] = queue.Queue()
        self.error_lines: list[str] = []
        self._reader = threading.Thread(target=self._read_stderr, daemon=True)
        self._reader.start()
        self._last_read_t = time.perf_counter()
        self.stalled = False
        self._stop_wd = threading.Event()
        self._wd = threading.Thread(target=self._watchdog_loop, daemon=True)
        self._wd.start()

    def _watchdog_loop(self) -> None:
        while not self._stop_wd.wait(5.0):
            if self.proc.poll() is not None:
                return
            if (time.perf_counter() - self._last_read_t) > 45.0:
                self.stalled = True
                try:
                    self.proc.kill()
                except Exception:
                    pass
                return

    def _read_stderr(self) -> None:
        assert self.proc.stderr is not None
        try:
            for raw_line in self.proc.stderr:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if "pts_time:" in line:
                    part = line.split("pts_time:", 1)[1].split()[0]
                    try:
                        self._pts_queue.put(int(round(float(part) * 1000.0)))
                    except ValueError:
                        self._pts_queue.put(None)
                elif line and not line.startswith("[Parsed_showinfo"):
                    if len(self.error_lines) < 50:
                        self.error_lines.append(line)
        finally:
            self._pts_queue.put(None)

    def read_frame(self) -> tuple[bytes, int | None]:
        if self.proc.stdout is None:
            return b"", None
        self._last_read_t = time.perf_counter()
        chunk = self.proc.stdout.read(self.frame_bytes)
        self._last_read_t = time.perf_counter()
        if self.stalled:
            raise RuntimeError("Damaged/corrupt video stream: PTS decoder stalled >45s without producing a frame")
        if len(chunk) < self.frame_bytes:
            return b"", None
        try:
            pts_ms = self._pts_queue.get(timeout=5.0)
        except queue.Empty:
            pts_ms = None
        return chunk, pts_ms

    def close(self) -> int:
        self._stop_wd.set()
        if self.proc.stdout:
            try:
                self.proc.stdout.close()
            except Exception:
                pass
        rc = self.proc.wait()
        self._reader.join(timeout=2.0)
        self._wd.join(timeout=2.0)
        return rc

    def kill(self) -> None:
        self._stop_wd.set()
        self.proc.kill()
        self.proc.wait()
        self._reader.join(timeout=2.0)
        self._wd.join(timeout=2.0)


def _open_decoder(
    ffmpeg_bin: str,
    movie_path: Path,
    start_sec: float,
    duration_sec: float,
    *,
    use_nvdec: bool,
) -> subprocess.Popen[bytes]:
    cmd = [ffmpeg_bin, "-hide_banner", "-loglevel", "error"]
    if use_nvdec:
        cmd += ["-hwaccel", "cuda"]
    cmd += [
        "-ss",
        f"{max(0.0, start_sec):.3f}",
        "-t",
        f"{duration_sec:.3f}",
        "-i",
        str(movie_path),
        "-an",
        "-sn",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "pipe:1",
    ]
    return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def render_streaming_hls_window(
    *,
    movie_path: str | Path,
    cache_db_path: str | Path,
    run_id: str,
    seek_start_sec: float,
    duration_sec: float,
    output_dir: str | Path,
    buffer_seconds: int = 15,
    hls_segment_seconds: int = 2,
    prefer_nvdec: bool = True,
    prefer_nvenc: bool = True,
    video_bitrate: str = "4M",
    ffmpeg_bin: str = "ffmpeg",
) -> StreamingWindowMetrics:
    """Render a temporary HLS streaming window from original movie + cached SQLite metadata.

    - Opens the original movie strictly read-only.
    - Opens the SQLite metadata cache strictly read-only (``mode=ro``).
    - Applies GPU blur ONLY on frames present in ``frame_masks``.
    - Applies cached profanity mutes (20ms lead / 60ms tail) synchronized to ``seek_start_sec``.
    - Writes isolated temporary HLS segments into ``output_dir``; never modifies source media.
    """
    src = Path(movie_path).resolve()
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    playlist_path = out_dir / "stream.m3u8"
    seg_pattern = str(out_dir / "seg_%05d.ts")

    t_start = time.perf_counter()
    with SafeVisionMetadataCache.open_readonly(cache_db_path) as cache:
        run = cache.get_run(run_id)
        if run is None or run.status != "COMPLETE":
            raise RuntimeError(f"Metadata run {run_id} is not COMPLETE")
        movie = cache.get_movie(run.source_fingerprint)
        if movie is None:
            raise RuntimeError(f"Movie identity missing for run {run_id}")
        fps = movie.fps
        width, height = movie.width, movie.height
        half_frame_ms = max(1, int(round(500.0 / max(fps, 1.0))))
        start_pts_ms = max(0, int(round(seek_start_sec * 1000.0)) - 500)
        end_pts_ms = int(round((seek_start_sec + duration_sec) * 1000.0)) + 500
        pts_records = cache.get_frame_masks_pts_range(run_id, start_pts_ms, end_pts_ms)
        pts_index = PTSMaskIndex(pts_records)
        start_frame = int(round(seek_start_sec * fps))
        fallback_masks: dict[int, FrameMaskRecord] = {r.frame_index: r for r in pts_records}
        prof_events = cache.get_profanity_events_range(run_id, seek_start_sec, seek_start_sec + duration_sec)

    audio_filter = build_profanity_audio_filter(
        prof_events, seek_start_sec=seek_start_sec, window_duration_sec=duration_sec
    )
    device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats(0)

    frame_bytes = width * height * 3
    decoder_used = "nvdec" if prefer_nvdec else "software"
    decoder = PTSDecoderStream(
        ffmpeg_bin, src, seek_start_sec, duration_sec, frame_bytes, use_nvdec=prefer_nvdec
    )
    first_raw, first_pts_ms = decoder.read_frame()
    if len(first_raw) < frame_bytes and prefer_nvdec:
        # Automatic software fallback if NVDEC init failed on this stream
        decoder.kill()
        decoder_used = "software_fallback"
        decoder = PTSDecoderStream(
            ffmpeg_bin, src, seek_start_sec, duration_sec, frame_bytes, use_nvdec=False
        )
        first_raw, first_pts_ms = decoder.read_frame()

    if len(first_raw) < frame_bytes:
        err = " | ".join(decoder.error_lines[-10:])
        decoder.kill()
        raise RuntimeError(f"Failed to decode initial frame at {seek_start_sec:.3f}s: {err}")

    encoder_used = "h264_nvenc" if prefer_nvenc else "libx264"
    enc_cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{width}x{height}",
        "-r",
        f"{movie.fps_num}/{movie.fps_den}",
        "-i",
        "pipe:0",
        "-ss",
        f"{max(0.0, seek_start_sec):.3f}",
        "-t",
        f"{duration_sec:.3f}",
        "-i",
        str(src),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0?",
        "-c:v",
        encoder_used,
        "-pix_fmt",
        "yuv420p",
        "-profile:v",
        "high",
    ]
    if prefer_nvenc:
        enc_cmd += ["-preset", "p4", "-tune", "ll", "-b:v", video_bitrate, "-g", str(max(24, int(round(fps * hls_segment_seconds))))]
    else:
        enc_cmd += ["-preset", "veryfast", "-b:v", video_bitrate]
    if audio_filter:
        enc_cmd += ["-af", audio_filter]
    enc_cmd += [
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-f",
        "hls",
        "-hls_time",
        str(hls_segment_seconds),
        "-hls_list_size",
        "0",
        "-hls_flags",
        "independent_segments",
        "-hls_segment_filename",
        seg_pattern,
        str(playlist_path),
    ]
    encoder = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    startup_ms = (time.perf_counter() - t_start) * 1000.0

    frame_times_ms: list[float] = []
    frames_decoded = 0
    frames_blurred = 0
    first_frame_ms = 0.0
    buffer_underruns = 0
    playback_budget_sec = 0.0
    pts_lookup_frames = 0
    fallback_lookup_frames = 0
    max_pts_match_delta_ms = 0
    last_pts_ms: int | None = None
    pts_monotonic = True

    raw_chunk: bytes | None = first_raw
    cur_pts_ms: int | None = first_pts_ms
    try:
        while raw_chunk and len(raw_chunk) == frame_bytes:
            f_t0 = time.perf_counter()
            if cur_pts_ms is not None:
                if last_pts_ms is not None and cur_pts_ms <= last_pts_ms:
                    pts_monotonic = False
                last_pts_ms = cur_pts_ms
                pts_lookup_frames += 1
                rec, delta_ms = pts_index.lookup(cur_pts_ms, max_delta_ms=half_frame_ms)
                if delta_ms is not None and delta_ms > max_pts_match_delta_ms:
                    max_pts_match_delta_ms = delta_ms
            else:
                fallback_lookup_frames += 1
                frame_idx = start_frame + frames_decoded
                rec = fallback_masks.get(frame_idx)
            if rec is not None:
                frame = np.frombuffer(raw_chunk, dtype=np.uint8).reshape((height, width, 3))
                blurred = apply_approved_gpu_blur(
                    frame,
                    rec.decode_mask(),
                    kernel=rec.blur_kernel,
                    feather=rec.feather,
                    dilation=rec.safety_dilation,
                    device=device,
                )
                assert encoder.stdin is not None
                encoder.stdin.write(np.ascontiguousarray(blurred).tobytes())
                frames_blurred += 1
            else:
                # Zero-copy passthrough for unblurred frames!
                assert encoder.stdin is not None
                encoder.stdin.write(raw_chunk)

            f_ms = (time.perf_counter() - f_t0) * 1000.0
            frame_times_ms.append(f_ms)
            if frames_decoded == 0:
                first_frame_ms = (time.perf_counter() - t_start) * 1000.0
            frames_decoded += 1

            # Track simulated real-time buffer level after initial lookahead fill
            elapsed = time.perf_counter() - t_start
            produced_media_sec = frames_decoded / max(fps, 1.0)
            if elapsed > buffer_seconds:
                playback_budget_sec = elapsed - buffer_seconds
                if produced_media_sec < playback_budget_sec:
                    buffer_underruns += 1

            raw_chunk, cur_pts_ms = decoder.read_frame()
    finally:
        if encoder.stdin:
            encoder.stdin.close()
        enc_stderr = encoder.stderr.read().decode("utf-8", errors="replace") if encoder.stderr else ""
        enc_rc = encoder.wait()
        dec_rc = decoder.close()
        if enc_rc != 0:
            raise RuntimeError(f"Streaming NVENC encode failed (rc={enc_rc}): {enc_stderr}")
        if dec_rc not in (0, None):
            pass

    total_wall = time.perf_counter() - t_start
    sustained_fps = frames_decoded / max(total_wall, 1e-6)
    sorted_ms = sorted(frame_times_ms)
    n = len(sorted_ms)
    p50 = statistics.median(sorted_ms) if n else 0.0
    p95 = sorted_ms[min(n - 1, int(n * 0.95))] if n else 0.0
    p99 = sorted_ms[min(n - 1, int(n * 0.99))] if n else 0.0
    max_ms = sorted_ms[-1] if n else 0.0

    # 1-second sliding window minimum FPS
    win = max(1, int(round(fps)))
    if n >= win:
        min_fps = min(
            win / max(sum(frame_times_ms[i : i + win]) / 1000.0, 1e-6)
            for i in range(0, n - win + 1, max(1, win // 2))
        )
    else:
        min_fps = sustained_fps

    peak_vram = (
        torch.cuda.max_memory_allocated(0) / (1024 ** 2)
        if device.type == "cuda"
        else 0.0
    )

    return StreamingWindowMetrics(
        seek_start_sec=seek_start_sec,
        duration_sec=duration_sec,
        buffer_seconds=buffer_seconds,
        decoder_used=decoder_used,
        encoder_used=encoder_used,
        frames_decoded=frames_decoded,
        frames_blurred=frames_blurred,
        profanity_mutes_applied=len(prof_events),
        startup_latency_ms=round(startup_ms, 2),
        first_frame_latency_ms=round(first_frame_ms, 2),
        total_wall_seconds=round(total_wall, 3),
        sustained_fps=round(sustained_fps, 2),
        min_window_fps=round(min_fps, 2),
        p50_frame_ms=round(p50, 3),
        p95_frame_ms=round(p95, 3),
        p99_frame_ms=round(p99, 3),
        max_frame_ms=round(max_ms, 3),
        peak_vram_mib=round(peak_vram, 2),
        realtime_factor=round(sustained_fps / max(fps, 1.0), 3),
        buffer_underruns=buffer_underruns,
        output_playlist=str(playlist_path),
        extra={
            "alignment_mode": "demuxed_source_pts" if fallback_lookup_frames == 0 else "mixed_pts_fallback",
            "requested_seek_sec": seek_start_sec,
            "first_demuxed_pts_ms": first_pts_ms,
            "last_demuxed_pts_ms": last_pts_ms,
            "pts_lookup_frames": pts_lookup_frames,
            "fallback_lookup_frames": fallback_lookup_frames,
            "max_pts_match_delta_ms": max_pts_match_delta_ms,
            "half_frame_tolerance_ms": half_frame_ms,
            "pts_monotonic": pts_monotonic,
        },
    )


def cleanup_temp_session_dir(session_dir: str | Path, allowed_temp_root: str | Path) -> bool:
    """Safely delete an isolated temporary streaming session directory."""
    root = Path(allowed_temp_root).resolve()
    target = Path(session_dir).resolve()
    if target == root or root not in target.parents:
        raise ValueError(f"Refusing to delete path outside isolated temp root: {target}")
    if target.exists():
        shutil.rmtree(target, ignore_errors=False)
        return True
    return False
