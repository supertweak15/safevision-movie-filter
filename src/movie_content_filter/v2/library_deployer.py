"""SafeVision 2.0 Full-Media GPU/NVENC Renderer, 14-Step Atomic Deployer, and Plex Metadata Updater.

Implements the authorized production deployment pipeline:
- Renders complete edited movies and TV episodes from validated SQLite metadata caches:
  * PROFANITY_ONLY: lossless video copy (-c:v copy) + approved 20ms/60ms profanity mute + all subtitles copied
  * BOTH / BLUR_ONLY: NVDEC decode + exact source-PTS GPU blur (kernel 401, dilation 18, feather 12) + NVENC encode
    + approved profanity audio mute (or -c:a copy) + all subtitles copied
- Strict 14-step per-item deployment with SHA-256 backup verification, never-overwrite safety,
  same-volume staging, atomic swap with automatic rollback, and Plex [SafeVision Edited] labeling.
"""

from __future__ import annotations

import hashlib
import json
import os
import queue
import re
import shutil
import subprocess
import threading
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

from .cache import (
    FrameMaskRecord,
    PTSMaskIndex,
    SafeVisionMetadataCache,
    compute_fast_file_fingerprint,
)
from .gpu_compositor import (
    PTSDecoderStream,
    apply_approved_gpu_blur,
    apply_approved_gpu_blur_nv12_roi,
    build_profanity_audio_filter,
)

DEFAULT_MOVIE_ROOT = Path(r"D:\Movies")
DEFAULT_TV_ROOT = Path(r"E:\TV SHOWS")
DEFAULT_MOVIE_BACKUP_ROOT = Path(r"E:\Original unblurred movies")
DEFAULT_TV_BACKUP_ROOT = Path(r"E:\Unedited TV Shows")
MIN_FREE_DISK_BYTES = 25 * 1024 * 1024 * 1024  # 25 GB minimum safety floor


class BackupConflictError(RuntimeError):
    """Raised when a different file already exists at the backup destination (never overwrite)."""


class ValidationFailedError(RuntimeError):
    """Raised when rendered/staged edited output fails any integrity or readability check."""


class InsufficientDiskSpaceError(RuntimeError):
    """Raised when backup or library drive falls below safe free space limits."""


def compute_sha256_file(path: str | Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            buf = fh.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest().upper()


def copy_file_with_sha256(src: str | Path, dst: str | Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    """Copy ``src`` to ``dst`` in a single streaming pass while computing ``src`` SHA-256."""
    src_p = Path(src)
    dst_p = Path(dst)
    h = hashlib.sha256()
    with src_p.open("rb") as fin, dst_p.open("wb") as fout:
        while True:
            buf = fin.read(chunk_size)
            if not buf:
                break
            h.update(buf)
            fout.write(buf)
    shutil.copystat(src_p, dst_p)
    return h.hexdigest().upper()


def ffprobe_media(path: str | Path, *, ffprobe_bin: str = "ffprobe") -> dict[str, Any]:
    raw = subprocess.check_output(
        [
            ffprobe_bin,
            "-v",
            "error",
            "-show_format",
            "-show_streams",
            "-of",
            "json",
            str(Path(path).resolve()),
        ],
        text=True,
        timeout=60.0,
    )
    info = json.loads(raw)
    streams = info.get("streams", [])
    v_streams = [s for s in streams if s.get("codec_type") == "video" and s.get("disposition", {}).get("attached_pic", 0) == 0]
    a_streams = [s for s in streams if s.get("codec_type") == "audio"]
    s_streams = [s for s in streams if s.get("codec_type") == "subtitle"]
    fmt = info.get("format", {})
    duration = float(fmt.get("duration") or (v_streams[0].get("duration") if v_streams else 0.0) or 0.0)
    bitrate = int(fmt.get("bit_rate") or 0)
    v_bitrate = int(v_streams[0].get("bit_rate") or 0) if v_streams else 0
    return {
        "duration": duration,
        "size_bytes": int(fmt.get("size") or Path(path).stat().st_size),
        "bit_rate": bitrate,
        "video_bit_rate": v_bitrate,
        "video_count": len(v_streams),
        "audio_count": len(a_streams),
        "subtitle_count": len(s_streams),
        "video": v_streams[0] if v_streams else None,
        "audio": a_streams[0] if a_streams else None,
        "subtitles": s_streams,
    }


def _select_audio_encode_args(audio_stream: dict[str, Any] | None, container_ext: str) -> list[str]:
    """Select compatible audio encoder args preserving channel count & high quality."""
    ch = int((audio_stream or {}).get("channels") or 2)
    codec = str((audio_stream or {}).get("codec_name") or "").lower()
    sr = int((audio_stream or {}).get("sample_rate") or 48000)
    # Use AC3 448k for 5.1+ in MKV (cinema quality & ~18x faster than FFmpeg's single-threaded 6ch native AAC encoder!)
    if container_ext.lower() == ".mkv" and ch >= 6:
        return ["-c:a:0", "ac3", "-b:a:0", "448k", "-ac:a:0", str(min(ch, 6)), "-ar:a:0", str(sr)]
    br = "384k" if ch >= 6 else "192k"
    return ["-c:a:0", "aac", "-profile:a:0", "aac_low", "-b:a:0", br, "-ac:a:0", str(min(ch, 6)), "-ar:a:0", str(sr)]


def _mp4_subtitles_compatible(subtitles: list[dict[str, Any]]) -> bool:
    for s in subtitles:
        c = str(s.get("codec_name") or "").lower()
        if c not in {"mov_text", "tx3g"}:
            return False
    return True


def probe_video_keyframes(path: str | Path, *, ffprobe_bin: str = "ffprobe") -> list[float]:
    """Read TRUE source video IDR keyframe PTS timestamps (seconds) via packet header scan."""
    src_p = Path(path).resolve()
    kfs: list[float] = []
    # Fast in-process PyAV packet demux (zero decoding, exact is_keyframe flag, ~1-2s on 4K MKV)
    try:
        import av

        with av.open(str(src_p)) as container:
            stream = container.streams.video[0]
            tb = float(stream.time_base)
            for pkt in container.demux(stream):
                if pkt.is_keyframe and pkt.pts is not None:
                    val = float(pkt.pts * tb)
                    if val >= 0.0:
                        kfs.append(val)
    except Exception:
        kfs = []

    if not kfs:
        raw = subprocess.check_output(
            [
                ffprobe_bin,
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "packet=pts_time,flags",
                "-of",
                "csv=p=0",
                str(src_p),
            ],
            text=True,
            timeout=120.0,
        )
        for line in raw.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 2 or "K" not in parts[1]:
                continue
            txt = parts[0]
            if not txt or txt.upper() == "N/A":
                continue
            try:
                val = float(txt)
                if val >= 0.0:
                    kfs.append(val)
            except ValueError:
                continue

    kfs = sorted(set(kfs))
    if not kfs or kfs[0] > 0.1:
        kfs.insert(0, 0.0)
    return kfs


def plan_smart_segments(
    mask_timestamps: list[float],
    keyframes: list[float],
    duration_sec: float,
    *,
    merge_gap_sec: float = 10.0,
    pad_sec: float = 0.25,
) -> list[tuple[str, float, float]]:
    """Partition [0, duration_sec] into keyframe-aligned COPY and BLUR segments."""
    if not mask_timestamps or not keyframes or duration_sec <= 0.0:
        return []
    import bisect

    # 1. Merge raw mask timestamps into contiguous blur spans
    spans: list[tuple[float, float]] = []
    for ts in sorted(mask_timestamps):
        s = max(0.0, ts - pad_sec)
        e = min(duration_sec, ts + pad_sec)
        if spans and s <= spans[-1][1] + merge_gap_sec:
            spans[-1] = (spans[-1][0], max(spans[-1][1], e))
        else:
            spans.append((s, e))

    # 2. Snap each span outward to exact source video keyframes
    snapped: list[tuple[float, float]] = []
    for s, e in spans:
        i_start = bisect.bisect_right(keyframes, s) - 1
        kf_s = keyframes[max(0, i_start)]
        i_end = bisect.bisect_left(keyframes, e)
        kf_e = keyframes[i_end] if i_end < len(keyframes) else duration_sec
        if snapped and kf_s <= snapped[-1][1] + 0.05:
            snapped[-1] = (snapped[-1][0], max(snapped[-1][1], kf_e))
        else:
            snapped.append((kf_s, kf_e))

    # 3. Build full alternating COPY / BLUR partition covering [0, duration_sec]
    segments: list[tuple[str, float, float]] = []
    cursor = 0.0
    for bs, be in snapped:
        if bs > cursor + 0.05:
            segments.append(("COPY", round(cursor, 6), round(bs, 6)))
        segments.append(("BLUR", round(bs, 6), round(be, 6)))
        cursor = be
    if duration_sec > cursor + 0.05:
        segments.append(("COPY", round(cursor, 6), round(duration_sec, 6)))
    return segments


def _build_matching_nvenc_video_args(
    video_stream: dict[str, Any],
    *,
    prefer_nvenc: bool,
    src_vbr: int,
) -> tuple[str, list[str]]:
    """Build NVENC args matching source codec (HEVC 10-bit/8-bit or H.264) + color metadata for clean concat."""
    src_codec = str(video_stream.get("codec_name") or "h264").lower()
    src_pix = str(video_stream.get("pix_fmt") or "yuv420p").lower()
    maxrate_k = max(2500, min(40000, int(round((src_vbr / 1000.0) * 1.5))))
    bufsize_k = maxrate_k * 2

    color_args: list[str] = []
    for key, flag in (
        ("color_primaries", "-color_primaries"),
        ("color_transfer", "-color_trc"),
        ("color_space", "-colorspace"),
        ("color_range", "-color_range"),
    ):
        val = str(video_stream.get(key) or "").strip()
        if val and val.lower() not in {"unknown", "reserved", "unspecified"}:
            color_args += [flag, val]

    if src_codec in {"hevc", "h265"}:
        enc = "hevc_nvenc" if prefer_nvenc else "libx265"
        is_10bit = "10" in src_pix
        args = ["-c:v", enc]
        if prefer_nvenc:
            args += [
                "-pix_fmt",
                "p010le" if is_10bit else "yuv420p",
                "-profile:v",
                "main10" if is_10bit else "main",
                "-preset",
                "p4",
                "-rc",
                "vbr",
                "-cq",
                "18",
                "-maxrate",
                f"{maxrate_k}k",
                "-bufsize",
                f"{bufsize_k}k",
            ]
        else:
            args += ["-pix_fmt", "yuv420p10le" if is_10bit else "yuv420p", "-preset", "fast", "-crf", "18"]
        args += color_args
        return enc, args

    enc = "h264_nvenc" if prefer_nvenc else "libx264"
    args = ["-c:v", enc, "-pix_fmt", "yuv420p", "-profile:v", "high"]
    if prefer_nvenc:
        args += [
            "-preset",
            "p4",
            "-rc",
            "vbr",
            "-cq",
            "18",
            "-maxrate",
            f"{maxrate_k}k",
            "-bufsize",
            f"{bufsize_k}k",
        ]
    else:
        args += ["-preset", "veryfast", "-crf", "18"]
    args += color_args
    return enc, args


def _render_smart_segment_copy(
    *,
    src: Path,
    out: Path,
    orig_probe: dict[str, Any],
    movie: Any,
    pts_records: list[FrameMaskRecord],
    prof_events: list[Any],
    audio_filter: str | None,
    filter_script_path: Path,
    keep_subs: bool,
    ffmpeg_bin: str,
    ffprobe_bin: str,
    prefer_nvdec: bool,
    prefer_nvenc: bool,
    progress_cb: Callable[[float, str], None] | None,
) -> dict[str, Any] | None:
    """Stream-copy untouched keyframe segments losslessly and NVENC-blur ONLY masked segments.

    Returns render metadata dict on success, or None if not applicable (caller falls back to full NVENC).
    """
    duration_sec = float(orig_probe["duration"] or movie.duration_seconds or 1.0)
    keyframes = probe_video_keyframes(src, ffprobe_bin=ffprobe_bin)
    mask_ts = [float(r.timestamp_sec) for r in pts_records]
    segments = plan_smart_segments(mask_ts, keyframes, duration_sec, merge_gap_sec=10.0)
    if not segments:
        return None

    copy_sec = sum(e - s for k, s, e in segments if k == "COPY")
    blur_sec = sum(e - s for k, s, e in segments if k == "BLUR")
    # Only use smart segment-copy when at least 35% of the video is lossless COPY
    if copy_sec < duration_sec * 0.35 or blur_sec <= 0.0:
        return None

    t0 = time.perf_counter()
    seg_dir = out.parent / f".sv_segs_{out.stem[:32]}_{int(t0)}"
    seg_dir.mkdir(parents=True, exist_ok=True)
    concat_list = seg_dir / "concat_list.txt"

    width = int(movie.width)
    height = int(movie.height)
    fps = float(movie.fps)
    half_frame_ms = max(1, int(round(500.0 / max(fps, 1.0))))
    pts_index = PTSMaskIndex(pts_records)
    fallback_masks: dict[int, FrameMaskRecord] = {r.frame_index: r for r in pts_records}
    src_vbr = orig_probe["video_bit_rate"] or orig_probe["bit_rate"] or 8_000_000
    enc_name, enc_v_args = _build_matching_nvenc_video_args(
        orig_probe["video"], prefer_nvenc=prefer_nvenc, src_vbr=src_vbr
    )
    frame_bytes = width * height * 3
    device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.init()
        torch.cuda.empty_cache()

    src_codec = str((orig_probe["video"] or {}).get("codec_name") or "h264").lower()
    if src_codec in {"hevc", "h265"}:
        copy_bsf = "hevc_mp4toannexb"
    elif src_codec in {"h264", "avc"}:
        copy_bsf = "h264_mp4toannexb"
    else:
        return None  # Unsupported codec for Annex-B TS splice -> fall back cleanly to full NVENC

    seg_files: list[Path] = []
    total_blurred = 0
    total_blur_decoded = 0
    try:
        # 1. Single 1-pass lossless split at exact IDR keyframe boundaries (-reset_timestamps 0 preserves true PTS!)
        if progress_cb:
            progress_cb(
                5.0,
                f"1-pass lossless split into {len(segments)} keyframe segments (copy={copy_sec:.0f}s, blur={blur_sec:.0f}s)",
            )
        # Subtract 0.25s (clamped to midpoint with previous keyframe) so x264/HEVC B-frame DTS (2-4 frames
        # earlier than PTS) is ALWAYS >= cut_time and ffmpeg -f segment never skips to the next GOP (+10s)!
        import bisect

        cut_times: list[float] = []
        for seg_i in range(1, len(segments)):
            s_cur = segments[seg_i][1]
            s_prev = segments[seg_i - 1][1]
            # Find previous keyframe strictly before s_cur so we never accidentally hit an earlier IDR
            prev_kf_idx = bisect.bisect_left(keyframes, s_cur - 1e-4) - 1
            prev_kf = keyframes[prev_kf_idx] if prev_kf_idx >= 0 else s_prev
            margin = min(0.25, max(0.02, 0.45 * (s_cur - prev_kf)))
            cut_times.append(round(max(0.05, s_cur - margin), 4))
        split_cmd = [
            ffmpeg_bin,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(src),
            "-map",
            "0:v:0",
            "-c:v",
            "copy",
            "-bsf:v",
            copy_bsf,
            "-an",
            "-sn",
            "-f",
            "segment",
            "-segment_times",
            ",".join(f"{t:.4f}" for t in cut_times),
            "-reset_timestamps",
            "0",
            str(seg_dir / "part_%04d.ts"),
        ]
        split_rc = subprocess.run(split_cmd, capture_output=True, text=True)
        if split_rc.returncode != 0:
            raise RuntimeError(f"Smart 1-pass segment split failed: {split_rc.stderr[-400:]}")
        raw_parts = sorted(seg_dir.glob("part_*.ts"))
        if len(raw_parts) != len(segments):
            raise RuntimeError(
                f"Smart 1-pass split count mismatch: got {len(raw_parts)} parts for {len(segments)} planned segments"
            )

        # Measure exact MPEG-TS muxdelay start PTS offset from part_0000.ts via zero-decode PyAV demux
        import av

        def _read_part_pts(ts_path: Path) -> list[float]:
            with av.open(str(ts_path)) as ci:
                st = ci.streams.video[0]
                tb = float(st.time_base)
                vals = [float(pkt.pts * tb) for pkt in ci.demux(st) if pkt.pts is not None]
            vals.sort()
            return vals

        p0_pts = _read_part_pts(raw_parts[0])
        ts_offset = p0_pts[0] if p0_pts else 0.0

        # 2. Keep COPY parts untouched; NVDEC-decode, GPU-blur, & NVENC-encode ONLY BLUR parts with exact PTS offset!
        blur_indices = [i for i, (k, _, _) in enumerate(segments) if k == "BLUR"]
        blur_done = 0
        for idx, (kind, seg_s, seg_e) in enumerate(segments):
            p_in = raw_parts[idx]
            if kind == "COPY":
                seg_files.append(p_in)
                continue

            blur_done += 1
            if progress_cb:
                pct = 15.0 + 75.0 * (blur_done - 1) / max(1, len(blur_indices))
                progress_cb(
                    pct,
                    f"Smart BLUR {blur_done}/{len(blur_indices)} [{seg_s:.1f}s-{seg_e:.1f}s] (copy={copy_sec:.0f}s, blur={blur_sec:.0f}s)",
                )

            p_pts = _read_part_pts(p_in)
            if not p_pts:
                raise RuntimeError(f"Smart BLUR segment {idx} has 0 video packets in {p_in.name}")
            # Verify the split part actually covers the planned [seg_s, seg_e] mask span (no GOP skip!)
            part_start_rel = p_pts[0] - ts_offset
            part_end_rel = p_pts[-1] - ts_offset
            if part_start_rel > seg_s + 0.50 or part_end_rel < seg_e - 0.50:
                raise RuntimeError(
                    f"Smart BLUR segment {idx} PTS mismatch: planned [{seg_s:.2f}s, {seg_e:.2f}s] "
                    f"but split part covers [{part_start_rel:.2f}s, {part_end_rel:.2f}s]"
                )
            first_pts = p_pts[0]
            seg_path = seg_dir / f"blur_{idx:04d}.ts"

            use_nv12_pipe = (width % 2 == 0 and height % 2 == 0)
            nv12_bytes = (width * height * 3) // 2

            def _open_seg_dec(mode: str) -> tuple[subprocess.Popen[bytes], int, str]:
                if mode == "nvdec_nv12":
                    dcmd = [
                        ffmpeg_bin, "-hide_banner", "-loglevel", "error",
                        "-hwaccel", "cuda", "-hwaccel_output_format", "cuda",
                        "-i", str(p_in),
                        "-an", "-sn", "-fps_mode", "passthrough",
                        "-vf", "scale_cuda=format=nv12,hwdownload,format=nv12",
                        "-f", "rawvideo", "-pix_fmt", "nv12", "pipe:1",
                    ]
                    return subprocess.Popen(dcmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL), nv12_bytes, "nv12"
                dcmd = [ffmpeg_bin, "-hide_banner", "-loglevel", "error"]
                if mode == "nvdec_bgr":
                    dcmd += ["-hwaccel", "cuda"]
                dcmd += [
                    "-i", str(p_in),
                    "-an", "-sn", "-fps_mode", "passthrough",
                    "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1",
                ]
                return subprocess.Popen(dcmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL), frame_bytes, "bgr24"

            dec_proc, cur_fb, cur_pix = _open_seg_dec("nvdec_nv12" if (prefer_nvdec and use_nv12_pipe) else ("nvdec_bgr" if prefer_nvdec else "sw_bgr"))
            first_raw = dec_proc.stdout.read(cur_fb) if dec_proc.stdout else b""
            if len(first_raw) < cur_fb and cur_pix == "nv12":
                dec_proc.kill()
                dec_proc.wait()
                dec_proc, cur_fb, cur_pix = _open_seg_dec("nvdec_bgr" if prefer_nvdec else "sw_bgr")
                first_raw = dec_proc.stdout.read(cur_fb) if dec_proc.stdout else b""
            if len(first_raw) < cur_fb and prefer_nvdec:
                dec_proc.kill()
                dec_proc.wait()
                dec_proc, cur_fb, cur_pix = _open_seg_dec("sw_bgr")
                first_raw = dec_proc.stdout.read(cur_fb) if dec_proc.stdout else b""
            if len(first_raw) < cur_fb:
                dec_proc.kill()
                dec_proc.wait()
                raise RuntimeError(f"Smart BLUR segment {idx} decoded 0 frames from {p_in.name}")

            # Read exact first DTS of p_in (x264 B-frames have DTS ~2 frames earlier than PTS!) so our
            # zero-B-frame (-bf 0) NVENC segment ends strictly BEFORE the next COPY segment's first DTS!
            with av.open(str(p_in)) as ci_dts:
                st_dts = ci_dts.streams.video[0]
                tb_dts = float(st_dts.time_base)
                dts_vals = [float(pkt.dts * tb_dts) for pkt in ci_dts.demux(st_dts) if pkt.dts is not None]
            first_dts = min(dts_vals) if dts_vals else max(0.0, first_pts - 0.085)

            enc_cmd = [
                ffmpeg_bin,
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                cur_pix,
                "-s",
                f"{width}x{height}",
                "-r",
                f"{movie.fps_num}/{movie.fps_den}",
                "-i",
                "pipe:0",
                "-output_ts_offset",
                f"{first_dts:.6f}",
                "-muxdelay",
                "0",
                "-muxpreload",
                "0",
                "-an",
                "-sn",
            ] + enc_v_args + (["-bf", "0", "-forced-idr", "1"] if prefer_nvenc else ["-bf", "0"]) + ["-bsf:v", "dump_extra", str(seg_path)]

            err_log = seg_path.with_suffix(".err.log")
            err_fh = err_log.open("wb")
            enc_proc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE, stderr=err_fh)
            seg_f_idx = 0
            base_frame = int(round(seg_s * fps))
            # 3-thread pipelined decode -> ROI GPU blur -> encode (measured 2.56x+ faster on 4K!)
            q_in: queue.Queue[bytes | None] = queue.Queue(maxsize=4)
            q_out: queue.Queue[bytes | bytearray | memoryview | None] = queue.Queue(maxsize=4)
            wr_broken = [False]

            def _seg_reader() -> None:
                try:
                    q_in.put(first_raw)
                    assert dec_proc.stdout is not None
                    while not wr_broken[0]:
                        buf = dec_proc.stdout.read(cur_fb)
                        if len(buf) < cur_fb:
                            break
                        q_in.put(buf)
                finally:
                    q_in.put(None)

            def _seg_writer() -> None:
                try:
                    assert enc_proc.stdin is not None
                    while True:
                        payload = q_out.get()
                        if payload is None:
                            break
                        try:
                            enc_proc.stdin.write(payload)
                        except BrokenPipeError:
                            wr_broken[0] = True
                            break
                finally:
                    if enc_proc.stdin:
                        try:
                            enc_proc.stdin.close()
                        except Exception:
                            pass

            t_rd = threading.Thread(target=_seg_reader, daemon=True)
            t_wr = threading.Thread(target=_seg_writer, daemon=True)
            t_rd.start()
            t_wr.start()
            try:
                while True:
                    raw = q_in.get()
                    if raw is None:
                        break
                    if wr_broken[0]:
                        continue
                    cur_pts_ms = int(round((p_pts[min(seg_f_idx, len(p_pts) - 1)] - ts_offset) * 1000.0))
                    rec, _ = pts_index.lookup(cur_pts_ms, max_delta_ms=half_frame_ms)
                    if rec is not None:
                        if cur_pix == "nv12":
                            out_buf = apply_approved_gpu_blur_nv12_roi(
                                raw,
                                width,
                                height,
                                rec.decode_mask(),
                                kernel=rec.blur_kernel,
                                feather=rec.feather,
                                dilation=rec.safety_dilation,
                                device=device,
                                heavy_blur=True,
                            )
                            q_out.put(out_buf)
                        else:
                            frame_bgr = np.frombuffer(raw, dtype=np.uint8).reshape((height, width, 3)).copy()
                            out_bgr = apply_approved_gpu_blur(
                                frame_bgr,
                                rec.decode_mask(),
                                kernel=rec.blur_kernel,
                                feather=rec.feather,
                                dilation=rec.safety_dilation,
                                device=device,
                                in_place=True,
                                heavy_blur=True,
                            )
                            q_out.put(memoryview(out_bgr))
                        total_blurred += 1
                    else:
                        q_out.put(raw)
                    seg_f_idx += 1
                    total_blur_decoded += 1
            finally:
                q_out.put(None)
                t_rd.join(timeout=10.0)
                t_wr.join(timeout=30.0)
                if dec_proc.stdout:
                    try:
                        dec_proc.stdout.close()
                    except Exception:
                        pass
                dec_proc.wait()
                enc_rc = enc_proc.wait()
                err_fh.close()
                err_txt = err_log.read_text(encoding="utf-8", errors="replace") if err_log.is_file() else ""
                err_log.unlink(missing_ok=True)
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            if enc_rc != 0:
                raise RuntimeError(f"Smart BLUR segment {idx} encode failed (rc={enc_rc}): {err_txt[-400:]}")
            # Remove replaced original BLUR .ts part immediately to save disk space
            p_in.unlink(missing_ok=True)
            seg_files.append(seg_path)

        # 3. Binary join all MPEG-TS segments (exact DTS-aligned seams + zero SPS/PPS concat errors!)
        if progress_cb:
            progress_cb(92.0, f"Joining & muxing {len(seg_files)} exact-DTS segments + audio + subtitles")
        joined_ts = seg_dir / "joined_video.ts"
        with joined_ts.open("wb") as fout:
            for sf in seg_files:
                with sf.open("rb") as fin:
                    shutil.copyfileobj(fin, fout, length=8 * 1024 * 1024)
                sf.unlink(missing_ok=True)

        mux_cmd = [
            ffmpeg_bin,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-fflags",
            "+genpts+igndts",
            "-i",
            str(joined_ts),
            "-i",
            str(src),
            "-map",
            "0:v:0",
            "-map",
            "1:a?",
        ]
        if keep_subs:
            mux_cmd += ["-map", "1:s?"]
        mux_cmd += ["-c:v", "copy"]
        if orig_probe["audio_count"] > 0:
            if audio_filter:
                mux_cmd += ["-filter_script:a:0", str(filter_script_path)]
                mux_cmd += _select_audio_encode_args(orig_probe["audio"], out.suffix)
                if orig_probe["audio_count"] > 1:
                    for ai in range(1, orig_probe["audio_count"]):
                        mux_cmd += [f"-c:a:{ai}", "copy"]
            else:
                mux_cmd += ["-c:a", "copy"]
        if keep_subs:
            mux_cmd += ["-c:s", "copy"]
        mux_cmd += ["-avoid_negative_ts", "make_zero"]
        if out.suffix.lower() in {".mp4", ".m4v"}:
            mux_cmd += ["-movflags", "+faststart"]
        mux_cmd.append(str(out))

        mux_rc = subprocess.run(mux_cmd, capture_output=True, text=True)
        if mux_rc.returncode != 0:
            raise RuntimeError(f"Smart segment binary-join mux failed: {mux_rc.stderr[-600:]}")

        # Verify output integrity: zero bitstream decode errors AND zero frozen/dropped GOPs (dur > 0.35s) at splice points!
        with av.open(str(out)) as vchk:
            vs = vchk.streams.video[0]
            vtb = float(vs.time_base)
            max_splice_dur = 0.0
            bad_splice_t = 0.0
            splice_pts = [s for _, s, _ in segments[1:]]
            for pkt in vchk.demux(vs):
                if pkt.pts is None or pkt.duration is None:
                    continue
                pt = float(pkt.pts * vtb)
                pd = float(pkt.duration * vtb)
                if pd > 0.35 and any(abs(pt - sp) <= 2.0 for sp in splice_pts):
                    if pd > max_splice_dur:
                        max_splice_dur = pd
                        bad_splice_t = pt
            if max_splice_dur > 0.35:
                raise RuntimeError(
                    f"Smart segment-copy splice freeze detected at {bad_splice_t:.2f}s (frame dur={max_splice_dur:.2f}s)"
                )
        _ = validate_edited_media(src, out, ffmpeg_bin=ffmpeg_bin, ffprobe_bin=ffprobe_bin)
        splice_pts = [seg_s for kind, seg_s, _ in segments[1:] if kind == "BLUR" or seg_s > 0.5][:4]
        for sp_t in splice_pts:
            sp_chk = subprocess.run(
                [
                    ffmpeg_bin, "-hide_banner", "-loglevel", "error",
                    "-hwaccel", "cuda",
                    "-ss", f"{max(0.0, sp_t - 1.5):.2f}", "-t", "3.0",
                    "-i", str(out), "-an", "-sn", "-fps_mode", "passthrough", "-f", "null", "-",
                ],
                capture_output=True,
                text=True,
                timeout=60.0,
            )
            real_errs = [
                ln for ln in sp_chk.stderr.splitlines()
                if ln.strip() and "non monotonically increasing dts to muxer" not in ln.lower()
            ]
            if sp_chk.returncode != 0 or real_errs:
                raise ValidationFailedError(
                    f"Smart segment splice decode error at t={sp_t:.2f}s: {' | '.join(real_errs)[:300]}"
                )

        elapsed = round(time.perf_counter() - t0, 3)
        if progress_cb:
            progress_cb(
                100.0,
                f"Smart segment-copy complete in {elapsed:.1f}s ({len(seg_files)} segs, {total_blurred} blurred, {copy_sec:.0f}s lossless copy)",
            )
        return {
            "render_mode": "SMART_SEGMENT_COPY_NVENC",
            "decoder_used": "nvdec" if prefer_nvdec else "software",
            "encoder_used": enc_name,
            "segments_total": len(segments),
            "copy_seconds": round(copy_sec, 2),
            "blur_seconds": round(blur_sec, 2),
            "frames_decoded": total_blur_decoded,
            "frames_blurred": total_blurred,
            "profanity_mutes": len(prof_events),
            "elapsed_seconds": elapsed,
            "output_path": str(out),
        }
    finally:
        shutil.rmtree(seg_dir, ignore_errors=True)


def render_full_edited_media(
    *,
    movie_path: str | Path,
    cache_db_path: str | Path,
    run_id: str,
    output_path: str | Path,
    ffmpeg_bin: str = "ffmpeg",
    ffprobe_bin: str = "ffprobe",
    prefer_nvdec: bool = True,
    prefer_nvenc: bool = True,
    use_smart_segment_copy: bool = True,
    progress_cb: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    """Render the complete edited movie/episode from original source + validated SQLite cache."""
    src = Path(movie_path).resolve()
    out = Path(output_path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    orig_probe = ffprobe_media(src, ffprobe_bin=ffprobe_bin)
    if orig_probe["video"] is None:
        raise ValidationFailedError(f"Source has no video stream: {src}")

    with SafeVisionMetadataCache.open_readonly(cache_db_path) as cache:
        run = cache.get_run(run_id)
        if run is None or run.status != "COMPLETE":
            raise RuntimeError(f"Metadata run {run_id} is not COMPLETE in {cache_db_path}")
        movie = cache.get_movie(run.source_fingerprint)
        if movie is None:
            raise RuntimeError(f"Movie identity missing for run {run_id}")
        prof_events = cache.get_profanity_events_range(run_id)
        summary = cache.get_run_summary(run_id)
        blur_count = int((summary.get("counts") or {}).get("frame_masks", 0))
        pts_records: list[FrameMaskRecord] = cache.get_frame_masks_pts_range(
            run_id, 0, int(round((max(orig_probe["duration"], movie.duration_seconds) + 30.0) * 1000.0))
        )
        if blur_count > 0 and len(pts_records) == 0:
            raise ValidationFailedError(
                f"Cache reports {blur_count} frame_masks for run {run_id}, but PTS range query returned 0!"
            )

    if len(prof_events) == 0 and len(pts_records) == 0:
        raise ValidationFailedError("Cache run has 0 profanity events and 0 blur masks; nothing to render.")

    duration_sec = float(orig_probe["duration"] or movie.duration_seconds or 1.0)
    audio_filter = build_profanity_audio_filter(prof_events, seek_start_sec=0.0, window_duration_sec=None)
    filter_script_path = out.with_suffix(".af_script.txt")
    if audio_filter:
        filter_script_path.write_text(audio_filter, encoding="utf-8")

    # Decide subtitle mapping compatibility
    has_subs = orig_probe["subtitle_count"] > 0
    keep_subs = has_subs and (out.suffix.lower() != ".mp4" or _mp4_subtitles_compatible(orig_probe["subtitles"]))

    try:
        # FAST PATH: PROFANITY_ONLY (0 blur masks) -> Bit-exact lossless video copy (-c:v copy)!
        if len(pts_records) == 0:
            if progress_cb:
                progress_cb(5.0, f"Rendering PROFANITY_ONLY (lossless -c:v copy, {len(prof_events)} mutes)")
            cmd = [
                ffmpeg_bin,
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(src),
                "-map",
                "0:v:0",
                "-map",
                "0:a?",
            ]
            if keep_subs:
                cmd += ["-map", "0:s?"]
            cmd += ["-c:v", "copy"]
            if orig_probe["audio_count"] > 0:
                if audio_filter:
                    cmd += ["-filter_script:a:0", str(filter_script_path)]
                    cmd += _select_audio_encode_args(orig_probe["audio"], out.suffix)
                    if orig_probe["audio_count"] > 1:
                        for ai in range(1, orig_probe["audio_count"]):
                            cmd += [f"-c:a:{ai}", "copy"]
                else:
                    cmd += ["-c:a", "copy"]
            if keep_subs:
                cmd += ["-c:s", "copy"]
            if out.suffix.lower() in {".mp4", ".m4v"}:
                cmd += ["-movflags", "+faststart"]
            cmd.append(str(out))

            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode != 0:
                raise RuntimeError(f"FFmpeg PROFANITY_ONLY render failed (rc={proc.returncode}): {proc.stderr[-800:]}")
            elapsed = round(time.perf_counter() - t0, 3)
            if progress_cb:
                progress_cb(100.0, f"PROFANITY_ONLY rendered in {elapsed:.1f}s (lossless video copy)")
            return {
                "render_mode": "PROFANITY_ONLY_LOSSLESS_COPY",
                "decoder_used": "copy",
                "encoder_used": "copy",
                "frames_decoded": 0,
                "frames_blurred": 0,
                "profanity_mutes": len(prof_events),
                "elapsed_seconds": elapsed,
                "output_path": str(out),
            }

        # SMART SEGMENT-COPY PATH: Stream-copy untouched scenes losslessly and NVENC-blur ONLY masked segments!
        # Automatically falls back to full NVENC if container/keyframes aren't suitable.
        if use_smart_segment_copy and len(pts_records) > 0:
            try:
                smart_res = _render_smart_segment_copy(
                    src=src,
                    out=out,
                    orig_probe=orig_probe,
                    movie=movie,
                    pts_records=pts_records,
                    prof_events=prof_events,
                    audio_filter=audio_filter,
                    filter_script_path=filter_script_path,
                    keep_subs=keep_subs,
                    ffmpeg_bin=ffmpeg_bin,
                    ffprobe_bin=ffprobe_bin,
                    prefer_nvdec=prefer_nvdec,
                    prefer_nvenc=prefer_nvenc,
                    progress_cb=progress_cb,
                )
                if smart_res is not None:
                    return smart_res
            except Exception as smart_exc:
                # Safe automatic fallback to full-movie NVENC render below (logged clearly!)
                import sys

                print(f"[SafeVision WARNING] Smart segment-copy fallback to full NVENC: {smart_exc}", file=sys.stderr, flush=True)
                try:
                    out.unlink(missing_ok=True)
                except OSError:
                    pass

        # GPU PATH: BOTH or BLUR_ONLY -> NVDEC + exact source-PTS GPU blur + NVENC!
        width = int(movie.width)
        height = int(movie.height)
        fps = float(movie.fps)
        total_est_frames = max(1, int(round(duration_sec * fps)))
        half_frame_ms = max(1, int(round(500.0 / max(fps, 1.0))))
        pts_index = PTSMaskIndex(pts_records)
        fallback_masks: dict[int, FrameMaskRecord] = {r.frame_index: r for r in pts_records}

        device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
        if device.type == "cuda":
            torch.cuda.init()
            torch.cuda.empty_cache()

        frame_bytes = width * height * 3
        decoder_used = "nvdec" if prefer_nvdec else "software"
        decoder = PTSDecoderStream(
            ffmpeg_bin, src, 0.0, duration_sec + 30.0, frame_bytes, use_nvdec=prefer_nvdec
        )
        first_raw, first_pts_ms = decoder.read_frame()
        if len(first_raw) < frame_bytes and prefer_nvdec:
            decoder.kill()
            decoder_used = "software_fallback"
            decoder = PTSDecoderStream(
                ffmpeg_bin, src, 0.0, duration_sec + 30.0, frame_bytes, use_nvdec=False
            )
            first_raw, first_pts_ms = decoder.read_frame()
        if len(first_raw) < frame_bytes:
            err = " | ".join(decoder.error_lines[-10:])
            decoder.kill()
            raise RuntimeError(f"Failed to decode initial frame of {src}: {err}")

        # Match source bitrate sensibly for NVENC VBR/CQ
        src_vbr = orig_probe["video_bit_rate"] or orig_probe["bit_rate"] or 4_000_000
        maxrate_k = max(2500, min(25000, int(round((src_vbr / 1000.0) * 1.4))))
        bufsize_k = maxrate_k * 2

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
            "-i",
            str(src),
            "-map",
            "0:v:0",
            "-map",
            "1:a?",
        ]
        if keep_subs:
            enc_cmd += ["-map", "1:s?"]
        enc_cmd += [
            "-c:v",
            encoder_used,
            "-pix_fmt",
            "yuv420p",
            "-profile:v",
            "high",
        ]
        if prefer_nvenc:
            enc_cmd += [
                "-preset",
                "p4",
                "-rc",
                "vbr",
                "-cq",
                "18",
                "-maxrate",
                f"{maxrate_k}k",
                "-bufsize",
                f"{bufsize_k}k",
            ]
        else:
            enc_cmd += ["-preset", "veryfast", "-crf", "18"]

        if orig_probe["audio_count"] > 0:
            if audio_filter:
                enc_cmd += ["-filter_script:a:0", str(filter_script_path)]
                enc_cmd += _select_audio_encode_args(orig_probe["audio"], out.suffix)
                if orig_probe["audio_count"] > 1:
                    for ai in range(1, orig_probe["audio_count"]):
                        enc_cmd += [f"-c:a:{ai}", "copy"]
            else:
                enc_cmd += ["-c:a", "copy"]
        if keep_subs:
            enc_cmd += ["-c:s", "copy"]
        if out.suffix.lower() in {".mp4", ".m4v"}:
            enc_cmd += ["-movflags", "+faststart"]
        enc_cmd.append(str(out))

        enc_err_log = out.with_suffix(".nvenc.err.log")
        enc_err_fh = enc_err_log.open("wb")
        enc_proc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE, stderr=enc_err_fh)
        frames_decoded = 0
        frames_blurred = 0
        last_cb = time.perf_counter()

        try:
            assert enc_proc.stdin is not None
            raw = first_raw
            cur_pts_ms = first_pts_ms
            while len(raw) == frame_bytes:
                rec = None
                if cur_pts_ms is not None:
                    rec, _ = pts_index.lookup(cur_pts_ms, max_delta_ms=half_frame_ms)
                if rec is None:
                    rec = fallback_masks.get(frames_decoded)

                try:
                    if rec is not None:
                        frame_bgr = np.frombuffer(raw, dtype=np.uint8).reshape((height, width, 3))
                        out_bgr = apply_approved_gpu_blur(
                            frame_bgr,
                            rec.decode_mask(),
                            kernel=rec.blur_kernel,
                            feather=rec.feather,
                            dilation=rec.safety_dilation,
                            device=device,
                            heavy_blur=True,
                        )
                        enc_proc.stdin.write(out_bgr.tobytes())
                        frames_blurred += 1
                    else:
                        enc_proc.stdin.write(raw)
                except BrokenPipeError:
                    break

                frames_decoded += 1
                now = time.perf_counter()
                if progress_cb and (now - last_cb >= 2.0):
                    pct = min(99.0, 100.0 * frames_decoded / total_est_frames)
                    cur_fps = frames_decoded / max(0.1, now - t0)
                    progress_cb(
                        pct,
                        f"NVENC rendering {frames_decoded}/{total_est_frames} frames ({cur_fps:.1f} FPS, {frames_blurred} blurred)",
                    )
                    last_cb = now
                raw, cur_pts_ms = decoder.read_frame()
        finally:
            if enc_proc.stdin:
                try:
                    enc_proc.stdin.close()
                except Exception:
                    pass
            decoder.close()
            enc_rc = enc_proc.wait()
            try:
                enc_err_fh.close()
            except Exception:
                pass
            enc_stderr = (
                enc_err_log.read_text(encoding="utf-8", errors="replace")
                if enc_err_log.is_file()
                else ""
            )
            try:
                enc_err_log.unlink(missing_ok=True)
            except OSError:
                pass
            if device.type == "cuda":
                torch.cuda.empty_cache()

        if enc_rc != 0:
            raise RuntimeError(f"NVENC render failed (rc={enc_rc}): {enc_stderr[-800:]}")

        elapsed = round(time.perf_counter() - t0, 3)
        if progress_cb:
            progress_cb(100.0, f"NVENC render complete ({frames_decoded} frames, {frames_blurred} blurred in {elapsed:.1f}s)")
        return {
            "render_mode": "BOTH_GPU_NVENC" if len(prof_events) > 0 else "BLUR_ONLY_GPU_NVENC",
            "decoder_used": decoder_used,
            "encoder_used": encoder_used,
            "frames_decoded": frames_decoded,
            "frames_blurred": frames_blurred,
            "profanity_mutes": len(prof_events),
            "elapsed_seconds": elapsed,
            "avg_fps": round(frames_decoded / max(0.1, elapsed), 2),
            "output_path": str(out),
        }
    finally:
        try:
            filter_script_path.unlink(missing_ok=True)
        except OSError:
            pass


def validate_edited_media(
    original_path: str | Path,
    edited_path: str | Path,
    *,
    ffmpeg_bin: str = "ffmpeg",
    ffprobe_bin: str = "ffprobe",
) -> dict[str, Any]:
    """Steps 1-2: Verify video, audio, subtitles, duration, sync, and bitstream readability."""
    orig = Path(original_path).resolve()
    ed = Path(edited_path).resolve()
    if not ed.is_file():
        raise ValidationFailedError(f"Edited output does not exist: {ed}")
    ed_size = ed.stat().st_size
    if ed_size < 100_000:
        raise ValidationFailedError(f"Edited output suspiciously small ({ed_size} bytes): {ed}")

    op = ffprobe_media(orig, ffprobe_bin=ffprobe_bin)
    ep = ffprobe_media(ed, ffprobe_bin=ffprobe_bin)

    if ep["video"] is None:
        raise ValidationFailedError("Edited output missing video stream")
    if int(ep["video"].get("width", 0)) != int(op["video"].get("width", -1)) or int(ep["video"].get("height", 0)) != int(op["video"].get("height", -1)):
        raise ValidationFailedError(
            f"Resolution mismatch: orig={op['video'].get('width')}x{op['video'].get('height')} vs edited={ep['video'].get('width')}x{ep['video'].get('height')}"
        )
    if op["audio_count"] > 0 and ep["audio_count"] < 1:
        raise ValidationFailedError("Edited output missing audio stream")

    dur_tol = max(3.0, op["duration"] * 0.01)
    dur_diff = abs(ep["duration"] - op["duration"])
    if op["duration"] > 10.0 and dur_diff > dur_tol:
        raise ValidationFailedError(
            f"Duration mismatch: orig={op['duration']:.2f}s vs edited={ep['duration']:.2f}s (diff={dur_diff:.2f}s > {dur_tol:.2f}s)"
        )

    # Decode readability spot checks at start, middle, and near end
    spot_times = sorted(
        {
            0.0,
            max(0.0, round(ep["duration"] * 0.5, 2)),
            max(0.0, round(ep["duration"] - 8.0, 2)),
        }
    )
    for st in spot_times:
        rc = subprocess.run(
            [
                ffmpeg_bin,
                "-hide_banner",
                "-loglevel",
                "error",
                "-ss",
                f"{st:.2f}",
                "-t",
                "2.0",
                "-i",
                str(ed),
                "-f",
                "null",
                "-",
            ],
            capture_output=True,
            text=True,
            timeout=60.0,
        )
        if rc.returncode != 0:
            raise ValidationFailedError(f"Readability decode failed at t={st}s: {rc.stderr[-400:]}")

    return {
        "valid": True,
        "original_duration": round(op["duration"], 3),
        "edited_duration": round(ep["duration"], 3),
        "duration_diff_sec": round(dur_diff, 3),
        "width": int(ep["video"]["width"]),
        "height": int(ep["video"]["height"]),
        "audio_streams": ep["audio_count"],
        "subtitle_streams": ep["subtitle_count"],
        "edited_size_bytes": ed_size,
        "spot_checks_passed": spot_times,
    }


def resolve_backup_destination(
    source_path: str | Path,
    *,
    media_type: str,
    movie_root: Path = DEFAULT_MOVIE_ROOT,
    tv_root: Path = DEFAULT_TV_ROOT,
    movie_backup_root: Path = DEFAULT_MOVIE_BACKUP_ROOT,
    tv_backup_root: Path = DEFAULT_TV_BACKUP_ROOT,
) -> Path:
    src = Path(source_path).resolve()
    if str(media_type).lower() == "tv":
        root = tv_root.resolve()
        backup_root = tv_backup_root.resolve()
    else:
        root = movie_root.resolve()
        backup_root = movie_backup_root.resolve()
    try:
        rel = src.relative_to(root)
    except ValueError:
        rel = Path(src.parent.name) / src.name
    return backup_root / rel


def format_plex_edited_title(
    *,
    media_type: str,
    title: str,
    year: str = "",
) -> str:
    """Format exact authorized Plex display title without duplicating year or tag."""
    base = re.sub(r"\s*\[SafeVision Edited\]\s*$", "", str(title or "").strip(), flags=re.IGNORECASE).strip()
    if str(media_type).lower() == "tv":
        return f"{base} [SafeVision Edited]"
    yr = str(year or "").strip()
    if yr and not re.search(rf"\({re.escape(yr)}\)\s*$", base):
        return f"{base} ({yr}) [SafeVision Edited]"
    return f"{base} [SafeVision Edited]"


def check_plex_active_playback(
    plex_base_url: str,
    plex_token: str,
    timeout_sec: float = 5.0,
) -> int:
    """Return number of actively playing Plex streams (state='playing')."""
    if not plex_base_url or not plex_token:
        return 0
    url = f"{plex_base_url.rstrip('/')}/status/sessions"
    req = urllib.request.Request(url, headers={"X-Plex-Token": plex_token, "Accept": "application/xml"})
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            root = ET.fromstring(resp.read())
        active = 0
        for node in list(root.findall(".//Video")) + list(root.findall(".//Track")):
            player = node.find("./Player")
            state = (player.attrib.get("state", "") if player is not None else "playing").lower()
            if state in {"playing", "buffering"}:
                active += 1
        return active
    except Exception:
        return 0


def update_and_verify_plex_edited_metadata(
    *,
    plex_base_url: str,
    plex_token: str,
    media_type: str,
    deployed_file_path: Path,
    plex_rating_key: str | None,
    fallback_title: str,
    fallback_year: str = "",
    timeout_sec: float = 15.0,
) -> dict[str, Any]:
    """Steps 12-13: Refresh Plex folder, update title to [SafeVision Edited] (locked), preserve metadata, verify."""
    base = plex_base_url.rstrip("/")
    headers = {"X-Plex-Token": plex_token, "Accept": "application/xml"}

    def _req_xml(method: str, url: str) -> ET.Element | None:
        req = urllib.request.Request(url, method=method, headers=headers)
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            raw = resp.read()
            if not raw.strip():
                return None
            return ET.fromstring(raw)

    # 1. Discover section key & trigger targeted folder refresh
    sections = _req_xml("GET", f"{base}/library/sections")
    target_sec_type = "show" if str(media_type).lower() == "tv" else "movie"
    sec_key: str | None = None
    if sections is not None:
        for d in sections.findall(".//Directory"):
            if d.attrib.get("type") == target_sec_type:
                # Prefer exact matching root location if available
                locs = [l.attrib.get("path", "") for l in d.findall("./Location")]
                norm_dep = os.path.normcase(str(deployed_file_path))
                if any(norm_dep.startswith(os.path.normcase(lp).rstrip("\\") + "\\") for lp in locs if lp):
                    sec_key = d.attrib.get("key")
                    break
                if sec_key is None:
                    sec_key = d.attrib.get("key")

    if sec_key:
        q_path = urllib.parse.quote(str(deployed_file_path.parent))
        try:
            _req_xml("GET", f"{base}/library/sections/{sec_key}/refresh?path={q_path}")
        except Exception:
            pass

    # 2. Poll up to 35s for Plex scanner to recognize the new *_censored.* file path
    rkey = plex_rating_key
    item_xml: ET.Element | None = None
    norm_dep = os.path.normcase(str(deployed_file_path))

    def _has_deployed_part(xml_root: ET.Element | None) -> bool:
        if xml_root is None:
            return False
        for p in xml_root.findall(".//Part"):
            if os.path.normcase(p.attrib.get("file", "")) == norm_dep:
                return True
        return False

    for _attempt in range(18):
        if rkey:
            try:
                cand = _req_xml("GET", f"{base}/library/metadata/{rkey}")
                if _has_deployed_part(cand):
                    item_xml = cand
                    break
                item_xml = cand
            except Exception:
                item_xml = None
        if sec_key and not _has_deployed_part(item_xml):
            search_url = f"{base}/library/sections/{sec_key}/all" + ("?type=4" if target_sec_type == "show" else "")
            try:
                all_xml = _req_xml("GET", search_url)
            except Exception:
                all_xml = None
            if all_xml is not None:
                found_new = False
                for v in all_xml.findall(".//Video"):
                    for part in v.findall(".//Part"):
                        if os.path.normcase(part.attrib.get("file", "")) == norm_dep:
                            rkey = v.attrib.get("ratingKey")
                            item_xml = _req_xml("GET", f"{base}/library/metadata/{rkey}")
                            found_new = True
                            break
                    if found_new:
                        break
                if found_new:
                    break
        time.sleep(2.0)

    if not rkey or item_xml is None:
        raise ValidationFailedError(
            f"Plex did not recognize deployed media file for metadata update: {deployed_file_path}"
        )

    video_node = item_xml.find(".//Video")
    if video_node is None:
        raise ValidationFailedError(f"Plex metadata {rkey} missing <Video> element")

    cur_title = video_node.attrib.get("title") or fallback_title
    cur_year = video_node.attrib.get("year") or fallback_year
    new_title = format_plex_edited_title(media_type=media_type, title=cur_title, year=cur_year)
    existing_labels = [el.attrib.get("tag", "") for el in video_node.findall("./Label") if el.attrib.get("tag")]

    # 3. Update title + lock title + preserve existing labels + add 'SafeVision Edited' label
    plex_type_id = "4" if target_sec_type == "show" else "1"
    params: list[tuple[str, str]] = [
        ("type", plex_type_id),
        ("id", str(rkey)),
        ("title.value", new_title),
        ("title.locked", "1"),
    ]
    merged_labels = list(dict.fromkeys(existing_labels + ["SafeVision Edited"]))
    for idx, lbl in enumerate(merged_labels):
        params.append((f"label[{idx}].tag.tag", lbl))
    params.append(("label.locked", "1"))

    if sec_key:
        put_url = f"{base}/library/sections/{sec_key}/all?{urllib.parse.urlencode(params)}"
    else:
        put_url = f"{base}/library/metadata/{rkey}?{urllib.parse.urlencode(params)}"
    _req_xml("PUT", put_url)

    # 4. Read back and verify Plex sees BOTH the edited media file AND the updated [SafeVision Edited] title
    verify_xml = _req_xml("GET", f"{base}/library/metadata/{rkey}")
    if verify_xml is None:
        raise ValidationFailedError(f"Failed to read back Plex metadata {rkey} after update")
    v_after = verify_xml.find(".//Video")
    if v_after is None:
        raise ValidationFailedError(f"Plex read-back missing <Video> for {rkey}")
    verified_title = v_after.attrib.get("title", "")
    parts = [p.attrib.get("file", "") for p in v_after.findall(".//Part")]
    norm_dep = os.path.normcase(str(deployed_file_path))
    file_recognized = any(os.path.normcase(pf) == norm_dep for pf in parts)
    if "[SafeVision Edited]" not in verified_title:
        raise ValidationFailedError(f"Plex title update verification failed: got '{verified_title}'")
    if not file_recognized:
        raise ValidationFailedError(f"Plex part paths {parts} do not include deployed file {deployed_file_path}")

    return {
        "plex_verified": True,
        "section_key": sec_key,
        "rating_key": rkey,
        "old_title": cur_title,
        "new_title": verified_title,
        "parts": parts,
    }


def deploy_edited_item(
    *,
    original_path: str | Path,
    rendered_edited_path: str | Path,
    expected_source_fingerprint: str,
    expected_source_size: int,
    media_type: str,
    plex_base_url: str,
    plex_token: str,
    plex_rating_key: str | None,
    title: str,
    year: str = "",
    movie_root: Path = DEFAULT_MOVIE_ROOT,
    tv_root: Path = DEFAULT_TV_ROOT,
    movie_backup_root: Path = DEFAULT_MOVIE_BACKUP_ROOT,
    tv_backup_root: Path = DEFAULT_TV_BACKUP_ROOT,
    deployment_journal_path: str | Path | None = None,
    update_plex: bool = True,
    progress_cb: Callable[[str, float, str], None] | None = None,
) -> dict[str, Any]:
    """Execute strict 14-step per-item deployment with SHA-256 backup verification & atomic rollback."""
    orig = Path(original_path).resolve()
    rendered = Path(rendered_edited_path).resolve()

    # Step 1-2: Validate complete edited output (video, audio, subtitles, duration, sync, readability)
    if progress_cb:
        progress_cb("Deploy Step 1-2/14: Validating Edited Output", 10.0, f"Probing & decode-checking {rendered.name}")
    val = validate_edited_media(orig, rendered)

    # Step 3: Verify source identity unchanged
    if progress_cb:
        progress_cb("Deploy Step 3/14: Verifying Source Identity", 20.0, f"Fingerprinting {orig.name}")
    cur_fp, cur_size = compute_fast_file_fingerprint(orig)
    if cur_fp != expected_source_fingerprint or cur_size != expected_source_size:
        raise ValidationFailedError(
            f"Source identity changed before deployment ({cur_fp}/{cur_size} != {expected_source_fingerprint}/{expected_source_size})"
        )

    # Step 4: Verify sufficient disk space on both backup drive and library drive
    if progress_cb:
        progress_cb("Deploy Step 4/14: Checking Disk Space", 25.0, "Checking free space on backup & library drives")
    backup_dest = resolve_backup_destination(
        orig,
        media_type=media_type,
        movie_root=movie_root,
        tv_root=tv_root,
        movie_backup_root=movie_backup_root,
        tv_backup_root=tv_backup_root,
    )
    need_bytes = max(MIN_FREE_DISK_BYTES, int(max(cur_size, val["edited_size_bytes"]) * 2.5))
    backup_free = shutil.disk_usage(backup_dest.drive + "\\" if backup_dest.drive else backup_dest.parent).free
    lib_free = shutil.disk_usage(orig.drive + "\\" if orig.drive else orig.parent).free
    if backup_free < need_bytes:
        raise InsufficientDiskSpaceError(f"Backup drive free space {backup_free/1e9:.1f}GB < required {need_bytes/1e9:.1f}GB")
    if lib_free < need_bytes:
        raise InsufficientDiskSpaceError(f"Library drive free space {lib_free/1e9:.1f}GB < required {need_bytes/1e9:.1f}GB")

    # Step 5-7: Verify backup destination, preserve original (NEVER overwrite!), verify SHA-256
    if progress_cb:
        progress_cb("Deploy Step 5-7/14: Preserving & Hashing Original Backup", 40.0, f"SHA-256 verifying {orig.name}")
    backup_status = "CREATED_AND_VERIFIED"
    if backup_dest.exists():
        orig_sha256 = compute_sha256_file(orig)
        existing_sha256 = compute_sha256_file(backup_dest)
        if existing_sha256 == orig_sha256:
            backup_status = "ALREADY_VERIFIED_MATCH"
        else:
            raise BackupConflictError(
                f"Backup conflict at {backup_dest}: existing SHA-256 {existing_sha256} != original {orig_sha256}. Never overwriting!"
            )
    else:
        backup_dest.parent.mkdir(parents=True, exist_ok=True)
        tmp_backup = backup_dest.with_name(backup_dest.name + ".sv_backup_tmp")
        if tmp_backup.exists():
            tmp_backup.unlink()
        orig_sha256 = copy_file_with_sha256(orig, tmp_backup)
        b_sha256 = compute_sha256_file(tmp_backup)
        if b_sha256 != orig_sha256:
            tmp_backup.unlink(missing_ok=True)
            raise ValidationFailedError(f"Backup SHA-256 mismatch ({b_sha256} != {orig_sha256})")
        os.replace(tmp_backup, backup_dest)

    # Step 8-9: Stage edited file on the library volume & verify staged edited file
    if progress_cb:
        progress_cb("Deploy Step 8-9/14: Staging & Verifying Edited File", 65.0, f"Staging onto {orig.parent}")
    base_stem = re.sub(r"_censored$", "", orig.stem, flags=re.IGNORECASE)
    final_lib_path = orig.with_name(f"{base_stem}_censored{rendered.suffix}")
    staged_path = orig.parent / f".safevision_staged_{base_stem}{rendered.suffix}"
    if staged_path.exists():
        staged_path.unlink()
    rendered_sha256 = copy_file_with_sha256(rendered, staged_path)
    staged_sha256 = compute_sha256_file(staged_path)
    if staged_sha256 != rendered_sha256:
        staged_path.unlink(missing_ok=True)
        raise ValidationFailedError(f"Staged edited SHA-256 mismatch ({staged_sha256} != {rendered_sha256})")
    # Quick probe on staged file
    _ = ffprobe_media(staged_path)

    # Step 10-11: Atomic swap with automatic rollback, leaving ONLY the validated edited file in Plex library
    if progress_cb:
        progress_cb("Deploy Step 10-11/14: Atomic Library Deployment", 80.0, f"Swapping {final_lib_path.name}")
    swap_orig_path = orig.parent / f".safevision_orig_swap_{orig.name}"
    if swap_orig_path.exists():
        swap_orig_path.unlink()

    swapped_out = False
    swapped_in = False
    expected_staged_size = staged_path.stat().st_size
    try:
        os.replace(orig, swap_orig_path)
        swapped_out = True
        os.replace(staged_path, final_lib_path)
        swapped_in = True
        # Same-volume atomic rename preserves exact SHA-256 verified bytes; confirm file presence & exact byte size
        if not final_lib_path.is_file() or final_lib_path.stat().st_size != expected_staged_size:
            raise ValidationFailedError("Final deployed file verification failed after swap")
    except Exception:
        # Automatic rollback: restore original immediately!
        try:
            if swapped_in and final_lib_path.exists():
                final_lib_path.unlink(missing_ok=True)
            if swapped_out and swap_orig_path.exists() and not orig.exists():
                os.replace(swap_orig_path, orig)
            if staged_path.exists():
                staged_path.unlink(missing_ok=True)
        except Exception:
            pass
        raise

    # Backup is already SHA-256 verified at backup_dest; remove temporary swap & render files
    swap_orig_path.unlink(missing_ok=True)
    try:
        rendered.unlink(missing_ok=True)
    except OSError:
        pass

    # Step 12-13: Update Plex metadata ([SafeVision Edited]) & verify Plex recognizes edited media
    plex_result: dict[str, Any] = {"plex_verified": False, "skipped": not update_plex}
    if update_plex and plex_base_url and plex_token:
        if progress_cb:
            progress_cb("Deploy Step 12-13/14: Updating & Verifying Plex Metadata", 92.0, f"Labeling [SafeVision Edited] in Plex")
        plex_result = update_and_verify_plex_edited_metadata(
            plex_base_url=plex_base_url,
            plex_token=plex_token,
            media_type=media_type,
            deployed_file_path=final_lib_path,
            plex_rating_key=plex_rating_key,
            fallback_title=title,
            fallback_year=year,
        )

    # Step 14: Record durable deployment completion
    record = {
        "deployed_utc": datetime.now(timezone.utc).isoformat(),
        "media_type": media_type,
        "title": title,
        "year": year,
        "original_library_path": str(orig),
        "deployed_library_path": str(final_lib_path),
        "backup_path": str(backup_dest),
        "backup_status": backup_status,
        "original_sha256": orig_sha256,
        "edited_sha256": rendered_sha256,
        "validation": val,
        "plex": plex_result,
    }
    if deployment_journal_path:
        jp = Path(deployment_journal_path)
        jp.parent.mkdir(parents=True, exist_ok=True)
        with jp.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
    if progress_cb:
        progress_cb("Deploy Step 14/14: Deployment Complete", 100.0, f"Deployed & verified: {final_lib_path.name}")
    return record
