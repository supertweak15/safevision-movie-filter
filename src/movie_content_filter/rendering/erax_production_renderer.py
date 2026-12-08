from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from ultralytics import SAM


@dataclass
class Detection:
    frame_number: int
    confidence: float
    box: list[int]
    class_name: str


@dataclass
class Keyframe:
    local_index: int
    confidence: float
    box: list[int]
    mask: np.ndarray
    class_name: str


@dataclass
class Timings:
    keyframes_seconds: float
    flow_seconds: float
    render_seconds: float
    mux_seconds: float
    total_seconds: float

PipelineOverlapMode = Literal["sequential", "decode-prefetch"]

@dataclass(frozen=True)
class PipelineConfig:
    overlap_mode: PipelineOverlapMode = "sequential"
    prefetch_workers: int = 1
    prefetch_depth: int = 1
    minimum_available_ram_gb: float = 8.0
    @property
    def prefetch_enabled(self) -> bool:
        return self.overlap_mode == "decode-prefetch"


def load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Report not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_manual_overrides(
    path: Path | None,
    fps: float,
    start_frame: int,
    end_frame: int,
) -> list[Detection]:
    if path is None:
        return []
    payload = load_json(path)
    detections: list[Detection] = []
    for item in payload.get("overrides", []):
        frame = round(float(item["clip_seconds"]) * fps)
        if not start_frame <= frame <= end_frame:
            continue
        detections.append(
            Detection(
                frame_number=frame,
                confidence=1.0,
                box=[int(value) for value in item["box"]],
                class_name=str(item.get("class_name", "NIPPLE_EXPOSED")),
            )
        )
    return detections


def elapsed_text(seconds: float) -> str:
    seconds = max(0, round(seconds))
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


def progress(stage: str, done: int, total: int, started: float, source_fps: float | None = None) -> None:
    elapsed = max(time.perf_counter() - started, 1e-9)
    fps = done / elapsed
    remaining = (total - done) / fps if fps > 0 else 0.0
    realtime = fps / source_fps if source_fps else 0.0
    extra = f" | {realtime:.3f}x realtime" if source_fps else ""
    print(f"{stage}: {done}/{total} | {fps:.2f} FPS{extra} | ETA {elapsed_text(remaining)}", flush=True)


def clamp_box(box: list[int], width: int, height: int) -> list[int]:
    x1, y1, x2, y2 = box
    x1 = max(0, min(x1, width - 1))
    y1 = max(0, min(y1, height - 1))
    x2 = max(x1 + 1, min(x2, width))
    y2 = max(y1 + 1, min(y2, height))
    return [x1, y1, x2, y2]


def shrink_box(box: list[int], fraction: float) -> list[int]:
    x1, y1, x2, y2 = box
    dx = int((x2 - x1) * fraction)
    dy = int((y2 - y1) * fraction)
    return [x1 + dx, y1 + dy, x2 - dx, y2 - dy]


def expand_box_fraction(box: list[int], fraction: float, width: int, height: int) -> list[int]:
    x1, y1, x2, y2 = box
    dx = round((x2 - x1) * fraction / 2.0)
    dy = round((y2 - y1) * fraction / 2.0)
    return clamp_box([x1 - dx, y1 - dy, x2 + dx, y2 + dy], width, height)


def box_mask(height: int, width: int, box: list[int]) -> np.ndarray:
    mask = np.zeros((height, width), dtype=np.bool_)
    x1, y1, x2, y2 = box
    mask[y1:y2, x1:x2] = True
    return mask


def select_mask(results) -> np.ndarray:
    if not results or results[0].masks is None:
        raise RuntimeError("SAM returned no mask")
    masks = results[0].masks.data
    index = int(torch.argmax(masks.sum(dim=(1, 2))).item())
    return masks[index].detach().float().cpu().numpy() > 0.5


def valid_mask(mask: np.ndarray, box: list[int]) -> bool:
    pixels = int(np.count_nonzero(mask))
    x1, y1, x2, y2 = box
    coverage = pixels / max(1, (x2 - x1) * (y2 - y1)) * 100.0
    return pixels >= 100 and 10.0 <= coverage <= 220.0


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
    coordinates = torch.arange(size, device=device, dtype=torch.float32) - size // 2
    kernel = torch.exp(-(coordinates * coordinates) / (2.0 * sigma * sigma))
    kernel = kernel / kernel.sum()
    _GAUSSIAN_1D_CACHE[key] = kernel
    return kernel


def separable_gaussian(tensor: torch.Tensor, size: int) -> torch.Tensor:
    if size % 2 == 0:
        size += 1
    channels = tensor.shape[1]
    kernel = gaussian_kernel_1d(size, tensor.device)
    horizontal = kernel.view(1, 1, 1, size).repeat(channels, 1, 1, 1)
    vertical = kernel.view(1, 1, size, 1).repeat(channels, 1, 1, 1)
    tensor = F.conv2d(tensor, horizontal, padding=(0, size // 2), groups=channels)
    return F.conv2d(tensor, vertical, padding=(size // 2, 0), groups=channels)


def gpu_blur_frame(
    frame: np.ndarray,
    mask: np.ndarray,
    kernel: int,
    feather: int,
    dilation: int,
    device: torch.device,
) -> np.ndarray:
    if kernel % 2 == 0:
        kernel += 1
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return frame

    height, width = mask.shape
    padding = dilation + kernel // 2 + feather + 2
    x1 = max(0, int(xs.min()) - padding)
    y1 = max(0, int(ys.min()) - padding)
    x2 = min(width, int(xs.max()) + 1 + padding)
    y2 = min(height, int(ys.max()) + 1 + padding)

    frame_roi = np.ascontiguousarray(frame[y1:y2, x1:x2])
    mask_roi = np.ascontiguousarray(mask[y1:y2, x1:x2].astype(np.uint8))

    with torch.inference_mode():
        # Transfer compact uint8 image data first, then convert on GPU. This cuts
        # host-to-device traffic versus converting the RGB ROI to float32 on CPU.
        image = (
            torch.from_numpy(frame_roi)
            .to(device=device, non_blocking=True)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .float()
            .div_(255.0)
        )
        alpha = (
            torch.from_numpy(mask_roi)
            .to(device=device, non_blocking=True)
            .unsqueeze(0)
            .unsqueeze(0)
            .float()
        )

        if alpha.dtype != torch.float32:
            alpha = alpha.float()
        if dilation > 0:
            dilation_size = dilation * 2 + 1
            alpha = F.max_pool2d(alpha, dilation_size, stride=1, padding=dilation)

        blurred = separable_gaussian(image, kernel)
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

    output = frame.copy()
    output[y1:y2, x1:x2] = composited_roi
    return output

def box_iou(first: list[int], second: list[int]) -> float:
    ix1, iy1 = max(first[0], second[0]), max(first[1], second[1])
    ix2, iy2 = min(first[2], second[2]), min(first[3], second[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    aa = max(0, first[2] - first[0]) * max(0, first[3] - first[1])
    ab = max(0, second[2] - second[0]) * max(0, second[3] - second[1])
    union = aa + ab - inter
    return inter / union if union else 0.0


def box_size_similarity(first: list[int], second: list[int]) -> float:
    first_width = max(1, first[2] - first[0])
    first_height = max(1, first[3] - first[1])
    second_width = max(1, second[2] - second[0])
    second_height = max(1, second[3] - second[1])
    width_ratio = min(first_width, second_width) / max(first_width, second_width)
    height_ratio = min(first_height, second_height) / max(first_height, second_height)
    return min(width_ratio, height_ratio)


def consolidate_same_frame_nipples(
    detections: list[Detection],
    maximum_center_distance: float = 60.0,
    minimum_size_similarity: float = 0.70,
) -> tuple[list[Detection], int]:
    by_frame: dict[int, list[Detection]] = {}
    passthrough: list[Detection] = []
    for detection in detections:
        if detection.class_name == "NIPPLE_EXPOSED":
            by_frame.setdefault(detection.frame_number, []).append(detection)
        else:
            passthrough.append(detection)

    consolidated: list[Detection] = []
    removed = 0
    for frame_number in sorted(by_frame):
        frame_detections = sorted(
            by_frame[frame_number],
            key=lambda item: item.confidence,
            reverse=True,
        )
        representatives: list[Detection] = []
        for detection in frame_detections:
            duplicate = any(
                box_center_distance(detection.box, representative.box)
                <= maximum_center_distance
                and box_size_similarity(detection.box, representative.box)
                >= minimum_size_similarity
                for representative in representatives
            )
            if duplicate:
                removed += 1
            else:
                representatives.append(detection)
        consolidated.extend(representatives)

    result = passthrough + consolidated
    result.sort(key=lambda item: (item.frame_number, -item.confidence))
    return result, removed


def load_detections(report: dict[str, Any], start_frame: int, end_frame: int, confidence: float) -> list[Detection]:
    raw = []
    for item in report.get("detections", []):
        class_name = str(item.get("normalized_class", ""))
        if class_name not in {
            "NIPPLE_EXPOSED",
            "MALE_GENITALIA_EXPOSED",
            "FEMALE_GENITALIA_EXPOSED",
            "ANUS_EXPOSED",
            "BUTTOCKS_EXPOSED",
        }:
            continue
        frame = int(item["frame_number"])
        conf = float(item.get("confidence", 0.0))
        if start_frame <= frame <= end_frame and conf >= confidence:
            raw.append(Detection(frame, conf, [int(v) for v in item["box"]], class_name))
    scene_evidence_frames = [
        int(item["frame_number"])
        for item in report.get("detections", [])
        if item.get("normalized_class") == "SEXUAL_ACTIVITY_EVIDENCE"
        and float(item.get("confidence", 0.0)) >= 0.12
    ]
    recovered_nipple_frames = {
        detection.frame_number
        for detection in raw
        if detection.class_name == "NIPPLE_EXPOSED"
        and detection.confidence >= 0.18
        and any(
            abs(frame - detection.frame_number) <= 12
            for frame in scene_evidence_frames
        )
    }

    raw.sort(key=lambda d: (d.frame_number, -d.confidence))

    strong_confidence = max(confidence, 0.25)
    support_frame_gap = 12
    support_iou = 0.10
    filtered: list[Detection] = []

    for detection in raw:
        if (
            detection.confidence >= strong_confidence
            or detection.frame_number in recovered_nipple_frames
        ):
            filtered.append(detection)
            continue

        supported = any(
            other is not detection
            and other.class_name == detection.class_name
            and abs(other.frame_number - detection.frame_number) <= support_frame_gap
            and box_iou(other.box, detection.box) >= support_iou
            for other in raw
        )
        if supported:
            filtered.append(detection)

    raw = filtered
    kept: list[Detection] = []
    for detection in raw:
        same_frame = [
            d for d in kept
            if d.frame_number == detection.frame_number and d.class_name == detection.class_name
        ]
        if not any(box_iou(detection.box, other.box) >= 0.20 for other in same_frame):
            kept.append(detection)
    return kept


def box_center_distance(first: list[int], second: list[int]) -> float:
    first_center = ((first[0] + first[2]) / 2.0, (first[1] + first[3]) / 2.0)
    second_center = ((second[0] + second[2]) / 2.0, (second[1] + second[3]) / 2.0)
    dx = first_center[0] - second_center[0]
    dy = first_center[1] - second_center[1]
    return (dx * dx + dy * dy) ** 0.5


def thin_detections(
    detections: list[Detection],
    minimum_frame_gap: int,
    movement_pixels: float,
    confidence_gain: float,
    match_iou: float,
) -> list[Detection]:
    if minimum_frame_gap <= 1 or not detections:
        return detections

    selected: list[Detection] = []
    tracks: list[Detection] = []
    for detection in detections:
        candidates = [
            previous for previous in tracks
            if previous.class_name == detection.class_name
            and box_iou(previous.box, detection.box) >= match_iou
        ]
        previous = (
            max(candidates, key=lambda item: box_iou(item.box, detection.box))
            if candidates else None
        )
        keep = previous is None
        if previous is not None:
            frame_gap = detection.frame_number - previous.frame_number
            moved = box_center_distance(previous.box, detection.box) >= movement_pixels
            improved = detection.confidence >= previous.confidence + confidence_gain
            keep = frame_gap >= minimum_frame_gap or moved or improved
        if keep:
            selected.append(detection)
            if previous is not None:
                tracks.remove(previous)
            tracks.append(detection)
    return selected


def load_frames(source: Path, start_frame: int, end_frame: int) -> tuple[list[np.ndarray], float, int, int]:
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open {source}")
    fps = capture.get(cv2.CAP_PROP_FPS)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    frames = []
    for _ in range(start_frame, end_frame + 1):
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(frame)
    capture.release()
    return frames, fps, width, height


def create_keyframes(frames: list[np.ndarray], detections: list[Detection], start_frame: int,
                     model_name: str, width: int, height: int, prompt_shrink: float) -> tuple[list[Keyframe], int, float]:
    model = SAM(model_name)
    keyframes = []
    failures = 0
    started = time.perf_counter()
    total = len(detections)
    for index, detection in enumerate(detections, 1):
        local = detection.frame_number - start_frame
        if not 0 <= local < len(frames):
            continue
        box = clamp_box(detection.box, width, height)
        if detection.class_name in {"ANUS_EXPOSED", "BUTTOCKS_EXPOSED"}:
            box = expand_box_fraction(box, 0.15, width, height)
        prompt = clamp_box(shrink_box(box, prompt_shrink), width, height)
        try:
            results = model.predict(source=frames[local], bboxes=[prompt], device=0, verbose=False, save=False)
            mask = select_mask(results)
            if not valid_mask(mask, prompt):
                raise ValueError("SAM geometry rejected")
        except Exception:
            failures += 1
            expanded = clamp_box([box[0] - 12, box[1] - 12, box[2] + 12, box[3] + 12], width, height)
            mask = box_mask(height, width, expanded)
        keyframes.append(Keyframe(local, detection.confidence, box, mask, detection.class_name))
        if index % 10 == 0 or index == total:
            progress("SAM keyframes", index, total, started)
    return keyframes, failures, time.perf_counter() - started


def farneback(current_gray: np.ndarray, source_gray: np.ndarray) -> np.ndarray:
    return cv2.calcOpticalFlowFarneback(
        current_gray, source_gray, None,
        pyr_scale=0.5, levels=3, winsize=21, iterations=3,
        poly_n=5, poly_sigma=1.2, flags=0,
    )


def precompute_flows(
    frames: list[np.ndarray],
    fps: float,
    flow_scale: float,
    workers: int = 1,
) -> tuple[list[np.ndarray], list[np.ndarray], list[bool], float]:
    """Build chunk-local optical flow, optionally computing frame pairs in parallel."""
    if not 0.25 <= flow_scale <= 1.0:
        raise ValueError("--flow-scale must be between 0.25 and 1.0")
    if workers < 1:
        raise ValueError("--flow-workers must be at least 1")
    if len(frames) < 2:
        return [], [], [], 0.0
    full_height, full_width = frames[0].shape[:2]
    flow_width=max(16,round(full_width*flow_scale)); flow_height=max(16,round(full_height*flow_scale))
    started=time.perf_counter(); total=len(frames)-1
    # Preconvert once. At 0.25 scale this is small relative to decoded BGR frames and
    # avoids repeating cvtColor/resize inside both flow directions.
    scaled=[]; cut_gray=[]
    for frame in frames:
        gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
        scaled.append(cv2.resize(gray,(flow_width,flow_height),interpolation=cv2.INTER_AREA))
        cut_gray.append(cv2.resize(gray,(160,90),interpolation=cv2.INTER_AREA))
    cuts=[float(np.mean(cv2.absdiff(cut_gray[i],cut_gray[i+1])))>=35.0 for i in range(total)]
    def pair(i:int):
        return (
            i,
            farneback(scaled[i+1],scaled[i]).astype(np.float16),
            farneback(scaled[i],scaled[i+1]).astype(np.float16),
        )
    forward=[None]*total; backward=[None]*total; done=0
    if workers == 1:
        iterator=map(pair,range(total))
        pool=None
    else:
        # Disable OpenCV's own pool while we parallelize at the frame-pair level,
        # preventing nested thread oversubscription.
        old_threads=cv2.getNumThreads(); cv2.setNumThreads(1)
        pool=ThreadPoolExecutor(max_workers=workers)
        iterator=pool.map(pair,range(total))
    try:
        for i,fwd,bwd in iterator:
            forward[i]=fwd; backward[i]=bwd; done+=1
            if done%25==0 or done==total: progress("Optical flow",done,total,started,fps)
    finally:
        if pool is not None:
            pool.shutdown(wait=True); cv2.setNumThreads(old_threads)
    return forward,backward,cuts,time.perf_counter()-started

def warp(mask: np.ndarray, flow: np.ndarray) -> np.ndarray:
    full_height, full_width = mask.shape
    flow_height, flow_width = flow.shape[:2]
    working_mask = (
        cv2.resize(mask.astype(np.uint8), (flow_width, flow_height), interpolation=cv2.INTER_NEAREST)
        if (flow_width, flow_height) != (full_width, full_height)
        else mask.astype(np.uint8)
    )
    gx, gy = np.meshgrid(np.arange(flow_width, dtype=np.float32), np.arange(flow_height, dtype=np.float32))
    flow_x = flow[..., 0].astype(np.float32, copy=False)
    flow_y = flow[..., 1].astype(np.float32, copy=False)
    warped = cv2.remap(
        working_mask, gx + flow_x, gy + flow_y, cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    )
    warped = cv2.morphologyEx(
        warped, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
    )
    if (flow_width, flow_height) != (full_width, full_height):
        warped = cv2.resize(warped, (full_width, full_height), interpolation=cv2.INTER_NEAREST)
    return warped > 0

def propagate(keyframe: Keyframe, target: int, forward: list[np.ndarray], backward: list[np.ndarray],
              cuts: list[bool]) -> np.ndarray | None:
    mask = keyframe.mask.copy()
    initial = max(1, int(np.count_nonzero(mask)))
    if target > keyframe.local_index:
        for index in range(keyframe.local_index, target):
            if cuts[index]:
                return None
            mask = warp(mask, forward[index])
    elif target < keyframe.local_index:
        for index in range(keyframe.local_index - 1, target - 1, -1):
            if cuts[index]:
                return None
            mask = warp(mask, backward[index])
    area = int(np.count_nonzero(mask))
    return mask if area >= 100 and 0.30 <= area / initial <= 3.0 else None


def nearest(keyframes: list[Keyframe], index: int, max_distance: int) -> tuple[Keyframe | None, Keyframe | None]:
    before = [k for k in keyframes if k.local_index <= index and index - k.local_index <= max_distance]
    after = [k for k in keyframes if k.local_index >= index and k.local_index - index <= max_distance]
    return (max(before, key=lambda k: k.local_index) if before else None,
            min(after, key=lambda k: k.local_index) if after else None)


def torso_mask(height: int, width: int) -> np.ndarray:
    return box_mask(height, width, [width // 5, height // 4, width * 4 // 5, height * 4 // 5])


def build_spatial_tracks(
    keyframes: list[Keyframe],
    maximum_frame_gap: int = 12,
    minimum_iou: float = 0.10,
    maximum_center_distance: float = 220.0,
) -> list[list[Keyframe]]:
    tracks: list[list[Keyframe]] = []

    for keyframe in sorted(keyframes, key=lambda item: item.local_index):
        candidates: list[tuple[float, float, list[Keyframe]]] = []

        for track in tracks:
            previous = track[-1]
            frame_gap = keyframe.local_index - previous.local_index
            # Same-frame anatomy detections must never share one spatial track.
            # propagate_track_masks stores exact masks by frame index, so allowing
            # frame_gap == 0 would cause one simultaneous region to overwrite another.
            if frame_gap <= 0 or frame_gap > maximum_frame_gap:
                continue
            if previous.class_name != keyframe.class_name:
                continue

            overlap = box_iou(previous.box, keyframe.box)
            distance = box_center_distance(previous.box, keyframe.box)
            if overlap >= minimum_iou or distance <= maximum_center_distance:
                candidates.append((overlap, -distance, track))

        if candidates:
            _, _, best_track = max(
                candidates,
                key=lambda item: (item[0], item[1]),
            )
            best_track.append(keyframe)
        else:
            tracks.append([keyframe])

    return tracks


def mask_geometry(mask: np.ndarray) -> tuple[float, float, int]:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return 0.0, 0.0, 0
    return float(xs.mean()), float(ys.mean()), int(len(xs))


def mask_iou(first: np.ndarray, second: np.ndarray) -> float:
    intersection = int(np.count_nonzero(first & second))
    union = int(np.count_nonzero(first | second))
    return intersection / union if union else 0.0


def mask_transition_valid(
    previous: np.ndarray,
    candidate: np.ndarray,
    maximum_centroid_jump: float = 45.0,
    minimum_area_ratio: float = 0.55,
    maximum_area_ratio: float = 1.80,
    minimum_area_pixels: int = 100,
) -> bool:
    previous_x, previous_y, previous_area = mask_geometry(previous)
    candidate_x, candidate_y, candidate_area = mask_geometry(candidate)
    if previous_area < minimum_area_pixels or candidate_area < minimum_area_pixels:
        return False
    dx = candidate_x - previous_x
    dy = candidate_y - previous_y
    distance = (dx * dx + dy * dy) ** 0.5
    area_ratio = candidate_area / previous_area
    return (
        distance <= maximum_centroid_jump
        and minimum_area_ratio <= area_ratio <= maximum_area_ratio
    )


def propagate_track_masks(
    track: list[Keyframe],
    total: int,
    forward: list[np.ndarray],
    backward: list[np.ndarray],
    cuts: list[bool],
    height: int,
    width: int,
    max_distance: int,
    propagation_scale: float = 1.0,
) -> list[np.ndarray | None]:
    exact: dict[int, np.ndarray] = {}
    for keyframe in track:
        if keyframe.local_index in exact:
            raise RuntimeError(
                "Spatial track contains duplicate frame index "
                f"{keyframe.local_index}; simultaneous regions must be separate tracks"
            )
        exact[keyframe.local_index] = keyframe.mask

    forward_masks: list[np.ndarray | None] = [None] * total
    current_mask: np.ndarray | None = None
    last_seed = -10**9

    for index in range(total):
        seed = exact.get(index)
        if seed is not None:
            selected_seed = seed.copy()
            if (
                current_mask is not None
                and index > 0
                and not cuts[index - 1]
            ):
                predicted = warp(current_mask, forward[index - 1])
                if (
                    mask_transition_valid(current_mask, predicted, maximum_centroid_jump=max(2.0, 45.0 * propagation_scale), minimum_area_pixels=max(6, round(100 * propagation_scale * propagation_scale)))
                    and mask_iou(predicted, selected_seed) < 0.15
                ):
                    selected_seed = predicted
            current_mask = selected_seed
            last_seed = index
            forward_masks[index] = current_mask.copy()
            continue
        if (
            current_mask is not None
            and index - last_seed <= max_distance
            and index > 0
            and not cuts[index - 1]
        ):
            previous_mask = current_mask
            candidate_mask = warp(previous_mask, forward[index - 1])
            if mask_transition_valid(previous_mask, candidate_mask, maximum_centroid_jump=max(2.0, 45.0 * propagation_scale), minimum_area_pixels=max(6, round(100 * propagation_scale * propagation_scale))):
                current_mask = candidate_mask
                forward_masks[index] = current_mask.copy()
            else:
                current_mask = None
        else:
            current_mask = None

    backward_masks: list[np.ndarray | None] = [None] * total
    current_mask = None
    next_seed = 10**9

    for index in range(total - 1, -1, -1):
        seed = exact.get(index)
        if seed is not None:
            selected_seed = seed.copy()
            if (
                current_mask is not None
                and index < total - 1
                and not cuts[index]
            ):
                predicted = warp(current_mask, backward[index])
                if (
                    mask_transition_valid(current_mask, predicted, maximum_centroid_jump=max(2.0, 45.0 * propagation_scale), minimum_area_pixels=max(6, round(100 * propagation_scale * propagation_scale)))
                    and mask_iou(predicted, selected_seed) < 0.15
                ):
                    selected_seed = predicted
            current_mask = selected_seed
            next_seed = index
            backward_masks[index] = current_mask.copy()
            continue
        if (
            current_mask is not None
            and next_seed - index <= max_distance
            and index < total - 1
            and not cuts[index]
        ):
            previous_mask = current_mask
            candidate_mask = warp(previous_mask, backward[index])
            if mask_transition_valid(previous_mask, candidate_mask, maximum_centroid_jump=max(2.0, 45.0 * propagation_scale), minimum_area_pixels=max(6, round(100 * propagation_scale * propagation_scale))):
                current_mask = candidate_mask
                backward_masks[index] = current_mask.copy()
            else:
                current_mask = None
        else:
            current_mask = None

    result: list[np.ndarray | None] = [None] * total
    for index in range(total):
        masks = [
            mask
            for mask in (forward_masks[index], backward_masks[index])
            if mask is not None
        ]
        if not masks:
            continue
        combined = np.zeros((height, width), dtype=np.bool_)
        for mask in masks:
            combined |= mask
        result[index] = combined

    return result


def render(
    frames: list[np.ndarray],
    fps: float,
    keyframes: list[Keyframe],
    forward: list[np.ndarray],
    backward: list[np.ndarray],
    cuts: list[bool],
    silent: Path,
    width: int,
    height: int,
    max_flow_seconds: float,
    nipple_max_flow_seconds: float | None,
    dilation: int,
    blur_kernel: int,
    feather: int,
    failsafe_start: float,
    device: torch.device,
) -> tuple[int, int, int, int, int, float]:
    writer = cv2.VideoWriter(
        str(silent), cv2.VideoWriter_fourcc(*"MJPG"), fps, (width, height)
    )
    if not writer.isOpened():
        raise RuntimeError("Could not create intermediate video")

    max_distance = round(max_flow_seconds * fps)
    total = len(frames)
    started = time.perf_counter()
    blurred = forward_uses = backward_uses = failsafe = 0

    spatial_tracks = build_spatial_tracks(keyframes)
    propagated_tracks = []
    nipple_max_distance = (
        round(nipple_max_flow_seconds * fps)
        if nipple_max_flow_seconds is not None
        else max_distance
    )
    for track in spatial_tracks:
        track_max_distance = (
            nipple_max_distance
            if track and track[0].class_name == "NIPPLE_EXPOSED"
            else max_distance
        )
        propagated_tracks.append(
            propagate_track_masks(
                track=track,
                total=total,
                forward=forward,
                backward=backward,
                cuts=cuts,
                height=height,
                width=width,
                max_distance=track_max_distance,
            )
        )

    print(
        f"Spatial mask tracks: {len(spatial_tracks)} "
        f"from {len(keyframes)} retained keyframes",
        flush=True,
    )

    try:
        for index, frame in enumerate(frames):
            masks = [
                track_masks[index]
                for track_masks in propagated_tracks
                if track_masks[index] is not None
            ]

            if (
                failsafe_start >= 0.0
                and index / fps >= failsafe_start
                and not masks
            ):
                masks.append(torso_mask(height, width))
                failsafe += 1

            output = frame
            if masks:
                combined = np.zeros((height, width), dtype=np.bool_)
                for mask in masks:
                    combined |= mask
                combined = cv2.morphologyEx(
                    combined.astype(np.uint8),
                    cv2.MORPH_CLOSE,
                    _STRUCTURING_ELEMENT_7,
                ) > 0
                output = gpu_blur_frame(
                    frame, combined, blur_kernel, feather, dilation, device
                )
                blurred += 1

            writer.write(output)

            done = index + 1
            if done % 25 == 0 or done == total:
                progress("Render", done, total, started, fps)
    finally:
        # Sink lifetime is owned by main so FFmpeg stderr/return code can be checked.
        pass

    return total, blurred, forward_uses, backward_uses, failsafe, time.perf_counter() - started

def run_command(command: list[str], description: str) -> subprocess.CompletedProcess:
    result = subprocess.run(command, check=False, capture_output=True, text=True, timeout=600)
    if result.returncode != 0:
        raise RuntimeError(f"{description} failed:\n{result.stderr}")
    return result


def validate_media(ffprobe: str, path: Path) -> dict[str, Any]:
    probe = run_command([
        ffprobe, "-v", "error", "-print_format", "json", "-show_streams",
        "-show_format", str(path),
    ], "ffprobe")
    payload = json.loads(probe.stdout)
    streams = payload.get("streams", [])
    if not any(stream.get("codec_type") == "video" for stream in streams):
        raise RuntimeError(f"Validated media has no video stream: {path}")
    if path.stat().st_size <= 0:
        raise RuntimeError(f"Validated media is empty: {path}")
    return payload


def nvenc_video_args(video_bitrate: int | None) -> list[str]:
    """HEVC NVENC settings: bitrate-matched when a target is given, else the legacy CQ 20."""
    if video_bitrate and video_bitrate > 0:
        return [
            "-c:v", "hevc_nvenc", "-preset", "p6", "-tune", "hq",
            "-rc", "vbr", "-multipass", "fullres",
            "-b:v", str(int(video_bitrate)), "-maxrate", str(int(video_bitrate * 1.5)),
            "-bufsize", str(int(video_bitrate * 2)),
        ]
    return ["-c:v", "hevc_nvenc", "-preset", "p6", "-cq", "20"]


def open_rawvideo_encoder(source: Path, output: Path, start: float, end: float, fps: float, width: int, height: int, video_bitrate: int | None = None, writer_pixel_format: str = "bgr24"):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg must be on PATH")
    if writer_pixel_format not in {"bgr24", "nv12"}:
        raise ValueError(f"Unsupported writer pixel format: {writer_pixel_format}")
    if writer_pixel_format == "nv12" and (width % 2 or height % 2):
        raise ValueError("NV12 writer requires even frame dimensions")
    output.parent.mkdir(parents=True, exist_ok=True)
    video_only = output.with_name(output.name + ".video-only.partial.mkv")
    video_only.unlink(missing_ok=True)
    command = [
        ffmpeg, "-hide_banner", "-loglevel", "warning", "-y",
        "-f", "rawvideo", "-pix_fmt", writer_pixel_format, "-s:v", f"{width}x{height}",
        "-r", f"{fps:.12f}", "-i", "pipe:0",
        "-map", "0:v:0", "-an",
        *nvenc_video_args(video_bitrate), "-pix_fmt", "yuv420p",
        str(video_only),
    ]
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    if process.stdin is None:
        raise RuntimeError("Could not open FFmpeg rawvideo stdin")
    return process, video_only

def finish_rawvideo_encoder(
    process, video_only: Path, output: Path, source: Path, start: float, end: float,
    video_only_output: bool = False,
) -> tuple[dict[str, Any], float]:
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        raise RuntimeError("ffmpeg and ffprobe must be on PATH")
    started = time.perf_counter()
    if process.stdin is not None and not process.stdin.closed:
        process.stdin.close()
    stderr_bytes = process.stderr.read() if process.stderr is not None else b""
    returncode = process.wait(timeout=120)
    stderr = stderr_bytes.decode("utf-8", errors="replace")
    if returncode != 0:
        raise RuntimeError(
            f"Video-only FFmpeg encoder failed with exit code {returncode}: "
            f"{stderr[-2000:]}"
        )
    if not video_only.is_file() or video_only.stat().st_size <= 0:
        raise RuntimeError(f"Video-only output missing or empty: {video_only}")
    validate_media(ffprobe, video_only)

    if video_only_output:
        # Candidate segments are video-only. The orchestrator copies the original
        # audio/subtitles once during final movie assembly. Avoiding a redundant
        # per-segment audio remux also removes the corrupt Matroska failure mode.
        output.unlink(missing_ok=True)
        video_only.replace(output)
        probe = validate_media(ffprobe, output)
        return probe, time.perf_counter() - started

    duration = end - start
    final_partial = output.with_name(output.name + ".partial.mkv")
    last_error: Exception | None = None
    probe: dict[str, Any] | None = None
    for attempt in range(1, 3):
        final_partial.unlink(missing_ok=True)
        try:
            run_command([
                ffmpeg, "-hide_banner", "-loglevel", "warning", "-y",
                "-i", str(video_only),
                "-ss", f"{start:.6f}", "-t", f"{duration:.6f}", "-i", str(source),
                "-map", "0:v:0", "-map", "1:a:0?",
                "-map_metadata", "-1", "-map_chapters", "-1",
                "-c:v", "copy", "-c:a", "copy", "-shortest", str(final_partial),
            ], f"Video/audio stream-copy remux attempt {attempt}")
            probe = validate_media(ffprobe, final_partial)
            break
        except Exception as error:
            last_error = error
            final_partial.unlink(missing_ok=True)
            if attempt < 2:
                print(
                    "Segment remux validation failed; retrying with a fresh partial: "
                    f"{error}",
                    flush=True,
                )
    if probe is None:
        raise RuntimeError(f"Atomic segment remux failed after 2 attempts: {last_error}")
    output.unlink(missing_ok=True)
    final_partial.replace(output)
    video_only.unlink(missing_ok=True)
    return probe, time.perf_counter() - started

def mux(source: Path, silent: Path, output: Path, start: float, end: float, video_bitrate: int | None = None) -> tuple[dict[str, Any], float]:
    """Encode processed video once while stream-copying the original audio segment.

    The previous path first transcoded source audio to temporary AAC and then muxed it.
    For this benchmark source, audio can be trimmed by input seeking and copied directly,
    eliminating the redundant audio encode and temporary-file pass.
    """
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        raise RuntimeError("ffmpeg and ffprobe must be on PATH")
    duration = end - start
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_name(output.name + ".partial.mkv")
    started = time.perf_counter()
    last_error: Exception | None = None
    for attempt in range(1, 3):
        partial.unlink(missing_ok=True)
        try:
            run_command([
                ffmpeg, "-hide_banner", "-loglevel", "warning", "-y",
                "-i", str(silent),
                "-ss", f"{start:.6f}", "-t", f"{duration:.6f}", "-i", str(source),
                "-map", "0:v:0", "-map", "1:a:0?",
                "-map_metadata", "-1", "-map_chapters", "-1",
                *nvenc_video_args(video_bitrate),
                "-pix_fmt", "yuv420p",
                "-c:a", "copy", "-shortest", str(partial),
            ], f"Direct audio-copy NVENC output attempt {attempt}")
            probe = validate_media(ffprobe, partial)
            output.unlink(missing_ok=True)
            partial.replace(output)
            return probe, time.perf_counter() - started
        except Exception as error:
            last_error = error
            partial.unlink(missing_ok=True)
            if attempt < 2:
                print(f"Direct audio-copy mux validation failed on attempt {attempt}; retrying once: {error}", flush=True)
    raise RuntimeError(f"Direct audio-copy atomic mux failed after 2 attempts: {last_error}")

def create_keyframes_from_source(
    source: Path, detections: list[Detection], start_frame: int, end_frame: int,
    model_name: str, width: int, height: int, prompt_shrink: float,
    multi_box_per_frame: bool = True,
) -> tuple[list[Keyframe], int, float]:
    """Create SAM anchors sequentially, batching same-frame prompts when supported."""
    model = SAM(model_name)
    wanted: dict[int, list[Detection]] = {}
    for detection in detections:
        wanted.setdefault(detection.frame_number, []).append(detection)
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open {source}")
    capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    keyframes: list[Keyframe] = []
    failures = processed = 0
    total = len(detections)
    started = time.perf_counter()
    try:
        for absolute_frame in range(start_frame, end_frame + 1):
            ok, frame = capture.read()
            if not ok: break
            frame_detections = wanted.get(absolute_frame, [])
            if not frame_detections: continue
            prepared=[]
            for detection in frame_detections:
                box=clamp_box(detection.box,width,height)
                if detection.class_name in {"ANUS_EXPOSED","BUTTOCKS_EXPOSED"}: box=expand_box_fraction(box,0.15,width,height)
                prompt=clamp_box(shrink_box(box,prompt_shrink),width,height)
                prepared.append((detection,box,prompt))
            batch_masks=None
            if multi_box_per_frame and len(prepared)>1:
                try:
                    results=model.predict(source=frame,bboxes=[x[2] for x in prepared],device=0,verbose=False,save=False)
                    if results and results[0].masks is not None and len(results[0].masks.data)>=len(prepared):
                        batch_masks=[m.detach().float().cpu().numpy()>0.5 for m in results[0].masks.data[:len(prepared)]]
                except Exception:
                    batch_masks=None
            for idx,(detection,box,prompt) in enumerate(prepared):
                try:
                    if batch_masks is not None:
                        mask=batch_masks[idx]
                    else:
                        results=model.predict(source=frame,bboxes=[prompt],device=0,verbose=False,save=False)
                        mask=select_mask(results)
                    if not valid_mask(mask,prompt): raise ValueError("SAM geometry rejected")
                except Exception:
                    failures+=1; expanded=clamp_box([box[0]-12,box[1]-12,box[2]+12,box[3]+12],width,height); mask=box_mask(height,width,expanded)
                keyframes.append(Keyframe(absolute_frame-start_frame,detection.confidence,box,mask,detection.class_name)); processed+=1
                if processed%10==0 or processed==total: progress("SAM keyframes",processed,total,started)
    finally:
        capture.release()
    return keyframes, failures, time.perf_counter()-started

def render_chunked(
    source: Path, start_frame: int, end_frame: int, fps: float,
    detections: list[Detection], frame_sink: Any, width: int, height: int,
    flow_scale: float, flow_workers: int, chunk_seconds: float, overlap_seconds: float,
    max_flow_seconds: float, nipple_max_flow_seconds: float | None,
    dilation: int, blur_kernel: int, feather: int, failsafe_start: float,
    device: torch.device, model_name: str, prompt_shrink: float,
    memory_ceiling_gb: float,
    writer_pixel_format: str = "bgr24",
    pipeline_config: PipelineConfig = PipelineConfig(),
    flow_prune_empty_chunks: bool = False,
    adaptive_cuda_cache: bool = False,
    cuda_cache_threshold_gb: float = 8.0,
):
    """Bound RAM by decoding, flowing, rendering, and releasing one chunk at a time."""
    total = end_frame - start_frame + 1
    chunk_frames = max(2, round(chunk_seconds * fps))
    overlap_frames = max(1, round(overlap_seconds * fps))
    writer = frame_sink
    written = blurred = failsafe = 0
    total_keyframes = keyframe_failures = total_tracks = 0
    sam_keyframes_seconds = 0.0
    flow_seconds = render_seconds = 0.0
    chunk_decode_seconds = propagation_seconds = chunk_cleanup_seconds = 0.0
    mask_upscale_combine_seconds = morphology_seconds = gpu_blur_seconds = writer_seconds = 0.0
    chunk_count = 0
    prefetch_chunks_submitted = prefetch_chunks_completed = 0
    prefetch_wait_seconds = prefetch_decode_seconds = 0.0
    maximum_prefetched_frames = 0
    pipeline_chunk_metrics: list[dict[str, Any]] = []
    prefetch_pool: ThreadPoolExecutor | None = None
    prefetched = None
    prefetched_key: tuple[int, int] | None = None
    if pipeline_config.prefetch_enabled:
        prefetch_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="movie-decode-prefetch")
    try:
        for core_start in range(0, total, chunk_frames):
            core_end = min(total, core_start + chunk_frames)
            ext_start = max(0, core_start - overlap_frames)
            ext_end = min(total, core_end + overlap_frames)
            _decode_t = time.perf_counter()
            wanted_key = (start_frame + ext_start, start_frame + ext_end - 1)
            decode_mode = "sequential"
            prefetch_wait = 0.0
            if pipeline_config.prefetch_enabled and prefetched is not None and prefetched_key == wanted_key:
                wait_started = time.perf_counter()
                frames, _, _, _ = prefetched.result()
                prefetch_wait = time.perf_counter() - wait_started
                prefetch_wait_seconds += prefetch_wait
                prefetch_chunks_completed += 1
                decode_mode = "prefetched"
                prefetched = None
                prefetched_key = None
            else:
                frames, _, _, _ = load_frames(source, *wanted_key)
            decode_elapsed = time.perf_counter() - _decode_t
            chunk_decode_seconds += decode_elapsed
            if decode_mode == "prefetched":
                prefetch_decode_seconds += decode_elapsed
            if pipeline_config.prefetch_enabled and prefetch_pool is not None:
                next_core_start = core_start + chunk_frames
                if next_core_start < total:
                    try:
                        import psutil  # type: ignore
                        available_gb = psutil.virtual_memory().available / 1024**3
                        if available_gb < pipeline_config.minimum_available_ram_gb:
                            raise RuntimeError(f"Insufficient RAM for decode prefetch: {available_gb:.2f} GiB available")
                    except ImportError:
                        pass
                    next_core_end = min(total, next_core_start + chunk_frames)
                    next_ext_start = max(0, next_core_start - overlap_frames)
                    next_ext_end = min(total, next_core_end + overlap_frames)
                    if prefetched is not None:
                        raise RuntimeError("Prefetch depth violation")
                    prefetched_key = (start_frame + next_ext_start, start_frame + next_ext_end - 1)
                    prefetched = prefetch_pool.submit(load_frames, source, *prefetched_key)
                    prefetch_chunks_submitted += 1
            if not frames:
                raise RuntimeError(f"Could not decode chunk beginning at scene frame {core_start}")
            maximum_prefetched_frames = max(maximum_prefetched_frames, len(frames))
            # Clamp the final chunk to what the decoder actually returned. The
            # requested scene end can round one frame beyond physical EOF.
            actual_ext_end = ext_start + len(frames)
            actual_core_end = min(core_end, actual_ext_end)
            if actual_core_end <= core_start:
                break
            try:
                import psutil  # type: ignore
                used_gb = (psutil.virtual_memory().total - psutil.virtual_memory().available) / (1024 ** 3)
                if used_gb >= memory_ceiling_gb:
                    raise RuntimeError(
                        f"Renderer memory ceiling reached before chunk {chunk_count + 1}: "
                        f"system used={used_gb:.2f} GB; prior segment checkpoints remain safe"
                    )
            except ImportError:
                pass
            absolute_ext_start = start_frame + ext_start
            absolute_ext_end = start_frame + actual_ext_end - 1
            chunk_detections = [d for d in detections if absolute_ext_start <= d.frame_number <= absolute_ext_end]
            keyframes, chunk_failures, chunk_sam_seconds = create_keyframes(
                frames, chunk_detections, absolute_ext_start, model_name, width, height, prompt_shrink
            )
            total_keyframes += len(keyframes)
            keyframe_failures += chunk_failures
            sam_keyframes_seconds += chunk_sam_seconds
            tracks = build_spatial_tracks(keyframes)
            total_tracks += len(tracks)
            print(f"Chunk {chunk_count + 1} SAM: {len(keyframes)} keyframes, {len(tracks)} tracks", flush=True)
            if flow_prune_empty_chunks and not chunk_detections:
                forward, backward, cuts = [], [], [False] * max(0, len(frames) - 1)
                chunk_flow_seconds = 0.0
                print(f"Chunk {chunk_count + 1}: no detections; optical flow pruned", flush=True)
            else:
                forward, backward, cuts, chunk_flow_seconds = precompute_flows(frames, fps, flow_scale, flow_workers)
            flow_seconds += chunk_flow_seconds
            _prop_t = time.perf_counter()
            propagated_tracks: list[list[np.ndarray | None]] = []
            normal_distance = round(max_flow_seconds * fps)
            nipple_distance = round((nipple_max_flow_seconds if nipple_max_flow_seconds is not None else max_flow_seconds) * fps)
            for track in tracks:
                flow_height, flow_width = forward[0].shape[:2] if forward else (
                    max(1, round(height * flow_scale)), max(1, round(width * flow_scale))
                )
                local_track = [
                    Keyframe(
                        k.local_index, k.confidence, k.box,
                        cv2.resize(k.mask.astype(np.uint8), (flow_width, flow_height), interpolation=cv2.INTER_NEAREST) > 0,
                        k.class_name,
                    )
                    for k in track
                ]
                if not local_track:
                    continue
                distance = nipple_distance if local_track[0].class_name == "NIPPLE_EXPOSED" else normal_distance
                propagated_tracks.append(propagate_track_masks(
                    local_track, len(frames), forward, backward, cuts,
                    flow_height, flow_width, distance,
                    propagation_scale=flow_scale,
                ))
            propagation_seconds += time.perf_counter() - _prop_t
            render_started = time.perf_counter()
            for global_index in range(core_start, actual_core_end):
                local_index = global_index - ext_start
                frame = frames[local_index]
                _mask_t = time.perf_counter()
                masks = [
                    cv2.resize(
                        track_masks[local_index].astype(np.uint8),
                        (width, height),
                        interpolation=cv2.INTER_NEAREST,
                    ) > 0
                    for track_masks in propagated_tracks
                    if track_masks[local_index] is not None
                ]
                if failsafe_start >= 0.0 and global_index / fps >= failsafe_start and not masks:
                    masks.append(torso_mask(height, width)); failsafe += 1
                combined = None
                if masks:
                    combined = np.zeros((height, width), dtype=np.bool_)
                    for mask in masks:
                        combined |= mask
                mask_upscale_combine_seconds += time.perf_counter() - _mask_t
                output = frame
                if combined is not None:
                    _morph_t = time.perf_counter()
                    combined = cv2.morphologyEx(combined.astype(np.uint8), cv2.MORPH_CLOSE, _STRUCTURING_ELEMENT_7) > 0
                    morphology_seconds += time.perf_counter() - _morph_t
                    _blur_t = time.perf_counter()
                    output = gpu_blur_frame(frame, combined, blur_kernel, feather, dilation, device)
                    gpu_blur_seconds += time.perf_counter() - _blur_t
                    blurred += 1
                _write_t = time.perf_counter()
                if writer_pixel_format == "nv12":
                    i420 = cv2.cvtColor(np.ascontiguousarray(output), cv2.COLOR_BGR2YUV_I420).reshape(-1)
                    y_size = width * height
                    quarter = y_size // 4
                    nv12 = np.empty(y_size + 2 * quarter, dtype=np.uint8)
                    nv12[:y_size] = i420[:y_size]
                    nv12[y_size::2] = i420[y_size:y_size + quarter]
                    nv12[y_size + 1::2] = i420[y_size + quarter:y_size + 2 * quarter]
                    writer.write(nv12.tobytes())
                else:
                    writer.write(np.ascontiguousarray(output).tobytes())
                written += 1
                writer_seconds += time.perf_counter() - _write_t
            render_seconds += time.perf_counter() - render_started
            chunk_count += 1
            pipeline_chunk_metrics.append({"sequence": chunk_count - 1, "decode_mode": decode_mode, "decode_seconds": decode_elapsed, "prefetch_wait_seconds": prefetch_wait, "frames": len(frames), "first_frame": wanted_key[0], "last_frame": wanted_key[1]})
            print(
                f"Chunk {chunk_count}: core {core_start}:{core_end} | "
                f"extended {ext_start}:{ext_end} | written {written}/{total}",
                flush=True,
            )
            _cleanup_t = time.perf_counter()
            del frames, forward, backward, cuts, propagated_tracks, tracks, keyframes, chunk_detections
            gc.collect()
            torch.cuda.synchronize()
            if not adaptive_cuda_cache or torch.cuda.memory_reserved() / 1024**3 >= cuda_cache_threshold_gb:
                torch.cuda.empty_cache()
            chunk_cleanup_seconds += time.perf_counter() - _cleanup_t
    finally:
        if prefetched is not None:
            prefetched.cancel()
        if prefetch_pool is not None:
            prefetch_pool.shutdown(wait=True, cancel_futures=True)
        # OpenCV VideoWriter has release(); an FFmpeg stdin BufferedWriter does not.
        # Raw-pipe finalization is owned by finish_rawvideo_encoder().
        release = getattr(writer, "release", None)
        if callable(release):
            release()
    return (written, blurred, 0, 0, failsafe, render_seconds, flow_seconds, chunk_count,
            sam_keyframes_seconds, total_keyframes, keyframe_failures, total_tracks,
            chunk_decode_seconds, propagation_seconds, chunk_cleanup_seconds,
            mask_upscale_combine_seconds, morphology_seconds, gpu_blur_seconds, writer_seconds,
            {"prefetch_chunks_submitted": prefetch_chunks_submitted, "prefetch_chunks_completed": prefetch_chunks_completed, "prefetch_wait_seconds": prefetch_wait_seconds, "prefetch_decode_seconds": prefetch_decode_seconds, "maximum_prefetched_frames": maximum_prefetched_frames, "chunks": pipeline_chunk_metrics})

def main() -> None:
    parser = argparse.ArgumentParser(description="GPU render + Sequential propagation + GPU render + ROI + half-resolution-flow renderer with FPS metrics.")
    parser.add_argument("source_video", type=Path)
    parser.add_argument("--detections", type=Path, default=Path("erax-lowlight-results.json"))
    parser.add_argument("--movie-offset", type=float, default=170.0)
    parser.add_argument("--scene-start", type=float, default=8.0)
    parser.add_argument("--scene-end", type=float, default=38.0)
    parser.add_argument(
        "--manual-overrides",
        type=Path,
        default=None,
        help=(
            "Optional JSON containing narrow manual spatial keyframes "
            "for known detector blind spots."
        ),
    )
    parser.add_argument("--model", default="sam2.1_t.pt")
    parser.add_argument("--sam-multi-box-per-frame", action=argparse.BooleanOptionalAction, default=True, help="Batch all retained SAM box prompts that occur on the same source frame into one model call.")
    parser.add_argument("--minimum-keyframe-confidence", type=float, default=0.12)
    parser.add_argument("--keyframe-min-gap", type=int, default=6)
    parser.add_argument("--keyframe-movement-pixels", type=float, default=48.0)
    parser.add_argument("--keyframe-confidence-gain", type=float, default=0.08)
    parser.add_argument("--keyframe-match-iou", type=float, default=0.20)
    parser.add_argument("--prompt-shrink", type=float, default=0.05)
    parser.add_argument(
        "--max-flow-seconds",
        type=float,
        default=0.5,
        help=(
            "Maximum propagation distance from an exact SAM keyframe. "
            "Short-propagation test profile defaults to 0.5 seconds."
        ),
    )
    parser.add_argument(
        "--nipple-max-flow-seconds",
        type=float,
        default=None,
        help=(
            "Optional scene-cut-bounded propagation distance for NIPPLE_EXPOSED "
            "tracks only. Defaults to --max-flow-seconds when omitted."
        ),
    )
    parser.add_argument("--flow-scale", type=float, default=0.25)
    parser.add_argument("--flow-workers", type=int, default=12, help="Parallel Farneback frame-pair workers. Start with 4; 1 preserves serial behavior.")
    parser.add_argument("--flow-chunk-seconds", type=float, default=10.0)
    parser.add_argument(
        "--flow-overlap-seconds", type=float, default=None,
        help="Chunk overlap; defaults to the largest configured propagation distance.",
    )
    parser.add_argument("--safety-dilation", type=int, default=18)
    parser.add_argument("--blur-kernel", type=int, default=401)
    parser.add_argument("--feather", type=int, default=12)
    parser.add_argument(
        "--late-failsafe-start",
        type=float,
        default=-1.0,
        help=(
            "Enable broad torso fallback at this scene-relative second. "
            "Disabled by default; pass a non-negative value explicitly."
        ),
    )
    parser.add_argument("--render-memory-ceiling-gb", type=float, default=18.0,
                        help="Abort before another chunk when total system RAM in use exceeds this value.")
    parser.add_argument("--video-bitrate", type=int, default=0,
                        help="Target video bitrate in bits/s (match the source movie). 0 = legacy constant quality (CQ 20).")
    parser.add_argument(
        "--writer-pixel-format",
        choices=("bgr24", "nv12"),
        default="bgr24",
        help="Experimental writer transport. Default bgr24 preserves production behavior; nv12 enables the candidate path.",
    )
    parser.add_argument("--pipeline-overlap-mode", choices=("sequential", "decode-prefetch"), default=None,
                        help="sequential preserves production; decode-prefetch overlaps next-chunk decode. CLI overrides MCF_PIPELINE_OVERLAP_MODE.")
    parser.add_argument("--pipeline-prefetch-workers", type=int, default=1)
    parser.add_argument("--pipeline-prefetch-depth", type=int, default=1)
    parser.add_argument("--pipeline-minimum-available-ram-gb", type=float, default=8.0)
    parser.add_argument("--video-only-output", action="store_true", help="Finalize a validated video-only candidate segment; final orchestrator assembly supplies source audio/subtitles.")
    parser.add_argument("--vnext-profile", choices=("production", "prefetch", "prefetch-flow-prune", "prefetch-flow-prune-adaptive-cache"), default="production")
    parser.add_argument("--flow-prune-empty-chunks", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--adaptive-cuda-cache", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--cuda-cache-threshold-gb", type=float, default=8.0)
    parser.add_argument("--output", type=Path,
                        default=Path("reports/lowlight-scene/erax-production-thinned-401-d18.mkv"))
    parser.add_argument("--report", type=Path,
                        default=Path("reports/lowlight-scene/erax-production-thinned-401-d18-report.json"))
    args = parser.parse_args()
    pipeline_overlap_mode = args.pipeline_overlap_mode or os.getenv("MCF_PIPELINE_OVERLAP_MODE", "sequential").strip().lower()
    if pipeline_overlap_mode not in {"sequential", "decode-prefetch"}:
        raise ValueError(f"Invalid pipeline overlap mode: {pipeline_overlap_mode}")
    if args.pipeline_prefetch_workers != 1 or args.pipeline_prefetch_depth != 1:
        raise ValueError("Production supports exactly one prefetch worker and depth one")
    if args.pipeline_minimum_available_ram_gb <= 0:
        raise ValueError("Minimum available RAM must be positive")
    pipeline_config = PipelineConfig(pipeline_overlap_mode, args.pipeline_prefetch_workers, args.pipeline_prefetch_depth, args.pipeline_minimum_available_ram_gb)
    if args.vnext_profile != "production":
        pipeline_config = PipelineConfig("decode-prefetch", 1, 1, args.pipeline_minimum_available_ram_gb)
    flow_prune_empty_chunks = args.flow_prune_empty_chunks or args.vnext_profile in {"prefetch-flow-prune", "prefetch-flow-prune-adaptive-cache"}
    adaptive_cuda_cache = args.adaptive_cuda_cache or args.vnext_profile == "prefetch-flow-prune-adaptive-cache"
    if args.cuda_cache_threshold_gb <= 0: raise ValueError("--cuda-cache-threshold-gb must be positive")

    if args.max_flow_seconds < 0:
        raise ValueError("--max-flow-seconds must be non-negative")
    if args.nipple_max_flow_seconds is not None and args.nipple_max_flow_seconds < 0:
        raise ValueError("--nipple-max-flow-seconds must be non-negative")
    if args.flow_workers < 1:
        raise ValueError("--flow-workers must be at least 1")
    if args.flow_chunk_seconds <= 0:
        raise ValueError("--flow-chunk-seconds must be greater than zero")
    if args.flow_overlap_seconds is not None and args.flow_overlap_seconds < 0:
        raise ValueError("--flow-overlap-seconds must be non-negative")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    device = torch.device("cuda:0")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    overall_started = time.perf_counter()
    _setup_t = time.perf_counter()
    capture = cv2.VideoCapture(str(args.source_video))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open {args.source_video}")
    fps = capture.get(cv2.CAP_PROP_FPS)
    capture.release()
    start_frame = round(args.scene_start * fps)
    end_frame = round(args.scene_end * fps)
    probe_capture = cv2.VideoCapture(str(args.source_video))
    width = int(probe_capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(probe_capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    probe_capture.release()
    total_scene_frames = end_frame - start_frame + 1
    setup_seconds = time.perf_counter() - _setup_t
    _det_t = time.perf_counter()
    raw_detections = load_detections(
        load_json(args.detections), start_frame, end_frame,
        args.minimum_keyframe_confidence,
    )
    manual_overrides = load_manual_overrides(
        args.manual_overrides,
        fps,
        start_frame,
        end_frame,
    )
    raw_detections.extend(manual_overrides)
    raw_detections.sort(key=lambda item: (item.frame_number, -item.confidence))
    raw_detection_count_before_consolidation = len(raw_detections)
    raw_detections, same_frame_nipple_duplicates_removed = (
        consolidate_same_frame_nipples(raw_detections)
    )

    detections = thin_detections(
        raw_detections,
        args.keyframe_min_gap,
        args.keyframe_movement_pixels,
        args.keyframe_confidence_gain,
        args.keyframe_match_iou,
    )
    detection_seconds = time.perf_counter() - _det_t

    print("EraX production GPU renderer - flow050 + anchor stabilization")
    print("=" * 78)
    print(f"Pipeline overlap:       {pipeline_config.overlap_mode}")
    print(f"vNext profile:          {args.vnext_profile}")
    print(
        f"Frames: {total_scene_frames} | Source FPS: {fps:.2f} | "
        f"Raw keyframes: {len(raw_detections)} | Retained: {len(detections)} | "
        f"Removed: {len(raw_detections) - len(detections)}"
    )
    failures = 0
    keyframe_seconds = 0.0
    keyframe_count = 0
    print(f"Optical-flow scale:      {args.flow_scale:.2f} ({round(width * args.flow_scale)}x{round(height * args.flow_scale)})")
    overlap_seconds = (
        args.flow_overlap_seconds
        if args.flow_overlap_seconds is not None
        else max(args.max_flow_seconds, args.nipple_max_flow_seconds or args.max_flow_seconds)
    )
    encoder_started = time.perf_counter()
    encoder, partial_output = open_rawvideo_encoder(
        args.source_video, args.output, args.scene_start, args.scene_end, fps, width, height,
        video_bitrate=args.video_bitrate or None,
        writer_pixel_format=args.writer_pixel_format,
    )
    try:
        (written, blurred, forward_uses, backward_uses, failsafe,
         render_seconds, flow_seconds, flow_chunk_count, keyframe_seconds, keyframe_count, failures, total_tracks,
         chunk_decode_seconds, propagation_seconds, chunk_cleanup_seconds,
         mask_upscale_combine_seconds, morphology_seconds, gpu_blur_seconds, writer_seconds,
         pipeline_runtime) = render_chunked(
            args.source_video, start_frame, end_frame, fps, detections, encoder.stdin, width, height,
            args.flow_scale, args.flow_workers, args.flow_chunk_seconds, overlap_seconds,
            args.max_flow_seconds, args.nipple_max_flow_seconds,
            args.safety_dilation, args.blur_kernel, args.feather,
            args.late_failsafe_start, device, args.model, args.prompt_shrink,
            args.render_memory_ceiling_gb,
            args.writer_pixel_format,
            pipeline_config,
            flow_prune_empty_chunks, adaptive_cuda_cache, args.cuda_cache_threshold_gb,
        )
        probe, finalize_seconds = finish_rawvideo_encoder(encoder, partial_output, args.output, args.source_video, args.scene_start, args.scene_end, video_only_output=args.video_only_output)
    except Exception:
        try:
            if encoder.stdin and not encoder.stdin.closed: encoder.stdin.close()
        except Exception:
            pass
        encoder.kill()
        try:
            encoder.wait(timeout=5)
        except Exception:
            pass
        try:
            partial_output.unlink(missing_ok=True)
        except PermissionError:
            # Windows can briefly retain the FFmpeg output handle after termination.
            pass
        raise
    mux_seconds = time.perf_counter() - encoder_started

    total_seconds = time.perf_counter() - overall_started
    processing_fps = written / total_seconds
    realtime = processing_fps / fps
    timings = Timings(keyframe_seconds, flow_seconds, render_seconds, mux_seconds, total_seconds)
    accounted_seconds = setup_seconds + detection_seconds + keyframe_seconds + chunk_decode_seconds + flow_seconds + propagation_seconds + render_seconds + chunk_cleanup_seconds + mux_seconds
    detailed_timings = {
        "setup_probe_seconds": setup_seconds,
        "detection_load_filter_thin_seconds": detection_seconds,
        "sam_keyframes_seconds": keyframe_seconds,
        "chunk_video_decode_seconds": chunk_decode_seconds,
        "optical_flow_total_seconds": flow_seconds,
        "track_mask_propagation_seconds": propagation_seconds,
        "render_write_seconds": render_seconds,
        "render_mask_upscale_combine_seconds": mask_upscale_combine_seconds,
        "render_morphology_seconds": morphology_seconds,
        "render_gpu_blur_composite_seconds": gpu_blur_seconds,
        "render_intermediate_writer_seconds": writer_seconds,
        "render_other_seconds": max(0.0, render_seconds - mask_upscale_combine_seconds - morphology_seconds - gpu_blur_seconds - writer_seconds),
        "chunk_cleanup_seconds": chunk_cleanup_seconds,
        "rawvideo_encode_mux_total_seconds": mux_seconds,
        "rawvideo_finalize_validate_seconds": finalize_seconds,
        "accounted_seconds": accounted_seconds,
        "residual_unaccounted_seconds": max(0.0, total_seconds - accounted_seconds),
    }
    payload = {
        "source_fps": fps,
        "production_profile": "erax_sam_chunklocal_boundedmemory_parallelflow_v1",
        "supported_spatial_classes": [
            "NIPPLE_EXPOSED",
            "MALE_GENITALIA_EXPOSED",
            "FEMALE_GENITALIA_EXPOSED",
            "ANUS_EXPOSED",
            "BUTTOCKS_EXPOSED",
        ],
        "temporal_smoothing_frames": 0,
        "sam_multi_box_per_frame": args.sam_multi_box_per_frame,
        "same_frame_nipple_consolidation": {
            "enabled": True,
            "input_detections": raw_detection_count_before_consolidation,
            "duplicates_removed": same_frame_nipple_duplicates_removed,
            "minimum_iou": None,
            "maximum_center_distance_pixels": 60.0,
            "minimum_size_similarity": 0.70,
            "representative": "highest_confidence",
        },
        "keyframe_thinning": {
            "raw_detections": len(raw_detections),
            "retained_detections": len(detections),
            "removed_detections": len(raw_detections) - len(detections),
            "minimum_frame_gap": args.keyframe_min_gap,
            "movement_pixels": args.keyframe_movement_pixels,
            "confidence_gain": args.keyframe_confidence_gain,
            "match_iou": args.keyframe_match_iou,
        },
        "context_guessing": False,
        "seed_filter": {
            "strong_confidence": 0.25,
            "weak_support_frame_gap": 12,
            "weak_support_iou": 0.10,
        },
        "propagation_mode": "independent_spatial_tracks",
        "nipple_scene_evidence_recovery": {
            "minimum_confidence": 0.18,
            "scene_evidence_frame_radius": 12,
            "minimum_scene_evidence_confidence": 0.12,
            "maximum_flow_seconds": (
                args.nipple_max_flow_seconds
                if args.nipple_max_flow_seconds is not None
                else args.max_flow_seconds
            ),
            "scene_cut_bounded": True,
        },
        "spatial_track_maximum_frame_gap": 12,
        "spatial_track_minimum_iou": 0.10,
        "spatial_track_maximum_center_distance": 220.0,
        "broad_torso_failsafe_enabled": args.late_failsafe_start >= 0.0,
        "maximum_flow_seconds": args.max_flow_seconds,
        "short_propagation_test_profile": args.nipple_max_flow_seconds is None,
        "exact_anchor_stabilization": {
            "enabled": True,
            "minimum_predicted_vs_sam_iou": 0.15,
            "disagreement_action": "keep_flow_prediction",
            "default_anchor_gap_frames": args.keyframe_min_gap,
        },
        "mask_transition_stabilization": {
            "enabled": True,
            "maximum_centroid_jump_pixels": 45.0,
            "minimum_area_ratio": 0.55,
            "maximum_area_ratio": 1.80,
            "extends_mask_lifetime": False,
        },
        "supplemental_detectors": [],
        "manual_overrides": {
            "path": str(args.manual_overrides) if args.manual_overrides else None,
            "count": len(manual_overrides),
        },
        "flow_scale": args.flow_scale,
        "flow_memory_profile": {
            "mode": "true_chunked_pairwise_flow_lowres_mask_propagation",
            "mask_propagation_resolution": [round(width * args.flow_scale), round(height * args.flow_scale)],
            "mask_upscale_for_final_composite": True,
            "cache_dtype": "float16",
            "full_scene_frame_cache": False,
            "full_scene_flow_cache": False,
            "chunk_seconds": args.flow_chunk_seconds,
            "sam_keyframes_chunk_local": True,
            "render_memory_ceiling_gb": args.render_memory_ceiling_gb,
            "flow_workers": args.flow_workers,
            "overlap_seconds": overlap_seconds,
            "chunk_count": flow_chunk_count,
        },
        "pipeline": {"overlap_mode": pipeline_config.overlap_mode, "prefetch_enabled": pipeline_config.prefetch_enabled, "prefetch_workers": pipeline_config.prefetch_workers, "prefetch_depth": pipeline_config.prefetch_depth, "minimum_available_ram_gb": pipeline_config.minimum_available_ram_gb},
        "pipeline_runtime": pipeline_runtime,
        "vnext": {"profile": args.vnext_profile, "flow_prune_empty_chunks": flow_prune_empty_chunks, "adaptive_cuda_cache": adaptive_cuda_cache, "cuda_cache_threshold_gb": args.cuda_cache_threshold_gb},
        "video_only_output": args.video_only_output,
        "writer_pixel_format": args.writer_pixel_format,
        "writer_transport_feature_flag": args.writer_pixel_format != "bgr24",
        "render_device": torch.cuda.get_device_name(0),
        "peak_gpu_memory_mib": round(torch.cuda.max_memory_allocated() / 1024**2, 1),
        "processing_fps": round(processing_fps, 3),
        "realtime_factor": round(realtime, 4),
        "frames_written": written,
        "frames_blurred": blurred,
        "keyframes": keyframe_count,
        "keyframe_failures": failures,
        "forward_flow_uses": forward_uses,
        "backward_flow_uses": backward_uses,
        "torso_failsafe_frames": failsafe,
        "estimated_two_hour_seconds": round(7200 / max(realtime, 1e-9), 1),
        "timings": asdict(timings),
        "detailed_timings": detailed_timings,
        "ffprobe": probe,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\nSequential propagation + GPU render complete")
    print("=" * 78)
    print(f"Source FPS:             {fps:.2f}")
    print(f"Render device:          {torch.cuda.get_device_name(0)}")
    print(f"Writer pixel format:    {args.writer_pixel_format}")
    print(f"Pipeline overlap:       {pipeline_config.overlap_mode}")
    print(f"Peak GPU memory:        {torch.cuda.max_memory_allocated() / 1024**2:.1f} MiB")
    print(f"Overall processing FPS: {processing_fps:.2f}")
    print(f"Realtime factor:        {realtime:.3f}x")
    print(f"Elapsed wall time:      {total_seconds:.2f} sec")
    print(f"SAM keyframes:          {keyframe_seconds:.2f} sec")
    print(f"Optical-flow cache:     {flow_seconds:.2f} sec")
    print(f"Render/composite:       {render_seconds:.2f} sec")
    print(f"Rawvideo NVENC + mux:   {mux_seconds:.2f} sec")
    print("Detailed timing budget:")
    for _name, _value in detailed_timings.items():
        print(f"  {_name:36s} {_value:8.2f} sec")
    print(f"Estimated 2-hour movie: {elapsed_text(7200 / max(realtime, 1e-9))}")
    print(f"Output: {args.output.resolve()}")
    print(f"Report: {args.report.resolve()}")


if __name__ == "__main__":
    main()












