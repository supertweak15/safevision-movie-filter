from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

MODEL_PATH = Path("models/erax_nsfw_yolo11m.pt")
SPATIAL_CLASS_MAP = {
    "anus": "ANUS_EXPOSED",
    "nipple": "NIPPLE_EXPOSED",
    "penis": "MALE_GENITALIA_EXPOSED",
    "vagina": "FEMALE_GENITALIA_EXPOSED",
}
SCENE_EVIDENCE_CLASSES = {"make_love"}


@dataclass
class VariantDetection:
    frame_number: int
    clip_seconds: float
    movie_seconds: float
    source_class: str
    normalized_class: str
    confidence: float
    box: list[int]
    variant: str
    spatial_candidate: bool


@dataclass
class MergedDetection:
    frame_number: int
    clip_seconds: float
    movie_seconds: float
    source_class: str
    normalized_class: str
    confidence: float
    box: list[int]
    variants: list[str]
    variant_count: int
    spatial_candidate: bool


@dataclass
class ScanReport:
    model: str
    device: str
    inference_resolution: int
    confidence_threshold: float
    gamma: float
    video_fps: float
    frames_scanned: int
    inference_passes: int
    maximum_inference_passes: int
    passes_avoided: int
    enhanced_frames: int
    raw_detection_count: int
    merged_detection_count: int
    spatial_detection_count: int
    nipple_detection_count: int
    elapsed_seconds: float
    effective_source_fps: float
    detections: list[MergedDetection]


def normalize_class(source_class: str) -> tuple[str, bool]:
    if source_class in SPATIAL_CLASS_MAP:
        return SPATIAL_CLASS_MAP[source_class], True
    if source_class in SCENE_EVIDENCE_CLASSES:
        return "SEXUAL_ACTIVITY_EVIDENCE", False
    return source_class.upper(), False


def apply_clahe(frame: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    lightness, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(lightness)
    return cv2.cvtColor(cv2.merge((enhanced, a, b)), cv2.COLOR_LAB2BGR)


def apply_gamma(frame: np.ndarray, gamma: float) -> np.ndarray:
    if gamma <= 0:
        raise ValueError("Gamma must be greater than zero.")
    values = np.arange(256, dtype=np.float32) / 255.0
    lookup = np.clip(np.power(values, gamma) * 255.0, 0, 255).astype(np.uint8)
    return cv2.LUT(frame, lookup)


def apply_degraded_screen_recovery(frame: np.ndarray) -> np.ndarray:
    """Recover local anatomy features from noisy screen-within-screen footage."""
    denoised = cv2.fastNlMeansDenoisingColored(frame, None, 4, 4, 7, 21)
    sharpened = cv2.addWeighted(denoised, 1.6, cv2.GaussianBlur(denoised, (0, 0), 1.2), -0.6, 0)
    return apply_clahe(sharpened)


def create_variants(frame: np.ndarray, gamma: float) -> dict[str, np.ndarray]:
    return {
        "original": frame,
        "clahe": apply_clahe(frame),
        "gamma": apply_gamma(frame, gamma),
    }


def box_area(box: list[int]) -> float:
    x1, y1, x2, y2 = box
    return float(max(0, x2 - x1) * max(0, y2 - y1))


def intersection_over_union(first: list[int], second: list[int]) -> float:
    ax1, ay1, ax2, ay2 = first
    bx1, by1, bx2, by2 = second
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    intersection = float(max(0, ix2 - ix1) * max(0, iy2 - iy1))
    if intersection <= 0:
        return 0.0
    union = box_area(first) + box_area(second) - intersection
    return intersection / union if union > 0 else 0.0


def class_aware_nms(detections: list[VariantDetection], iou_threshold: float) -> list[MergedDetection]:
    grouped: dict[str, list[VariantDetection]] = {}
    for detection in detections:
        grouped.setdefault(detection.normalized_class, []).append(detection)

    merged: list[MergedDetection] = []
    for normalized_class, class_detections in grouped.items():
        remaining = sorted(class_detections, key=lambda item: item.confidence, reverse=True)
        while remaining:
            best = remaining.pop(0)
            compatible = [best]
            keep: list[VariantDetection] = []
            for candidate in remaining:
                if intersection_over_union(best.box, candidate.box) >= iou_threshold:
                    compatible.append(candidate)
                else:
                    keep.append(candidate)
            remaining = keep
            variants = sorted({item.variant for item in compatible})
            highest = max(compatible, key=lambda item: item.confidence)
            merged.append(
                MergedDetection(
                    frame_number=highest.frame_number,
                    clip_seconds=highest.clip_seconds,
                    movie_seconds=highest.movie_seconds,
                    source_class=highest.source_class,
                    normalized_class=normalized_class,
                    confidence=round(highest.confidence, 4),
                    box=highest.box,
                    variants=variants,
                    variant_count=len(variants),
                    spatial_candidate=highest.spatial_candidate,
                )
            )
    merged.sort(key=lambda item: (item.frame_number, item.normalized_class, -item.confidence))
    return merged


def extract_variant_detections(results, class_names: dict, frame_number: int, clip_seconds: float,
                               movie_seconds: float, variant_name: str) -> list[VariantDetection]:
    detections: list[VariantDetection] = []
    for result in results:
        if result.boxes is None:
            continue
        boxes = result.boxes.xyxy.detach().cpu().numpy()
        confidences = result.boxes.conf.detach().cpu().numpy()
        class_ids = result.boxes.cls.detach().cpu().numpy().astype(int)
        for box, confidence, class_id in zip(boxes, confidences, class_ids):
            source_class = str(class_names[int(class_id)]).lower()
            if source_class not in SPATIAL_CLASS_MAP and source_class not in SCENE_EVIDENCE_CLASSES:
                continue
            normalized_class, spatial_candidate = normalize_class(source_class)
            x1, y1, x2, y2 = [round(value) for value in box]
            detections.append(
                VariantDetection(
                    frame_number=frame_number,
                    clip_seconds=round(clip_seconds, 3),
                    movie_seconds=round(movie_seconds, 3),
                    source_class=source_class,
                    normalized_class=normalized_class,
                    confidence=round(float(confidence), 4),
                    box=[x1, y1, x2, y2],
                    variant=variant_name,
                    spatial_candidate=spatial_candidate,
                )
            )
    return detections


def scan_video(video_path: Path, model_path: Path, movie_offset_seconds: float, minimum_confidence: float,
               inference_resolution: int, gamma: float, nms_iou_threshold: float,
               degraded_recovery: bool = False, recovery_resolution: int = 640, recovery_frame_step: int = 8,
               frame_step: int = 1, periodic_enhanced_enabled: bool = True) -> ScanReport:
    if not video_path.is_file():
        raise FileNotFoundError(f"Video not found: {video_path}")
    if not model_path.is_file():
        raise FileNotFoundError(f"Model not found: {model_path}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the dense low-light scan.")

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    video_fps = capture.get(cv2.CAP_PROP_FPS)
    if not video_fps or video_fps <= 0:
        capture.release()
        raise RuntimeError("Could not determine video FPS.")

    model = YOLO(str(model_path))
    class_names = model.names
    print(f"Loading EraX low-light model: {model_path.resolve()}")
    print(f"CUDA device: {torch.cuda.get_device_name(0)}")
    print(f"Source FPS: {video_fps:.4f}")
    print("Detector policy: original first; CLAHE + gamma on relevant/uncertain frames plus 6 FPS safety sampling")
    print(f"Confidence floor: {minimum_confidence:.3f}")
    print(f"Gamma: {gamma:.2f}")
    print(f"Degraded-screen recovery: {'enabled' if degraded_recovery else 'disabled'}")
    if degraded_recovery:
        print(f"Recovery resolution: {recovery_resolution}")
        print(f"Recovery frame step: {recovery_frame_step} (~{video_fps / recovery_frame_step:.2f} FPS)")

    all_detections: list[MergedDetection] = []
    raw_detection_count = 0
    frames_scanned = 0
    inference_passes = 0
    enhanced_frames = 0
    frame_number = 0
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()

    try:
        while True:
            success, frame = capture.read()
            if not success:
                break
            clip_seconds = frame_number / video_fps
            movie_seconds = movie_offset_seconds + clip_seconds

            if frame_step > 1 and frame_number % frame_step != 0:
                frame_number += 1
                continue

            frame_detections: list[VariantDetection] = []

            original_results = model.predict(
                source=frame,
                imgsz=inference_resolution,
                conf=minimum_confidence,
                device=0,
                verbose=False,
                save=False,
            )
            inference_passes += 1
            original_detections = extract_variant_detections(
                original_results, class_names, frame_number, clip_seconds, movie_seconds, "original"
            )
            raw_detection_count += len(original_detections)
            frame_detections.extend(original_detections)

            original_has_spatial = any(item.spatial_candidate for item in original_detections)
            original_has_context = any(
                item.normalized_class == "SEXUAL_ACTIVITY_EVIDENCE"
                for item in original_detections
            )
            # Preserve enhanced recovery near relevant content while avoiding two
            # extra passes on clearly ordinary frames. Context evidence is treated
            # as uncertainty because enhanced variants may recover spatial anatomy.
            # Safety sampling: even when Original is silent, run CLAHE + Gamma
            # every fourth source frame (6 FPS at a 24 FPS source). This preserves
            # periodic opportunities for enhanced-only anatomy recovery.
            periodic_enhanced = periodic_enhanced_enabled and frame_number % 4 == 0
            run_enhanced = original_has_spatial or original_has_context or periodic_enhanced
            if run_enhanced:
                enhanced_frames += 1
                for variant_name, variant_frame in (
                    ("clahe", apply_clahe(frame)),
                    ("gamma", apply_gamma(frame, gamma)),
                ):
                    results = model.predict(
                        source=variant_frame,
                        imgsz=inference_resolution,
                        conf=minimum_confidence,
                        device=0,
                        verbose=False,
                        save=False,
                    )
                    inference_passes += 1
                    variant_detections = extract_variant_detections(
                        results, class_names, frame_number, clip_seconds, movie_seconds, variant_name
                    )
                    raw_detection_count += len(variant_detections)
                    frame_detections.extend(variant_detections)
            # Optional benchmark mode for noisy monitor/TV imagery. Run only when
            # the normal original/CLAHE/gamma passes still found no spatial anatomy.
            if (degraded_recovery and frame_number % recovery_frame_step == 0
                    and not any(item.spatial_candidate for item in frame_detections)):
                recovery_frame = apply_degraded_screen_recovery(frame)
                recovery_results = model.predict(
                    source=recovery_frame,
                    imgsz=recovery_resolution,
                    conf=minimum_confidence,
                    device=0,
                    verbose=False,
                    save=False,
                )
                inference_passes += 1
                recovery_detections = extract_variant_detections(
                    recovery_results, class_names, frame_number, clip_seconds, movie_seconds,
                    "degraded_recovery"
                )
                raw_detection_count += len(recovery_detections)
                frame_detections.extend(recovery_detections)
            all_detections.extend(class_aware_nms(frame_detections, nms_iou_threshold))
            frames_scanned += 1
            frame_number += 1
            if frames_scanned % 50 == 0:
                nipple_count = sum(
                    1 for item in all_detections if item.normalized_class == "NIPPLE_EXPOSED"
                )
                print(
                    f"Scanned {frames_scanned} frames ({inference_passes} passes), "
                    f"nipple detections={nipple_count}",
                    flush=True,
                )
    finally:
        capture.release()

    torch.cuda.synchronize()
    elapsed_seconds = time.perf_counter() - started
    spatial_count = sum(1 for item in all_detections if item.spatial_candidate)
    nipple_count = sum(1 for item in all_detections if item.normalized_class == "NIPPLE_EXPOSED")
    effective_source_fps = frames_scanned / elapsed_seconds if elapsed_seconds > 0 else 0.0
    return ScanReport(
        model=model_path.name,
        device=torch.cuda.get_device_name(0),
        inference_resolution=inference_resolution,
        confidence_threshold=minimum_confidence,
        gamma=gamma,
        video_fps=round(video_fps, 4),
        frames_scanned=frames_scanned,
        inference_passes=inference_passes,
        maximum_inference_passes=frames_scanned * 3,
        passes_avoided=(frames_scanned * 3) - inference_passes,
        enhanced_frames=enhanced_frames,
        raw_detection_count=raw_detection_count,
        merged_detection_count=len(all_detections),
        spatial_detection_count=spatial_count,
        nipple_detection_count=nipple_count,
        elapsed_seconds=round(elapsed_seconds, 3),
        effective_source_fps=round(effective_source_fps, 2),
        detections=all_detections,
    )


def print_summary(report: ScanReport) -> None:
    print("\nEraX progressive dense scan v2")
    print("=" * 78)
    print(f"Model:              {report.model}")
    print(f"GPU:                {report.device}")
    print(f"Resolution:         {report.inference_resolution}")
    print(f"Confidence floor:   {report.confidence_threshold:.3f}")
    print(f"Gamma:              {report.gamma:.2f}")
    print(f"Source FPS:         {report.video_fps:.4f}")
    print(f"Frames scanned:     {report.frames_scanned}")
    print(f"Inference passes:   {report.inference_passes}")
    print(f"Maximum passes:     {report.maximum_inference_passes}")
    print(f"Passes avoided:     {report.passes_avoided}")
    print(f"Enhanced frames:    {report.enhanced_frames}")
    print(f"Raw detections:     {report.raw_detection_count}")
    print(f"Merged detections:  {report.merged_detection_count}")
    print(f"Spatial detections: {report.spatial_detection_count}")
    print(f"Nipple detections:  {report.nipple_detection_count}")
    print(f"Elapsed:            {report.elapsed_seconds:.3f} sec")
    print(f"Effective speed:    {report.effective_source_fps:.2f} source FPS")

    print("\nVariant contribution")
    print("-" * 78)
    for variant in ("original", "clahe", "gamma", "degraded_recovery"):
        any_count = sum(1 for item in report.detections if variant in item.variants)
        nipple_count = sum(
            1 for item in report.detections
            if item.normalized_class == "NIPPLE_EXPOSED" and variant in item.variants
        )
        exclusive = sum(
            1 for item in report.detections
            if item.normalized_class == "NIPPLE_EXPOSED" and item.variants == [variant]
        )
        print(f"{variant:10} all={any_count:4}  nipple={nipple_count:4}  exclusive_nipple={exclusive:4}")

    print("\nNipple detections")
    print("-" * 78)
    for item in report.detections:
        if item.normalized_class == "NIPPLE_EXPOSED":
            print(
                f"{item.movie_seconds:9.3f} sec  conf={item.confidence:.4f}  "
                f"variants={','.join(item.variants)}  box={item.box}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Progressive EraX CUDA scan v2: original first, enhanced variants on relevant/uncertain frames plus 6 FPS safety sampling."
    )
    parser.add_argument("video", type=Path)
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    parser.add_argument("--movie-offset", type=float, default=170.0)
    parser.add_argument("--minimum-confidence", type=float, default=0.12)
    parser.add_argument(
        "--frame-step",
        type=int,
        default=1,
        help="Run inference every Nth source frame. 1=all frames, 6=4 FPS, 12=2 FPS, 24=1 FPS for 24 FPS video.",
    )
    parser.add_argument(
        "--no-periodic-enhanced",
        action="store_true",
        help="Disable periodic CLAHE/gamma safety passes. Enhanced passes still run when the original detector finds spatial/context evidence.",
    )
    parser.add_argument("--inference-resolution", type=int, default=640)
    parser.add_argument("--gamma", type=float, default=0.70)
    parser.add_argument("--nms-iou", type=float, default=0.45)
    parser.add_argument(
        "--degraded-recovery", action="store_true",
        help="Add denoise, local sharpening, and CLAHE EraX recovery on sampled frames where normal passes find no spatial anatomy.",
    )
    parser.add_argument("--recovery-resolution", type=int, default=640)
    parser.add_argument("--recovery-frame-step", type=int, default=8, help="Run degraded recovery every Nth source frame; 8 is about 3 FPS at 23.976 FPS.")
    parser.add_argument("--output", type=Path, default=Path("erax-lowlight-results.json"))
    args = parser.parse_args()

    if not 0.0 <= args.minimum_confidence <= 1.0:
        raise ValueError("--minimum-confidence must be between 0 and 1.")
    if args.gamma <= 0:
        raise ValueError("--gamma must be greater than zero.")
    if not 0.0 < args.nms_iou <= 1.0:
        raise ValueError("--nms-iou must be greater than 0 and at most 1.")
    if args.recovery_resolution < args.inference_resolution:
        raise ValueError("--recovery-resolution must be at least --inference-resolution.")
    if args.recovery_frame_step < 1:
        raise ValueError("--recovery-frame-step must be at least 1.")

    report = scan_video(
        video_path=args.video,
        model_path=args.model,
        movie_offset_seconds=args.movie_offset,
        minimum_confidence=args.minimum_confidence,
        inference_resolution=args.inference_resolution,
        gamma=args.gamma,
        nms_iou_threshold=args.nms_iou,
        degraded_recovery=args.degraded_recovery,
        recovery_resolution=args.recovery_resolution,
        recovery_frame_step=args.recovery_frame_step,
        frame_step=args.frame_step,
        periodic_enhanced_enabled=not args.no_periodic_enhanced,
    )
    args.output.write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")
    print_summary(report)
    print(f"\nFull report: {args.output.resolve()}")


if __name__ == "__main__":
    main()



