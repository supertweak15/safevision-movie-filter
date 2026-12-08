"""SafeVision 2.3 first-run setup wizard & local GPU TensorRT engine builder.

Runs on any Windows or Linux machine:
  1. Verifies Python, PyTorch CUDA, GPU VRAM, FFmpeg/NVENC, and TensorRT availability.
  2. Creates ``safevision.config.json`` and ``.env`` from example templates if missing.
  3. Checks for base detection weights (EraX, YOLO26, NudeNet 640m, SAM 2.1) and optionally
     compiles GPU-specific TensorRT FP16/dynamic-batch engines for the local NVIDIA GPU.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import time
from pathlib import Path

from .config import DEFAULT_CONFIG_PATH, PROJECT_ROOT, load_safevision_config


def _check_ffmpeg() -> tuple[bool, bool]:
    """Return (ffmpeg_found, nvenc_supported)."""
    ff = shutil.which("ffmpeg")
    if not ff:
        return False, False
    try:
        out = subprocess.run([ff, "-hide_banner", "-encoders"], capture_output=True, text=True, timeout=10)
        return True, ("h264_nvenc" in (out.stdout or ""))
    except Exception:
        return True, False


def _build_nudenet_640m_trt(onnx_path: Path, engine_path: Path) -> bool:
    import tensorrt as trt

    engine_path.parent.mkdir(parents=True, exist_ok=True)
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    try:
        network = builder.create_network()
    except TypeError:
        network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)
    with onnx_path.open("rb") as fh:
        if not parser.parse(fh.read()):
            for i in range(parser.num_errors):
                print(f"  [ERROR] ONNX parse error: {parser.get_error(i)}")
            return False
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
    if hasattr(trt.BuilderFlag, "FP16"):
        config.set_flag(trt.BuilderFlag.FP16)
    inp = network.get_input(0)
    profile = builder.create_optimization_profile()
    profile.set_shape(inp.name, (1, 3, 640, 640), (32, 3, 640, 640), (32, 3, 640, 640))
    config.add_optimization_profile(profile)
    t0 = time.perf_counter()
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        return False
    engine_path.write_bytes(bytes(serialized))
    print(f"  [OK] Built {engine_path.name} ({engine_path.stat().st_size / 1e6:.1f} MB) in {time.perf_counter() - t0:.1f}s")
    return True


def _build_ultralytics_trt(pt_path: Path, engine_path: Path, imgsz: int, batch: int = 32) -> bool:
    from ultralytics import YOLO

    engine_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    model = YOLO(str(pt_path))
    exported = Path(model.export(format="engine", imgsz=imgsz, batch=batch, half=True, dynamic=True, device=0))
    if exported.is_file() and exported.resolve() != engine_path.resolve():
        shutil.move(str(exported), str(engine_path))
    if engine_path.is_file():
        print(f"  [OK] Built {engine_path.name} ({engine_path.stat().st_size / 1e6:.1f} MB) in {time.perf_counter() - t0:.1f}s")
        return True
    return False


def run_setup_wizard(*, build_trt: bool = True, force_rebuild_trt: bool = False) -> int:
    print("=== SafeVision 2.3 Portable Setup ===\n")
    print(f"Repository root : {PROJECT_ROOT}")
    print(f"Python          : {sys.version.split()[0]} ({sys.executable})")

    # 1. Config & .env scaffolding
    example_cfg = PROJECT_ROOT / "safevision.config.example.json"
    if not DEFAULT_CONFIG_PATH.is_file() and example_cfg.is_file():
        shutil.copy2(example_cfg, DEFAULT_CONFIG_PATH)
        print(f"[CREATED] {DEFAULT_CONFIG_PATH} (edit this file with your movie/backup folders!)")
    else:
        print(f"[OK] Config     : {DEFAULT_CONFIG_PATH if DEFAULT_CONFIG_PATH.is_file() else 'using legacy/defaults'}")

    env_file = PROJECT_ROOT / ".env"
    env_example = PROJECT_ROOT / ".env.example"
    if not env_file.is_file() and env_example.is_file():
        shutil.copy2(env_example, env_file)
        print(f"[CREATED] {env_file} (add SAFEVISION_PLEX_TOKEN if using plex/plex+kometa mode)")

    cfg = load_safevision_config()
    print(f"Library mode    : {cfg.library_mode}")

    # 2. Hardware & runtime checks
    ff_ok, nvenc_ok = _check_ffmpeg()
    print(f"FFmpeg          : {'OK' if ff_ok else 'MISSING (install ffmpeg on PATH)'} | NVENC: {'OK' if nvenc_ok else 'not detected (will use CPU x264)'}")

    cuda_ok = False
    try:
        import torch

        cuda_ok = bool(torch.cuda.is_available())
        if cuda_ok:
            name = torch.cuda.get_device_name(0)
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            print(f"CUDA GPU        : {name} ({vram_gb:.1f} GB VRAM)")
        else:
            print("CUDA GPU        : NOT AVAILABLE (CPU fallback will be much slower)")
    except Exception as exc:
        print(f"PyTorch         : ERROR ({exc})")

    trt_ok = False
    try:
        import tensorrt as trt

        trt_ok = True
        print(f"TensorRT        : {trt.__version__}")
    except Exception:
        print("TensorRT        : not installed (PyTorch/ONNX fallback will be used)")

    # 3. Check base models & optionally compile local GPU TensorRT engines
    models_dir = cfg.paths.models_dir
    erax_pt = models_dir / "erax_nsfw_yolo11m.pt"
    y26_pt = models_dir / "yolo26s-nsfw_v2.pt"
    nn_onnx = models_dir / "640m.onnx"
    sam_pt = models_dir / "sam2.1_b.pt"

    print("\nBase Models:")
    for label, p in [
        ("EraX YOLO11m", erax_pt),
        ("YOLO26s NSFW", y26_pt),
        ("NudeNet 640m", nn_onnx),
        ("SAM 2.1 Base", sam_pt),
    ]:
        print(f"  [{'OK' if p.is_file() else 'MISSING'}] {label:14s} -> {p}")

    if build_trt and cuda_ok and trt_ok:
        print("\nTensorRT Engines (compiled for your exact GPU):")
        targets = [
            ("EraX 512 b32", erax_pt, cfg.erax_trt_engine, lambda: _build_ultralytics_trt(erax_pt, cfg.erax_trt_engine, 512, 32)),
            ("YOLO26 640 b32", y26_pt, cfg.yolo26_trt_engine, lambda: _build_ultralytics_trt(y26_pt, cfg.yolo26_trt_engine, 640, 32)),
            ("NudeNet 640m b32", nn_onnx, cfg.nudenet_640m_trt_engine, lambda: _build_nudenet_640m_trt(nn_onnx, cfg.nudenet_640m_trt_engine)),
        ]
        for label, src_p, eng_p, fn in targets:
            if eng_p.is_file() and not force_rebuild_trt:
                print(f"  [OK] {label:18s} -> {eng_p.name} ({eng_p.stat().st_size / 1e6:.1f} MB)")
            elif not src_p.is_file():
                print(f"  [SKIP] {label:16s} -> base model missing ({src_p.name})")
            else:
                print(f"  [BUILD] Compiling {label} for your GPU (one-time, ~1-3 min)...")
                fn()

    print("\nSetup complete! Next steps:")
    print("  1. Edit safevision.config.json with your movie/backup folders and library_mode ('folder', 'plex', or 'plex+kometa').")
    print("  2. Run:  safevision run")
    print("  3. Monitor: safevision dashboard  (or: safevision status)")
    return 0
