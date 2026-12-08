# SafeVision 2.3 (`movie-content-filter`)

Portable, GPU-accelerated profanity muting and nudity blurring pipeline for movie and TV collections on **Windows and Linux** (NVIDIA RTX / TensorRT 11.5 / NVDEC / NVOF / NVENC). Works standalone on plain media folders, with Plex, or with Plex + Kometa.

---

## Install on Any Machine (3 Steps)

```bash
git clone https://github.com/supertweak15/safevision-movie-filter.git
cd safevision-movie-filter
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux: source .venv/bin/activate
pip install -e .
```

### 1. Run First-Time Setup (Hardware Check + Local TensorRT Build)
```bash
safevision setup
```
This creates `safevision.config.json` and `.env` from templates, checks CUDA/FFmpeg/NVENC/TensorRT, and compiles GPU-specific TensorRT engines for your exact NVIDIA GPU (pass `--skip-trt` to use PyTorch/ONNX instead).

### 2. Configure Your Folders & Mode
Edit `safevision.config.json` (git-ignored) and choose your `library_mode`:
- **`"folder"`** — Plain local movie/TV folders (no Plex or Kometa required; untouched originals are copied to your backup folder before replacing).
- **`"plex"`** — Integrates with Plex metadata & refreshes Plex after deployment.
- **`"plex+kometa"`** — Runs Kometa first to refresh Plex `Nudity:Severe` / `Nudity:Moderate` labels, then processes via Plex.

*(If using `plex` or `plex+kometa`, put `SAFEVISION_PLEX_TOKEN=...` in `.env`.)*

### 3. Run or Monitor Anywhere
```bash
safevision run                           # Run or resume full library
safevision run --mode folder             # Force plain folder mode
safevision run --skip-kometa             # Skip Kometa pre-step
safevision process "path/to/movie.mp4"   # Process a single standalone movie
safevision dashboard                     # Live read-only terminal dashboard
safevision status                        # One-shot read-only progress snapshot
```

---

## Pipeline Features

- **Kometa + Plex Integration:** Automatically runs [Kometa](https://kometa.wiki/) (`C:\SafeVision\Kometa\kometa.py`) to refresh `Nudity:Severe` / `Nudity:Moderate` classifications in Plex, reads live Plex/Kometa metadata, skips already-processed or clean items, and updates Plex titles/labels (`[SafeVision Edited]`) after deployment.
- **5-Stage SafeVision 2.2 Pipeline:**
  1. **Stage 1 — Profanity Detection:** Persistent Whisper `large-v3` audio transcription with approved mute timing (`20 ms` pre-pad / `60 ms` post-pad / `1200 ms` merge / `80 ms` fade).
  2. **Stage 2 — 2 FPS Discovery:** Full-movie TensorRT FP16 scan (`EraX` + `YOLO26`, `batch=32`) to locate candidate windows cleanly and skip clean sections.
  3. **Stage 3 — Dense Analysis & Precision/Recall Guards:**
     - **TensorRT 11.5 `batch=32` Trio:** `EraX` (512 px) + `YOLO26` (640 px) + **8.6× accelerated `NudeNet 640m`** (GPU-vectorized postprocessing) across full-frame and dark-frame `3×2` overlapping (`120 px` seam overlap, `stride=8`) native-resolution tiles.
     - **3-Layer False-Positive Filter + OpenCLIP (`ViT-B-16`):** Tight + wide upper-body/head anti-male guard (prevents shirtless muscular men from false-triggering), `FEMALE_BREAST_COVERED` / clothed / robot-mesh vetoes, genitalia box-size sanity + non-genital object veto, and illuminated-screen gating for degraded TV/monitor nudity recovery.
     - **SAM 2.1 + Safety Core Ellipse + Hardware NVOF:** Refines masks per keyframe while guaranteeing SAM never drifts off a detected nipple, then propagates masks with Hardware NVOF (`0.20` scale), lighting-invariant dark-cut detection, and `0.75 s` hold so blurs terminate cleanly at hard scene cuts.
  4. **Stage 4 — GPU Rendering (Smart Segment-Copy + Freeze Guard):**
     - Applies approved GPU NV12 ROI Gaussian blur (`kernel=401`, `dilation=18`, `feather=12`) and profanity audio muting.
     - Losslessly stream-copies unblurred IDR keyframe segments and NVENC-encodes (`-bf 0`) only blurred segments with B-frame-safe DTS alignment (`first_dts`), strict PTS coverage verification, and an automatic **PyAV splice-freeze guard** (falls back to full NVENC if any splice boundary exceeds `0.35 s` frame duration).
  5. **Stage 5 — 14-Step SHA-256 Verified Deployment:**
     - Backs up every untouched original with SHA-256 verification before atomically replacing the library file, writes an append-only audit entry to `deployment-journal.jsonl`, and triggers Plex metadata refresh.

---

## Quick Start Commands

### Run / Resume Full Library (with Kometa Pre-Step)
```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File "E:\movie-content-filter\scripts\Run-SafeVision2-FullLibrary.ps1"
```

### Resume Immediately Without Running Kometa
```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File "E:\movie-content-filter\scripts\Run-SafeVision2-FullLibrary.ps1" -SkipKometa
```

### Enable Plex Playback Pausing (Optional)
By default, processing continues while Plex is playing. To automatically pause processing during active Plex streams:
```powershell
$env:SAFEVISION_PAUSE_FOR_PLEX = "1"
pwsh -NoProfile -ExecutionPolicy Bypass -File "E:\movie-content-filter\scripts\Run-SafeVision2-FullLibrary.ps1"
```

---

## Read-Only Monitoring

### Live Auto-Refreshing Terminal Dashboard
```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File "E:\movie-content-filter\scripts\SafeVision2-LiveDashboard.ps1"
```
Press `Ctrl+C` anytime to exit the dashboard without affecting the background runner.

### One-Shot Status Snapshot
```powershell
Get-Content "E:\movie-content-filter\reports\v2-full-library\dashboard-telemetry.json" | ConvertFrom-Json
```

---

## Directory & Backup Safety Layout

| Purpose | Path |
| --- | --- |
| Movies Library (Live Plex) | `D:\Movies` |
| Untouched Original Movie Backups | `E:\Original unblurred movies` |
| TV Shows Library (Live Plex) | `E:\TV SHOWS` |
| Untouched Original TV Backups | `E:\Unedited TV Shows` |
| NVMe Scratch / Temp Render | `C:\SafeVisionTemp` |
| Durable Processing Queue DB | `E:\movie-content-filter\cache\v2-metadata\safevision-v2-full-library-queue.sqlite` |
| Per-Movie Analysis Caches | `E:\movie-content-filter\cache\v2-metadata\movies\` & `tv\` |
| Deployment Audit Journal | `E:\movie-content-filter\reports\v2-full-library\deployment-journal.jsonl` |
| Live Telemetry JSON | `E:\movie-content-filter\reports\v2-full-library\dashboard-telemetry.json` |
| Kometa Installation | `C:\SafeVision\Kometa` (`config/config.yml`) |

> **Safety Guarantee:** Untouched original files in `E:\Original unblurred movies` and `E:\Unedited TV Shows` are SHA-256 verified before deployment and are never modified or deleted by the runner.

---

## Repository Structure

```text
config/
  safevision-v2-libraries.json          # Library paths, backup roots, and Plex section config
scripts/
  Run-SafeVision2-FullLibrary.ps1       # Master unattended runner (Kometa -> backup check -> queue runner)
  SafeVision2-LiveDashboard.ps1         # Read-only live terminal progress dashboard
  Consolidate-SafeVisionBackups.ps1     # One-time backup consolidation & verification utility
src/movie_content_filter/v2/
  full_library_runner.py                # Durable SQLite queue builder, Kometa label sync, & job loop
  full_movie_qualifier.py               # Stages 1-3 orchestrator (Whisper, 2 FPS discovery, dense analysis)
  fp_filter.py                          # 3-layer FP filter, TensorRT 11.5 NudeNet 640m verifier, screen recovery
  recall_upgrade.py                     # Dark-frame 3x2 tiled pass + OpenCLIP-verified rescues
  clip_verifier.py                      # OpenCLIP ViT-B-16 chest, genitalia, & degraded-screen verifiers
  tournament.py                         # Persistent SAM 2.1 keyframe builder (+ safety core ellipse) & NVOF
  gpu_compositor.py                     # Approved GPU NV12 ROI Gaussian blur compositor
  library_deployer.py                   # Smart Segment-Copy NVENC renderer, PyAV splice guard, & 14-step deploy
  cache.py                              # SQLite mask/detection/profanity cache schema & PTS lookup
  media_library.py                      # MediaCatalog & live Plex/Kometa label reader
  auto_analyzer.py                      # Processing mode rules (BOTH / BLUR_ONLY / PROFANITY_ONLY / SKIP)
  profanity_analyze_worker.py           # Persistent Whisper large-v3 worker
  reporting.py                          # Telemetry & qualification reporting
tests/v2/                               # Unit test suite (pytest)
```

---

## Requirements & Setup

- **OS / Hardware:** Windows 11, NVIDIA GPU with CUDA + TensorRT 11.5 (tested on RTX 5070 12 GB Blackwell), NVMe scratch drive (`C:\SafeVisionTemp`).
- **Python Environment:** `E:\movie-content-filter\.venv` (Python 3.11, PyTorch CUDA, Ultralytics, TensorRT 11.5, OpenCLIP, ONNX Runtime, PyAV, FFmpeg/FFprobe with NVDEC/NVENC).
- **Compiled TensorRT Engines** (stored locally in `models/trt/`, git-ignored):
  - `erax_nsfw_yolo11m_fp16_s512_b32.engine`
  - `yolo26s-nsfw_v2_fp16_s640_b32.engine`
  - `nudenet_640m_fp16_s640_b32.engine`
- **Plex Token:** Set `SAFEVISION_PLEX_TOKEN` in your environment or pass `-PlexToken <YOUR_PLEX_TOKEN>` to `Run-SafeVision2-FullLibrary.ps1`.

### Running the Unit Tests
```powershell
$env:YOLO_CONFIG_DIR = "E:\movie-content-filter\cache\ultralytics-cfg"
$env:PYTHONPATH = "E:\movie-content-filter\src"
E:\movie-content-filter\.venv\Scripts\pytest.exe tests/v2 -q
```
