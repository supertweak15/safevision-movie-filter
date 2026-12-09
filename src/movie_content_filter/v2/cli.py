"""SafeVision 2.3 unified cross-platform CLI (Windows & Linux).

Commands:
  safevision setup                  Verify hardware, scaffold config, build local GPU TensorRT engines
  safevision run                    Run/resume library processing (folder, plex, or plex+kometa mode)
  safevision process <video_file>   Process a single movie/episode file standalone
  safevision status                 One-shot read-only progress snapshot
  safevision dashboard              Live auto-refreshing read-only terminal dashboard
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from .config import SafeVisionConfig, load_safevision_config
from .setup_wizard import run_setup_wizard

VIDEO_EXTS = {".mp4", ".mkv", ".avi", ".mov", ".m4v", ".ts", ".wmv"}


def _run_kometa_if_enabled(cfg: SafeVisionConfig, *, skip_kometa: bool = False) -> None:
    if skip_kometa or not cfg.kometa.enabled or cfg.library_mode != "plex+kometa":
        return
    if not cfg.kometa.kometa_dir:
        print("[SafeVision] Kometa enabled but kometa_dir is not set; skipping Kometa pre-step.")
        return
    kometa_py = cfg.kometa.kometa_dir / "kometa.py"
    if not kometa_py.is_file():
        print(f"[SafeVision] Kometa script not found at {kometa_py}; continuing with existing Plex labels.")
        return
    print(f"[SafeVision] Running Kometa ({kometa_py})...")
    rc = subprocess.run(
        [cfg.kometa.python_exe, str(kometa_py), "--run", "--config", cfg.kometa.config_file],
        cwd=str(cfg.kometa.kometa_dir),
    ).returncode
    if rc != 0:
        raise RuntimeError(f"Kometa exited with code {rc}")
    print("[SafeVision] Kometa refresh complete.")


def _process_single_file(
    src: Path,
    *,
    out_path: Path,
    qual_dir: Path,
    run_profanity: bool = True,
    run_nudity_blur: bool = True,
) -> dict:
    from .full_movie_qualifier import run_full_movie_qualification
    from .library_deployer import render_full_edited_media

    qual_dir.mkdir(parents=True, exist_ok=True)
    report = run_full_movie_qualification(
        movie_path=src,
        qual_dir=qual_dir,
        run_profanity=run_profanity,
        run_nudity_blur=run_nudity_blur,
        enable_clip_male_veto=True,
        enable_clip_screen_recovery=True,
        skip_streaming_validation=True,
        skip_if_no_hits=False,
    )
    cache_db = Path(str(report["sqlite_cache_path"]))
    run_id = str(report["sqlite_cache_run_id"])
    render_full_edited_media(
        movie_path=src,
        cache_db_path=cache_db,
        run_id=run_id,
        output_path=out_path,
        prefer_nvdec=True,
        prefer_nvenc=True,
    )
    return report


def _run_folder_mode(cfg: SafeVisionConfig) -> int:
    """Plain folder mode: process every video in movies_dir/tv_dir with backup preservation (no Plex/Kometa)."""
    pairs: list[tuple[str, Path, Path]] = []
    if cfg.paths.movies_dir and cfg.paths.movies_dir.is_dir():
        bak = cfg.paths.movies_backup_dir or (cfg.paths.movies_dir.parent / "SafeVision_Originals_Movies")
        pairs.append(("movies", cfg.paths.movies_dir, bak))
    if cfg.paths.tv_dir and cfg.paths.tv_dir.is_dir():
        bak = cfg.paths.tv_backup_dir or (cfg.paths.tv_dir.parent / "SafeVision_Originals_TV")
        pairs.append(("tv", cfg.paths.tv_dir, bak))
    if not pairs:
        print("[SafeVision] No valid movies_dir or tv_dir configured in safevision.config.json.")
        return 1

    done_marker = cfg.paths.reports_dir / "folder-mode-completed.json"
    cfg.paths.reports_dir.mkdir(parents=True, exist_ok=True)
    completed: set[str] = set(json.loads(done_marker.read_text(encoding="utf-8"))) if done_marker.is_file() else set()

    videos: list[tuple[str, Path, Path, Path]] = []
    for kind, src_root, bak_root in pairs:
        for p in sorted(src_root.rglob("*")):
            if p.is_file() and p.suffix.lower() in VIDEO_EXTS and str(p) not in completed:
                rel = p.relative_to(src_root)
                videos.append((kind, p, bak_root / rel, cfg.paths.cache_dir / kind / p.stem))

    print(f"[SafeVision folder mode] Found {len(videos)} unprocessed videos across {len(pairs)} folder(s).")
    for idx, (kind, vid, bak_path, qdir) in enumerate(videos, 1):
        print(f"\n[{idx}/{len(videos)}] Processing ({kind}): {vid.name}", flush=True)
        bak_path.parent.mkdir(parents=True, exist_ok=True)
        if not bak_path.is_file():
            shutil.copy2(str(vid), str(bak_path))
        tmp_out = cfg.paths.temp_dir / f"{vid.stem}_safevision_tmp{vid.suffix}"
        tmp_out.parent.mkdir(parents=True, exist_ok=True)
        _process_single_file(
            bak_path,
            out_path=tmp_out,
            qual_dir=qdir,
            run_profanity=cfg.default_run_profanity,
            run_nudity_blur=cfg.default_run_nudity_blur,
        )
        shutil.move(str(tmp_out), str(vid))
        completed.add(str(vid))
        done_marker.write_text(json.dumps(sorted(completed), indent=2), encoding="utf-8")
        print(f"  [DEPLOYED] {vid} (untouched backup at {bak_path})", flush=True)
    print("\n[SafeVision folder mode] All queued videos complete!")
    return 0


def _print_status(cfg: SafeVisionConfig) -> int:
    tel = cfg.paths.reports_dir / "dashboard-telemetry.json"
    if not tel.is_file():
        print(f"No telemetry file found yet at {tel}")
        return 1
    data = json.loads(tel.read_text(encoding="utf-8"))
    print(f"State      : {data.get('state')} | Stage: {data.get('stage')}")
    print(f"Current    : {data.get('current_item')} ({data.get('current_item_percent')}%)")
    print(
        f"Progress   : {data.get('newly_completed_items', 0)} newly completed | "
        f"{data.get('already_deployed_items', 0)} already deployed | "
        f"{data.get('remaining_items', 0)} remaining | {data.get('failed_items', 0)} failed"
    )
    print(f"Last action: {data.get('latest_action')}")
    if data.get("recent_errors"):
        print(f"Errors     : {data.get('recent_errors')[-3:]}")
    qdb = cfg.paths.cache_dir / "safevision-v2-full-library-queue.sqlite"
    if qdb.is_file():
        try:
            import sqlite3

            con = sqlite3.connect(f"file:///{qdb.as_posix().lstrip('/')}?mode=ro", uri=True)
            rows = con.execute(
                "SELECT title, year, processing_mode, elapsed_seconds "
                "FROM full_library_jobs WHERE status='COMPLETE' ORDER BY updated_utc ASC"
            ).fetchall()
            con.close()
            if rows:
                avg_m = sum(float(r[3] or 0) for r in rows) / len(rows) / 60.0
                print(f"\nProcessed Movies ({len(rows)}) — Avg: {avg_m:.1f} min")
                print("-" * 72)
                for idx, (ttl, yr, mode, sec) in enumerate(rows, 1):
                    name = f"{ttl} ({yr})" if yr else str(ttl)
                    if len(name) > 40:
                        name = name[:37] + "..."
                    print(f" {idx:3d}. {name:<40s} | {str(mode):<14s} | {float(sec or 0)/60.0:5.1f} min")
        except Exception:
            pass
    return 0


def _run_dashboard(cfg: SafeVisionConfig, interval: float = 3.0) -> int:
    try:
        while True:
            os.system("cls" if os.name == "nt" else "clear")
            print("=== SafeVision Live Dashboard (Read-Only, Ctrl+C to exit) ===\n")
            _print_status(cfg)
            time.sleep(max(1.0, interval))
    except KeyboardInterrupt:
        print("\nDashboard closed.")
        return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="safevision", description="SafeVision 2.3 GPU Movie & TV Content Filter")
    parser.add_argument("--config", type=str, default=None, help="Path to safevision.config.json")
    sub = parser.add_subparsers(dest="command", required=True)

    p_setup = sub.add_parser("setup", help="Verify hardware, create config, and build local TensorRT engines")
    p_setup.add_argument("--skip-trt", action="store_true", help="Skip TensorRT engine compilation")
    p_setup.add_argument("--rebuild-trt", action="store_true", help="Force rebuild existing TensorRT engines")

    p_run = sub.add_parser("run", help="Run or resume full-library processing")
    p_run.add_argument("--mode", choices=["folder", "plex", "plex+kometa"], default=None, help="Override library_mode")
    p_run.add_argument("--skip-kometa", action="store_true", help="Skip Kometa pre-step")
    p_run.add_argument("--pause-for-plex", action="store_true", help="Pause while Plex streams are active")

    p_proc = sub.add_parser("process", help="Process a single standalone video file")
    p_proc.add_argument("video", type=Path, help="Input video file")
    p_proc.add_argument("--output", type=Path, default=None, help="Output video path (default: <name>_safevision.mp4)")
    p_proc.add_argument("--no-profanity", action="store_true", help="Disable profanity muting")
    p_proc.add_argument("--no-blur", action="store_true", help="Disable nudity blurring")

    sub.add_parser("status", help="Print one-shot read-only progress snapshot")

    p_dash = sub.add_parser("dashboard", help="Open live auto-refreshing read-only terminal dashboard")
    p_dash.add_argument("--interval", type=float, default=3.0, help="Refresh interval in seconds")

    args = parser.parse_args(argv)
    cfg = load_safevision_config(args.config)

    if args.command == "setup":
        return run_setup_wizard(build_trt=not args.skip_trt, force_rebuild_trt=args.rebuild_trt)

    if args.command == "status":
        return _print_status(cfg)

    if args.command == "dashboard":
        return _run_dashboard(cfg, interval=args.interval)

    if args.command == "process":
        src = args.video.resolve()
        if not src.is_file():
            print(f"[ERROR] File not found: {src}")
            return 1
        out_p = args.output or src.with_name(f"{src.stem}_safevision{src.suffix}")
        qdir = cfg.paths.cache_dir / "single" / src.stem
        _process_single_file(
            src,
            out_path=out_p,
            qual_dir=qdir,
            run_profanity=not args.no_profanity,
            run_nudity_blur=not args.no_blur,
        )
        print(f"[DONE] Saved edited video -> {out_p}")
        return 0

    if args.command == "run":
        mode = args.mode or cfg.library_mode
        if mode == "folder":
            return _run_folder_mode(cfg)
        _run_kometa_if_enabled(cfg, skip_kometa=args.skip_kometa)
        if cfg.plex.token and not os.environ.get("SAFEVISION_PLEX_TOKEN"):
            os.environ["SAFEVISION_PLEX_TOKEN"] = cfg.plex.token
        runner_argv: list[str] = []
        if args.pause_for_plex or cfg.plex.pause_for_playback:
            runner_argv.append("--pause-for-plex")
        from . import full_library_runner

        return int(full_library_runner.main(runner_argv) or 0)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
