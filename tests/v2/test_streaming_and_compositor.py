"""Automated tests for SafeVision 2.0 GPU compositor parity, audio muting, and streaming security."""

from __future__ import annotations

import asyncio
from pathlib import Path

import cv2
import httpx
import numpy as np
import pytest
import torch

from movie_content_filter.rendering.erax_production_renderer import (
    _STRUCTURING_ELEMENT_7,
    gpu_blur_frame,
)
from movie_content_filter.v2.cache import (
    MovieIdentity,
    ProfanityEventRecord,
    SafeVisionMetadataCache,
    compute_fast_file_fingerprint,
)
from movie_content_filter.v2.gpu_compositor import (
    apply_approved_gpu_blur,
    apply_approved_gpu_blur_nv12_roi,
    build_profanity_audio_filter,
    cleanup_temp_session_dir,
)
from movie_content_filter.v2.streaming_server import (
    StreamingServiceConfig,
    create_streaming_app,
    validate_allowed_movie_path,
)


def test_v2_gpu_blur_matches_approved_renderer_exactly() -> None:
    rng = np.random.default_rng(42)
    frame = rng.integers(0, 256, size=(360, 640, 3), dtype=np.uint8)
    lowres_mask = np.zeros((90, 160), dtype=np.bool_)
    lowres_mask[25:55, 50:110] = True

    device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")

    # Approved production path from erax_production_renderer.py
    ref_full = cv2.resize(lowres_mask.astype(np.uint8), (640, 360), interpolation=cv2.INTER_NEAREST) > 0
    ref_full = cv2.morphologyEx(ref_full.astype(np.uint8), cv2.MORPH_CLOSE, _STRUCTURING_ELEMENT_7) > 0
    ref_out = gpu_blur_frame(frame, ref_full, kernel=101, feather=12, dilation=18, device=device)

    # SafeVision 2.0 standalone compositor
    v2_out = apply_approved_gpu_blur(frame, lowres_mask, kernel=101, feather=12, dilation=18, device=device)

    assert v2_out.shape == ref_out.shape
    assert np.array_equal(v2_out, ref_out)


def test_v2_nv12_roi_blur_preserves_unblurred_pixels_and_blurs_mask() -> None:
    rng = np.random.default_rng(7)
    h, w = 360, 640
    bgr = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
    i420 = cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV_I420)
    y = i420[:h, :]
    u = i420[h : h + h // 4, :].reshape(h // 2, w // 2)
    v = i420[h + h // 4 :, :].reshape(h // 2, w // 2)
    uv = np.empty((h // 2, w), dtype=np.uint8)
    uv[:, 0::2] = u
    uv[:, 1::2] = v
    raw_nv12 = np.vstack([y, uv]).tobytes()

    lowres_mask = np.zeros((90, 160), dtype=np.bool_)
    lowres_mask[40:50, 75:85] = True  # Small center box
    device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")

    out_nv12 = apply_approved_gpu_blur_nv12_roi(
        raw_nv12, w, h, lowres_mask, kernel=51, feather=12, dilation=18, device=device
    )
    assert len(out_nv12) == len(raw_nv12)
    in_arr = np.frombuffer(raw_nv12, dtype=np.uint8).reshape((h * 3 // 2, w))
    out_arr = np.frombuffer(out_nv12, dtype=np.uint8).reshape((h * 3 // 2, w))
    # Far corner pixels outside ROI must be 100% bit-exact untouched NV12!
    assert np.array_equal(in_arr[:40, :40], out_arr[:40, :40])
    # Center masked region must be visibly blurred!
    assert float(np.mean(np.abs(in_arr[160:200, 300:340].astype(np.float32) - out_arr[160:200, 300:340].astype(np.float32)))) > 10.0


def test_profanity_audio_filter_relative_to_seek() -> None:
    events = [
        ProfanityEventRecord(0, "fuck", 10.0, 10.4, 9.98, 10.46),
        ProfanityEventRecord(0, "fucking", 100.0, 100.5, 99.98, 100.56),
        ProfanityEventRecord(0, "fucker", 125.0, 125.4, 124.98, 125.46),
    ]
    # Window [95.0, 125.2] should include event 2 (4.98..5.56) and clamped event 3 (29.98..30.20)
    flt = build_profanity_audio_filter(events, seek_start_sec=95.0, window_duration_sec=30.2)
    assert flt == "asetpts=PTS-STARTPTS,volume=enable='between(t,4.980,5.560)+between(t,29.980,30.200)':volume=0"
    assert build_profanity_audio_filter(events, seek_start_sec=200.0, window_duration_sec=30.0) is None


def test_path_validation_and_temp_cleanup_security(tmp_path: Path) -> None:
    allowed = tmp_path / "movies"
    outside = tmp_path / "secret"
    allowed.mkdir()
    outside.mkdir()
    good_movie = allowed / "movie.mp4"
    good_movie.write_bytes(b"movie-bytes")
    secret_file = outside / "secret.txt"
    secret_file.write_bytes(b"secret")

    assert validate_allowed_movie_path(good_movie, [allowed]) == good_movie.resolve()

    with pytest.raises(PermissionError):
        validate_allowed_movie_path(allowed / ".." / "secret" / "secret.txt", [allowed])
    with pytest.raises(PermissionError):
        validate_allowed_movie_path(secret_file, [allowed])
    with pytest.raises(PermissionError):
        validate_allowed_movie_path("bad\x00path.mp4", [allowed])

    temp_root = tmp_path / "temp_streams"
    sess_dir = temp_root / "sess1"
    sess_dir.mkdir(parents=True)
    (sess_dir / "seg_00001.ts").write_bytes(b"ts")
    assert cleanup_temp_session_dir(sess_dir, temp_root) is True
    assert not sess_dir.exists()

    with pytest.raises(ValueError):
        cleanup_temp_session_dir(outside, temp_root)


def test_streaming_server_auth_original_mode_and_cleanup(tmp_path: Path) -> None:
    movies_dir = tmp_path / "movies"
    movies_dir.mkdir()
    movie_file = movies_dir / "demo.mp4"
    original_bytes = b"ORIGINAL_UNTOUCHED_PAYLOAD" * 64
    movie_file.write_bytes(original_bytes)
    fp, size = compute_fast_file_fingerprint(movie_file)

    db_path = tmp_path / "meta.sqlite"
    with SafeVisionMetadataCache(db_path) as cache:
        movie = MovieIdentity(fp, str(movie_file), size, 120.0, 24, 1, 1920, 1080)
        run = cache.create_or_resume_run(movie, {"m": "v1"}, {"k": 401}, {"lead": 20})
        cache.finalize_run(run.run_id)
        run_id = run.run_id

    cfg = StreamingServiceConfig(
        cache_db_path=db_path,
        allowed_movie_roots=[movies_dir],
        temp_root=tmp_path / "sessions",
        auth_token="test-secret-token",
        plex_token=None,
    )
    app = create_streaming_app(cfg)

    async def _exercise() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
            # Unauthenticated API call rejected
            assert (await client.get("/api/movies")).status_code == 401

            headers = {"Authorization": "Bearer test-secret-token"}
            res = await client.get("/api/movies", headers=headers)
            assert res.status_code == 200
            assert len(res.json()["movies"]) == 1
            assert res.json()["movies"][0]["modes_available"] == ["ORIGINAL", "SAFEVISION_EDITED"]

            # Create ORIGINAL session and verify original movie served read-only and unchanged
            sess_res = await client.post(
                f"/api/sessions?run_id={run_id}&mode=ORIGINAL",
                headers=headers,
            )
            assert sess_res.status_code == 200
            sess = sess_res.json()
            dl = await client.get(sess["stream_url"], headers=headers)
            assert dl.status_code == 200
            assert dl.content == original_bytes
            assert movie_file.read_bytes() == original_bytes

            # Delete session cleans up temp folder
            del_res = await client.delete(f"/api/sessions/{sess['session_id']}", headers=headers)
            assert del_res.status_code == 200 and del_res.json()["cleaned"] is True
            assert not Path(sess["session_dir"]).exists()

            # Plex endpoint cleanly reports unconfigured state
            plex_res = await client.get("/api/plex/library", headers=headers)
            assert plex_res.status_code == 200
            assert plex_res.json()["configured"] is False

    asyncio.run(_exercise())
