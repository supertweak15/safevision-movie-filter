"""Automated tests for SafeVision 2.0 SQLite metadata cache."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from movie_content_filter.v2.cache import (
    CURRENT_SCHEMA_VERSION,
    FrameMaskRecord,
    MovieIdentity,
    NudityDetectionRecord,
    NudityTrackRecord,
    PTSMaskIndex,
    ProfanityEventRecord,
    SafeVisionMetadataCache,
    atomic_publish_sqlite_cache,
    compute_config_fingerprint,
    compute_fast_file_fingerprint,
    decode_mask_zlib_bits,
    encode_mask_zlib_bits,
)


def _sample_movie(tmp_path: Path, name: str = "sample.mp4", content: bytes = b"0123456789abcdef" * 1024) -> tuple[Path, MovieIdentity]:
    movie_file = tmp_path / name
    movie_file.write_bytes(content)
    fp, size = compute_fast_file_fingerprint(movie_file, chunk_bytes=128)
    identity = MovieIdentity(
        source_fingerprint=fp,
        source_path=str(movie_file),
        file_size_bytes=size,
        duration_seconds=6640.676,
        fps_num=24000,
        fps_den=1001,
        width=1920,
        height=1040,
        video_stream={"codec_name": "h264", "width": 1920, "height": 1040},
        audio_stream={"codec_name": "aac", "channels": 2},
    )
    return movie_file, identity


def test_mask_zlib_bitpack_roundtrip_and_compression() -> None:
    mask = np.zeros((260, 480), dtype=np.bool_)
    mask[80:140, 150:230] = True
    blob, w, h, bbox = encode_mask_zlib_bits(mask)
    assert (w, h) == (480, 260)
    assert bbox == (150, 80, 230, 140)
    # Sparse 480x260 mask should compress to well under 2 KB
    assert len(blob) < 2048
    decoded = decode_mask_zlib_bits(blob, w, h)
    assert decoded.dtype == np.bool_
    assert np.array_equal(decoded, mask)


def test_cache_lifecycle_invalidation_resume_and_random_access(tmp_path: Path) -> None:
    _, movie = _sample_movie(tmp_path)
    db_path = tmp_path / "cache.sqlite"
    models = {"profanity": "whisper-large-v3", "nudity": "erax-v11m", "sam": "sam2.1_t"}
    renderer_params = {"blur_kernel": 401, "safety_dilation": 18, "feather": 12}
    profanity_params = {"lead_ms": 20, "tail_ms": 60, "max_interval_ms": 1200, "dedupe_ms": 80}
    cfg_fp = compute_config_fingerprint(models, renderer_params, profanity_params)

    with SafeVisionMetadataCache(db_path) as cache:
        assert cache.schema_version() == CURRENT_SCHEMA_VERSION
        run = cache.create_or_resume_run(movie, models, renderer_params, profanity_params)
        assert run.status == "IN_PROGRESS"

        # Incomplete runs must NEVER be returned as valid cache hits
        assert cache.find_valid_run(movie.source_fingerprint, cfg_fp) is None

        # Resume returns the same IN_PROGRESS run
        resumed = cache.create_or_resume_run(movie, models, renderer_params, profanity_params)
        assert resumed.run_id == run.run_id

        # Durable checkpoints
        cache.record_checkpoint(run.run_id, "candidate_masks", 1, "COMPLETE", 1.25)
        cache.record_checkpoint(run.run_id, "candidate_masks", 2, "COMPLETE", 2.50)
        assert cache.completed_checkpoints(run.run_id, "candidate_masks") == {1, 2}

        # Profanity events (20ms lead / 60ms tail)
        cache.replace_profanity_events(
            run.run_id,
            [
                ProfanityEventRecord(0, "fuck", 10.0, 10.4, 9.98, 10.46, 0.98),
                ProfanityEventRecord(0, "fucking", 500.0, 500.5, 499.98, 500.56, 0.95),
            ],
        )
        cache.add_nudity_tracks(
            run.run_id,
            [NudityTrackRecord(1, "NIPPLE_EXPOSED", 100, 120, 0.87, 3, 21)],
        )
        cache.add_nudity_detections(
            run.run_id,
            [NudityDetectionRecord(100, 4.17, "erax", "NIPPLE_EXPOSED", 0.87, 100, 100, 200, 200, 1, True)],
        )

        # Store frame masks at frames 100..105 and 5000..5002
        masks_to_write = []
        for idx in (100, 101, 102, 5000, 5001):
            m = np.zeros((260, 480), dtype=np.bool_)
            m[50:80, 60:100] = True
            blob, w, h, bbox = encode_mask_zlib_bits(m)
            ts = idx / movie.fps
            masks_to_write.append(
                FrameMaskRecord(
                    frame_index=idx,
                    pts_ms=int(round(ts * 1000)),
                    timestamp_sec=ts,
                    mask_width=w,
                    mask_height=h,
                    mask_zlib_bits=blob,
                    union_x0=bbox[0],
                    union_y0=bbox[1],
                    union_x1=bbox[2],
                    union_y1=bbox[3],
                    track_ids_csv="1",
                )
            )
        assert cache.upsert_frame_masks(run.run_id, masks_to_write) == 5

        # Finalize validates and marks COMPLETE
        final = cache.finalize_run(run.run_id)
        assert final["status"] == "COMPLETE"
        assert final["counts"]["frame_masks"] == 5
        assert final["counts"]["profanity_events"] == 2

        # Valid hit returned when everything matches
        hit = cache.find_valid_run(
            movie.source_fingerprint,
            cfg_fp,
            expected_file_size=movie.file_size_bytes,
            expected_duration=movie.duration_seconds,
        )
        assert hit is not None and hit.run_id == run.run_id

        # Invalidation checks: size change, duration change, model change, config change, schema change
        assert cache.find_valid_run(movie.source_fingerprint, cfg_fp, expected_file_size=movie.file_size_bytes + 1) is None
        assert cache.find_valid_run(movie.source_fingerprint, cfg_fp, expected_duration=movie.duration_seconds + 5.0) is None
        other_cfg = compute_config_fingerprint({"profanity": "whisper-v4"}, renderer_params, profanity_params)
        assert cache.find_valid_run(movie.source_fingerprint, other_cfg) is None
        assert cache.find_valid_run(movie.source_fingerprint, cfg_fp, schema_version=99) is None

        # Random-access range queries for seeking
        early_masks = cache.get_frame_masks_range(run.run_id, 95, 105)
        assert sorted(early_masks.keys()) == [100, 101, 102]
        late_masks = cache.get_frame_masks_range(run.run_id, 4990, 5010)
        assert sorted(late_masks.keys()) == [5000, 5001]
        early_prof = cache.get_profanity_events_range(run.run_id, 0.0, 20.0)
        assert len(early_prof) == 1 and early_prof[0].word == "fuck"

    # Atomic publish + read-only streaming mode isolation
    published = atomic_publish_sqlite_cache(db_path, tmp_path / "published.sqlite")
    with SafeVisionMetadataCache.open_readonly(published) as ro:
        assert ro.find_valid_run(movie.source_fingerprint, cfg_fp) is not None
        with pytest.raises(PermissionError):
            ro.record_checkpoint(run.run_id, "stream", 0)


def test_pts_mask_index_and_range_lookup(tmp_path: Path) -> None:
    _, movie = _sample_movie(tmp_path, name="pts_sample.mp4")
    db_path = tmp_path / "pts_cache.sqlite"
    with SafeVisionMetadataCache(db_path) as cache:
        run = cache.create_or_resume_run(movie, {"m": "v1"}, {"k": 401}, {"lead": 20})
        m = np.zeros((16, 16), dtype=np.bool_)
        m[4:8, 4:8] = True
        blob, w, h, bbox = encode_mask_zlib_bits(m)
        # Simulate real 23.976 fps demuxed source PTS values at seek boundary 3910s (+31ms offset)
        pts_values = [3910031, 3910073, 3910115]
        records = [
            FrameMaskRecord(
                frame_index=93747 + i,
                pts_ms=pts,
                timestamp_sec=pts / 1000.0,
                mask_width=w,
                mask_height=h,
                mask_zlib_bits=blob,
                union_x0=bbox[0],
                union_y0=bbox[1],
                union_x1=bbox[2],
                union_y1=bbox[3],
            )
            for i, pts in enumerate(pts_values)
        ]
        cache.upsert_frame_masks(run.run_id, records)
        cache.finalize_run(run.run_id)

        fetched = cache.get_frame_masks_pts_range(run.run_id, 3910000, 3910200)
        assert [r.pts_ms for r in fetched] == pts_values
        idx = PTSMaskIndex(fetched)
        # Exact hit
        rec, delta = idx.lookup(3910073, max_delta_ms=21)
        assert rec is not None and rec.frame_index == 93748 and delta == 0
        # Sub-frame container rounding jitter (+2 ms) still matches exact frame
        rec, delta = idx.lookup(3910075, max_delta_ms=21)
        assert rec is not None and rec.frame_index == 93748 and delta == 2
        # Unblurred adjacent frame (-42 ms before first blurred frame) MUST NOT match
        rec, delta = idx.lookup(3909989, max_delta_ms=21)
        assert rec is None and delta is None
        # Unblurred frame +42 ms after last blurred frame MUST NOT match
        rec, delta = idx.lookup(3910157, max_delta_ms=21)
        assert rec is None and delta is None
