"""Unit tests for SafeVision 2.0 Movies + TV Shows multi-library support, Kometa rules, and Companion API."""

from __future__ import annotations

import os
from pathlib import Path

from movie_content_filter.v2.auto_analyzer import (
    AutoAnalysisScheduler,
    EligibilityPolicy,
    MediaClassification,
    evaluate_eligibility,
)
from movie_content_filter.v2.cache import (
    MovieIdentity,
    SafeVisionMetadataCache,
    compute_fast_file_fingerprint,
)
from movie_content_filter.v2.media_library import (
    DEFAULT_MOVIE_LIBRARY_PATH,
    DEFAULT_TV_LIBRARY_PATH,
    LibraryConfig,
    MediaCatalog,
    per_item_cache_path,
)


def test_default_library_config_uses_rtx5070_movie_and_tv_paths(tmp_path: Path) -> None:
    cfg = LibraryConfig()
    assert cfg.unattended_auto_processing_enabled is False
    by_type = {f.media_type: Path(f.path) for f in cfg.folders}
    assert by_type["movie"] == DEFAULT_MOVIE_LIBRARY_PATH == Path(r"D:\Movies")
    assert by_type["tv"] == DEFAULT_TV_LIBRARY_PATH == Path(r"E:\TV SHOWS")

    # Supports adding future additional folders and persisting cleanly for the Windows app
    added = cfg.add_folder(name="4K Movies", media_type="movie", path=str(tmp_path / "4K"))
    assert added.media_type == "movie"
    saved = cfg.save(tmp_path / "libraries.json")
    reloaded = LibraryConfig.load(saved)
    assert len(reloaded.folders) == 3
    assert reloaded.unattended_auto_processing_enabled is False


def test_tv_series_season_episode_organization_and_independent_caches(tmp_path: Path) -> None:
    movies_dir = tmp_path / "Movies"
    tv_dir = tmp_path / "TV SHOWS"
    cache_root = tmp_path / "cache"

    # Movie fixture
    ap2_dir = movies_dir / "American Pie 2 (2001) [1080p] [YTS.AG]"
    ap2_dir.mkdir(parents=True)
    ap2_file = ap2_dir / "American.Pie.2.2001.1080p.BluRay.x264-[YTS.AG].mp4"
    ap2_file.write_bytes(b"AP2_MOVIE_BYTES" * 128)

    # Real-world TV Show layouts matching E:\TV SHOWS
    # 1. Separate root season packs (Bluey Season 1 + Season 2 -> MUST merge into ONE series)
    b_s1 = tv_dir / "Bluey (2018) Season 1 S01 (1080p DSNP WEB-DL x265)"
    b_s2 = tv_dir / "Bluey (2018) Season 2 S02 (1080p DSNP WEB-DL x265)"
    b_s1.mkdir(parents=True)
    b_s2.mkdir(parents=True)
    (b_s1 / "Bluey (2018) - S01E01 - Magic Xylophone.mkv").write_bytes(b"BLUEY1" * 64)
    (b_s1 / "Bluey (2018) - S01E02 - Hospital.mkv").write_bytes(b"BLUEY2" * 64)
    (b_s2 / "Bluey (2018) - S02E01 - Dance Mode.mkv").write_bytes(b"BLUEY3" * 64)

    # 2. Flat series folder with Specials (Season 0) + Season 1
    bsg = tv_dir / "Battlestar Galactica"
    bsg.mkdir(parents=True)
    ep_spec = bsg / "S00E01  Pilot 1.CLEAN.mkv"
    ep_s1e1 = bsg / "S01E01  33.CLEAN.mkv"
    ep_spec.write_bytes(b"BSG0" * 64)
    ep_s1e1.write_bytes(b"BSG1" * 64)

    # 3. Standard Season folder with Plex DVR .ts files
    agt = tv_dir / "America's Got Talent (2006)" / "Season 20"
    agt.mkdir(parents=True)
    (agt / "America's Got Talent (2006) - S20E12 - Quarterfinals 1.ts").write_bytes(b"AGT1" * 64)

    # 4. Ignored folders (.grab, Featurettes, Screens) MUST be skipped
    (tv_dir / ".grab" / "abc").mkdir(parents=True)
    (tv_dir / ".grab" / "abc" / "temp.ts").write_bytes(b"GRAB" * 64)
    (tv_dir / "Battlestar Galactica" / "Featurettes").mkdir(parents=True)
    (tv_dir / "Battlestar Galactica" / "Featurettes" / "MakingOf.mkv").write_bytes(b"FEAT" * 64)

    # Create a validated cache ONLY for Battlestar Galactica S01E01 (not S00E01) to prove independent per-episode caches
    ep_cache_db = per_item_cache_path(cache_root, "tv", ep_s1e1, series_title="Battlestar Galactica", season_number=1)
    ep_fp, ep_size = compute_fast_file_fingerprint(ep_s1e1)
    with SafeVisionMetadataCache(ep_cache_db) as c:
        r = c.create_or_resume_run(
            MovieIdentity(ep_fp, str(ep_s1e1.resolve()), ep_size, 2640.0, 24, 1, 1920, 1080),
            {"whisper": "large-v3"},
            {"blur_kernel": 401},
            {"lead_ms": 20, "tail_ms": 60},
        )
        c.finalize_run(r.run_id)

    cfg = LibraryConfig(cache_root=str(cache_root))
    cfg.folders = []
    cfg.add_folder(name="Movies", media_type="movie", path=str(movies_dir))
    cfg.add_folder(name="TV Shows", media_type="tv", path=str(tv_dir))

    catalog = MediaCatalog(cfg)
    summary = catalog.refresh(query_plex=False)

    assert summary["movies_count"] == 1
    assert summary["tv_series_count"] == 3  # Bluey (merged!), Battlestar Galactica, America's Got Talent
    assert summary["tv_episodes_count"] == 6  # .grab and Featurettes excluded!
    assert summary["analyzed_tv_episodes_count"] == 1

    # Verify Bluey merged into ONE series with Seasons 1 & 2
    bluey = next(s for s in catalog.series if s.title == "Bluey")
    assert [s.season_number for s in bluey.seasons] == [1, 2]
    assert len(bluey.seasons[0].episodes) == 2
    assert len(bluey.seasons[1].episodes) == 1

    # Verify Battlestar Galactica has Season 0 (Specials) + Season 1, and ONLY S01E01 is analyzed with its own separate SQLite cache
    bsg_ser = next(s for s in catalog.series if s.title == "Battlestar Galactica")
    assert [s.season_number for s in bsg_ser.seasons] == [0, 1]
    assert bsg_ser.seasons[0].title == "Specials"
    assert bsg_ser.seasons[0].episodes[0].analyzed is False
    assert bsg_ser.seasons[1].episodes[0].analyzed is True
    assert bsg_ser.seasons[0].episodes[0].cache_db_path != bsg_ser.seasons[1].episodes[0].cache_db_path

    # Unified search works across both Movies and TV Shows
    s_movie = catalog.search("American Pie")
    assert len(s_movie["movies"]) == 1
    assert len(s_movie["tv_series"]) == 0

    s_ep = catalog.search("S02E01")
    assert len(s_ep["tv_episodes"]) == 1
    assert s_ep["tv_episodes"][0]["series_title"] == "Bluey"


def test_separate_movie_vs_tv_kometa_eligibility_and_unattended_lock(tmp_path: Path) -> None:
    policy = EligibilityPolicy()
    assert policy.unattended_processing_enabled is False

    # TV-PG with None nudity -> skipped (NOT treated like movie PG-13)
    tv_pg = evaluate_eligibility(
        MediaClassification("ep1.mkv", content_rating="TV-PG", nudity_level="None", media_type="tv"),
        policy,
    )
    assert tv_pg.eligible is False

    # TV-MA episode inheriting series Kometa label 'Sex & Nudity: Moderate' -> both profanity & blur
    tv_ma = evaluate_eligibility(
        MediaClassification(
            "ep2.mkv",
            content_rating="Unknown",
            nudity_level="Unknown",
            media_type="tv",
            series_title="Breaking Bad",
            season_number=1,
            episode_number=1,
            series_content_rating="TV-MA",
            series_kometa_labels=("Sex & Nudity: Moderate",),
        ),
        policy,
    )
    assert tv_ma.eligible is True
    assert tv_ma.run_profanity is True
    assert tv_ma.run_nudity_blur is True

    # Live Plex/Kometa collection 'Nudity Auto-Scan' triggers nudity blur for both Movies and TV
    auto_scan_tv = evaluate_eligibility(
        MediaClassification("ep3.mkv", content_rating="TV-14", kometa_labels=("Nudity Auto-Scan",), media_type="tv"),
        policy,
    )
    assert auto_scan_tv.eligible is True
    assert auto_scan_tv.run_profanity is True
    assert auto_scan_tv.run_nudity_blur is True

    # Neither Unrated Movie nor Unrated TV blurs without explicit Moderate/Severe nudity!
    unrated_movie = evaluate_eligibility(MediaClassification("m.mp4", "Unrated", "Unknown", media_type="movie"), policy)
    unrated_tv = evaluate_eligibility(MediaClassification("t.mkv", "TV-NR", "Unknown", media_type="tv"), policy)
    assert unrated_movie.run_nudity_blur is False
    assert unrated_tv.run_nudity_blur is False

    # Any TV episode with ANY f-word (even TV-PG!) MUST process profanity only (and NOT blur)
    tv_pg_fword = evaluate_eligibility(
        MediaClassification("ep_f.mkv", content_rating="TV-PG", nudity_level="None", media_type="tv", has_f_word=True, f_word_count=1),
        policy,
    )
    assert tv_pg_fword.eligible is True
    assert tv_pg_fword.processing_mode == "PROFANITY_ONLY"
    assert tv_pg_fword.run_profanity is True
    assert tv_pg_fword.run_nudity_blur is False

    # Queue supports independent TV episodes + strictly blocks unattended ticks while disabled
    ep_file = tmp_path / "ep2.mkv"
    ep_file.write_bytes(b"TV_EPISODE_BYTES" * 128)
    os.utime(ep_file, (1_700_000_000.0, 1_700_000_000.0))

    qdb = tmp_path / "queue.sqlite"
    with AutoAnalysisScheduler(qdb, policy) as sched:
        job = sched.evaluate_and_enqueue(
            MediaClassification(
                str(ep_file),
                content_rating="TV-MA",
                nudity_level="Strong",
                title="Breaking Bad S01E01 - Pilot",
                media_type="tv",
                series_title="Breaking Bad",
                season_number=1,
                episode_number=1,
                cache_db_path=str(tmp_path / "caches" / "bb_s01e01.sqlite"),
            )
        )
        assert job.status == "QUEUED"
        assert job.media_type == "tv"
        assert job.series_title == "Breaking Bad"
        assert job.season_number == 1 and job.episode_number == 1
        assert job.cache_db_path is not None and job.cache_db_path.endswith("bb_s01e01.sqlite")

        # Unattended tick MUST refuse to execute while unattended_processing_enabled=False
        ran = sched.run_unattended_tick(lambda _j: "should-never-run")
        assert ran is None
        assert sched.queue_summary()["unattended_processing_enabled"] is False
