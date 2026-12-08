"""Automated tests for SafeVision 2.0 automatic background analysis & Kometa eligibility rules."""

from __future__ import annotations

import os
from pathlib import Path

from movie_content_filter.v2.auto_analyzer import (
    AutoAnalysisScheduler,
    EligibilityPolicy,
    MovieClassification,
    PROCESSING_MODE_BLUR_ONLY,
    PROCESSING_MODE_BOTH,
    PROCESSING_MODE_PROFANITY_ONLY,
    PROCESSING_MODE_SKIP,
    evaluate_eligibility,
    find_f_words_in_text,
    scan_subtitles_for_f_words,
)
from movie_content_filter.v2.cache import (
    MovieIdentity,
    SafeVisionMetadataCache,
    compute_fast_file_fingerprint,
)


def test_kometa_policy_eligibility_rules() -> None:
    profile = Path(r"E:\movie-content-filter\SafeVision-1.0.0\profiles\Bryan-Production-Approved.json")
    policy = EligibilityPolicy.from_bryan_profile(profile)

    # G-rated with no nudity -> SKIP (not processed at all)
    g_movie = evaluate_eligibility(MovieClassification("g.mp4", "G", "None"), policy)
    assert g_movie.eligible is False
    assert g_movie.processing_mode == PROCESSING_MODE_SKIP
    assert g_movie.run_profanity is False
    assert g_movie.run_nudity_blur is False

    # PG-13 with Mild nudity -> PROFANITY_ONLY (Mild nudity is NOT blurred)
    pg13 = evaluate_eligibility(MovieClassification("pg13.mp4", "PG-13", "Mild"), policy)
    assert pg13.eligible is True
    assert pg13.processing_mode == PROCESSING_MODE_PROFANITY_ONLY
    assert pg13.run_profanity is True
    assert pg13.run_nudity_blur is False

    # R with Severe nudity (via Kometa label) -> BOTH profanity and blur
    r_movie = evaluate_eligibility(
        MovieClassification("r.mp4", "R", "Unknown", kometa_labels=("Sex & Nudity: Severe",)),
        policy,
    )
    assert r_movie.eligible is True
    assert r_movie.processing_mode == PROCESSING_MODE_BOTH
    assert r_movie.run_profanity is True
    assert r_movie.run_nudity_blur is True

    # Unrated with unknown nudity -> NO automatic nudity blur (strict Moderate/Severe only!)
    unrated = evaluate_eligibility(MovieClassification("u.mp4", "Unrated", "Unknown"), policy)
    assert unrated.eligible is True
    assert unrated.processing_mode == PROCESSING_MODE_PROFANITY_ONLY
    assert unrated.run_profanity is True
    assert unrated.run_nudity_blur is False

    # Bare 'Scan Me' without Moderate/Severe nudity label -> NO nudity blur
    scan_me_only = evaluate_eligibility(
        MovieClassification("sm.mp4", "R", "Unknown", kometa_labels=("Scan Me",), has_f_word=False),
        policy,
    )
    assert scan_me_only.eligible is False
    assert scan_me_only.processing_mode == PROCESSING_MODE_SKIP

    # Verified 0 f-words + Moderate nudity -> BLUR_ONLY
    blur_only = evaluate_eligibility(
        MovieClassification("b.mp4", "PG-13", "Unknown", kometa_labels=("Nudity:Moderate",), has_f_word=False),
        policy,
    )
    assert blur_only.eligible is True
    assert blur_only.processing_mode == PROCESSING_MODE_BLUR_ONLY
    assert blur_only.run_profanity is False
    assert blur_only.run_nudity_blur is True

    # Verified 0 f-words + NO Moderate/Severe nudity (even if rated R) -> SKIP completely
    r_clean = evaluate_eligibility(
        MovieClassification("rc.mp4", "R", "Mild", has_f_word=False),
        policy,
    )
    assert r_clean.eligible is False
    assert r_clean.processing_mode == PROCESSING_MODE_SKIP

    # Explicit opt-in override for unrated blur still works if configured
    custom = EligibilityPolicy(include_unrated_for_blur=True)
    unrated_custom = evaluate_eligibility(MovieClassification("u.mp4", "NR", "Unknown"), custom)
    assert unrated_custom.run_profanity is True
    assert unrated_custom.run_nudity_blur is True
    assert unrated_custom.processing_mode == PROCESSING_MODE_BOTH


def test_subtitle_f_word_scan_and_selective_modes(tmp_path: Path) -> None:
    assert find_f_words_in_text("What the fuck is going on? That's effing wild!") == ["fuck", "effing"]
    assert find_f_words_in_text("A completely clean family friendly script.") == []

    # TV-PG episode with a sidecar .srt containing ONE f-word -> MUST process PROFANITY_ONLY
    ep_f = tmp_path / "Show.S01E01.mkv"
    ep_f.write_bytes(b"EP_WITH_F" * 64)
    (tmp_path / "Show.S01E01.en.srt").write_text(
        "1\n00:01:02,000 --> 00:01:04,000\nOh, what the fuck!\n", encoding="utf-8"
    )
    sub_f = scan_subtitles_for_f_words(ep_f, check_embedded=False)
    assert sub_f.scanned is True
    assert sub_f.has_f_word is True
    assert sub_f.f_word_count == 1

    # R-rated movie with a clean .srt (0 f-words) and Mild nudity -> MUST SKIP completely
    mov_clean = tmp_path / "CleanDrama.2024.mp4"
    mov_clean.write_bytes(b"CLEAN_MOVIE" * 64)
    (tmp_path / "CleanDrama.2024.srt").write_text(
        "1\n00:00:10,000 --> 00:00:12,000\nHello there, nice weather today.\n", encoding="utf-8"
    )

    qdb = tmp_path / "q.sqlite"
    with AutoAnalysisScheduler(qdb, EligibilityPolicy()) as sched:
        j_tv = sched.evaluate_and_enqueue(
            MovieClassification(str(ep_f), content_rating="TV-PG", nudity_level="None", media_type="tv"),
            scan_subtitles=True,
            check_embedded_subtitles=False,
        )
        assert j_tv.status == "QUEUED"
        assert j_tv.processing_mode == PROCESSING_MODE_PROFANITY_ONLY
        assert j_tv.run_profanity is True
        assert j_tv.run_nudity_blur is False

        j_clean = sched.evaluate_and_enqueue(
            MovieClassification(str(mov_clean), content_rating="R", nudity_level="Mild", media_type="movie"),
            scan_subtitles=True,
            check_embedded_subtitles=False,
        )
        assert j_clean.status == "SKIPPED"
        assert j_clean.processing_mode == PROCESSING_MODE_SKIP


def test_auto_analysis_scheduler_dedupe_yield_and_completion(tmp_path: Path) -> None:
    lib = tmp_path / "Movies"
    lib.mkdir()
    movie_a = lib / "NewMovie (2024).mkv"
    movie_a.write_bytes(b"MOVIE_A_DATA" * 256)
    movie_g = lib / "KidsMovie (2024).mp4"
    movie_g.write_bytes(b"KIDS_DATA" * 256)
    # Ignored output artifact must never be discovered
    ignored = lib / "NewMovie (2024)_censored.mkv"
    ignored.write_bytes(b"IGNORED" * 64)

    # Make files old enough to pass quiet_file_age_seconds
    old_ts = 1_700_000_000.0
    for f in (movie_a, movie_g, ignored):
        os.utime(f, (old_ts, old_ts))

    db_path = tmp_path / "safevision.sqlite"
    policy = EligibilityPolicy(quiet_file_age_seconds=30.0)
    policy_path = policy.to_json(tmp_path / "policy.json")
    reloaded_policy = EligibilityPolicy.from_json(policy_path)

    with AutoAnalysisScheduler(db_path, reloaded_policy, telemetry_dir=tmp_path / "telemetry") as sched:
        discovered = sched.discover_library_files([lib])
        assert sorted(p.name for p in discovered) == ["KidsMovie (2024).mp4", "NewMovie (2024).mkv"]

        j1 = sched.evaluate_and_enqueue(MovieClassification(str(movie_a), "R", "Strong", title="NewMovie"))
        assert j1.status == "QUEUED"
        assert j1.run_profanity is True and j1.run_nudity_blur is True

        # Duplicate enqueue returns exact same job without creating a duplicate
        j1_dup = sched.evaluate_and_enqueue(MovieClassification(str(movie_a), "R", "Strong", title="NewMovie"))
        assert j1_dup.job_id == j1.job_id

        # Ineligible movie marked SKIPPED
        j2 = sched.evaluate_and_enqueue(MovieClassification(str(movie_g), "G", "None", title="KidsMovie"))
        assert j2.status == "SKIPPED"

        # Yields when a live streaming session is active
        assert sched.process_next_job(lambda job: "run-never", active_stream_count=1) is None

        # Runs when idle and marks COMPLETE with run_id
        def fake_analyzer(job) -> str:
            fp, size = compute_fast_file_fingerprint(job.movie_path)
            with SafeVisionMetadataCache(db_path) as c:
                run = c.create_or_resume_run(
                    MovieIdentity(fp, job.movie_path, size, 6000.0, 24, 1, 1920, 1080),
                    sched.models,
                    sched.renderer_params,
                    sched.profanity_params,
                )
                c.finalize_run(run.run_id)
                return run.run_id

        finished = sched.process_next_job(fake_analyzer, active_stream_count=0)
        assert finished is not None
        assert finished.status == "COMPLETE"
        assert finished.run_id is not None
        assert (tmp_path / "telemetry" / "status.json").is_file()
        assert (tmp_path / "telemetry" / "heartbeat.json").is_file()
