"""Unit tests for the SafeVision 2.0 3-layer false-positive suppression filter."""

from __future__ import annotations

import numpy as np

from movie_content_filter.v2.clip_verifier import ChestClipScore, ScreenNudityClipScore
from movie_content_filter.v2.fp_filter import FPFilterConfig, filter_window_detections


def _det(
    frame: int,
    norm_cls: str,
    conf: float,
    box: list[int],
    *,
    variants: list[str] | None = None,
    source_class: str = "nipple",
) -> dict:
    v = variants or ["original", "gamma"]
    return {
        "frame_number": frame,
        "clip_seconds": frame / 24.0,
        "movie_seconds": frame / 24.0,
        "source_class": source_class,
        "normalized_class": norm_cls,
        "confidence": conf,
        "box": box,
        "variants": v,
        "variant_count": len(v),
        "spatial_candidate": True,
    }


def test_male_chest_and_non_nude_vetoes_suppress_false_positives() -> None:
    dets = [
        # Male chest (EraX nipple + YOLO26 residual) overlapped by MALE_BREAST_EXPOSED
        _det(10, "NIPPLE_EXPOSED", 0.42, [420, 320, 480, 380]),
        _det(12, "NIPPLE_EXPOSED", 0.55, [400, 300, 520, 420], variants=["yolo26_fullframe"], source_class="FEMALE_BREAST_EXPOSED"),
        # Hands close-up overlapped by HAND
        _det(20, "NIPPLE_EXPOSED", 0.35, [500, 400, 620, 520]),
        # Girl stomach overlapped by BELLY_EXPOSED
        _det(30, "NIPPLE_EXPOSED", 0.38, [600, 450, 760, 600]),
        # Guy's shorts misclassified as low-conf vagina, overlapped by FEMALE_GENITALIA_COVERED
        _det(40, "FEMALE_GENITALIA_EXPOSED", 0.25, [700, 650, 820, 770], source_class="vagina"),
        # Nipple directly under FACE_MALE (no female face)
        _det(50, "NIPPLE_EXPOSED", 0.40, [320, 340, 380, 400]),
    ]
    ctx = {
        10: [("MALE_BREAST_EXPOSED", 0.68, [390, 290, 530, 430])],
        12: [("MALE_BREAST_EXPOSED", 0.75, [395, 295, 525, 425])],
        20: [("HAND", 0.85, [480, 380, 640, 540])],
        30: [("BELLY_EXPOSED", 0.81, [580, 430, 780, 620])],
        40: [("FEMALE_GENITALIA_COVERED", 0.66, [690, 640, 830, 780])],
        50: [("FACE_MALE", 0.84, [300, 100, 420, 220])],
    }
    kept, stats = filter_window_detections(
        detections=dets,
        yolo26_context_by_frame=ctx,
        frames=None,
        cfg=FPFilterConfig(enable_640m_verifier=False),
    )
    assert kept == []
    assert stats.dropped_layer1_male_breast_veto == 2
    assert stats.dropped_layer1_non_nude_veto == 3
    assert stats.dropped_layer1_male_torso_context == 1


def test_real_exposed_female_breast_kept_by_640m_verifier() -> None:
    dummy_frames = [np.zeros((1040, 1920, 3), dtype=np.uint8) for _ in range(30)]
    dets = [
        _det(4, "NIPPLE_EXPOSED", 0.62, [800, 400, 940, 540], variants=["yolo26_fullframe"], source_class="FEMALE_BREAST_EXPOSED"),
        _det(6, "NIPPLE_EXPOSED", 0.34, [820, 420, 910, 500], variants=["original", "gamma", "clahe"]),
        _det(8, "NIPPLE_EXPOSED", 0.78, [805, 405, 945, 545], variants=["yolo26_fullframe"], source_class="FEMALE_BREAST_EXPOSED"),
    ]
    ctx = {
        4: [("FACE_FEMALE", 0.88, [780, 120, 930, 270]), ("FEMALE_BREAST_EXPOSED", 0.62, [800, 400, 940, 540])],
        6: [("FACE_FEMALE", 0.89, [780, 120, 930, 270])],
        8: [("FACE_FEMALE", 0.90, [780, 120, 930, 270]), ("FEMALE_BREAST_EXPOSED", 0.78, [805, 405, 945, 545])],
    }

    def fake_640m(_frame: np.ndarray):
        return [("FEMALE_BREAST_EXPOSED", 0.58, [795.0, 395.0, 950.0, 550.0])]

    kept, stats = filter_window_detections(
        detections=dets,
        yolo26_context_by_frame=ctx,
        frames=dummy_frames,
        verifier_fn=fake_640m,
    )
    assert len(kept) == 3
    assert stats.tracks_kept_640m_confirmed == 1
    assert stats.tracks_rejected_640m_male_breast == 0


def test_640m_rejects_male_chest_that_bypassed_yolo26() -> None:
    dummy_frames = [np.zeros((1040, 1920, 3), dtype=np.uint8) for _ in range(30)]
    dets = [
        _det(10, "NIPPLE_EXPOSED", 0.45, [500, 300, 620, 420], variants=["yolo26_fullframe"], source_class="FEMALE_BREAST_EXPOSED"),
        _det(12, "NIPPLE_EXPOSED", 0.48, [505, 305, 625, 425], variants=["yolo26_fullframe"], source_class="FEMALE_BREAST_EXPOSED"),
    ]

    def fake_640m(_frame: np.ndarray):
        return [("MALE_BREAST_EXPOSED", 0.64, [490.0, 290.0, 640.0, 440.0])]

    kept, stats = filter_window_detections(
        detections=dets,
        yolo26_context_by_frame={10: [], 12: []},
        frames=dummy_frames,
        verifier_fn=fake_640m,
    )
    assert kept == []
    assert stats.tracks_rejected_640m_male_breast == 1


def test_lowlight_dual_detector_safety_net_preserves_unconfirmed_real_nudity() -> None:
    dummy_frames = [np.zeros((1040, 1920, 3), dtype=np.uint8) for _ in range(30)]
    dets = []
    for fn in (2, 4, 6, 8):
        dets.append(_det(fn, "NIPPLE_EXPOSED", 0.36, [600, 350, 700, 450], variants=["original", "gamma", "clahe"]))
        dets.append(_det(fn, "NIPPLE_EXPOSED", 0.72, [590, 340, 710, 460], variants=["yolo26_fullframe"], source_class="FEMALE_BREAST_EXPOSED"))

    # 640m misses in very dark frame (returns empty), no male-breast veto -> dual-detector safety net keeps it!
    kept, stats = filter_window_detections(
        detections=dets,
        yolo26_context_by_frame={fn: [("FACE_FEMALE", 0.80, [580, 100, 700, 220])] for fn in (2, 4, 6, 8)},
        frames=dummy_frames,
        verifier_fn=lambda _f: [],
    )
    assert len(kept) == 8
    assert stats.tracks_kept_dual_detector_safety == 1


def test_640m_male_face_torso_and_same_torso_pec_veto_block_side_profile_male() -> None:
    """Reproduces W4 side-profile shirtless male (Jim in bed) and W1 male next to female."""
    dummy_frames = [np.zeros((1040, 1920, 3), dtype=np.uint8) for _ in range(30)]
    # Far pec detected as FEMALE_BREAST_EXPOSED while near pec has MALE_BREAST_EXPOSED (same torso)
    dets_w4 = [
        _det(10, "NIPPLE_EXPOSED", 0.68, [1102, 429, 1208, 539], variants=["yolo26_fullframe"], source_class="FEMALE_BREAST_EXPOSED"),
        _det(12, "NIPPLE_EXPOSED", 0.70, [1104, 432, 1209, 541], variants=["yolo26_fullframe"], source_class="FEMALE_BREAST_EXPOSED"),
    ]
    ctx_w4 = {
        10: [("MALE_BREAST_EXPOSED", 0.57, [1142, 486, 1306, 623]), ("FACE_FEMALE", 0.60, [1190, 202, 1361, 384])],
        12: [("MALE_BREAST_EXPOSED", 0.60, [1143, 489, 1308, 632]), ("FACE_FEMALE", 0.78, [1191, 207, 1365, 385])],
    }
    kept_w4, stats_w4 = filter_window_detections(
        detections=dets_w4, yolo26_context_by_frame=ctx_w4, frames=dummy_frames, verifier_fn=lambda _f: []
    )
    assert kept_w4 == []
    assert stats_w4.dropped_layer1_male_breast_veto == 2

    # W1 case: YOLO26 mislabels male face as FACE_FEMALE, 640m correctly labels FACE_MALE above chest!
    dets_w1 = [
        _det(6, "NIPPLE_EXPOSED", 0.79, [242, 691, 554, 914], variants=["yolo26_fullframe"], source_class="FEMALE_BREAST_EXPOSED"),
        _det(8, "NIPPLE_EXPOSED", 0.75, [245, 695, 550, 910], variants=["yolo26_fullframe"], source_class="FEMALE_BREAST_EXPOSED"),
    ]
    ctx_w1 = {
        6: [("FACE_FEMALE", 0.89, [277, 168, 612, 490])],
        8: [("FACE_FEMALE", 0.90, [280, 170, 610, 492])],
    }

    def fake_640m_w1(_frame: np.ndarray):
        return [
            ("FACE_MALE", 0.737, [295.0, 181.0, 589.0, 486.0]),
            ("FACE_FEMALE", 0.83, [1127.0, 308.0, 1438.0, 571.0]),
            ("FEMALE_BREAST_EXPOSED", 0.565, [243.0, 713.0, 542.0, 910.0]),
        ]

    kept_w1, stats_w1 = filter_window_detections(
        detections=dets_w1, yolo26_context_by_frame=ctx_w1, frames=dummy_frames, verifier_fn=fake_640m_w1
    )
    assert kept_w1 == []
    assert stats_w1.tracks_rejected_640m_male_breast == 1


def test_hand_near_real_female_breast_does_not_veto_strong_detection() -> None:
    dummy_frames = [np.zeros((1040, 1920, 3), dtype=np.uint8) for _ in range(20)]
    dets = [
        _det(4, "NIPPLE_EXPOSED", 0.82, [148, 710, 404, 934], variants=["yolo26_fullframe"], source_class="FEMALE_BREAST_EXPOSED"),
        _det(6, "NIPPLE_EXPOSED", 0.79, [152, 712, 408, 936], variants=["yolo26_fullframe"], source_class="FEMALE_BREAST_EXPOSED"),
    ]
    ctx = {
        4: [("FACE_FEMALE", 0.90, [241, 168, 603, 483]), ("HAND", 0.78, [120, 760, 402, 990])],
        6: [("FACE_FEMALE", 0.91, [245, 170, 605, 485]), ("HAND", 0.80, [125, 765, 405, 992])],
    }

    def fake_640m_w5(_frame: np.ndarray):
        return [
            ("FACE_FEMALE", 0.857, [271.0, 174.0, 582.0, 469.0]),
            ("FEMALE_BREAST_EXPOSED", 0.547, [151.0, 701.0, 395.0, 925.0]),
        ]

    kept, stats = filter_window_detections(
        detections=dets, yolo26_context_by_frame=ctx, frames=dummy_frames, verifier_fn=fake_640m_w5
    )
    assert len(kept) == 2
    assert stats.tracks_kept_640m_confirmed == 1


def test_640m_male_face_majority_vote_overrides_single_female_face_glitch() -> None:
    """Fix #1a: A single spurious FACE_FEMALE frame no longer breaks a 3-to-1 FACE_MALE track veto."""
    dummy_frames = [np.zeros((1040, 1920, 3), dtype=np.uint8) for _ in range(40)]
    dets = [
        _det(fn, "NIPPLE_EXPOSED", 0.72, [1050, 630, 1280, 820], variants=["yolo26_fullframe"], source_class="FEMALE_BREAST_EXPOSED")
        for fn in (2, 8, 14, 20)
    ]
    call_idx = {"n": 0}

    def fake_640m(_frame: np.ndarray):
        i = call_idx["n"]
        call_idx["n"] += 1
        face_cls = "FACE_FEMALE" if i == 0 else "FACE_MALE"
        return [
            (face_cls, 0.74, [1060.0, 260.0, 1270.0, 480.0]),
            ("FEMALE_BREAST_EXPOSED", 0.56, [1055.0, 635.0, 1275.0, 815.0]),
        ]

    kept, stats = filter_window_detections(
        detections=dets,
        yolo26_context_by_frame={fn: [] for fn in (2, 8, 14, 20)},
        frames=dummy_frames,
        verifier_fn=fake_640m,
    )
    assert kept == []
    assert stats.tracks_rejected_640m_male_breast == 1
    assert stats.veto_reason_counts.get("640M_UNDER_FACE_MALE_VETO") == 1


def test_clip_male_chest_veto_blocks_downward_male_and_preserves_female_breasts() -> None:
    """Fix #1b: OpenCLIP person-crop verifier rejects downward-looking shirtless male while keeping female breasts."""
    dummy_frames = [np.zeros((1040, 1920, 3), dtype=np.uint8) for _ in range(30)]
    dets = [
        _det(4, "NIPPLE_EXPOSED", 0.78, [1380, 710, 1660, 920], variants=["yolo26_fullframe"], source_class="FEMALE_BREAST_EXPOSED"),
        _det(6, "NIPPLE_EXPOSED", 0.75, [1385, 712, 1662, 922], variants=["yolo26_fullframe"], source_class="FEMALE_BREAST_EXPOSED"),
    ]

    def fake_640m_fooled(_frame: np.ndarray):
        return [
            ("FACE_FEMALE", 0.69, [1390.0, 320.0, 1640.0, 560.0]),
            ("FEMALE_BREAST_EXPOSED", 0.56, [1382.0, 712.0, 1658.0, 918.0]),
        ]

    class FakeMaleClip:
        def verify_chest_region(self, _frame, _box):
            return ChestClipScore(male_prob=0.999, female_breast_prob=0.000, clothed_other_prob=0.001)

    kept_male, stats_male = filter_window_detections(
        detections=dets,
        yolo26_context_by_frame={4: [], 6: []},
        frames=dummy_frames,
        verifier_fn=fake_640m_fooled,
        clip_verifier=FakeMaleClip(),
        cfg=FPFilterConfig(enable_clip_male_veto=True),
    )
    assert kept_male == []
    assert stats_male.tracks_rejected_clip_male_chest == 1
    assert stats_male.veto_reason_counts.get("CLIP_SHIRTLESS_MALE_VETO") == 1

    class FakeFemaleClip:
        def verify_chest_region(self, _frame, _box):
            return ChestClipScore(male_prob=0.002, female_breast_prob=0.985, clothed_other_prob=0.013)

    kept_fem, stats_fem = filter_window_detections(
        detections=dets,
        yolo26_context_by_frame={4: [], 6: []},
        frames=dummy_frames,
        verifier_fn=fake_640m_fooled,
        clip_verifier=FakeFemaleClip(),
        cfg=FPFilterConfig(enable_clip_male_veto=True),
    )
    assert len(kept_fem) == 2
    assert stats_fem.tracks_kept_640m_confirmed == 1
    assert stats_fem.tracks_rejected_clip_male_chest == 0


def test_clip_degraded_screen_recovery_confirms_tv_nudity_and_rejects_flicker_and_clothed() -> None:
    """Fix #2: Recovers confirmed >=2-frame TV nudity on EraX make_love; rejects 1-frame flicker and clothed kissing."""
    # Dark bedroom with bright illuminated TV screen in center (so is_illuminated_screen_frame is True)
    tv_frame = np.full((120, 160, 3), 5, dtype=np.uint8)
    tv_frame[20:100, 35:125] = 95
    dummy_frames = [tv_frame.copy() for _ in range(60)]
    erax_ctx = {fn: 0.20 for fn in range(10, 35)}

    # Case A: Real CRT TV topless scene (>=2 confirmed frames) with zero spatial detections
    class FakeTVPositiveClip:
        def verify_degraded_screen_nudity(self, _frame):
            return ScreenNudityClipScore(full_pos_prob=0.98, crop_pos_prob=0.99, tv_box=[436, 274, 1270, 844])

    kept_tv, stats_tv = filter_window_detections(
        detections=[],
        yolo26_context_by_frame={},
        frames=dummy_frames,
        clip_verifier=FakeTVPositiveClip(),
        erax_context_frames=erax_ctx,
        cfg=FPFilterConfig(enable_clip_screen_recovery=True),
    )
    assert len(kept_tv) >= 2
    assert stats_tv.screen_recovery_detections_added == len(kept_tv)
    assert all(d["box"] == [436, 274, 1270, 844] for d in kept_tv)
    assert all(d["detection_source"] == "clip_degraded_screen_recovery" for d in kept_tv)

    # Case B: Single-frame flicker rejected (requires >= 2 confirmed frames)
    flicker_calls = {"n": 0}

    class FakeFlickerClip:
        def verify_degraded_screen_nudity(self, _frame):
            flicker_calls["n"] += 1
            if flicker_calls["n"] == 1:
                return ScreenNudityClipScore(full_pos_prob=0.95, crop_pos_prob=0.92, tv_box=[436, 274, 1270, 844])
            return ScreenNudityClipScore(full_pos_prob=0.12, crop_pos_prob=0.05, tv_box=[436, 274, 1270, 844])

    kept_flicker, stats_flicker = filter_window_detections(
        detections=[],
        yolo26_context_by_frame={},
        frames=dummy_frames,
        clip_verifier=FakeFlickerClip(),
        erax_context_frames=erax_ctx,
        cfg=FPFilterConfig(enable_clip_screen_recovery=True),
    )
    assert kept_flicker == []
    assert stats_flicker.screen_recovery_detections_added == 0

    # Case C: Clothed kissing bedroom scene (<0.85) -> 0 false positives
    class FakeClothedClip:
        def verify_degraded_screen_nudity(self, _frame):
            return ScreenNudityClipScore(full_pos_prob=0.31, crop_pos_prob=0.14, tv_box=[400, 250, 1400, 900])

    kept_clothed, stats_clothed = filter_window_detections(
        detections=[],
        yolo26_context_by_frame={},
        frames=dummy_frames,
        clip_verifier=FakeClothedClip(),
        erax_context_frames=erax_ctx,
        cfg=FPFilterConfig(enable_clip_screen_recovery=True),
    )
    assert kept_clothed == []
    assert stats_clothed.screen_recovery_detections_added == 0


def test_illuminated_screen_gap_sweep_recovers_tv_shot_without_normal_room_fps() -> None:
    """Gap sweep inside an active make_love chunk recovers bright-TV-in-dark-room shots while skipping normal lit rooms."""
    # Frame 0..23: normal lit room (bright borders -> must NOT trigger gap sweep)
    lit_room = np.full((120, 160, 3), 110, dtype=np.uint8)
    # Frame 24..47: dark room with bright centered CRT TV screen (border ~5, center ~95)
    dark_tv = np.full((120, 160, 3), 5, dtype=np.uint8)
    dark_tv[20:100, 35:125] = 95

    frames = [lit_room] * 24 + [dark_tv] * 24
    # EraX make_love fired only at frame 0 (NOT during frames 24..47!)
    erax_ctx = {0: 0.25}

    class FakeTvOnlyClip:
        def verify_degraded_screen_nudity(self, frame):
            # Only return high score for dark_tv frames; even if lit_room scored high, luminance gate skips lit_room
            is_tv = int(frame[60, 5, 0]) < 20
            if is_tv:
                return ScreenNudityClipScore(full_pos_prob=0.99, crop_pos_prob=0.99, tv_box=[35, 20, 125, 100])
            return ScreenNudityClipScore(full_pos_prob=0.10, crop_pos_prob=0.10, tv_box=[0, 0, 160, 120])

    kept, stats = filter_window_detections(
        detections=[],
        yolo26_context_by_frame={},
        frames=frames,
        clip_verifier=FakeTvOnlyClip(),
        erax_context_frames=erax_ctx,
        cfg=FPFilterConfig(enable_clip_screen_recovery=True),
    )
    assert len(kept) >= 2
    assert all(int(d["frame_number"]) >= 24 for d in kept)
    assert stats.screen_recovery_detections_added == len(kept)


def test_zoomed_640m_rescues_small_distant_wide_shot_female_breast() -> None:
    """When full-frame 640m misses a <115px breast in a wide 1080p shot, zoomed 640m crop confirms it."""
    dummy_frames = [np.zeros((1040, 1920, 3), dtype=np.uint8) for _ in range(30)]
    dets = [
        _det(10, "NIPPLE_EXPOSED", 0.62, [272, 319, 344, 395], variants=["yolo26_fullframe"], source_class="FEMALE_BREAST_EXPOSED"),
        _det(12, "NIPPLE_EXPOSED", 0.60, [276, 318, 343, 395], variants=["yolo26_fullframe"], source_class="FEMALE_BREAST_EXPOSED"),
    ]

    def fake_640m(img: np.ndarray):
        # Full-frame 1920x1040 misses the tiny 72px breast; zoomed crop (<1000px wide) sees it clearly!
        if img.shape[1] >= 1900:
            return [("BUTTOCKS_EXPOSED", 0.77, [347.0, 478.0, 529.0, 621.0])]
        # Crop origin is x1=52, y1=59 -> local breast box around [220, 260, 292, 336]
        return [
            ("FEMALE_BREAST_EXPOSED", 0.38, [220.0, 260.0, 292.0, 336.0]),
            ("BUTTOCKS_EXPOSED", 0.80, [295.0, 419.0, 477.0, 562.0]),
        ]

    kept, stats = filter_window_detections(
        detections=dets,
        yolo26_context_by_frame={10: [], 12: []},
        frames=dummy_frames,
        verifier_fn=fake_640m,
    )
    assert len(kept) == 2
    assert stats.tracks_kept_640m_confirmed == 1
