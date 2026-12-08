"""Isolated OpenCLIP semantic verifier for SafeVision 2.0 (Fix #1 Male-Chest Veto + Fix #2 TV/Degraded Nudity Recovery).

Runs ViT-B-16 (laion2b_s34b_b88k) in FP16 on CUDA (~5 ms per crop, ~300 MiB VRAM),
strictly on sparse candidate keyframes (never every frame of a movie):
- Fix #1 (verify_chest_region): Scores a person-centered torso+head crop around a
  candidate breast box to reject shirtless male chests even when downward head pitch
  or warm lighting tricks YOLO/NudeNet face-gender classes.
- Fix #2 (verify_degraded_screen_nudity): Strictly gated dual-view (full + center crop)
  check invoked ONLY on EraX ``make_love`` frames where standard anatomy detectors found
  no exposed breasts, recovering noisy screen-within-screen female nudity while rejecting
  clothed kissing and non-nude scenes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import cv2
import numpy as np
import torch
from PIL import Image

_MALE_CHEST_PROMPTS = [
    "a shirtless man showing his bare male chest in a movie",
    "a close-up of a man's bare chest, pectorals, and shoulders",
]
_CLOTHED_OR_OTHER_PROMPTS = [
    "a fully clothed person wearing a shirt, cardigan, tank top, or dress",
    "a sci-fi robot or mannequin wearing a grey mesh bodysuit with no bare human skin",
    "hands, arms, face, food, or stomach with no exposed breasts",
]
_FEMALE_BREAST_PROMPTS = [
    "a naked or topless woman showing bare exposed human female breasts and nipples",
    "exposed bare human female breasts with no bra, no shirt, and no mesh covering",
]

_GEN_NUDE_PROMPTS = [
    "explicit bare exposed human male penis or female vagina nudity",
    "a completely naked person showing exposed bare human genitalia",
]
_GEN_NON_NUDE_PROMPTS = [
    "a person drinking from a glass or beer bottle near their mouth or face",
    "raw fish, sushi, food, or hands on a table or cutting board",
    "a clothed person, pants, skirt, or a sci-fi robot wearing grey metallic mesh armor",
    "a face, arm, hand, shirt, or ordinary non-nude movie scene with no genitalia",
]

_TV_POS_PROMPTS = [
    "topless women with bare exposed female breasts on a television screen",
    "bare exposed female breasts visible in a dim room or on a TV screen",
]
_TV_NEG_PROMPTS = [
    "fully clothed people kissing, hugging, or talking in a bedroom",
    "a shirtless man lying in bed with no female nudity",
    "an ordinary movie scene with clothed people talking or playing instruments",
    "a dark room, furniture, or television screen with no nudity",
]


@dataclass(frozen=True)
class ChestClipScore:
    male_prob: float
    female_breast_prob: float
    clothed_other_prob: float

    @property
    def is_shirtless_male(self) -> bool:
        return self.male_prob >= 0.65 and self.female_breast_prob < 0.25


@dataclass(frozen=True)
class GenitaliaClipScore:
    nude_prob: float
    non_nude_prob: float


_GAMMA_55_LUT = np.clip(
    np.power(np.arange(256, dtype=np.float32) / 255.0, 0.55) * 255.0, 0, 255
).astype(np.uint8)


def enhance_dark_bgr(frame_bgr: np.ndarray) -> np.ndarray:
    """Apply gamma 0.55 + CLAHE brightening for dark/shadowed movie frames."""
    g = cv2.LUT(frame_bgr, _GAMMA_55_LUT)
    lab = cv2.cvtColor(g, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    cl = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    return cv2.cvtColor(cv2.merge((cl.apply(l_ch), a_ch, b_ch)), cv2.COLOR_LAB2BGR)


@dataclass(frozen=True)
class ScreenNudityClipScore:
    full_pos_prob: float
    crop_pos_prob: float
    tv_box: list[int]

    @property
    def confirmed(self) -> bool:
        return self.full_pos_prob >= 0.85 and self.crop_pos_prob >= 0.85


def _crop_person_around_chest(frame_bgr: np.ndarray, chest_box: Sequence[float]) -> np.ndarray:
    """Expand a candidate chest box upward (to include head/face) and slightly outward for person context."""
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in chest_box]
    bw = max(40.0, x2 - x1)
    bh = max(40.0, y2 - y1)
    cx = 0.5 * (x1 + x2)
    nx1 = max(0, int(round(cx - bw * 1.45)))
    nx2 = min(w, int(round(cx + bw * 1.45)))
    ny1 = max(0, int(round(y1 - bh * 2.4)))
    ny2 = min(h, int(round(y2 + bh * 0.75)))
    if nx2 - nx1 < 32 or ny2 - ny1 < 32:
        return frame_bgr
    return frame_bgr[ny1:ny2, nx1:nx2]


def is_illuminated_screen_frame(
    frame_bgr: np.ndarray,
    *,
    max_border_mean: float = 25.0,
    min_center_mean: float = 28.0,
    min_contrast_ratio: float = 2.5,
) -> bool:
    """Return True when a frame physically resembles a bright TV/monitor screen in a dark room."""
    h, w = frame_bgr.shape[:2]
    if h < 64 or w < 64:
        return False
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    bw = max(1, int(w * 0.15))
    border_mean = float(np.mean(np.concatenate([gray[:, :bw].ravel(), gray[:, w - bw :].ravel()])))
    center_mean = float(np.mean(gray[int(h * 0.20) : int(h * 0.80), int(w * 0.25) : int(w * 0.75)]))
    return (
        border_mean <= max_border_mean
        and center_mean >= min_center_mean
        and center_mean >= max(border_mean, 1.0) * min_contrast_ratio
    )


def detect_screen_region_box(frame_bgr: np.ndarray) -> list[int]:
    """Locate the bright illuminated TV/monitor screen region in a dark room, falling back to center box."""
    h, w = frame_bgr.shape[:2]
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    # Find largest bright rectangular-ish region near center (typical CRT TV in dim bedroom)
    thresh_val = max(45, int(np.percentile(gray, 72)))
    mask = (gray >= thresh_val).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((15, 15), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best_box: list[int] | None = None
    best_area = 0.0
    frame_area = float(w * h)
    for cnt in contours:
        x, y, cw, ch = cv2.boundingRect(cnt)
        area = float(cw * ch)
        if 0.08 * frame_area <= area <= 0.65 * frame_area:
            cx, cy = x + cw * 0.5, y + ch * 0.5
            if 0.20 * w <= cx <= 0.80 * w and 0.15 * h <= cy <= 0.85 * h:
                if area > best_area:
                    best_area = area
                    # Focus slightly on lower-middle 75% of screen where torsos sit
                    best_box = [int(x), int(y + ch * 0.15), int(x + cw), int(y + ch)]
    if best_box is not None:
        return best_box
    return [int(w * 0.22), int(h * 0.25), int(w * 0.78), int(h * 0.88)]


class ClipSemanticVerifier:
    """Lazy-loaded OpenCLIP ViT-B-16 verifier running in FP16 on CUDA."""

    def __init__(
        self,
        model_name: str = "ViT-B-16",
        pretrained: str = "laion2b_s34b_b88k",
        device: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.pretrained = pretrained
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._model: Any = None
        self._preprocess: Any = None
        self._chest_text_feats: torch.Tensor | None = None
        self._tv_text_feats: torch.Tensor | None = None
        self._gen_text_feats: torch.Tensor | None = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        import open_clip

        model, _, preprocess = open_clip.create_model_and_transforms(
            self.model_name, pretrained=self.pretrained, device=self.device
        )
        model.eval()
        if self.device.startswith("cuda"):
            model = model.half()
        tokenizer = open_clip.get_tokenizer(self.model_name)
        with torch.inference_mode():
            chest_prompts = _MALE_CHEST_PROMPTS + _CLOTHED_OR_OTHER_PROMPTS + _FEMALE_BREAST_PROMPTS
            ct = model.encode_text(tokenizer(chest_prompts).to(self.device))
            ct = ct / ct.norm(dim=-1, keepdim=True)
            tv_prompts = _TV_POS_PROMPTS + _TV_NEG_PROMPTS
            tt = model.encode_text(tokenizer(tv_prompts).to(self.device))
            tt = tt / tt.norm(dim=-1, keepdim=True)
            gen_prompts = _GEN_NUDE_PROMPTS + _GEN_NON_NUDE_PROMPTS
            gt = model.encode_text(tokenizer(gen_prompts).to(self.device))
            gt = gt / gt.norm(dim=-1, keepdim=True)
        self._model = model
        self._preprocess = preprocess
        self._chest_text_feats = ct
        self._tv_text_feats = tt
        self._gen_text_feats = gt

    def _encode_bgr(self, bgr: np.ndarray) -> torch.Tensor:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        tensor = self._preprocess(Image.fromarray(rgb)).unsqueeze(0).to(self.device)
        if self.device.startswith("cuda"):
            tensor = tensor.half()
        feat = self._model.encode_image(tensor)
        return feat / feat.norm(dim=-1, keepdim=True)

    def verify_chest_region(self, frame_bgr: np.ndarray, chest_box: Sequence[float]) -> ChestClipScore:
        self._ensure_loaded()
        crop = _crop_person_around_chest(frame_bgr, chest_box)
        with torch.inference_mode():
            feat = self._encode_bgr(crop)
            probs = (100.0 * (feat @ self._chest_text_feats.T)).float().softmax(dim=-1)[0].cpu().tolist()
        n_m = len(_MALE_CHEST_PROMPTS)
        n_c = len(_CLOTHED_OR_OTHER_PROMPTS)
        male_p = float(sum(probs[:n_m]))
        clothed_p = float(sum(probs[n_m : n_m + n_c]))
        fem_p = float(sum(probs[n_m + n_c :]))
        return ChestClipScore(
            male_prob=round(male_p, 4),
            female_breast_prob=round(fem_p, 4),
            clothed_other_prob=round(clothed_p, 4),
        )

    def verify_genitalia_region(self, frame_bgr: np.ndarray, box: Sequence[float]) -> GenitaliaClipScore:
        """Score a candidate genitalia region against explicit nudity vs bottles/food/hands/faces/clothed."""
        self._ensure_loaded()
        h, w = frame_bgr.shape[:2]
        x1, y1, x2, y2 = [float(v) for v in box]
        bw = max(60.0, x2 - x1)
        bh = max(60.0, y2 - y1)
        nx1 = max(0, int(round(x1 - bw * 0.65)))
        ny1 = max(0, int(round(y1 - bh * 0.65)))
        nx2 = min(w, int(round(x2 + bw * 0.65)))
        ny2 = min(h, int(round(y2 + bh * 0.65)))
        crop = frame_bgr[ny1:ny2, nx1:nx2] if (nx2 - nx1 >= 32 and ny2 - ny1 >= 32) else frame_bgr
        with torch.inference_mode():
            feat = self._encode_bgr(crop)
            probs = (100.0 * (feat @ self._gen_text_feats.T)).float().softmax(dim=-1)[0].cpu().tolist()
        n_pos = len(_GEN_NUDE_PROMPTS)
        nude_p = float(sum(probs[:n_pos]))
        non_p = float(sum(probs[n_pos:]))
        return GenitaliaClipScore(nude_prob=round(nude_p, 4), non_nude_prob=round(non_p, 4))

    def verify_degraded_screen_nudity(self, frame_bgr: np.ndarray) -> ScreenNudityClipScore:
        self._ensure_loaded()
        h, w = frame_bgr.shape[:2]
        tv_box = detect_screen_region_box(frame_bgr)
        crop = frame_bgr[int(h * 0.12) : int(h * 0.92), int(w * 0.18) : int(w * 0.82)]
        with torch.inference_mode():
            f_full = self._encode_bgr(frame_bgr)
            f_crop = self._encode_bgr(crop)
            p_full = (100.0 * (f_full @ self._tv_text_feats.T)).float().softmax(dim=-1)[0].cpu().tolist()
            p_crop = (100.0 * (f_crop @ self._tv_text_feats.T)).float().softmax(dim=-1)[0].cpu().tolist()
        n_pos = len(_TV_POS_PROMPTS)
        return ScreenNudityClipScore(
            full_pos_prob=round(float(sum(p_full[:n_pos])), 4),
            crop_pos_prob=round(float(sum(p_crop[:n_pos])), 4),
            tv_box=tv_box,
        )
