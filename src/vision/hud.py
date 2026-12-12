"""HUD health-bar monitoring and deterministic 2D dialog template triage."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.common.config import crop_norm_roi
from src.common.io_utils import PROJECT_ROOT, imread_unicode

DIALOG_TMPL_DIR = PROJECT_ROOT / "assets" / "templates" / "dialogs"


@dataclass
class DialogHit:
    kind: str               # "bag_full" | "revive" | "reconnect" | "close_popup"
    tap_norm: tuple[float, float] | None
    score: float
    template_name: str


def estimate_hp_ratio(frame_bgr: np.ndarray, hp_roi: dict[str, float]) -> float | None:
    """Estimate green HP fill ratio [0.0, 1.0] inside top-left HP bar; None if bar absent."""
    crop, _ = crop_norm_roi(frame_bgr, hp_roi)
    if crop.size == 0:
        return None

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    b = crop[:, :, 0].astype(np.int16)
    g = crop[:, :, 1].astype(np.int16)
    r = crop[:, :, 2].astype(np.int16)
    # LifeAfter translucent emerald HP fill can appear paler/mint-shifted over bright sky/foliage
    green = (
        (hsv[:, :, 0] >= 46)
        & (hsv[:, :, 0] <= 96)
        & (hsv[:, :, 1] >= 42)
        & (hsv[:, :, 2] >= 88)
        & ((g - r) >= 8)
    )
    # Dark bar track pixels (unfilled right part when HP < 100%)
    dark_track = (hsv[:, :, 2] <= 55) & (hsv[:, :, 1] <= 90)

    # Require >= 8% green height per column so overlaid white HP digits (e.g. '2586') do not mask filled tail
    col_green = np.mean(green, axis=0) >= 0.08
    col_bar = col_green | (np.mean(dark_track, axis=0) >= 0.35)
    # Require >= 45% of ROI columns to look like either green HP or dark bar track
    if float(np.mean(col_bar)) < 0.45:
        return None

    if not np.any(col_green):
        return 0.0
    # Rightmost green column index gives exact fill ratio even with white text digits overlaid
    rightmost = int(np.max(np.where(col_green)[0]))
    return max(0.0, min(1.0, (rightmost + 1) / crop.shape[1]))


def _classify_template_name(stem: str) -> str:
    low = stem.lower()
    if "bag" in low or "full" in low or "pack" in low:
        return "bag_full"
    if "revive" in low or "dead" in low:
        return "revive"
    if "net" in low or "reconnect" in low or "offline" in low:
        return "reconnect"
    return "close_popup"


def detect_known_dialog(
    frame_bgr: np.ndarray,
    dialogs_dir: Path = DIALOG_TMPL_DIR,
    threshold: float = 0.80,
) -> DialogHit | None:
    """Match deterministic 2D dialog button templates from assets/templates/dialogs/*.png."""
    if not dialogs_dir.exists():
        return None

    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    fh, fw = gray.shape[:2]

    best_hit: DialogHit | None = None
    for p in sorted(dialogs_dir.glob("*.png")):
        tmpl = imread_unicode(p, flags=cv2.IMREAD_GRAYSCALE)
        if tmpl.shape[0] >= fh or tmpl.shape[1] >= fw:
            continue
        res = cv2.matchTemplate(gray, tmpl, cv2.TM_CCOEFF_NORMED)
        _, score, _, loc = cv2.minMaxLoc(res)
        if score >= threshold and (best_hit is None or score > best_hit.score):
            kind = _classify_template_name(p.stem)
            tap_xy = None if kind == "bag_full" else (
                float((loc[0] + tmpl.shape[1] * 0.5) / fw),
                float((loc[1] + tmpl.shape[0] * 0.5) / fh),
            )
            best_hit = DialogHit(kind=kind, tap_norm=tap_xy, score=float(score), template_name=p.name)

    return best_hit
