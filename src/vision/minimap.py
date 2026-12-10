"""Minimap center-arrow heading estimation using rotated template matching."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from src.common.io_utils import PROJECT_ROOT, imread_unicode

DEFAULT_TEMPLATE_PATH = PROJECT_ROOT / "assets" / "templates" / "player_arrow_canon.png"


@dataclass
class ArrowEstimate:
    angle_deg: float        # 0 = North (up), +90 = East (right), -90 = West (left), +-180 = South
    confidence: float       # NCC score in [-1, 1]
    center_xy: tuple[int, int]
    tip_xy: tuple[int, int]


def angle_diff_deg(target_deg: float, current_deg: float) -> float:
    """Return signed shortest rotation from current_deg to target_deg in [-180, 180)."""
    return (target_deg - current_deg + 180.0) % 360.0 - 180.0


def _wrap_180(deg: float) -> float:
    return (deg + 180.0) % 360.0 - 180.0


@lru_cache(maxsize=4)
def _build_rotated_templates(
    template_path: str = str(DEFAULT_TEMPLATE_PATH),
    step_deg: int = 3,
) -> tuple[tuple[int, np.ndarray], ...]:
    canon = imread_unicode(Path(template_path), flags=cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
    th, tw = canon.shape[:2]
    center = (tw / 2.0, th / 2.0)
    templates: list[tuple[int, np.ndarray]] = []
    for deg in range(0, 360, step_deg):
        # Negative angle in cv2 rotates clockwise in image coordinates
        mat = cv2.getRotationMatrix2D(center, -float(deg), 1.0)
        rot = cv2.warpAffine(canon, mat, (tw, th), flags=cv2.INTER_LINEAR)
        rot = (rot > 0.45).astype(np.float32)
        rot = rot - rot.mean()
        norm = float(np.linalg.norm(rot))
        if norm > 1e-6:
            rot /= norm
        templates.append((deg, rot))
    return tuple(templates)


def detect_player_arrow(
    mm_bgr: np.ndarray,
    center_norm: tuple[float, float] = (0.5, 0.5),
    patch_radius_norm: float = 0.14,
    min_confidence: float = 0.45,
) -> ArrowEstimate | None:
    """Detect the white player heading arrow near the center of a fixed-North minimap."""
    h, w = mm_bgr.shape[:2]
    cx = int(round(center_norm[0] * w))
    cy = int(round(center_norm[1] * h))
    r = max(18, int(round(patch_radius_norm * min(h, w))))

    x1, y1 = max(0, cx - r), max(0, cy - r)
    x2, y2 = min(w, cx + r), min(h, cy + r)
    patch = mm_bgr[y1:y2, x1:x2]
    if patch.shape[0] < 25 or patch.shape[1] < 25:
        return None

    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV).astype(np.float32)
    v_norm = hsv[:, :, 2] / 255.0
    s_norm = hsv[:, :, 1] / 255.0
    # Soft whiteness score invariant to day/night brightness shifts
    score_map = np.clip(v_norm * (1.0 - 0.55 * s_norm), 0.0, 1.0)

    templates = _build_rotated_templates()
    best_score = -1.0
    best_deg = 0
    best_loc = (0, 0)
    best_size = (25, 25)

    for deg, tmpl in templates:
        res = cv2.matchTemplate(score_map, tmpl, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        if max_val > best_score:
            best_score = float(max_val)
            best_deg = deg
            best_loc = max_loc
            best_size = (tmpl.shape[1], tmpl.shape[0])

    if best_score < min_confidence:
        return None

    angle = _wrap_180(float(best_deg))
    acx = x1 + best_loc[0] + best_size[0] // 2
    acy = y1 + best_loc[1] + best_size[1] // 2
    rad = math.radians(angle)
    tip_x = int(round(acx + 12.0 * math.sin(rad)))
    tip_y = int(round(acy - 12.0 * math.cos(rad)))

    return ArrowEstimate(
        angle_deg=angle,
        confidence=best_score,
        center_xy=(acx, acy),
        tip_xy=(tip_x, tip_y),
    )


def draw_arrow_debug(mm_bgr: np.ndarray, est: ArrowEstimate | None) -> np.ndarray:
    """Draw detected center and heading vector onto a 2x zoomed copy of the minimap."""
    vis = cv2.resize(mm_bgr, (0, 0), fx=2.0, fy=2.0, interpolation=cv2.INTER_NEAREST)
    if est is None:
        cv2.putText(vis, "NO ARROW", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        return vis
    c = (est.center_xy[0] * 2, est.center_xy[1] * 2)
    t = (est.tip_xy[0] * 2, est.tip_xy[1] * 2)
    cv2.circle(vis, c, 4, (0, 255, 0), -1)
    cv2.arrowedLine(vis, c, t, (0, 0, 255), 2, tipLength=0.35)
    cv2.putText(
        vis,
        f"{est.angle_deg:+.1f} deg (ncc={est.confidence:.2f})",
        (8, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 255, 255),
        2,
    )
    return vis
