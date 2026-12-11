"""Minimap center-arrow heading estimation with temporal windowing & terrain-ring MAD."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from src.common.io_utils import PROJECT_ROOT, imread_unicode

DEFAULT_TEMPLATE_PATH = PROJECT_ROOT / "assets" / "templates" / "player_arrow_canon.png"
PERSIMMON_TEMPLATE_PATH = PROJECT_ROOT / "assets" / "templates" / "mm_crop_plant.png"


@lru_cache(maxsize=2)
def _persimmon_half_templates(
    template_path: str = str(PERSIMMON_TEMPLATE_PATH),
) -> tuple[tuple[np.ndarray, float], ...]:
    p = Path(template_path)
    if not p.exists():
        return ()
    full = imread_unicode(p)
    if full.shape[0] < 12 or full.shape[1] < 10:
        return ()
    return ((full[:8, :], 3.0), (full[6:, :], -3.0))


@dataclass
class ArrowEstimate:
    angle_deg: float        # 0 = North (up), +90 = East (right), -90 = West (left), +-180 = South
    confidence: float       # NCC score in [-1, 1]
    center_xy: tuple[int, int]
    tip_xy: tuple[int, int]


def angle_diff_deg(target_deg: float, current_deg: float) -> float:
    """Return signed shortest rotation from current_deg to target_deg in [-180, 180)."""
    return (target_deg - current_deg + 180.0) % 360.0 - 180.0


def wrap_180(deg: float) -> float:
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
        mat = cv2.getRotationMatrix2D(center, -float(deg), 1.0)
        rot = cv2.warpAffine(canon, mat, (tw, th), flags=cv2.INTER_LINEAR)
        rot = (rot > 0.45).astype(np.float32)
        rot = rot - rot.mean()
        norm = float(np.linalg.norm(rot))
        if norm > 1e-6:
            rot /= norm
        templates.append((deg, rot))
    return tuple(templates)


@lru_cache(maxsize=16)
def _terrain_ring_mask(height: int, width: int) -> np.ndarray:
    """Boolean mask covering fixed-North terrain ring while excluding center arrow and outer rim."""
    cy, cx = height * 0.5, width * 0.5
    yy, xx = np.ogrid[:height, :width]
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    r_base = min(height, width)
    return (dist >= 0.17 * r_base) & (dist <= 0.42 * r_base)


def minimap_terrain_mad(mm_a: np.ndarray, mm_b: np.ndarray) -> float:
    """Measure terrain displacement on fixed-North minimap ring (immune to in-place camera turns)."""
    if mm_a.shape != mm_b.shape:
        return 255.0
    mask = _terrain_ring_mask(mm_a.shape[0], mm_a.shape[1])
    ga = cv2.cvtColor(mm_a, cv2.COLOR_BGR2GRAY)[mask].astype(np.int16)
    gb = cv2.cvtColor(mm_b, cv2.COLOR_BGR2GRAY)[mask].astype(np.int16)
    return float(np.mean(np.abs(ga - gb)))


def ray_water_ratio(mm_bgr: np.ndarray, tx: float, ty: float, samples: int = 12) -> float:
    """Sample pixels along ray from minimap center to (tx, ty) and return dark-teal water fraction."""
    h, w = mm_bgr.shape[:2]
    cx, cy = w * 0.5, h * 0.5
    water_hits = 0
    for i in range(samples):
        t = 0.22 + 0.68 * (i / max(1, samples - 1))
        px = max(0, min(w - 1, int(round(cx + (tx - cx) * t))))
        py = max(0, min(h - 1, int(round(cy + (ty - cy) * t))))
        b, g, r = int(mm_bgr[py, px, 0]), int(mm_bgr[py, px, 1]), int(mm_bgr[py, px, 2])
        if min(b, g) - r >= 4 and r < 92:
            water_hits += 1
    return water_hits / max(1, samples)


def _match_candidates(
    score_map: np.ndarray,
    candidates: tuple[tuple[int, np.ndarray], ...],
) -> tuple[float, int, tuple[int, int], tuple[int, int]]:
    best_score = -1.0
    best_deg = 0
    best_loc = (0, 0)
    best_size = (25, 25)
    for deg, tmpl in candidates:
        res = cv2.matchTemplate(score_map, tmpl, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        if max_val > best_score:
            best_score = float(max_val)
            best_deg = deg
            best_loc = max_loc
            best_size = (tmpl.shape[1], tmpl.shape[0])
    return best_score, best_deg, best_loc, best_size


def detect_player_arrow(
    mm_bgr: np.ndarray,
    center_norm: tuple[float, float] = (0.5, 0.5),
    patch_radius_norm: float = 0.105,
    min_confidence: float = 0.62,
    expected_angle_deg: float | None = None,
    window_deg: float = 45.0,
) -> ArrowEstimate | None:
    """Detect player arrow using temporal continuity window (+-45 deg) with full-360 fallback."""
    h, w = mm_bgr.shape[:2]
    cx = int(round(center_norm[0] * w))
    cy = int(round(center_norm[1] * h))
    r = max(16, int(round(patch_radius_norm * min(h, w))))

    x1, y1 = max(0, cx - r), max(0, cy - r)
    x2, y2 = min(w, cx + r + 1), min(h, cy + r + 1)
    patch = mm_bgr[y1:y2, x1:x2]
    if patch.shape[0] < 25 or patch.shape[1] < 25:
        return None

    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV).astype(np.float32)
    v_norm = hsv[:, :, 2] / 255.0
    s_norm = hsv[:, :, 1] / 255.0
    score_map = np.clip(v_norm * (1.0 - 1.5 * s_norm), 0.0, 1.0)

    all_templates = _build_rotated_templates()
    active_min_conf = min_confidence
    if expected_angle_deg is not None:
        windowed = tuple(
            item for item in all_templates if abs(angle_diff_deg(float(item[0]), expected_angle_deg)) <= window_deg
        )
        best_score, best_deg, best_loc, best_size = _match_candidates(score_map, windowed or all_templates)
        if best_score >= max(0.52, min_confidence - 0.10):
            active_min_conf = max(0.52, min_confidence - 0.10)
        else:
            f_score, f_deg, f_loc, f_size = _match_candidates(score_map, all_templates)
            if f_score >= min_confidence:
                best_score, best_deg, best_loc, best_size = f_score, f_deg, f_loc, f_size
    else:
        best_score, best_deg, best_loc, best_size = _match_candidates(score_map, all_templates)

    if best_score < active_min_conf:
        return None

    angle = wrap_180(float(best_deg))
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


def detect_partial_persimmons(mm_bgr: np.ndarray) -> list[tuple[float, float, int]]:
    """Detect green persimmon icons on the minimap even when partially occluded."""
    h, w = mm_bgr.shape[:2]
    cx, cy = w * 0.5, h * 0.5
    yy, xx = np.ogrid[:h, :w]
    inside = ((xx - cx) ** 2 + (yy - cy) ** 2) <= (min(h, w) * 0.44) ** 2

    hsv = cv2.cvtColor(mm_bgr, cv2.COLOR_BGR2HSV)
    b = mm_bgr[:, :, 0].astype(np.int16)
    g = mm_bgr[:, :, 1].astype(np.int16)
    r = mm_bgr[:, :, 2].astype(np.int16)
    day_mask = (
        (hsv[:, :, 0] >= 30)
        & (hsv[:, :, 0] <= 48)
        & (hsv[:, :, 1] >= 58)
        & (hsv[:, :, 2] >= 135)
        & ((g - b) >= 32)
        & ((g - r) >= 6)
    )
    night_mask = (
        (hsv[:, :, 0] >= 27)
        & (hsv[:, :, 0] <= 48)
        & (hsv[:, :, 1] >= 75)
        & (hsv[:, :, 2] >= 145)
        & ((g - b) >= 44)
        & ((g - r) >= -4)
    )
    mask = inside & (day_mask | night_mask)
    n, _, stats, cents = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    hits: list[tuple[float, float, int]] = []
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        if 12 <= area <= 170 and bw <= 20 and bh <= 20:
            hits.append((float(cents[i][0]), float(cents[i][1]), area))

    # Also match half-templates inside inner ~24px radius where game fades icons to ~45% opacity
    for tmpl, dy_off in _persimmon_half_templates():
        th, tw = tmpl.shape[:2]
        if h < th or w < tw:
            continue
        res = cv2.matchTemplate(mm_bgr, tmpl, cv2.TM_CCOEFF_NORMED)
        ys, xs = np.where(res >= 0.70)
        for y, x in zip(ys, xs):
            px = float(x + tw * 0.5)
            py = float(y + th * 0.5 + dy_off)
            d = math.hypot(px - cx, py - cy)
            if not (2.0 <= d <= 24.0):
                continue
            patch = mm_bgr[int(y) : int(y + th), int(x) : int(x + tw)]
            ph = hsv[int(y) : int(y + th), int(x) : int(x + tw)]
            gb = float(np.mean(patch[:, :, 1].astype(np.int16) - patch[:, :, 0].astype(np.int16)))
            hmed = float(np.median(ph[:, :, 0]))
            if gb >= 12.0 and 18.0 <= hmed <= 52.0:
                if all(math.hypot(px - hx, py - hy) > 12.0 for hx, hy, _ in hits):
                    hits.append((px, py, 32))
    return hits
