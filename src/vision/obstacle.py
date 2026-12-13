"""Fast (<5ms) 3D forward-viewport and minimap-cone obstacle assessment."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np

# Cropped active forward viewport dimensions (~0.03ms resize, <1.5ms total CPU)
_VP_W = 160
_VP_H = 76

# Active forward viewport bounds in normalized full-frame coordinates (excludes outer HUD)
_VP_X1, _VP_X2 = 0.22, 0.78
_VP_Y1, _VP_Y2 = 0.14, 0.72

# Corridor horizontal splits in normalized full-frame coordinates
_CORRIDOR_BOUNDS_NORM = (
    (0.22, 0.39),  # Left
    (0.39, 0.62),  # Center
    (0.62, 0.78),  # Right
)

# Precomputed morph kernel for masking UI markers on minimap
_UI_DILATE_KERNEL = np.ones((5, 5), dtype=np.uint8)


@dataclass
class ForwardObstacleAssessment:
    center_blocked: bool
    cliff_or_wall: bool
    water_ahead: bool
    recommended_turn_deg: float
    should_jump: bool
    clearance_scores: tuple[float, float, float]


def _clamp01(val: float) -> float:
    return 0.0 if val < 0.0 else (1.0 if val > 1.0 else float(val))


@lru_cache(maxsize=8)
def _minimap_polar_grid(mh: int, mw: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cached polar angles and radial cone masks for a minimap crop of size (mh, mw)."""
    cx, cy = mw * 0.5, mh * 0.5
    yy, xx = np.mgrid[:mh, :mw]
    dx = xx - cx
    dy = yy - cy
    dist = np.hypot(dx, dy)
    r_base = float(min(mh, mw))
    ang = np.degrees(np.arctan2(dx, -dy)).astype(np.float32)
    ring_all = (dist >= 0.11 * r_base) & (dist <= 0.34 * r_base)
    ring_near = (dist >= 0.10 * r_base) & (dist <= 0.23 * r_base)
    return ang, ring_all, ring_near


@lru_cache(maxsize=2)
def _viewport_layout(
    vp_w: int = _VP_W,
    vp_h: int = _VP_H,
) -> tuple[
    np.ndarray,
    np.ndarray,
    tuple[tuple[int, int], ...],
    tuple[tuple[int, int], tuple[int, int], tuple[int, int]],
]:
    """Cached viewport player/banner exclusion mask, horizon mask, and band slices."""
    span_x = _VP_X2 - _VP_X1
    span_y = _VP_Y2 - _VP_Y1

    y_norm = _VP_Y1 + (np.arange(vp_h, dtype=np.float32) + 0.5) * (span_y / vp_h)
    below_horizon = (y_norm >= 0.34)[:, None]

    # Exclude third-person character/backpack silhouette [x: 0.36..0.51, y: 0.44..0.72],
    # bottom-center chat window [x: 0.34..0.63, y: 0.61..0.72], and server notice banner [y: 0.22..0.28]
    valid = np.ones((vp_h, vp_w), dtype=bool)
    px1 = max(0, int(round((0.36 - _VP_X1) / span_x * vp_w)))
    px2 = min(vp_w, int(round((0.51 - _VP_X1) / span_x * vp_w)))
    py1 = max(0, int(round((0.44 - _VP_Y1) / span_y * vp_h)))
    valid[py1:, px1:px2] = False

    cx_chat1 = max(0, int(round((0.34 - _VP_X1) / span_x * vp_w)))
    cx_chat2 = min(vp_w, int(round((0.63 - _VP_X1) / span_x * vp_w)))
    cy_chat1 = max(0, int(round((0.61 - _VP_Y1) / span_y * vp_h)))
    valid[cy_chat1:, cx_chat1:cx_chat2] = False

    ay1 = max(0, int(round((0.22 - _VP_Y1) / span_y * vp_h)))
    ay2 = min(vp_h, int(round((0.28 - _VP_Y1) / span_y * vp_h)))
    valid[ay1:ay2, :] = False

    c_bounds = tuple(
        (
            max(0, int(round((x1 - _VP_X1) / span_x * vp_w))),
            min(vp_w, int(round((x2 - _VP_X1) / span_x * vp_w))),
        )
        for x1, x2 in _CORRIDOR_BOUNDS_NORM
    )
    bands = (
        (
            max(0, int(round((0.28 - _VP_Y1) / span_y * vp_h))),
            min(vp_h, int(round((0.44 - _VP_Y1) / span_y * vp_h))),
        ),
        (
            max(0, int(round((0.36 - _VP_Y1) / span_y * vp_h))),
            min(vp_h, int(round((0.56 - _VP_Y1) / span_y * vp_h))),
        ),
        (
            max(0, int(round((0.48 - _VP_Y1) / span_y * vp_h))),
            vp_h,
        ),
    )
    return below_horizon, valid, c_bounds, bands


def _analyze_minimap_cones(
    mm_bgr: np.ndarray | None,
    heading_deg: float | None,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Inspect left/center/right forward cones on minimap for water and steep cliff boundaries."""
    if mm_bgr is None or mm_bgr.size == 0 or heading_deg is None:
        return (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)

    mh, mw = mm_bgr.shape[:2]
    if mh < 24 or mw < 24:
        return (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)

    ang, ring_all, ring_near = _minimap_polar_grid(mh, mw)
    diff = (ang - float(heading_deg) + 180.0) % 360.0 - 180.0

    b = mm_bgr[:, :, 0].astype(np.int16)
    g = mm_bgr[:, :, 1].astype(np.int16)
    r = mm_bgr[:, :, 2].astype(np.int16)
    water = (np.minimum(b, g) - r >= 4) & (r < 92)

    hsv = cv2.cvtColor(mm_bgr, cv2.COLOR_BGR2HSV)
    ui_raw = ((~water) & ((hsv[:, :, 1] > 105) | (hsv[:, :, 2] > 205) | (hsv[:, :, 2] < 20))).astype(np.uint8)
    ui_mask = cv2.dilate(ui_raw, _UI_DILATE_KERNEL) > 0

    gray = cv2.cvtColor(mm_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)
    steep_px = (hsv[:, :, 1] < 55) & (~water) & (~ui_mask) & (grad >= 52.0)

    not_ui_all = ring_all & (~ui_mask)
    not_ui_near = ring_near & (~ui_mask)

    w_scores: list[float] = []
    s_scores: list[float] = []
    for a_lo, a_hi in ((-75.0, -25.0), (-28.0, 28.0), (25.0, 75.0)):
        in_ang = (diff >= a_lo) & (diff <= a_hi)
        m_all = not_ui_all & in_ang
        m_near = not_ui_near & in_ang
        w_all = float(np.mean(water[m_all])) if np.any(m_all) else 0.0
        w_near = float(np.mean(water[m_near])) if np.any(m_near) else 0.0
        w_scores.append(max(w_all, 0.85 * w_near))
        s_scores.append(float(np.mean(steep_px[m_all])) if np.any(m_all) else 0.0)

    return (w_scores[0], w_scores[1], w_scores[2]), (s_scores[0], s_scores[1], s_scores[2])


def assess_forward_obstacles(
    frame_bgr: np.ndarray,
    mm_bgr: np.ndarray | None,
    heading_deg: float | None,
) -> ForwardObstacleAssessment:
    """Assess 3D forward corridors and minimap forward cone for cliffs, walls, SUVs, boulders, and water."""
    if frame_bgr is None or frame_bgr.size == 0 or frame_bgr.ndim != 3:
        return ForwardObstacleAssessment(
            center_blocked=False,
            cliff_or_wall=False,
            water_ahead=False,
            recommended_turn_deg=0.0,
            should_jump=False,
            clearance_scores=(1.0, 1.0, 1.0),
        )

    fh, fw = frame_bgr.shape[:2]
    fx1, fx2 = max(0, int(round(fw * _VP_X1))), min(fw, int(round(fw * _VP_X2)))
    fy1, fy2 = max(0, int(round(fh * _VP_Y1))), min(fh, int(round(fh * _VP_Y2)))
    if fx2 <= fx1 + 4 or fy2 <= fy1 + 4:
        return ForwardObstacleAssessment(False, False, False, 0.0, False, (1.0, 1.0, 1.0))

    vp = cv2.resize(frame_bgr[fy1:fy2, fx1:fx2], (_VP_W, _VP_H), interpolation=cv2.INTER_LINEAR)
    below_horizon, valid, c_bounds, bands = _viewport_layout(_VP_W, _VP_H)
    (u_y1, u_y2), (m_y1, m_y2), (n_y1, n_y2) = bands

    hsv = cv2.cvtColor(vp, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(vp, cv2.COLOR_BGR2GRAY)
    gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))
    lap_smooth = cv2.blur(lap, (5, 5))

    b = vp[:, :, 0].astype(np.int16)
    g = vp[:, :, 1].astype(np.int16)
    r = vp[:, :, 2].astype(np.int16)
    h_ch = hsv[:, :, 0]
    s_ch = hsv[:, :, 1]
    v_ch = hsv[:, :, 2]

    # Cool blue/teal river water below horizon (dark night water & sky-lit day river)
    water_px = below_horizon & (b - r >= 9) & (b >= g - 3) & ((v_ch < 130) | (s_ch >= 22))

    # Open sky / horizon haze strictly above ground horizon (never treat sky as solid wall)
    open_sky_px = (~below_horizon) & (s_ch < 85) & (v_ch >= 115) & (b >= r - 12) & (gx < 22.0) & (gy < 22.0)

    # Smooth yellow/amber vehicle paint (SUV body panels) distinct from warm orange-brown dirt/grass
    yellow_panel = (
        (h_ch >= 20)
        & (h_ch <= 34)
        & (s_ch >= 120)
        & (v_ch >= 130)
        & (g * 10 >= r * 7)
        & (g - b >= 45)
        & (lap_smooth < 24.0)
    )
    dark_car_part = (v_ch < 50) & (s_ch < 100)

    # Walkable warm earth / autumn grass / lush green grass (exclude night walls V<52 and neutral rock)
    warm_gnd = (h_ch >= 8) & (h_ch <= 42) & (s_ch >= 88) & (r > b + 14) & (v_ch >= 52)
    green_gnd = (h_ch >= 35) & (h_ch <= 75) & (s_ch >= 75) & (g > b + 8) & (g >= r - 4)
    walkable_px = (warm_gnd | green_gnd) & (~yellow_panel)

    # Solid non-walkable rock boulders, cliffs, concrete/camp walls, and metal structures
    day_boulder = (v_ch >= 55) & (s_ch < 126) & (~water_px) & (~walkable_px) & (~open_sky_px) & (v_ch < 215)
    desat_solid = (s_ch < 105) & (~water_px) & (~walkable_px) & (~open_sky_px) & (v_ch < 215)
    dark_cliff = (v_ch < 52) & (~water_px) & (~walkable_px)
    solid_obs_px = day_boulder | desat_solid | dark_cliff | yellow_panel

    mm_w, mm_s = _analyze_minimap_cones(mm_bgr, heading_deg)

    clearances: list[float] = []
    water_scores: list[float] = []
    wall_flags: list[bool] = []
    jump_flags: list[bool] = []

    for idx, (cx1, cx2) in enumerate(c_bounds):
        vm_u = valid[u_y1:u_y2, cx1:cx2]
        vm_m = valid[m_y1:m_y2, cx1:cx2]
        vm_n = valid[n_y1:n_y2, cx1:cx2]
        vm_mn = valid[m_y1:n_y2, cx1:cx2]
        vm_un = valid[u_y1:n_y2, cx1:cx2]

        open_u = walkable_px[u_y1:u_y2, cx1:cx2] | open_sky_px[u_y1:u_y2, cx1:cx2]
        g_u = float(np.mean(open_u[vm_u])) if np.any(vm_u) else 1.0
        g_m = float(np.mean(walkable_px[m_y1:m_y2, cx1:cx2][vm_m])) if np.any(vm_m) else 1.0
        g_n = float(np.mean(walkable_px[n_y1:n_y2, cx1:cx2][vm_n])) if np.any(vm_n) else 1.0

        w_mn = float(np.mean(water_px[m_y1:n_y2, cx1:cx2][vm_mn])) if np.any(vm_mn) else 0.0
        w_n = float(np.mean(water_px[n_y1:n_y2, cx1:cx2][vm_n])) if np.any(vm_n) else 0.0
        s_u = float(np.mean(solid_obs_px[u_y1:u_y2, cx1:cx2][vm_u])) if np.any(vm_u) else 0.0
        s_m = float(np.mean(solid_obs_px[m_y1:m_y2, cx1:cx2][vm_m])) if np.any(vm_m) else 0.0
        s_n = float(np.mean(solid_obs_px[n_y1:n_y2, cx1:cx2][vm_n])) if np.any(vm_n) else 0.0

        yp_mn = float(np.mean(yellow_panel[m_y1:n_y2, cx1:cx2][vm_mn])) if np.any(vm_mn) else 0.0
        dk_un = float(np.mean(dark_car_part[u_y1:n_y2, cx1:cx2][vm_un])) if np.any(vm_un) else 0.0
        suv_hit = yp_mn >= 0.14 and dk_un >= 0.06

        gx_m = float(np.mean(gx[m_y1:m_y2, cx1:cx2][vm_m])) if np.any(vm_m) else 0.0
        gy_m = float(np.mean(gy[m_y1:m_y2, cx1:cx2][vm_m])) if np.any(vm_m) else 1.0
        trunk_pen = 0.28 if (gx_m > 26.0 and gx_m > 1.25 * max(1.0, gy_m)) else 0.0

        w_comb = max(0.35 * w_mn + 0.65 * w_n, 0.90 * mm_w[idx])
        water_scores.append(w_comb)

        is_wall = (
            suv_hit
            or (g_u < 0.52 and (s_u >= 0.20 or g_m < 0.62) and w_comb < 0.30)
            or (s_m >= 0.42 and s_u >= 0.22 and w_comb < 0.30)
            or (mm_s[idx] >= 0.28 and g_u < 0.68 and w_comb < 0.30)
        )
        wall_flags.append(is_wall)

        is_jump = (
            (not is_wall)
            and (w_comb < 0.22)
            and (s_n >= 0.28 or g_n < 0.62)
            and (g_u >= 0.60 and s_u < 0.24)
        )
        jump_flags.append(is_jump)

        base_walk = 0.55 * g_n + 0.45 * g_m
        obs_pen = (
            0.70 * w_comb
            + 0.58 * max(s_m, s_n * 0.85)
            + (0.28 if is_wall else 0.0)
            + trunk_pen
            + 0.22 * mm_s[idx]
        )
        clearances.append(_clamp01(0.55 + 0.45 * base_walk - obs_pen))

    left_c, center_c, right_c = clearances
    water_ahead = (water_scores[1] >= 0.26) or (mm_w[1] >= 0.30)
    cliff_or_wall = wall_flags[1]
    should_jump = jump_flags[1] and (not water_ahead) and (not cliff_or_wall)
    center_blocked = water_ahead or cliff_or_wall or should_jump or (center_c < 0.45)

    recommended_turn_deg = 0.0
    if center_blocked:
        diff_lr = right_c - left_c
        if abs(diff_lr) < 0.03:
            mm_diff = mm_w[0] - mm_w[2]
            recommended_turn_deg = 45.0 if mm_diff >= -0.05 else -45.0
        else:
            mag = 28.0 + 32.0 * _clamp01((0.65 - center_c) / 0.65)
            recommended_turn_deg = mag if diff_lr > 0.0 else -mag

    return ForwardObstacleAssessment(
        center_blocked=center_blocked,
        cliff_or_wall=cliff_or_wall,
        water_ahead=water_ahead,
        recommended_turn_deg=round(recommended_turn_deg, 1),
        should_jump=should_jump,
        clearance_scores=(round(left_c, 3), round(center_c, 3), round(right_c, 3)),
    )
