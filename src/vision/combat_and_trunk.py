"""Perception for tree banners, IBVS screen-space trunk alignment, and active combat."""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import cv2
import numpy as np

from src.common.config import crop_norm_roi
from src.common.io_utils import PROJECT_ROOT, imread_unicode
from src.vision.hud import estimate_hp_ratio
from src.vision.minimap import angle_diff_deg, detect_player_arrow

TEMPLATES_DIR = PROJECT_ROOT / "assets" / "templates"


@dataclass
class CombatState:
    """Structured combat perception output for active fight-or-flee decisions."""

    status: str                                 # "NONE" | "UNDER_ATTACK" | "DEAD"
    target_dx_norm: float | None = None         # signed [-1.0, 1.0]; >0 steer right, <0 steer left
    prefer_weapon: str = "fist"                 # "gun" | "knife" | "fist"
    monster_in_mm: tuple[float, float] | None = None  # (mx, my) pixel coords in mm_bgr
    hp_ratio: float | None = None
    reason: str = ""


@lru_cache(maxsize=8)
def _load_gray_template(name: str) -> np.ndarray | None:
    path = TEMPLATES_DIR / name
    if not path.exists():
        return None
    return imread_unicode(path, flags=cv2.IMREAD_GRAYSCALE)


@lru_cache(maxsize=2)
def _load_danger_red_excess() -> np.ndarray | None:
    path = TEMPLATES_DIR / "mm_danger_monster.png"
    if not path.exists():
        return None
    bgr = imread_unicode(path)
    return _red_excess(bgr)


def _red_excess(bgr: np.ndarray) -> np.ndarray:
    b = bgr[:, :, 0].astype(np.float32)
    g = bgr[:, :, 1].astype(np.float32)
    r = bgr[:, :, 2].astype(np.float32)
    return np.clip(r - 0.5 * (g + b), 0.0, 255.0)


def _has_text_contrast(patch: np.ndarray, min_ptp: float = 18.0, min_std: float = 5.0) -> bool:
    """Reject uniform/near-uniform dark patches where normalized NCC can spike on 1-LSB noise."""
    if patch.size == 0:
        return False
    ptp = float(np.max(patch)) - float(np.min(patch))
    if ptp < min_ptp:
        return False
    return float(np.std(patch)) >= min_std


def detect_tree_banner(iz_bgr: np.ndarray, persimmon_only: bool = False) -> bool:
    """Detect tree/rock interaction banner ('等级'), optionally restricted to '柿子树'."""
    if iz_bgr is None or iz_bgr.size == 0:
        return False

    lvl_tmpl = _load_gray_template("level_only.png")
    if lvl_tmpl is None:
        lvl_tmpl = _load_gray_template("level_banner.png")
    if lvl_tmpl is None:
        return False

    iz_gray = cv2.cvtColor(iz_bgr, cv2.COLOR_BGR2GRAY) if iz_bgr.ndim == 3 else iz_bgr
    lh, lw = lvl_tmpl.shape[:2]
    if iz_gray.shape[0] < lh or iz_gray.shape[1] < lw:
        return False

    res_lvl = cv2.matchTemplate(iz_gray, lvl_tmpl, cv2.TM_CCOEFF_NORMED)
    _, lvl_score, _, lvl_loc = cv2.minMaxLoc(res_lvl)
    min_lvl = 0.84 if persimmon_only else 0.82
    if float(lvl_score) < min_lvl:
        return False

    lvl_patch = iz_gray[lvl_loc[1] : lvl_loc[1] + lh, lvl_loc[0] : lvl_loc[0] + lw]
    if not _has_text_contrast(lvl_patch):
        return False

    if not persimmon_only:
        return True

    pers_tmpl = _load_gray_template("persimmon_text.png")
    if pers_tmpl is None:
        return False
    ph, pw = pers_tmpl.shape[:2]
    if iz_gray.shape[0] < ph or iz_gray.shape[1] < pw:
        return False

    res_p = cv2.matchTemplate(iz_gray, pers_tmpl, cv2.TM_CCOEFF_NORMED)
    _, p_score, _, p_loc = cv2.minMaxLoc(res_p)
    if float(p_score) < 0.78:
        return False

    pers_patch = iz_gray[p_loc[1] : p_loc[1] + ph, p_loc[0] : p_loc[0] + pw]
    if not _has_text_contrast(pers_patch):
        return False

    # Enforce banner layout: '柿子树' sits on the same horizontal row and left of '等级'
    return abs(p_loc[1] - lvl_loc[1]) <= 8 and (p_loc[0] + 15) <= lvl_loc[0]


def detect_chop_ready_axe(frame_bgr: np.ndarray, threshold: float = 0.68) -> bool:
    """Detect the contextual white axe icon that highlights near (0.875, 0.485) when in true chop range."""
    if frame_bgr is None or frame_bgr.size == 0:
        return False
    tmpl = _load_gray_template("axe_highlighted.png")
    if tmpl is None:
        return False
    fh, fw = frame_bgr.shape[:2]
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY) if frame_bgr.ndim == 3 else frame_bgr
    x1, x2 = max(0, int(0.80 * fw)), min(fw, int(0.95 * fw))
    y1, y2 = max(0, int(0.40 * fh)), min(fh, int(0.58 * fh))
    patch = gray[y1:y2, x1:x2]
    if abs(fw - 1600) > 60 or abs(fh - 720) > 40:
        tw = max(tmpl.shape[1], int(round(0.15 * 1600)))
        th = max(tmpl.shape[0], int(round(0.18 * 720)))
        patch = cv2.resize(patch, (tw, th), interpolation=cv2.INTER_AREA)
    if patch.shape[0] < tmpl.shape[0] or patch.shape[1] < tmpl.shape[1]:
        return False
    res = cv2.matchTemplate(patch, tmpl, cv2.TM_CCOEFF_NORMED)
    _, score, _, loc = cv2.minMaxLoc(res)
    if float(score) < threshold:
        return False
    hit = patch[loc[1] : loc[1] + tmpl.shape[0], loc[0] : loc[0] + tmpl.shape[1]]
    return _has_text_contrast(hit, min_ptp=28.0, min_std=7.0)


def detect_persimmon_trunk_offset(frame_bgr: np.ndarray) -> float | None:
    """Estimate signed horizontal offset dx_norm in [-1.0, 1.0] to a tree trunk in forward corridor.

    Returns None when no vertical trunk is detected in the forward corridor x in [0.22, 0.76].
    Positive dx_norm means the trunk lies right of screen center (turn right); negative means left.
    """
    if frame_bgr is None or frame_bgr.size == 0:
        return None
    h, w = frame_bgr.shape[:2]
    if h < 120 or w < 240:
        return None

    # Exclude left quest panel (<0.22), right HUD/minimap (>0.76), and player avatar/backpack (y>=0.51)
    x1, x2 = int(0.22 * w), int(0.76 * w)
    y1, y2 = int(0.16 * h), int(0.50 * h)
    crop_full = frame_bgr[y1:y2, x1:x2]
    if crop_full.shape[0] < 24 or crop_full.shape[1] < 80:
        return None
    ds = 0.5 if w >= 640 else 1.0
    crop = (
        cv2.resize(crop_full, (0, 0), fx=ds, fy=ds, interpolation=cv2.INTER_AREA)
        if ds < 1.0
        else crop_full
    )
    mid_y = crop.shape[0] // 2

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
    b = crop[:, :, 0].astype(np.int16)
    g = crop[:, :, 1].astype(np.int16)
    r = crop[:, :, 2].astype(np.int16)

    # Warm brown tree bark (S>=40 excludes neutral grey UI/map water) or dark night bark (not blue/teal water)
    warm_bark = (
        (hsv[:, :, 0] >= 4)
        & (hsv[:, :, 0] <= 28)
        & (hsv[:, :, 1] >= 40)
        & (r >= b + 6)
        & (r >= g - 4)
        & (hsv[:, :, 2] >= 18)
        & (hsv[:, :, 2] <= 135)
    )
    blue_water = (hsv[:, :, 0] >= 75) & (hsv[:, :, 0] <= 145) & (hsv[:, :, 1] >= 18)
    night_bark = (hsv[:, :, 2] <= 42) & (hsv[:, :, 1] <= 90) & ((b - r) <= 3) & (~blue_water)
    bark = warm_bark | night_bark

    col_warm = warm_bark.mean(axis=0)
    col_bark = np.minimum(bark[:mid_y, :].mean(axis=0), bark[mid_y:, :].mean(axis=0))
    col_med = np.median(gray, axis=0)
    col_med_top = np.median(gray[:mid_y, :], axis=0)
    col_med_bot = np.median(gray[mid_y:, :], axis=0)

    gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    col_gx = gx.mean(axis=0)
    col_gy = gy.mean(axis=0)

    # Autumn persimmon foliage boost in upper canopy [0.02..0.38]
    cy1, cy2 = int(0.02 * h), int(0.38 * h)
    canopy_full = frame_bgr[cy1:cy2, x1:x2]
    canopy = (
        cv2.resize(canopy_full, (crop.shape[1], max(8, int(round(canopy_full.shape[0] * ds)))), interpolation=cv2.INTER_AREA)
        if ds < 1.0
        else canopy_full
    )
    chsv = cv2.cvtColor(canopy, cv2.COLOR_BGR2HSV)
    cb = canopy[:, :, 0].astype(np.int16)
    cr = canopy[:, :, 2].astype(np.int16)
    foliage = (
        (chsv[:, :, 0] >= 3)
        & (chsv[:, :, 0] <= 20)
        & (chsv[:, :, 1] >= 80)
        & (chsv[:, :, 2] >= 45)
        & (cr >= cb + 18)
    )
    col_fol = foliage.mean(axis=0)

    def _shoulder_stats(col_vals: np.ndarray, k: int, sh_off: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        c_g = cv2.blur(col_vals.reshape(1, -1), (k, 1)).flatten()
        l_g = np.roll(c_g, sh_off)
        r_g = np.roll(c_g, -sh_off)
        l_g[:sh_off] = c_g[:sh_off]
        r_g[-sh_off:] = c_g[-sh_off:]
        return c_g, l_g, r_g

    scale_x = (w / 1600.0) * ds
    best_score = 0.0
    best_cx_norm: float | None = None

    for base_hw in (14, 24):
        hw = max(3, int(round(base_hw * scale_x)))
        k = 2 * hw + 1
        if len(col_med) <= k * 2:
            continue

        sh_off = min(int(2.2 * hw), len(col_med) // 3)
        c_gray, l_gray, r_gray = _shoulder_stats(col_med, k, sh_off)
        c_top, l_top, r_top = _shoulder_stats(col_med_top, k, sh_off)
        c_bot, l_bot, r_bot = _shoulder_stats(col_med_bot, k, sh_off)

        contrast = np.minimum(l_gray - c_gray, r_gray - c_gray)
        contrast_top = np.minimum(l_top - c_top, r_top - c_top)
        contrast_bot = np.minimum(l_bot - c_bot, r_bot - c_bot)
        mean_contrast_bot = 0.5 * (l_bot + r_bot) - c_bot
        # Require a true centered dark column in upper trunk and no diagonal cliff-wedge step edge below
        valid_geom = (contrast_top >= 3.0) & (contrast_bot >= -1.5) & (mean_contrast_bot >= 1.5)

        mean_contrast = 0.5 * (l_gray + r_gray) - c_gray
        dark_rel = 0.7 * np.maximum(0.0, contrast) + 0.3 * np.maximum(0.0, mean_contrast)

        bark_min = cv2.blur(col_bark.reshape(1, -1), (k, 1)).flatten()
        warm_avg = cv2.blur(col_warm.reshape(1, -1), (k, 1)).flatten()
        edge_pad = max(4, int(round(16 * ds)))
        gx_avg = cv2.blur(col_gx.reshape(1, -1), (k + edge_pad, 1)).flatten()
        gy_avg = cv2.blur(col_gy.reshape(1, -1), (k + edge_pad, 1)).flatten()
        vert_ratio = np.clip((gx_avg + 2.0) / (gy_avg + 4.0), 0.4, 2.2)

        fol_k = max(5, min(k * 3, int(round(181 * scale_x))))
        if fol_k % 2 == 0:
            fol_k += 1
        fol_near = cv2.blur(col_fol.reshape(1, -1), (fol_k, 1)).flatten()
        fol_mult = 1.0 + 1.2 * np.clip(fol_near / 0.15, 0.0, 1.0)

        valid_bark = ((warm_avg >= 0.28) | ((bark_min >= 0.65) & (contrast >= 8.0))) & valid_geom
        sc = (
            dark_rel
            * np.clip((bark_min - 0.32) / 0.45, 0.0, 1.0)
            * vert_ratio
            * fol_mult
            * valid_bark.astype(np.float32)
        )
        sc[:hw] = 0.0
        sc[-hw:] = 0.0
        idx = int(np.argmax(sc))
        if sc[idx] > best_score:
            best_score = float(sc[idx])
            best_cx_norm = (x1 + idx / ds) / float(w)

    if best_score < 6.0 or best_cx_norm is None:
        return None
    return float(np.clip((best_cx_norm - 0.5) * 2.0, -1.0, 1.0))


def _resolve_rois(roi_cfg: dict[str, Any] | None) -> dict[str, Any]:
    if not roi_cfg:
        return {}
    return roi_cfg["rois"] if "rois" in roi_cfg else roi_cfg


def _match_hud_weapon(
    frame_gray: np.ndarray,
    tmpl_name: str,
    norm_box: tuple[float, float, float, float],
    min_score: float = 0.72,
) -> bool:
    tmpl = _load_gray_template(tmpl_name)
    if tmpl is None:
        return False
    fh, fw = frame_gray.shape[:2]
    x1 = max(0, int(norm_box[0] * fw))
    y1 = max(0, int(norm_box[1] * fh))
    x2 = min(fw, int(norm_box[2] * fw))
    y2 = min(fh, int(norm_box[3] * fh))
    patch = frame_gray[y1:y2, x1:x2]
    if patch.size == 0:
        return False

    # Normalize patch to 1600x720 reference scale when input resolution differs
    if abs(fw - 1600) > 60 or abs(fh - 720) > 40:
        tw = max(tmpl.shape[1], int(round((norm_box[2] - norm_box[0]) * 1600)))
        th = max(tmpl.shape[0], int(round((norm_box[3] - norm_box[1]) * 720)))
        patch = cv2.resize(patch, (tw, th), interpolation=cv2.INTER_AREA)

    if patch.shape[0] < tmpl.shape[0] or patch.shape[1] < tmpl.shape[1]:
        return False
    res = cv2.matchTemplate(patch, tmpl, cv2.TM_CCOEFF_NORMED)
    _, score, _, loc = cv2.minMaxLoc(res)
    if float(score) < min_score:
        return False
    hit_patch = patch[loc[1] : loc[1] + tmpl.shape[0], loc[0] : loc[0] + tmpl.shape[1]]
    return _has_text_contrast(hit_patch, min_ptp=22.0, min_std=6.0)


def has_secondary_gun_slot(frame_bgr: np.ndarray) -> bool:
    """Check whether the quick-swap gun slot (~0.915, 0.505) holds a gun rather than an empty crosshair."""
    h, w = frame_bgr.shape[:2]
    x1, x2 = int(0.885 * w), int(0.945 * w)
    y1, y2 = int(0.445 * h), int(0.565 * h)
    slot = frame_bgr[y1:y2, x1:x2]
    if slot.shape[0] < 16 or slot.shape[1] < 16:
        return False
    gray = cv2.cvtColor(slot, cv2.COLOR_BGR2GRAY) if slot.ndim == 3 else slot
    if float(np.std(gray)) < 11.0:
        return False
    ammo_band = gray[int(0.68 * gray.shape[0]) :, :]
    if ammo_band.size == 0:
        return False
    ammo_contrast = float(np.max(ammo_band)) - float(np.median(ammo_band))
    return ammo_contrast >= 55.0


_has_secondary_gun_slot = has_secondary_gun_slot


def _detect_prefer_weapon(frame_bgr: np.ndarray) -> str:
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY) if frame_bgr.ndim == 3 else frame_bgr
    fist_slot = _match_hud_weapon(gray, "hud_fist_slot.png", (0.84, 0.295, 0.955, 0.408), min_score=0.72)
    knife_atk = _match_hud_weapon(gray, "hud_knife_atk.png", (0.79, 0.65, 0.89, 0.79), min_score=0.72)
    has_gun_btn = _match_hud_weapon(gray, "hud_gun_btn.png", (0.76, 0.30, 0.84, 0.42), min_score=0.72)
    has_knife_btn = _match_hud_weapon(gray, "hud_knife_btn.png", (0.70, 0.80, 0.78, 0.91), min_score=0.72)

    if has_gun_btn and has_secondary_gun_slot(frame_bgr):
        return "gun"
    if knife_atk and not fist_slot:
        return "knife"

    if fist_slot:
        # Weapon slot shows bare fist and secondary gun slot is empty;
        # prefer safe quick-knife slash if available rather than toggling weapon slots blindly.
        return "knife" if has_knife_btn else "fist"

    fist_atk = _match_hud_weapon(gray, "hud_fist_atk.png", (0.79, 0.65, 0.89, 0.79), min_score=0.75)
    if not fist_atk and has_gun_btn:
        return "gun"
    if has_knife_btn:
        return "knife"
    return "fist"


def _detect_red_vignette(frame_bgr: np.ndarray) -> tuple[bool, float | None]:
    """Detect crimson screen-edge damage flash while excluding avatar skirt and orange-brown dirt."""
    h, w = frame_bgr.shape[:2]
    if h < 80 or w < 120:
        return False, None

    def _red_ratio(strip: np.ndarray) -> float:
        if strip.size == 0:
            return 0.0
        b = strip[:, :, 0].astype(np.int16)
        g = strip[:, :, 1].astype(np.int16)
        r = strip[:, :, 2].astype(np.int16)
        mask = (
            (r >= 135)
            & ((r - g) >= 75)
            & ((r - b) >= 80)
            & (r.astype(np.float32) >= 1.65 * np.maximum(g, 1))
        )
        return float(np.mean(mask))

    # Avoid top-right minimap, chat icons, and player skirt/legs at bottom-center [0.34w..0.56w]
    left_r = _red_ratio(frame_bgr[int(0.18 * h) : int(0.82 * h), : max(2, int(0.05 * w))])
    right_r = _red_ratio(frame_bgr[int(0.28 * h) : int(0.75 * h), min(w - 2, int(0.95 * w)) :])
    top_r = _red_ratio(frame_bgr[: max(2, int(0.05 * h)), int(0.25 * w) : int(0.72 * w)])
    bot_l = _red_ratio(frame_bgr[min(h - 2, int(0.95 * h)) :, int(0.18 * w) : int(0.34 * w)])
    bot_r = _red_ratio(frame_bgr[min(h - 2, int(0.95 * h)) :, int(0.56 * w) : int(0.74 * w)])
    bot_avg = 0.5 * (bot_l + bot_r)

    edges = (left_r, right_r, top_r, bot_avg)
    edges_hot = sum(1 for val in edges if val >= 0.06)
    avg_edge = 0.25 * sum(edges)
    if edges_hot < 2 and avg_edge < 0.08:
        return False, None

    lr_diff = right_r - left_r
    if abs(lr_diff) >= 0.04:
        return True, float(np.clip(lr_diff * 4.0, -1.0, 1.0))
    return True, None


def _detect_mm_danger_monster(mm_bgr: np.ndarray | None) -> tuple[tuple[float, float] | None, float]:
    """Locate danger_monster red-X icon on minimap using red-excess template NCC."""
    if mm_bgr is None or mm_bgr.size == 0:
        return None, 999.0
    tmpl_re = _load_danger_red_excess()
    if tmpl_re is None:
        return None, 999.0

    mh, mw = mm_bgr.shape[:2]
    th, tw = tmpl_re.shape[:2]
    if mh < th or mw < tw:
        return None, 999.0

    re_mm = _red_excess(mm_bgr)
    res = cv2.matchTemplate(re_mm, tmpl_re, cv2.TM_CCOEFF_NORMED)
    _, score, _, loc = cv2.minMaxLoc(res)
    if float(score) < 0.63:
        return None, 999.0

    patch = re_mm[loc[1] : loc[1] + th, loc[0] : loc[0] + tw]
    if float(np.max(patch)) < 35.0:
        return None, 999.0

    mx = float(loc[0] + tw * 0.5)
    my = float(loc[1] + th * 0.5)
    dist = math.hypot(mx - mw * 0.5, my - mh * 0.5)
    if dist > 0.42 * min(mh, mw):
        return None, 999.0
    return (mx, my), dist


def _infer_fg_threat_dx(frame_bgr: np.ndarray) -> float | None:
    """When already under attack without minimap hit, infer left/right threat bias from foreground occlusion."""
    h, w = frame_bgr.shape[:2]
    left_v = float(np.mean(cv2.cvtColor(frame_bgr[int(0.38 * h) : int(0.72 * h), int(0.02 * w) : int(0.24 * w)], cv2.COLOR_BGR2GRAY)))
    right_v = float(np.mean(cv2.cvtColor(frame_bgr[int(0.38 * h) : int(0.72 * h), int(0.70 * w) : int(0.92 * w)], cv2.COLOR_BGR2GRAY)))
    diff = right_v - left_v
    if abs(diff) < 18.0:
        return None
    # Much darker side indicates close creature/bear silhouette occluding background
    return -0.65 if diff > 0 else 0.65


def detect_combat_state(
    frame_bgr: np.ndarray,
    mm_bgr: np.ndarray | None,
    roi_cfg: dict[str, Any],
    hp_history: deque[tuple[float, float]] | list[tuple[float, float]] | None,
    now: float | None = None,
    expected_angle_deg: float | None = None,
) -> CombatState:
    """Evaluate HP drop, red damage vignette, close minimap monster, and available HUD weapon."""
    t_now = time.perf_counter() if now is None else float(now)
    rois = _resolve_rois(roi_cfg)
    if mm_bgr is None and "minimap" in rois and frame_bgr is not None and frame_bgr.size > 0:
        mm_bgr, _ = crop_norm_roi(frame_bgr, rois["minimap"])

    prefer_weapon = _detect_prefer_weapon(frame_bgr) if frame_bgr is not None and frame_bgr.size > 0 else "fist"

    hp: float | None = None
    hp_roi = rois.get("hp_bar")
    if hp_roi and frame_bgr is not None and frame_bgr.size > 0:
        hp = estimate_hp_ratio(frame_bgr, hp_roi)

    if hp is not None and hp_history is not None:
        hp_history.append((t_now, hp))
        while hp_history and (t_now - hp_history[0][0]) > 2.5:
            if isinstance(hp_history, deque):
                hp_history.popleft()
            else:
                hp_history.pop(0)

    if hp is not None and hp <= 0.05:
        return CombatState(
            status="DEAD",
            target_dx_norm=None,
            prefer_weapon=prefer_weapon,
            monster_in_mm=None,
            hp_ratio=hp,
            reason="hp_zero",
        )

    monster_mm, mm_dist = _detect_mm_danger_monster(mm_bgr)
    mm_dx_norm: float | None = None
    if monster_mm is not None and mm_bgr is not None:
        mh, mw = mm_bgr.shape[:2]
        mx, my = monster_mm
        monster_deg = math.degrees(math.atan2(mx - mw * 0.5, -(my - mh * 0.5)))
        arrow = detect_player_arrow(mm_bgr, expected_angle_deg=expected_angle_deg)
        if arrow is not None:
            err_deg = angle_diff_deg(monster_deg, arrow.angle_deg)
            mm_dx_norm = float(np.clip(err_deg / 60.0, -1.0, 1.0))
        else:
            mm_dx_norm = float(np.clip((mx - mw * 0.5) / max(1.0, 0.35 * mw), -1.0, 1.0))

    reasons: list[str] = []
    if hp is not None:
        if hp_history and len(hp_history) >= 3:
            peak_recent = max(val for _, val in hp_history)
            prev_hp = hp_history[-2][1]
            # Require 2 consecutive low readings so single-frame HP-bar OCR/digit flicker does not trigger combat
            if (peak_recent - prev_hp) >= 0.06 and (peak_recent - hp) >= 0.06:
                reasons.append("hp_drop")
        if hp <= 0.35:
            reasons.append("hp_low")

    vig_hit, vig_dx = _detect_red_vignette(frame_bgr) if frame_bgr is not None and frame_bgr.size > 0 else (False, None)
    if vig_hit:
        reasons.append("red_vignette")

    if monster_mm is not None and mm_bgr is not None:
        mm_close_thresh = 0.16 * min(mm_bgr.shape[0], mm_bgr.shape[1])
        if mm_dist <= mm_close_thresh:
            reasons.append("close_danger_monster")

    if not reasons:
        return CombatState(
            status="NONE",
            target_dx_norm=mm_dx_norm,
            prefer_weapon=prefer_weapon,
            monster_in_mm=monster_mm,
            hp_ratio=hp,
            reason="",
        )

    target_dx = mm_dx_norm if mm_dx_norm is not None else vig_dx
    if target_dx is None and frame_bgr is not None and frame_bgr.size > 0:
        target_dx = _infer_fg_threat_dx(frame_bgr)

    return CombatState(
        status="UNDER_ATTACK",
        target_dx_norm=target_dx,
        prefer_weapon=prefer_weapon,
        monster_in_mm=monster_mm,
        hp_ratio=hp,
        reason="+".join(reasons),
    )
