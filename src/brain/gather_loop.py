"""System-1 high-frequency CustomAction for 3D crop gathering in MaaFramework."""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import cv2
import numpy as np
from maa.context import Context
from maa.custom_action import CustomAction

from src.common.config import crop_norm_roi
from src.common.io_utils import PROJECT_ROOT, imread_unicode, imwrite_unicode
from src.control.touch_harness import TouchHarness
from src.vision.hud import estimate_hp_ratio
from src.vision.minimap import (
    angle_diff_deg,
    detect_partial_persimmons,
    detect_player_arrow,
    minimap_terrain_mad,
    ray_water_ratio,
    wrap_180,
)
from src.vision.yolo_openvino import Detection, OpenVinoYoloDetector

TEMPLATES_DIR = PROJECT_ROOT / "assets" / "templates"


@dataclass
class SessionState:
    exit_reason: str = ""
    stop_requested: bool = False
    gathered_count: int = 0
    consecutive_rescues: int = 0
    last_loop_fps: float = 0.0
    dialog_triage_hits: int = 0
    flee_events: int = 0
    vlm_rescues: int = 0
    vlm_successes: int = 0
    detour_rescues: int = 0
    detour_successes: int = 0


def _heuristic_minimap_targets(mm_bgr: np.ndarray) -> list[tuple[float, float, str]]:
    """Fallback color-blob detector for bright green plant/crop markers inside minimap."""
    h, w = mm_bgr.shape[:2]
    cx, cy = w * 0.5, h * 0.5
    hsv = cv2.cvtColor(mm_bgr, cv2.COLOR_BGR2HSV)

    yy, xx = np.ogrid[:h, :w]
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    ring = (dist >= 16.0) & (dist <= 0.38 * min(h, w))

    green_mask = cv2.inRange(hsv, np.array([30, 75, 120]), np.array([62, 255, 255]))
    blob_u8 = ((green_mask > 0) & ring).astype(np.uint8) * 255

    num, _, stats, centroids = cv2.connectedComponentsWithStats(blob_u8, connectivity=8)
    targets: list[tuple[float, float, str]] = []
    for lbl in range(1, num):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if 18 <= area <= 220:
            tx, ty = centroids[lbl]
            targets.append((float(tx), float(ty), "heuristic_crop"))
    return targets


@lru_cache(maxsize=6)
def _load_gray_template(name: str) -> np.ndarray | None:
    path = TEMPLATES_DIR / name
    if not path.exists():
        return None
    return imread_unicode(path, flags=cv2.IMREAD_GRAYSCALE)


def _detect_gather_button(iz_bgr: np.ndarray) -> tuple[float, float] | None:
    """Detect the '采集' button using box + tight text template matching (zero grass false positives)."""
    btn_tmpl = _load_gray_template("gather_btn.png")
    txt_tmpl = _load_gray_template("gather_text.png")
    if btn_tmpl is None or txt_tmpl is None:
        return None

    iz_gray = cv2.cvtColor(iz_bgr, cv2.COLOR_BGR2GRAY)
    if iz_gray.shape[0] < btn_tmpl.shape[0] or iz_gray.shape[1] < btn_tmpl.shape[1]:
        return None

    res_btn = cv2.matchTemplate(iz_gray, btn_tmpl, cv2.TM_CCOEFF_NORMED)
    _, btn_score, _, btn_loc = cv2.minMaxLoc(res_btn)
    if btn_score < 0.72:
        return None

    bx, by = btn_loc
    bh, bw = btn_tmpl.shape[:2]
    box_patch = iz_gray[by : by + bh, bx : bx + bw]
    res_txt = cv2.matchTemplate(box_patch, txt_tmpl, cv2.TM_CCOEFF_NORMED)
    _, txt_score, _, _ = cv2.minMaxLoc(res_txt)
    if txt_score < 0.62:
        return None

    ih, iw = iz_gray.shape[:2]
    return float((bx + bw * 0.5) / iw), float((by + bh * 0.5) / ih)


def _is_gathering_in_progress(iz_bgr: np.ndarray) -> bool:
    """Return True if the '采集中' progress banner is currently visible."""
    prog_tmpl = _load_gray_template("gather_progress.png")
    if prog_tmpl is None:
        return False
    iz_gray = cv2.cvtColor(iz_bgr, cv2.COLOR_BGR2GRAY)
    if iz_gray.shape[0] < prog_tmpl.shape[0] or iz_gray.shape[1] < prog_tmpl.shape[1]:
        return False
    res = cv2.matchTemplate(iz_gray, prog_tmpl, cv2.TM_CCOEFF_NORMED)
    _, score, _, _ = cv2.minMaxLoc(res)
    return float(score) >= 0.85


def _detect_tree_banner(iz_bgr: np.ndarray, persimmon_only: bool = False) -> bool:
    """Detect tree/rock target banner ('等级'), optionally restricted to '柿子树'."""
    lvl_tmpl = _load_gray_template("level_only.png")
    if lvl_tmpl is None:
        lvl_tmpl = _load_gray_template("level_banner.png")
    if lvl_tmpl is None:
        return False
    iz_gray = cv2.cvtColor(iz_bgr, cv2.COLOR_BGR2GRAY)
    if iz_gray.shape[0] < lvl_tmpl.shape[0] or iz_gray.shape[1] < lvl_tmpl.shape[1]:
        return False
    res = cv2.matchTemplate(iz_gray, lvl_tmpl, cv2.TM_CCOEFF_NORMED)
    _, score, _, _ = cv2.minMaxLoc(res)
    min_lvl = 0.84 if persimmon_only else 0.82
    if float(score) < min_lvl:
        return False
    if not persimmon_only:
        return True
    pers_tmpl = _load_gray_template("persimmon_text.png")
    if pers_tmpl is None:
        return False
    res_p = cv2.matchTemplate(iz_gray, pers_tmpl, cv2.TM_CCOEFF_NORMED)
    _, p_score, _, _ = cv2.minMaxLoc(res_p)
    return float(p_score) >= 0.78


class GatherLoopAction(CustomAction):
    """High-frequency System-1 loop: minimap arrow + target -> damped look + joystick -> gather."""

    def __init__(
        self,
        roi_cfg: dict[str, Any],
        dev_cfg: dict[str, Any],
        agent_cfg: dict[str, Any],
        session: SessionState,
        minimap_yolo: OpenVinoYoloDetector | None = None,
        interact_yolo: OpenVinoYoloDetector | None = None,
    ):
        super().__init__()
        self.roi_cfg = roi_cfg
        self.dev_cfg = dev_cfg
        self.agent_cfg = agent_cfg
        self.session = session
        self.minimap_yolo = minimap_yolo
        self.interact_yolo = interact_yolo

    def _find_nearest_target(
        self,
        mm_bgr: np.ndarray,
        prev_target: tuple[float, float] | None = None,
        blocked_bearing_deg: float | None = None,
    ) -> tuple[float, float, str] | None:
        h, w = mm_bgr.shape[:2]
        cx, cy = w * 0.5, h * 0.5
        candidates: list[tuple[float, float, str]] = []

        allowed = set(self.agent_cfg["gather"].get("target_classes", []))
        if self.minimap_yolo is not None:
            dets: list[Detection] = self.minimap_yolo.predict(mm_bgr)
            for d in dets:
                if not allowed or d.cls_name in allowed:
                    tx, ty = d.center
                    candidates.append((tx, ty, d.cls_name))
        elif self.agent_cfg["gather"].get("allow_heuristic_fallback", False):
            candidates = _heuristic_minimap_targets(mm_bgr)

        if not allowed or "crop_plant" in allowed:
            for px, py, _area in detect_partial_persimmons(mm_bgr):
                if all(math.hypot(px - cx0, py - cy0) > 14.0 for cx0, cy0, _ in candidates):
                    candidates.append((px, py, "crop_plant"))

        if not candidates:
            return None

        def _cost(cand: tuple[float, float, str]) -> float:
            tx, ty, _ = cand
            dist = math.hypot(tx - cx, ty - cy)
            water_pen = 140.0 * ray_water_ratio(mm_bgr, tx, ty)
            sticky_bonus = (
                24.0
                if (prev_target is not None and math.hypot(tx - prev_target[0], ty - prev_target[1]) <= 22.0)
                else 0.0
            )
            block_pen = 0.0
            if blocked_bearing_deg is not None:
                c_deg = math.degrees(math.atan2(tx - cx, -(ty - cy)))
                if abs(angle_diff_deg(c_deg, blocked_bearing_deg)) <= 50.0:
                    block_pen = 80.0
            return dist + water_pen + block_pen - sticky_bonus

        return min(candidates, key=_cost)

    def _find_interact_tap(self, iz_bgr: np.ndarray) -> tuple[float, float] | None:
        iz_roi = self.roi_cfg["rois"]["interact_zone"]
        if self.interact_yolo is not None:
            dets = self.interact_yolo.predict(iz_bgr)
            if dets:
                best = max(dets, key=lambda d: d.conf)
                cx, cy = best.center
                ih, iw = iz_bgr.shape[:2]
                rx, ry = cx / iw, cy / ih
                return (
                    iz_roi["x1"] + rx * (iz_roi["x2"] - iz_roi["x1"]),
                    iz_roi["y1"] + ry * (iz_roi["y2"] - iz_roi["y1"]),
                )
        if self.agent_cfg["gather"].get("allow_heuristic_fallback", False):
            hit = _detect_gather_button(iz_bgr)
            if hit is not None:
                rx, ry = hit
                return (
                    iz_roi["x1"] + rx * (iz_roi["x2"] - iz_roi["x1"]),
                    iz_roi["y1"] + ry * (iz_roi["y2"] - iz_roi["y1"]),
                )
        return None

    def _check_under_attack(
        self,
        frame: np.ndarray,
        now: float,
        hp_history: deque[tuple[float, float]],
    ) -> str | None:
        """Return 'DEAD' or 'UNDER_ATTACK' if HP bar dropped sharply or reached critical low."""
        ccfg = self.agent_cfg.get("combat", {})
        if not ccfg.get("enable_hp_escape", True):
            return None
        hp_roi = self.roi_cfg["rois"].get("hp_bar")
        if not hp_roi:
            return None

        hp = estimate_hp_ratio(frame, hp_roi)
        if hp is None:
            return None

        hp_history.append((now, hp))
        while hp_history and (now - hp_history[0][0]) > 2.0:
            hp_history.popleft()

        if hp <= 0.05:
            return "DEAD"
        peak_recent = max(val for _, val in hp_history)
        if (peak_recent - hp) >= float(ccfg.get("hp_drop_escape_delta", 0.08)) or hp <= float(
            ccfg.get("hp_low_threshold", 0.35)
        ):
            return "UNDER_ATTACK"
        return None

    def run(self, context: Context, argv: CustomAction.RunArg) -> CustomAction.RunResult:
        ctrl = context.tasker.controller
        touch = TouchHarness(ctrl, self.roi_cfg, self.dev_cfg)
        gcfg = self.agent_cfg["gather"]
        ccfg = self.agent_cfg.get("combat", {})

        max_loop_sec = float(gcfg.get("max_session_sec", 180.0))
        mm_mad_thres = float(gcfg.get("minimap_stuck_mad", 1.8))
        stuck_warn_sec = float(gcfg.get("stuck_wiggle_sec", 4.0))
        stuck_rescue_sec = float(gcfg.get("stuck_rescue_sec", 8.5))
        no_target_sec = float(gcfg.get("no_target_timeout_sec", 14.0))
        gather_hold_ms = int(gcfg.get("gather_hold_ms", 85))

        t_start = time.perf_counter()
        last_move_t = t_start
        last_target_t = t_start
        last_close_t = 0.0
        close_engage_start = 0.0
        close_aim_until = 0.0
        close_cooldown_until = 0.0
        close_sweep_dir = 1.0
        prev_target_xy: tuple[float, float] | None = None
        prev_target_t = 0.0
        prev_target_dist = 999.0
        blind_commit_start = 0.0
        progress_anchor_dist = 999.0
        progress_anchor_t = t_start
        blocked_bearing: float | None = None
        blocked_until = 0.0
        bypass_side = 1.0
        anchor_mm: np.ndarray | None = None
        anchor_mm_t = t_start
        expected_angle: float | None = None
        hp_history: deque[tuple[float, float]] = deque()
        wiggled = False
        frames = 0

        try:
            while not context.tasker.stopping and not self.session.stop_requested:
                now = time.perf_counter()
                if (now - t_start) >= max_loop_sec:
                    self.session.exit_reason = "SESSION_SLICE_DONE"
                    context.override_next(argv.node_name, ["GatherFieldLoop"])
                    return CustomAction.RunResult(success=True)

                if not ctrl.post_screencap().wait().succeeded:
                    time.sleep(0.08)
                    continue

                frame = ctrl.cached_image
                fh, fw = frame.shape[:2]
                touch.sync_dimensions(fw, fh)
                frames += 1

                # 0) Combat / HP-drop check (breaks gathering/walking immediately if attacked)
                atk_state = self._check_under_attack(frame, now, hp_history)
                if atk_state == "DEAD":
                    self.session.exit_reason = "PLAYER_KNOCKED_DOWN"
                    context.override_next(argv.node_name, ["CheckKnownDialogs"])
                    return CustomAction.RunResult(success=True)
                if atk_state == "UNDER_ATTACK":
                    print("[GatherLoop] HP drop detected! Executing emergency sprint escape...")
                    self.session.flee_events += 1
                    touch.flee_sprint(
                        self.roi_cfg["rois"].get("jump_button"),
                        duration_sec=float(ccfg.get("flee_duration_sec", 2.5)),
                    )
                    hp_history.clear()
                    expected_angle = None
                    anchor_mm = None
                    last_move_t = time.perf_counter()
                    continue

                # 1) Minimap terrain-ring displacement check over 0.5s window (immune to camera turns)
                mm_crop, _ = crop_norm_roi(frame, self.roi_cfg["rois"]["minimap"])
                if anchor_mm is None:
                    anchor_mm = mm_crop.copy()
                    anchor_mm_t = now
                elif (now - anchor_mm_t) >= 0.90:
                    ring_mad = minimap_terrain_mad(anchor_mm, mm_crop)
                    anchor_mm = mm_crop.copy()
                    anchor_mm_t = now
                    if ring_mad >= mm_mad_thres:
                        last_move_t = now
                        wiggled = False

                # 2) Check pickable '采集' button first (麻 / 浆果 / 南瓜)
                iz_crop, _ = crop_norm_roi(frame, self.roi_cfg["rois"]["interact_zone"])
                if gcfg.get("enable_pick_crops", True):
                    tap_xy = self._find_interact_tap(iz_crop)
                    if tap_xy is not None:
                        touch.stop_joystick()
                        time.sleep(0.10)
                        print(f"[GatherLoop] Pick button detected at ({tap_xy[0]:.3f}, {tap_xy[1]:.3f}), tapping...")
                        imwrite_unicode(PROJECT_ROOT / "logs" / "live_last_event.png", frame)
                        touch.tap_norm(tap_xy[0], tap_xy[1], hold_ms=gather_hold_ms)
                        self.session.gathered_count += 1
                        self.session.consecutive_rescues = 0

                        wait_deadline = time.perf_counter() + float(gcfg.get("post_gather_wait_sec", 2.8))
                        time.sleep(0.35)
                        while not context.tasker.stopping and not self.session.stop_requested and time.perf_counter() < wait_deadline:
                            if ctrl.post_screencap().wait().succeeded:
                                f_wait = ctrl.cached_image
                                if self._check_under_attack(f_wait, time.perf_counter(), hp_history) is not None:
                                    break
                                iz_now, _ = crop_norm_roi(f_wait, self.roi_cfg["rois"]["interact_zone"])
                                if not _is_gathering_in_progress(iz_now):
                                    break
                            time.sleep(0.20)
                        last_move_t = time.perf_counter()
                        last_target_t = last_move_t
                        anchor_mm = None
                        continue

                # 2b) Check choppable tree/rock banner ('柿子树 等级') -> tap fist/axe until tree falls
                persimmon_only = bool(gcfg.get("persimmon_only", False))
                if gcfg.get("enable_tree_chop", True) and _detect_tree_banner(iz_crop, persimmon_only=persimmon_only):
                    touch.stop_joystick()
                    time.sleep(0.08)
                    btn_key = "axe_button" if gcfg.get("chop_use_axe_button", False) else "fist_button"
                    chop_btn = self.roi_cfg["rois"][btn_key]
                    taps = int(gcfg.get("chop_taps_per_burst", 4))
                    print(f"[GatherLoop] Persimmon banner detected! Tapping {btn_key} ({chop_btn['x']}, {chop_btn['y']})")
                    imwrite_unicode(PROJECT_ROOT / "logs" / "live_last_event.png", frame)

                    nudge_angles = [0.0, -18.0, 36.0]
                    felled = False
                    for attempt, nudge in enumerate(nudge_angles):
                        if context.tasker.stopping or self.session.stop_requested:
                            break
                        if abs(nudge) > 1.0:
                            touch.look_delta_deg(nudge)
                        for _ in range(taps):
                            if context.tasker.stopping or self.session.stop_requested:
                                break
                            touch.tap_norm(chop_btn["x"], chop_btn["y"], hold_ms=gather_hold_ms)
                            time.sleep(0.26)
                        time.sleep(0.18)
                        if ctrl.post_screencap().wait().succeeded:
                            f_chk = ctrl.cached_image
                            if self._check_under_attack(f_chk, time.perf_counter(), hp_history) is not None:
                                break
                            iz_chk, _ = crop_norm_roi(f_chk, self.roi_cfg["rois"]["interact_zone"])
                            if not _detect_tree_banner(iz_chk, persimmon_only=persimmon_only):
                                felled = True
                                print(f"[GatherLoop] Tree felled on burst #{attempt + 1}!")
                                break

                    if felled:
                        self.session.gathered_count += 1
                    self.session.consecutive_rescues = 0
                    last_move_t = time.perf_counter()
                    last_target_t = last_move_t
                    last_close_t = 0.0
                    close_engage_start = 0.0
                    prev_target_xy = None
                    prev_target_dist = 999.0
                    blind_commit_start = 0.0
                    progress_anchor_dist = 999.0
                    progress_anchor_t = last_move_t
                    anchor_mm = None
                    continue

                # 3) Minimap arrow (temporal +-45 deg window) + target check
                arrow = detect_player_arrow(mm_crop, expected_angle_deg=expected_angle, window_deg=45.0)
                active_prev = prev_target_xy if (now - prev_target_t) <= 1.2 else None
                active_blocked = blocked_bearing if now < blocked_until else None
                target = self._find_nearest_target(mm_crop, prev_target=active_prev, blocked_bearing_deg=active_blocked)

                # If our close target (<=15px) just slid under the player arrow, don't let another far tree trigger a U-turn!
                if (
                    target is not None
                    and prev_target_xy is not None
                    and prev_target_dist <= 15.0
                    and (now - prev_target_t) <= 2.2
                    and math.hypot(target[0] - prev_target_xy[0], target[1] - prev_target_xy[1]) > 22.0
                ):
                    if blind_commit_start <= 0.0:
                        blind_commit_start = now
                    if (now - blind_commit_start) <= 2.2:
                        target = None
                    else:
                        prev_target_xy = None
                        prev_target_dist = 999.0
                        blind_commit_start = 0.0
                elif target is not None:
                    blind_commit_start = 0.0

                if arrow is not None and target is not None:
                    last_target_t = now
                    mh, mw = mm_crop.shape[:2]
                    tx, ty, cls_name = target
                    dist_px = math.hypot(tx - mw * 0.5, ty - mh * 0.5)
                    prev_target_xy = (tx, ty)
                    prev_target_t = now
                    prev_target_dist = dist_px
                    target_deg = math.degrees(math.atan2(tx - mw * 0.5, -(ty - mh * 0.5)))
                    err_deg = angle_diff_deg(target_deg, arrow.angle_deg)
                    if dist_px <= 15.0 and abs(err_deg) <= 35.0:
                        last_close_t = now
                    if dist_px <= 14.0:
                        if close_engage_start <= 0.0:
                            close_engage_start = now
                        elif (now - close_engage_start) >= 6.5:
                            print("[GatherLoop] Close-range target unharvestable after 6.5s; breaking away to next tree.")
                            touch.stop_joystick()
                            touch.look_delta_deg(115.0)
                            touch.set_joystick(0.0, -1.0)
                            time.sleep(1.3)
                            touch.stop_joystick()
                            close_engage_start = 0.0
                            last_close_t = 0.0
                            prev_target_xy = None
                            prev_target_dist = 999.0
                            blind_commit_start = 0.0
                            progress_anchor_dist = 999.0
                            progress_anchor_t = time.perf_counter()
                            expected_angle = None
                            anchor_mm = None
                            last_move_t = progress_anchor_t
                            continue
                    else:
                        close_engage_start = 0.0
                    if dist_px > 14.0:
                        if dist_px <= progress_anchor_dist - 2.5 or (now - progress_anchor_t) > 10.0:
                            progress_anchor_dist = dist_px
                            progress_anchor_t = now
                        elif (now - progress_anchor_t) >= 5.5:
                            print(f"[GatherLoop] Cliff/wall blocking bearing {target_deg:+.0f}° (dist={dist_px:.0f}px unchanged); bypassing...")
                            blocked_bearing = target_deg
                            blocked_until = now + 8.5
                            touch.set_joystick(0.0, 1.0)
                            time.sleep(0.55)
                            touch.stop_joystick()
                            touch.set_joystick(0.0, -0.35)
                            for _ in range(5):
                                touch.look_delta_deg(75.0 * bypass_side)
                            touch.stop_joystick()
                            jmp = self.roi_cfg["rois"].get("jump_button")
                            if jmp:
                                touch.tap_norm(jmp["x"], jmp["y"], hold_ms=60)
                            touch.set_joystick(0.25 * bypass_side, -0.97)
                            time.sleep(2.2)
                            touch.stop_joystick()
                            prev_target_xy = None
                            prev_target_dist = 999.0
                            progress_anchor_dist = 999.0
                            progress_anchor_t = time.perf_counter()
                            expected_angle = None
                            anchor_mm = None
                            last_move_t = progress_anchor_t
                            continue
                    else:
                        progress_anchor_dist = 999.0
                        progress_anchor_t = now
                    if frames % 4 == 1:
                        print(
                            f"[GatherLoop] tracking {cls_name} dist={dist_px:.0f}px "
                            f"arrow={arrow.angle_deg:+.0f}° target={target_deg:+.0f}° err={err_deg:+.0f}°"
                        )
                    if abs(err_deg) > 40.0 and dist_px > 5.0 and now >= close_aim_until:
                        # Rotate toward target without sprinting in the wrong direction
                        touch.set_joystick(0.0, -0.30)
                        turned_deg = touch.look_delta_deg(err_deg)
                        if abs(err_deg) > 75.0:
                            turned_deg += touch.look_delta_deg(err_deg - turned_deg)
                        time.sleep(0.08)
                        touch.stop_joystick()
                        expected_angle = wrap_180(arrow.angle_deg + turned_deg)
                    else:
                        turned_deg = touch.look_delta_deg(err_deg)
                        expected_angle = wrap_180(arrow.angle_deg + turned_deg)
                        if dist_px <= 5.0 and now >= close_cooldown_until:
                            close_aim_until = now + 1.4
                            close_cooldown_until = now + 2.6
                        if now < close_aim_until:
                            # Right beside persimmon tree: stay still and sweep gently to expose '等级' banner
                            touch.stop_joystick()
                            sweep_turn = touch.look_delta_deg(20.0 * close_sweep_dir)
                            expected_angle = wrap_180(expected_angle + sweep_turn)
                            if frames % 3 == 0:
                                close_sweep_dir *= -1.0
                            time.sleep(0.06)
                        elif dist_px <= 15.0:
                            # Smooth gentle glide into chopping distance without stopping 4m short
                            touch.set_joystick(0.0, -0.58)
                        else:
                            touch.set_joystick(0.0, -1.0)
                elif (now - last_close_t) <= 2.5:
                    if (now - last_close_t) <= 1.15:
                        # Continue final steps forward straight into trunk after close icon slid under arrow
                        touch.set_joystick(0.0, -0.60)
                        turned_deg = 0.0
                    else:
                        # Stop at trunk and sweep +-25 deg to lock '等级' banner
                        touch.stop_joystick()
                        turned_deg = touch.look_delta_deg(25.0 * close_sweep_dir)
                        if frames % 3 == 0:
                            close_sweep_dir *= -1.0
                    if arrow is not None:
                        expected_angle = wrap_180(arrow.angle_deg + turned_deg)
                    if frames % 5 == 1:
                        print("[GatherLoop] close-range commit/sweep for persimmon trunk...")
                else:
                    close_engage_start = 0.0
                    progress_anchor_dist = 999.0
                    progress_anchor_t = now
                    touch.set_joystick(0.0, -1.0)
                    turned_deg = 0.0
                    if frames % 28 == 0:
                        turned_deg = touch.look_delta_deg(26.0)
                    if arrow is not None:
                        expected_angle = wrap_180(arrow.angle_deg + turned_deg)
                    else:
                        expected_angle = None
                    if frames % 10 == 1:
                        print(f"[GatherLoop] roaming (arrow={'ok' if arrow else 'none'}, target={'ok' if target else 'none'})")
                    if (now - last_target_t) >= no_target_sec:
                        self.session.exit_reason = "NO_TARGET_TIMEOUT"
                        context.override_next(argv.node_name, ["CheckKnownDialogs"])
                        return CustomAction.RunResult(success=True)

                # 4) Stuck watchdog based on real minimap terrain movement
                stuck_elapsed = now - last_move_t
                if stuck_elapsed >= min(stuck_warn_sec, 2.4) and not wiggled:
                    wiggled = True
                    jmp = self.roi_cfg["rois"].get("jump_button")
                    if jmp:
                        touch.tap_norm(jmp["x"], jmp["y"], hold_ms=70)
                    touch.set_joystick(0.75, -0.65)
                    time.sleep(0.35)
                elif stuck_elapsed >= stuck_rescue_sec:
                    self.session.exit_reason = "STUCK_OBSTACLE"
                    context.override_next(argv.node_name, ["CheckKnownDialogs"])
                    return CustomAction.RunResult(success=True)

                self.session.last_loop_fps = frames / max(time.perf_counter() - t_start, 1e-3)
            if self.session.stop_requested:
                self.session.exit_reason = "USER_STOP"
                context.override_next(argv.node_name, ["StopGatherSafely"])
                return CustomAction.RunResult(success=True)
        finally:
            touch.release_all()

        return CustomAction.RunResult(success=False)
