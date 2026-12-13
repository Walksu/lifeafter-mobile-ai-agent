"""Minimap pathfinding, blocked-sector memory, obstacle-aware steering, and wide dispersal."""

from __future__ import annotations

import math
import time
from collections import deque
from typing import Any, Callable

import cv2
import numpy as np

from src.brain.combat import CombatHandler, sleep_interruptible
from src.common.config import crop_norm_roi
from src.control.touch_harness import TouchHarness
from src.vision.combat_and_trunk import CombatState, detect_combat_state
from src.vision.minimap import (
    ArrowEstimate,
    angle_diff_deg,
    detect_partial_persimmons,
    detect_player_arrow,
    ray_water_ratio,
    wrap_180,
)
from src.vision.obstacle import ForwardObstacleAssessment, assess_forward_obstacles
from src.vision.yolo_openvino import Detection, OpenVinoYoloDetector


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


class Navigator:
    """Manages minimap target scoring, blocked sectors, cruise steering, and dispersal walks."""

    def __init__(
        self,
        roi_cfg: dict[str, Any],
        agent_cfg: dict[str, Any],
        minimap_yolo: OpenVinoYoloDetector | None = None,
    ):
        self.roi_cfg = roi_cfg
        self.agent_cfg = agent_cfg
        self.minimap_yolo = minimap_yolo

    def find_nearest_target(
        self,
        mm_bgr: np.ndarray,
        prev_target: tuple[float, float] | None = None,
        blocked_bearing_deg: float | None = None,
        blocked_bearings: list[float] | None = None,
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

        active_blocked: list[float] = list(blocked_bearings or [])
        if blocked_bearing_deg is not None:
            active_blocked.append(blocked_bearing_deg)

        scored: list[tuple[float, bool, tuple[float, float, str]]] = []
        for cand in candidates:
            tx, ty, _ = cand
            dist = math.hypot(tx - cx, ty - cy)
            water_r = ray_water_ratio(mm_bgr, tx, ty)
            water_pen = 140.0 * water_r
            sticky_bonus = (
                24.0
                if (prev_target is not None and math.hypot(tx - prev_target[0], ty - prev_target[1]) <= 22.0)
                else 0.0
            )
            c_deg = math.degrees(math.atan2(tx - cx, -(ty - cy)))
            in_blocked = any(abs(angle_diff_deg(c_deg, b_deg)) <= 50.0 for b_deg in active_blocked)
            block_pen = 160.0 if in_blocked else 0.0
            reachable = (not in_blocked) and (water_r < 0.45)
            scored.append((dist + water_pen + block_pen - sticky_bonus, reachable, cand))

        reachable_cands = [item for item in scored if item[1]]
        if not reachable_cands:
            return None if active_blocked else min(scored, key=lambda item: item[0])[2]
        return min(reachable_cands, key=lambda item: item[0])[2]

    def wide_dispersal_walk(
        self,
        ctrl: Any,
        touch: TouchHarness,
        frame: np.ndarray,
        mm_crop: np.ndarray,
        heading_deg: float | None,
        duration_sec: float,
        hp_history: deque[tuple[float, float]],
        hp_critical_thres: float,
        combat_handler: CombatHandler,
        stop_cb: Callable[[], bool],
        preferred_turn_deg: float | None = None,
    ) -> tuple[str, float | None, CombatState | None, np.ndarray | None]:
        """Turn toward an open corridor and walk across a wide radius while staying obstacle/combat-aware."""
        touch.stop_joystick()
        obs = assess_forward_obstacles(frame, mm_crop, heading_deg)
        if preferred_turn_deg is None:
            left_c, _, right_c = obs.clearance_scores
            turn_side = 1.0 if right_c >= left_c else -1.0
            turn_total = 125.0 * turn_side
        else:
            turn_total = preferred_turn_deg

        rem = turn_total
        cur_angle = heading_deg
        for _ in range(4):
            if stop_cb() or abs(rem) <= 14.0:
                break
            turned = touch.look_delta_deg(rem)
            if abs(turned) < 1.0:
                break
            rem -= turned
            if cur_angle is not None:
                cur_angle = wrap_180(cur_angle + turned)

        if stop_cb():
            return "STOP", cur_angle, None, None

        if obs.should_jump:
            touch.tap_roi("jump_button", hold_ms=60)

        print(f"[GatherLoop] Wide dispersal walk ({duration_sec:.1f}s, turn={turn_total:+.0f} deg)...")
        deadline = time.perf_counter() + max(0.8, duration_sec)
        last_jump_t = 0.0
        while not stop_cb() and time.perf_counter() < deadline:
            touch.set_joystick(0.0, -1.0)
            if sleep_interruptible(0.18, stop_cb):
                break
            if not ctrl.post_screencap().wait().succeeded:
                continue
            f_cur = ctrl.cached_image
            touch.sync_dimensions(f_cur.shape[1], f_cur.shape[0])
            mm_cur, _ = crop_norm_roi(f_cur, self.roi_cfg["rois"]["minimap"])

            c_state = detect_combat_state(
                f_cur,
                mm_cur,
                self.roi_cfg,
                hp_history,
                now=time.perf_counter(),
                expected_angle_deg=cur_angle,
            )
            if c_state.status == "DEAD":
                touch.stop_joystick()
                return "DEAD", cur_angle, c_state, f_cur
            if combat_handler.is_active_threat(c_state, hp_critical_thres):
                touch.stop_joystick()
                return "COMBAT", cur_angle, c_state, f_cur

            arr = detect_player_arrow(mm_cur, expected_angle_deg=cur_angle, window_deg=45.0)
            if arr is not None:
                cur_angle = arr.angle_deg
            obs_cur = assess_forward_obstacles(f_cur, mm_cur, cur_angle)
            if obs_cur.should_jump and (time.perf_counter() - last_jump_t) >= 1.4:
                touch.tap_roi("jump_button", hold_ms=60)
                last_jump_t = time.perf_counter()
            elif obs_cur.water_ahead or obs_cur.cliff_or_wall or obs_cur.center_blocked:
                step_turn = obs_cur.recommended_turn_deg or (
                    45.0 if obs_cur.clearance_scores[2] >= obs_cur.clearance_scores[0] else -45.0
                )
                turned = touch.look_delta_deg(step_turn)
                if cur_angle is not None:
                    cur_angle = wrap_180(cur_angle + turned)

        touch.stop_joystick()
        return ("STOP" if stop_cb() else "OK"), cur_angle, None, None

    def steer_cruise(
        self,
        touch: TouchHarness,
        arrow: ArrowEstimate,
        dist_px: float,
        err_deg: float,
        close_aim_until: float,
        now: float,
        stop_cb: Callable[[], bool],
    ) -> float:
        """Steer toward a target outside close-range IBVS."""
        if abs(err_deg) > 40.0 and dist_px > 5.0 and now >= close_aim_until:
            touch.set_joystick(0.0, -0.30)
            turned_deg = touch.look_delta_deg(err_deg)
            if abs(err_deg) > 75.0 and not stop_cb():
                turned_deg += touch.look_delta_deg(err_deg - turned_deg)
            time.sleep(0.08)
            touch.stop_joystick()
            return wrap_180(arrow.angle_deg + turned_deg)

        use_fine = (dist_px <= 15.0) or (abs(err_deg) <= 18.0)
        turned_deg = touch.look_delta_deg(err_deg, fine=use_fine)
        touch.set_joystick(0.0, -0.62 if dist_px <= 15.0 else -1.0)
        return wrap_180(arrow.angle_deg + turned_deg)

    def roam_step(
        self,
        touch: TouchHarness,
        arrow: ArrowEstimate | None,
        obs: ForwardObstacleAssessment | None,
        bypass_side: float,
        frames: int,
        has_target: bool,
    ) -> float | None:
        """Roam forward while dodging water/cliffs when no minimap target is locked."""
        if obs is not None and (obs.water_ahead or obs.cliff_or_wall or obs.center_blocked):
            steer = obs.recommended_turn_deg or (48.0 * bypass_side)
            turned_deg = touch.look_delta_deg(steer)
            side = 1.0 if steer >= 0 else -1.0
            touch.set_joystick(0.35 * side, -0.92)
        else:
            touch.set_joystick(0.0, -1.0)
            turned_deg = touch.look_delta_deg(26.0) if (frames % 28 == 0) else 0.0

        if frames % 10 == 1:
            print(f"[GatherLoop] roaming (arrow={'ok' if arrow else 'none'}, target={'ok' if has_target else 'none'})")
        return wrap_180(arrow.angle_deg + turned_deg) if arrow is not None else None
