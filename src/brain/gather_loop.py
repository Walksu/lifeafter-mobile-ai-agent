"""System-1 high-frequency CustomAction for 3D crop gathering, obstacle avoidance, and combat."""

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
from src.vision.combat_and_trunk import (
    CombatState,
    _has_secondary_gun_slot,
    detect_chop_ready_axe,
    detect_combat_state,
    detect_persimmon_trunk_offset,
    detect_tree_banner,
)
from src.vision.hud import estimate_hp_ratio
from src.vision.minimap import (
    angle_diff_deg,
    detect_partial_persimmons,
    detect_player_arrow,
    minimap_terrain_mad,
    ray_water_ratio,
    wrap_180,
)
from src.vision.obstacle import ForwardObstacleAssessment, assess_forward_obstacles
from src.vision.yolo_openvino import Detection, OpenVinoYoloDetector

TEMPLATES_DIR = PROJECT_ROOT / "assets" / "templates"

# Preserve _detect_tree_banner export for tests/callers while delegating to tightened detector
_detect_tree_banner = detect_tree_banner


@dataclass
class SessionState:
    exit_reason: str = ""
    stop_requested: bool = False
    gathered_count: int = 0
    consecutive_rescues: int = 0
    last_loop_fps: float = 0.0
    dialog_triage_hits: int = 0
    flee_events: int = 0
    combat_engagements: int = 0
    combat_kills: int = 0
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


class GatherLoopAction(CustomAction):
    """High-frequency System-1 loop: obstacle-aware navigation + IBVS chop + active combat."""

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
            # All candidates lie in blocked sectors or across deep water -> trigger dispersal instead
            return None if active_blocked else min(scored, key=lambda item: item[0])[2]
        return min(reachable_cands, key=lambda item: item[0])[2]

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

    def _is_active_threat(self, c_state: CombatState, hp_critical_thres: float) -> bool:
        """Return True when combat state warrants fighting or critical fleeing."""
        if c_state.status == "DEAD":
            return True
        if c_state.hp_ratio is not None and c_state.hp_ratio < hp_critical_thres:
            return True
        if c_state.status != "UNDER_ATTACK":
            return False
        reasons = set(c_state.reason.split("+")) if c_state.reason else set()
        return bool(
            reasons & {"hp_drop", "red_vignette", "close_danger_monster"}
            or c_state.monster_in_mm is not None
        )

    def _check_under_attack(
        self,
        frame: np.ndarray,
        now: float,
        hp_history: deque[tuple[float, float]],
    ) -> str | None:
        """Legacy HP-bar drop check helper preserved for quick inline checks."""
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

    def _should_stop(self, context: Context) -> bool:
        return bool(context.tasker.stopping or self.session.stop_requested)

    def _sleep_interruptible(self, context: Context, duration_sec: float, slice_sec: float = 0.15) -> bool:
        """Sleep in short slices so stop_requested / tasker.stopping exits promptly."""
        deadline = time.perf_counter() + max(0.0, duration_sec)
        while True:
            if self._should_stop(context):
                return True
            rem = deadline - time.perf_counter()
            if rem <= 0.0:
                return False
            time.sleep(min(slice_sec, rem))

    def _handle_combat(
        self,
        context: Context,
        ctrl: Any,
        touch: TouchHarness,
        initial_frame: np.ndarray,
        initial_state: CombatState,
        hp_history: deque[tuple[float, float]],
        expected_angle: float | None,
    ) -> tuple[str, float | None]:
        """Engage aggressive zombie/bear using best weapon, strafing/kiting until clear or critical HP."""
        ccfg = self.agent_cfg.get("combat", {})
        enable_active = bool(ccfg.get("enable_active_combat", True))
        hp_critical_thres = float(ccfg.get("hp_critical_flee_threshold", 0.25))
        flee_sec = float(ccfg.get("flee_duration_sec", 2.5))
        combat_max_sec = float(ccfg.get("combat_max_sec", 18.0))
        burst_taps = int(ccfg.get("combat_burst_taps", 4))
        hold_ms = int(self.agent_cfg["gather"].get("gather_hold_ms", 85))

        if (
            not enable_active
            or (initial_state.hp_ratio is not None and initial_state.hp_ratio < hp_critical_thres)
        ):
            print(
                f"[GatherLoop] Critical/escape combat trigger ({initial_state.reason}, "
                f"hp={initial_state.hp_ratio}); sprinting away!"
            )
            self.session.flee_events += 1
            touch.flee_sprint(
                self.roi_cfg["rois"].get("jump_button"),
                duration_sec=flee_sec,
                stop_cb=lambda: self._should_stop(context),
            )
            hp_history.clear()
            return "FLED", None

        self.session.combat_engagements += 1
        touch.stop_joystick()
        imwrite_unicode(PROJECT_ROOT / "logs" / "live_last_event.png", initial_frame)
        print(
            f"[GatherLoop] Entering Combat mode! reason={initial_state.reason} "
            f"weapon={initial_state.prefer_weapon} dx={initial_state.target_dx_norm}"
        )

        active_weapon = initial_state.prefer_weapon
        if active_weapon == "gun" and _has_secondary_gun_slot(initial_frame):
            touch.tap_roi("quick_gun_button", hold_ms=70)
            if self._sleep_interruptible(context, 0.14):
                return "STOP", expected_angle
        elif active_weapon == "knife":
            touch.tap_roi("quick_knife_button", hold_ms=70)
            if self._sleep_interruptible(context, 0.14):
                return "STOP", expected_angle

        t_combat0 = time.perf_counter()
        quiet_frames = 0
        saw_monster = initial_state.monster_in_mm is not None
        saw_hp_drop = "hp_drop" in (initial_state.reason.split("+") if initial_state.reason else [])
        burst_count = 0
        strafe_dir = 1.0

        while not self._should_stop(context):
            t_now = time.perf_counter()
            if (t_now - t_combat0) >= combat_max_sec:
                break

            if not ctrl.post_screencap().wait().succeeded:
                if self._sleep_interruptible(context, 0.06):
                    break
                continue

            frame = ctrl.cached_image
            touch.sync_dimensions(frame.shape[1], frame.shape[0])
            mm_crop, _ = crop_norm_roi(frame, self.roi_cfg["rois"]["minimap"])
            c_state = detect_combat_state(
                frame,
                mm_crop,
                self.roi_cfg,
                hp_history,
                now=t_now,
                expected_angle_deg=expected_angle,
            )

            if c_state.status == "DEAD":
                touch.stop_joystick()
                return "DEAD", expected_angle

            if c_state.hp_ratio is not None and c_state.hp_ratio < hp_critical_thres:
                print(f"[GatherLoop] HP critical ({c_state.hp_ratio:.2f} < {hp_critical_thres}); emergency flee!")
                self.session.flee_events += 1
                touch.flee_sprint(
                    self.roi_cfg["rois"].get("jump_button"),
                    duration_sec=flee_sec,
                    stop_cb=lambda: self._should_stop(context),
                )
                hp_history.clear()
                return "FLED", None

            if c_state.monster_in_mm is not None:
                saw_monster = True

            mh, mw = mm_crop.shape[:2]
            mm_dist = (
                math.hypot(c_state.monster_in_mm[0] - mw * 0.5, c_state.monster_in_mm[1] - mh * 0.5)
                if c_state.monster_in_mm is not None
                else 999.0
            )
            reasons = set(c_state.reason.split("+")) if c_state.reason else set()
            if "hp_drop" in reasons:
                saw_hp_drop = True
            threat_live = bool(
                (reasons & {"hp_drop", "red_vignette", "close_danger_monster"})
                or (c_state.monster_in_mm is not None and mm_dist <= 0.28 * min(mh, mw))
            )

            if not threat_live and (t_now - t_combat0) >= 1.2:
                quiet_frames += 1
                if quiet_frames >= 3:
                    touch.stop_joystick()
                    if saw_monster or saw_hp_drop:
                        self.session.combat_kills += 1
                    print(f"[GatherLoop] Combat threat cleared (kills={self.session.combat_kills}); resuming gather.")
                    hp_history.clear()
                    return "CLEARED", expected_angle
            else:
                quiet_frames = 0

            # Fine aim toward attacker using target_dx_norm or minimap danger_monster
            if c_state.target_dx_norm is not None and abs(c_state.target_dx_norm) > 0.08:
                turned = touch.aim_screen_dx(c_state.target_dx_norm)
                if expected_angle is not None:
                    expected_angle = wrap_180(expected_angle + turned)
            elif c_state.monster_in_mm is not None:
                arr = detect_player_arrow(mm_crop, expected_angle_deg=expected_angle, window_deg=45.0)
                if arr is not None:
                    mx, my = c_state.monster_in_mm
                    m_deg = math.degrees(math.atan2(mx - mw * 0.5, -(my - mh * 0.5)))
                    err = angle_diff_deg(m_deg, arr.angle_deg)
                    turned = touch.look_delta_deg(err, fine=True)
                    expected_angle = wrap_180(arr.angle_deg + turned)

            # Strafe/kite while firing/swinging
            if active_weapon == "gun":
                touch.set_joystick(0.55 * strafe_dir, 0.55)
            else:
                touch.set_joystick(0.60 * strafe_dir, -0.35)

            for _ in range(burst_taps):
                if self._should_stop(context):
                    break
                touch.tap_roi("fist_button", hold_ms=hold_ms)
                if self._sleep_interruptible(context, 0.12):
                    break
            burst_count += 1
            if burst_count % 2 == 0:
                strafe_dir *= -1.0

        touch.stop_joystick()
        hp_history.clear()
        return ("STOP" if self._should_stop(context) else "TIMEOUT"), expected_angle

    def _wide_dispersal_walk(
        self,
        context: Context,
        ctrl: Any,
        touch: TouchHarness,
        frame: np.ndarray,
        mm_crop: np.ndarray,
        heading_deg: float | None,
        duration_sec: float,
        hp_history: deque[tuple[float, float]],
        hp_critical_thres: float,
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

        # Execute turn in bounded steps
        rem = turn_total
        cur_angle = heading_deg
        for _ in range(4):
            if self._should_stop(context) or abs(rem) <= 14.0:
                break
            turned = touch.look_delta_deg(rem)
            if abs(turned) < 1.0:
                break
            rem -= turned
            if cur_angle is not None:
                cur_angle = wrap_180(cur_angle + turned)

        if self._should_stop(context):
            return "STOP", cur_angle, None, None

        if obs.should_jump:
            touch.tap_roi("jump_button", hold_ms=60)

        print(f"[GatherLoop] Wide dispersal walk ({duration_sec:.1f}s, turn={turn_total:+.0f} deg)...")
        deadline = time.perf_counter() + max(0.8, duration_sec)
        last_jump_t = 0.0
        while not self._should_stop(context) and time.perf_counter() < deadline:
            touch.set_joystick(0.0, -1.0)
            if self._sleep_interruptible(context, 0.18):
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
            if self._is_active_threat(c_state, hp_critical_thres):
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
                step_turn = obs_cur.recommended_turn_deg or (45.0 if obs_cur.clearance_scores[2] >= obs_cur.clearance_scores[0] else -45.0)
                turned = touch.look_delta_deg(step_turn)
                if cur_angle is not None:
                    cur_angle = wrap_180(cur_angle + turned)

        touch.stop_joystick()
        return ("STOP" if self._should_stop(context) else "OK"), cur_angle, None, None

    def _chop_tree_burst(
        self,
        context: Context,
        ctrl: Any,
        touch: TouchHarness,
        frame: np.ndarray,
        hp_history: deque[tuple[float, float]],
        hp_critical_thres: float,
        persimmon_only: bool,
        gather_hold_ms: int,
    ) -> tuple[str, CombatState | None, np.ndarray | None]:
        """Step close from the banner edge, then chop until banner/tree is felled."""
        gcfg = self.agent_cfg["gather"]
        # Banner often appears at ~2.5m outer range; step forward ~0.45s into true melee reach (~1m)
        touch.set_joystick(0.0, -0.55)
        if self._sleep_interruptible(context, 0.42):
            touch.stop_joystick()
            return "NOT_FELLED", None, frame
        touch.stop_joystick()
        time.sleep(0.10)
        if ctrl.post_screencap().wait().succeeded:
            frame = ctrl.cached_image

        btn_key = "axe_button" if gcfg.get("chop_use_axe_button", False) else "fist_button"
        chop_btn = self.roi_cfg["rois"][btn_key]
        taps = max(6, int(gcfg.get("chop_taps_per_burst", 6)))
        print(f"[GatherLoop] Persimmon chop! Tapping {btn_key} ({chop_btn['x']}, {chop_btn['y']}) x{taps}")
        imwrite_unicode(PROJECT_ROOT / "logs" / "live_last_event.png", frame)

        nudge_angles = [0.0, -14.0, 28.0]
        cur_frame = frame
        for attempt, nudge in enumerate(nudge_angles):
            if self._should_stop(context):
                break
            if attempt > 0:
                trunk_dx = detect_persimmon_trunk_offset(cur_frame)
                if trunk_dx is not None and abs(trunk_dx) > 0.08:
                    touch.aim_screen_dx(trunk_dx)
                elif abs(nudge) > 1.0:
                    touch.look_delta_deg(nudge, fine=True)

            for _ in range(taps):
                if self._should_stop(context):
                    break
                touch.tap_norm(chop_btn["x"], chop_btn["y"], hold_ms=gather_hold_ms)
                if self._sleep_interruptible(context, 0.35):
                    break
            if self._sleep_interruptible(context, 0.25):
                break

            if ctrl.post_screencap().wait().succeeded:
                cur_frame = ctrl.cached_image
                mm_chk, _ = crop_norm_roi(cur_frame, self.roi_cfg["rois"]["minimap"])
                c_state = detect_combat_state(
                    cur_frame,
                    mm_chk,
                    self.roi_cfg,
                    hp_history,
                    now=time.perf_counter(),
                )
                if c_state.status == "DEAD":
                    return "DEAD", c_state, cur_frame
                if self._is_active_threat(c_state, hp_critical_thres):
                    return "COMBAT", c_state, cur_frame
                iz_chk, _ = crop_norm_roi(cur_frame, self.roi_cfg["rois"]["interact_zone"])
                if not detect_tree_banner(iz_chk, persimmon_only=persimmon_only):
                    imwrite_unicode(PROJECT_ROOT / "logs" / "live_chop_after.png", cur_frame)
                    print(f"[GatherLoop] Tree felled on burst #{attempt + 1}!")
                    return "FELLED", None, cur_frame

        return "NOT_FELLED", None, cur_frame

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
        enable_obs_avoid = bool(gcfg.get("enable_obstacle_avoidance", True))
        blocked_sector_sec = float(gcfg.get("blocked_sector_sec", 25.0))
        dispersal_walk_sec = float(gcfg.get("dispersal_walk_sec", 2.8))
        hp_critical_thres = float(ccfg.get("hp_critical_flee_threshold", 0.25))

        t_start = time.perf_counter()
        last_move_t = t_start
        last_target_t = t_start
        last_dispersal_t = t_start
        last_jump_t = 0.0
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
        blocked_sectors: list[tuple[float, float]] = []
        obstacle_streak = 0
        bypass_side = 1.0
        anchor_mm: np.ndarray | None = None
        anchor_mm_t = t_start
        expected_angle: float | None = None
        hp_history: deque[tuple[float, float]] = deque()
        wiggled = False
        frames = 0
        pending_combat: tuple[CombatState, np.ndarray] | None = None

        try:
            while not self._should_stop(context):
                now = time.perf_counter()
                if (now - t_start) >= max_loop_sec:
                    self.session.exit_reason = "SESSION_SLICE_DONE"
                    context.override_next(argv.node_name, ["GatherFieldLoop"])
                    return CustomAction.RunResult(success=True)

                if pending_combat is not None:
                    c_state, frame = pending_combat
                    pending_combat = None
                    mm_crop, _ = crop_norm_roi(frame, self.roi_cfg["rois"]["minimap"])
                else:
                    if not ctrl.post_screencap().wait().succeeded:
                        time.sleep(0.08)
                        continue
                    frame = ctrl.cached_image
                    fh, fw = frame.shape[:2]
                    touch.sync_dimensions(fw, fh)
                    frames += 1
                    mm_crop, _ = crop_norm_roi(frame, self.roi_cfg["rois"]["minimap"])
                    c_state = detect_combat_state(
                        frame,
                        mm_crop,
                        self.roi_cfg,
                        hp_history,
                        now=now,
                        expected_angle_deg=expected_angle,
                    )

                # 0) Active Combat / HP-drop check (breaks gathering/walking immediately if attacked)
                if c_state.status == "DEAD":
                    self.session.exit_reason = "PLAYER_KNOCKED_DOWN"
                    context.override_next(argv.node_name, ["CheckKnownDialogs"])
                    return CustomAction.RunResult(success=True)
                if self._is_active_threat(c_state, hp_critical_thres):
                    outcome, expected_angle = self._handle_combat(
                        context, ctrl, touch, frame, c_state, hp_history, expected_angle
                    )
                    if outcome == "STOP":
                        break
                    if outcome == "DEAD":
                        self.session.exit_reason = "PLAYER_KNOCKED_DOWN"
                        context.override_next(argv.node_name, ["CheckKnownDialogs"])
                        return CustomAction.RunResult(success=True)
                    last_move_t = time.perf_counter()
                    last_target_t = last_move_t
                    anchor_mm = None
                    obstacle_streak = 0
                    continue

                # 1) Minimap terrain-ring displacement check over 0.9s window (immune to camera turns)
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
                        if self._sleep_interruptible(context, 0.35):
                            break
                        while not self._should_stop(context) and time.perf_counter() < wait_deadline:
                            if ctrl.post_screencap().wait().succeeded:
                                f_wait = ctrl.cached_image
                                mm_wait, _ = crop_norm_roi(f_wait, self.roi_cfg["rois"]["minimap"])
                                c_wait = detect_combat_state(
                                    f_wait, mm_wait, self.roi_cfg, hp_history, now=time.perf_counter()
                                )
                                if self._is_active_threat(c_wait, hp_critical_thres):
                                    pending_combat = (c_wait, f_wait)
                                    break
                                iz_now, _ = crop_norm_roi(f_wait, self.roi_cfg["rois"]["interact_zone"])
                                if not _is_gathering_in_progress(iz_now):
                                    break
                            if self._sleep_interruptible(context, 0.15):
                                break
                        last_move_t = time.perf_counter()
                        last_target_t = last_move_t
                        anchor_mm = None
                        continue

                # 2b) Check choppable tree/rock banner ('柿子树 等级') -> step into melee reach & chop
                persimmon_only = bool(gcfg.get("persimmon_only", False))
                has_tree_banner = bool(
                    gcfg.get("enable_tree_chop", True)
                    and detect_tree_banner(iz_crop, persimmon_only=persimmon_only)
                )
                if has_tree_banner:
                    chop_res, chop_combat, chop_frame = self._chop_tree_burst(
                        context, ctrl, touch, frame, hp_history, hp_critical_thres, persimmon_only, gather_hold_ms
                    )
                    if chop_res == "DEAD":
                        self.session.exit_reason = "PLAYER_KNOCKED_DOWN"
                        context.override_next(argv.node_name, ["CheckKnownDialogs"])
                        return CustomAction.RunResult(success=True)
                    if chop_res == "COMBAT" and chop_combat is not None and chop_frame is not None:
                        pending_combat = (chop_combat, chop_frame)
                        continue
                    if chop_res == "FELLED":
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
                    obstacle_streak = 0
                    anchor_mm = None
                    continue

                # 3) Minimap arrow (temporal +-45 deg window) + blocked sector memory + obstacle assessment
                blocked_sectors = [(b, exp) for b, exp in blocked_sectors if exp > now]
                arrow = detect_player_arrow(mm_crop, expected_angle_deg=expected_angle, window_deg=45.0)
                active_prev = prev_target_xy if (now - prev_target_t) <= 1.2 else None
                target = self._find_nearest_target(
                    mm_crop,
                    prev_target=active_prev,
                    blocked_bearings=[b for b, _ in blocked_sectors],
                )

                # If our close target (<=15px) just slid under the player arrow, don't let another far tree trigger a U-turn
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

                heading_now = arrow.angle_deg if arrow is not None else expected_angle
                obs: ForwardObstacleAssessment | None = (
                    assess_forward_obstacles(frame, mm_crop, heading_now) if enable_obs_avoid else None
                )

                if obs is not None and obs.should_jump and (now - last_jump_t) >= 1.4:
                    touch.tap_roi("jump_button", hold_ms=60)
                    last_jump_t = now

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

                    if dist_px <= 15.0 and abs(err_deg) <= 25.0:
                        last_close_t = now

                    if dist_px <= 14.0:
                        if close_engage_start <= 0.0:
                            close_engage_start = now
                        elif (now - close_engage_start) >= 8.5:
                            print(
                                f"[GatherLoop] Close-range target unharvestable after 8.5s; blocking bearing {target_deg:+.0f}° and dispersing."
                            )
                            blocked_sectors.append((target_deg, now + blocked_sector_sec))
                            disp_res, expected_angle, disp_c, disp_f = self._wide_dispersal_walk(
                                context,
                                ctrl,
                                touch,
                                frame,
                                mm_crop,
                                arrow.angle_deg,
                                dispersal_walk_sec,
                                hp_history,
                                hp_critical_thres,
                                preferred_turn_deg=125.0 * bypass_side,
                            )
                            bypass_side *= -1.0
                            close_engage_start = 0.0
                            last_close_t = 0.0
                            prev_target_xy = None
                            prev_target_dist = 999.0
                            blind_commit_start = 0.0
                            progress_anchor_dist = 999.0
                            progress_anchor_t = time.perf_counter()
                            last_dispersal_t = progress_anchor_t
                            last_move_t = progress_anchor_t
                            anchor_mm = None
                            if disp_res == "STOP":
                                break
                            if disp_res == "DEAD":
                                self.session.exit_reason = "PLAYER_KNOCKED_DOWN"
                                context.override_next(argv.node_name, ["CheckKnownDialogs"])
                                return CustomAction.RunResult(success=True)
                            if disp_res == "COMBAT" and disp_c is not None and disp_f is not None:
                                pending_combat = (disp_c, disp_f)
                            continue
                    else:
                        close_engage_start = 0.0

                    # Progress watchdog + proactive obstacle bypass for cruise range (> 14px)
                    if dist_px > 14.0:
                        if dist_px <= progress_anchor_dist - 2.5 or (now - progress_anchor_t) > 10.0:
                            progress_anchor_dist = dist_px
                            progress_anchor_t = now
                        stalled = (now - progress_anchor_t) >= 4.5

                        approaching_clear_tree = (dist_px <= 20.0) and (abs(err_deg) <= 35.0)
                        obs_blocking = obs is not None and (
                            obs.water_ahead
                            or (obs.cliff_or_wall and not approaching_clear_tree)
                            or ((not approaching_clear_tree) and obs.center_blocked and obs.clearance_scores[1] < 0.42)
                        )
                        if obs_blocking:
                            obstacle_streak += 1
                        else:
                            obstacle_streak = 0

                        if stalled or obstacle_streak >= 6:
                            print(
                                f"[GatherLoop] Obstacle/stall on bearing {target_deg:+.0f}° "
                                f"(dist={dist_px:.0f}px, streak={obstacle_streak}); marking blocked for {blocked_sector_sec:.0f}s."
                            )
                            blocked_sectors.append((target_deg, now + blocked_sector_sec))
                            turn_hint = obs.recommended_turn_deg if (obs and abs(obs.recommended_turn_deg) >= 20.0) else (105.0 * bypass_side)
                            bypass_side *= -1.0
                            disp_res, expected_angle, disp_c, disp_f = self._wide_dispersal_walk(
                                context,
                                ctrl,
                                touch,
                                frame,
                                mm_crop,
                                arrow.angle_deg,
                                dispersal_walk_sec if len(blocked_sectors) >= 2 else min(1.8, dispersal_walk_sec),
                                hp_history,
                                hp_critical_thres,
                                preferred_turn_deg=turn_hint,
                            )
                            obstacle_streak = 0
                            prev_target_xy = None
                            prev_target_dist = 999.0
                            progress_anchor_dist = 999.0
                            progress_anchor_t = time.perf_counter()
                            last_dispersal_t = progress_anchor_t
                            last_move_t = progress_anchor_t
                            anchor_mm = None
                            if disp_res == "STOP":
                                break
                            if disp_res == "DEAD":
                                self.session.exit_reason = "PLAYER_KNOCKED_DOWN"
                                context.override_next(argv.node_name, ["CheckKnownDialogs"])
                                return CustomAction.RunResult(success=True)
                            if disp_res == "COMBAT" and disp_c is not None and disp_f is not None:
                                pending_combat = (disp_c, disp_f)
                            continue

                        if obs_blocking and obs is not None:
                            steer_deg = obs.recommended_turn_deg or (40.0 * bypass_side)
                            side = 1.0 if steer_deg >= 0 else -1.0
                            turned = touch.look_delta_deg(steer_deg, fine=abs(steer_deg) < 16.0)
                            expected_angle = wrap_180(arrow.angle_deg + turned)
                            touch.set_joystick(0.38 * side, -0.90)
                            if frames % 4 == 1:
                                print(
                                    f"[GatherLoop] Proactive obstacle steer {steer_deg:+.0f}° "
                                    f"(water={obs.water_ahead}, wall={obs.cliff_or_wall}, clr={obs.clearance_scores})"
                                )
                            self.session.last_loop_fps = frames / max(time.perf_counter() - t_start, 1e-3)
                            continue
                    else:
                        progress_anchor_dist = 999.0
                        progress_anchor_t = now
                        obstacle_streak = 0

                    if frames % 4 == 1:
                        print(
                            f"[GatherLoop] tracking {cls_name} dist={dist_px:.0f}px "
                            f"arrow={arrow.angle_deg:+.0f}° target={target_deg:+.0f}° err={err_deg:+.0f}°"
                        )

                    # Close-range IBVS trunk lock + fine aiming (dist <= 14px)
                    if dist_px <= 14.0:
                        if obs is not None and obs.water_ahead and ray_water_ratio(mm_crop, tx, ty) >= 0.45:
                            blocked_sectors.append((target_deg, now + blocked_sector_sec))
                            touch.stop_joystick()
                            turned = touch.look_delta_deg(obs.recommended_turn_deg or 90.0)
                            expected_angle = wrap_180(arrow.angle_deg + turned)
                            continue

                        if abs(err_deg) > 22.0:
                            # Align heading first before walking closer so we never brush past the tree
                            touch.stop_joystick()
                            turned_deg = touch.look_delta_deg(err_deg)
                            if abs(err_deg) > 75.0 and not self._should_stop(context):
                                turned_deg += touch.look_delta_deg(err_deg - turned_deg)
                            expected_angle = wrap_180(arrow.angle_deg + turned_deg)
                        elif abs(err_deg) > 12.0:
                            turned_deg = touch.look_delta_deg(err_deg, fine=True)
                            expected_angle = wrap_180(arrow.angle_deg + turned_deg)
                            touch.set_joystick(0.0, -0.22)
                        else:
                            trunk_dx = detect_persimmon_trunk_offset(frame)
                            if trunk_dx is not None and abs(trunk_dx) <= 0.28:
                                if abs(trunk_dx) > 0.08:
                                    turned_deg = touch.aim_screen_dx(trunk_dx)
                                    expected_angle = wrap_180(arrow.angle_deg + turned_deg)
                                else:
                                    expected_angle = arrow.angle_deg
                                if dist_px <= 6.5 and abs(trunk_dx) <= 0.22:
                                    touch.set_joystick(0.0, -0.42)
                                elif abs(trunk_dx) <= 0.25:
                                    touch.set_joystick(0.0, -0.58)
                                else:
                                    touch.set_joystick(0.0, -0.25)
                            else:
                                turned_deg = touch.look_delta_deg(err_deg, fine=True)
                                expected_angle = wrap_180(arrow.angle_deg + turned_deg)
                                if dist_px <= 6.5 and now >= close_cooldown_until:
                                    close_aim_until = now + 1.2
                                    close_cooldown_until = now + 2.6
                                if now < close_aim_until:
                                    touch.stop_joystick()
                                    sweep_turn = touch.look_delta_deg(16.0 * close_sweep_dir, fine=True)
                                    expected_angle = wrap_180(expected_angle + sweep_turn)
                                    if frames % 3 == 0:
                                        close_sweep_dir *= -1.0
                                    if self._sleep_interruptible(context, 0.06):
                                        break
                                else:
                                    touch.set_joystick(0.0, -0.45 if dist_px <= 6.5 else -0.60)
                    elif abs(err_deg) > 40.0 and dist_px > 5.0 and now >= close_aim_until:
                        touch.set_joystick(0.0, -0.30)
                        turned_deg = touch.look_delta_deg(err_deg)
                        if abs(err_deg) > 75.0 and not self._should_stop(context):
                            turned_deg += touch.look_delta_deg(err_deg - turned_deg)
                        time.sleep(0.08)
                        touch.stop_joystick()
                        expected_angle = wrap_180(arrow.angle_deg + turned_deg)
                    else:
                        use_fine = (dist_px <= 15.0) or (abs(err_deg) <= 18.0)
                        turned_deg = touch.look_delta_deg(err_deg, fine=use_fine)
                        expected_angle = wrap_180(arrow.angle_deg + turned_deg)
                        touch.set_joystick(0.0, -0.62 if dist_px <= 15.0 else -1.0)

                elif (now - last_close_t) <= 2.5:
                    trunk_dx = detect_persimmon_trunk_offset(frame)
                    if trunk_dx is not None and abs(trunk_dx) <= 0.28:
                        turned_deg = touch.aim_screen_dx(trunk_dx) if abs(trunk_dx) > 0.08 else 0.0
                        touch.set_joystick(0.0, -0.50 if abs(trunk_dx) <= 0.22 else -0.22)
                    elif (now - last_close_t) <= 1.25:
                        touch.set_joystick(0.0, -0.52)
                        turned_deg = 0.0
                    else:
                        touch.stop_joystick()
                        turned_deg = touch.look_delta_deg(18.0 * close_sweep_dir, fine=True)
                        if frames % 3 == 0:
                            close_sweep_dir *= -1.0
                    if arrow is not None:
                        expected_angle = wrap_180(arrow.angle_deg + turned_deg)
                    if frames % 5 == 1:
                        print("[GatherLoop] close-range IBVS commit/sweep for persimmon trunk...")

                else:
                    close_engage_start = 0.0
                    progress_anchor_dist = 999.0
                    progress_anchor_t = now
                    obstacle_streak = 0

                    if obs is not None and (obs.water_ahead or obs.cliff_or_wall or obs.center_blocked):
                        steer = obs.recommended_turn_deg or (48.0 * bypass_side)
                        turned_deg = touch.look_delta_deg(steer)
                        side = 1.0 if steer >= 0 else -1.0
                        touch.set_joystick(0.35 * side, -0.92)
                    else:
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

                    # Wide dispersal walk if no unblocked target found for ~6.5s before hard timeout
                    if (now - last_target_t) >= min(6.5, no_target_sec * 0.5) and (now - last_dispersal_t) >= 7.0:
                        disp_res, expected_angle, disp_c, disp_f = self._wide_dispersal_walk(
                            context,
                            ctrl,
                            touch,
                            frame,
                            mm_crop,
                            heading_now,
                            dispersal_walk_sec,
                            hp_history,
                            hp_critical_thres,
                        )
                        last_dispersal_t = time.perf_counter()
                        last_move_t = last_dispersal_t
                        anchor_mm = None
                        if disp_res == "STOP":
                            break
                        if disp_res == "DEAD":
                            self.session.exit_reason = "PLAYER_KNOCKED_DOWN"
                            context.override_next(argv.node_name, ["CheckKnownDialogs"])
                            return CustomAction.RunResult(success=True)
                        if disp_res == "COMBAT" and disp_c is not None and disp_f is not None:
                            pending_combat = (disp_c, disp_f)
                        continue

                    if (now - last_target_t) >= no_target_sec:
                        self.session.exit_reason = "NO_TARGET_TIMEOUT"
                        context.override_next(argv.node_name, ["CheckKnownDialogs"])
                        return CustomAction.RunResult(success=True)

                # 4) Stuck watchdog based on real minimap terrain movement
                stuck_elapsed = now - last_move_t
                if stuck_elapsed >= min(stuck_warn_sec, 2.4) and not wiggled:
                    wiggled = True
                    touch.tap_roi("jump_button", hold_ms=70)
                    touch.set_joystick(0.75, -0.65)
                    if self._sleep_interruptible(context, 0.35):
                        break
                elif stuck_elapsed >= stuck_rescue_sec:
                    self.session.exit_reason = "STUCK_OBSTACLE"
                    context.override_next(argv.node_name, ["CheckKnownDialogs"])
                    return CustomAction.RunResult(success=True)

                self.session.last_loop_fps = frames / max(time.perf_counter() - t_start, 1e-3)
            if self._should_stop(context):
                self.session.exit_reason = "USER_STOP"
                context.override_next(argv.node_name, ["StopGatherSafely"])
                return CustomAction.RunResult(success=True)
        finally:
            touch.release_all()

        return CustomAction.RunResult(success=False)
