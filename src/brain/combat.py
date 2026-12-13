"""Combat engagement, threat classification, and critical-HP emergency flee for System-1."""

from __future__ import annotations

import math
import time
from collections import deque
from typing import Any, Callable

import numpy as np

from src.common.config import crop_norm_roi
from src.common.io_utils import PROJECT_ROOT, imwrite_unicode
from src.control.touch_harness import TouchHarness
from src.vision.combat_and_trunk import (
    CombatState,
    detect_combat_state,
    has_secondary_gun_slot,
)
from src.vision.minimap import angle_diff_deg, detect_player_arrow, wrap_180


def sleep_interruptible(
    duration_sec: float,
    stop_cb: Callable[[], bool] | None = None,
    slice_sec: float = 0.15,
) -> bool:
    """Sleep in short slices so stop_requested / tasker.stopping exits promptly."""
    deadline = time.perf_counter() + max(0.0, duration_sec)
    while True:
        if stop_cb and stop_cb():
            return True
        rem = deadline - time.perf_counter()
        if rem <= 0.0:
            return False
        time.sleep(min(slice_sec, rem))


class CombatHandler:
    """Handles active threat classification, weapon engagement/kiting, and critical HP flee."""

    def __init__(
        self,
        roi_cfg: dict[str, Any],
        agent_cfg: dict[str, Any],
        session: Any,
    ):
        self.roi_cfg = roi_cfg
        self.agent_cfg = agent_cfg
        self.session = session

    def is_active_threat(self, c_state: CombatState, hp_critical_thres: float) -> bool:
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

    def handle_combat(
        self,
        ctrl: Any,
        touch: TouchHarness,
        initial_frame: np.ndarray,
        initial_state: CombatState,
        hp_history: deque[tuple[float, float]],
        expected_angle: float | None,
        stop_cb: Callable[[], bool],
        log_image_cb: Callable[[Any, np.ndarray], None] | None = None,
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
                stop_cb=stop_cb,
            )
            hp_history.clear()
            return "FLED", None

        self.session.combat_engagements += 1
        touch.stop_joystick()
        writer = log_image_cb or imwrite_unicode
        if self.agent_cfg.get("gather", {}).get("save_debug_screenshots", False):
            writer(PROJECT_ROOT / "logs" / "live_last_event.png", initial_frame)
        print(
            f"[GatherLoop] Entering Combat mode! reason={initial_state.reason} "
            f"weapon={initial_state.prefer_weapon} dx={initial_state.target_dx_norm}"
        )

        active_weapon = initial_state.prefer_weapon
        if active_weapon == "gun" and has_secondary_gun_slot(initial_frame):
            touch.tap_roi("quick_gun_button", hold_ms=70)
            if sleep_interruptible(0.14, stop_cb):
                return "STOP", expected_angle
        elif active_weapon == "knife":
            touch.tap_roi("quick_knife_button", hold_ms=70)
            if sleep_interruptible(0.14, stop_cb):
                return "STOP", expected_angle

        t_combat0 = time.perf_counter()
        quiet_frames = 0
        saw_monster = initial_state.monster_in_mm is not None
        saw_hp_drop = "hp_drop" in (initial_state.reason.split("+") if initial_state.reason else [])
        burst_count = 0
        strafe_dir = 1.0

        while not stop_cb():
            t_now = time.perf_counter()
            if (t_now - t_combat0) >= combat_max_sec:
                break

            if not ctrl.post_screencap().wait().succeeded:
                if sleep_interruptible(0.06, stop_cb):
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
                    stop_cb=stop_cb,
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

            if active_weapon == "gun":
                touch.set_joystick(0.55 * strafe_dir, 0.55)
            else:
                touch.set_joystick(0.60 * strafe_dir, -0.35)

            for _ in range(burst_taps):
                if stop_cb():
                    break
                touch.tap_roi("fist_button", hold_ms=hold_ms)
                if sleep_interruptible(0.12, stop_cb):
                    break
            burst_count += 1
            if burst_count % 2 == 0:
                strafe_dir *= -1.0

        touch.stop_joystick()
        hp_history.clear()
        return ("STOP" if stop_cb() else "TIMEOUT"), expected_angle
