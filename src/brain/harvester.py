"""Close-range IBVS aiming, crop picking, and persimmon tree chopping for System-1."""

from __future__ import annotations

import time
from collections import deque
from functools import lru_cache
from typing import Any, Callable

import cv2
import numpy as np

from src.brain.combat import CombatHandler, sleep_interruptible
from src.common.config import crop_norm_roi
from src.common.io_utils import PROJECT_ROOT, imread_unicode, imwrite_unicode
from src.control.touch_harness import TouchHarness
from src.vision.combat_and_trunk import (
    CombatState,
    detect_chop_ready_axe,
    detect_combat_state,
    detect_persimmon_trunk_offset,
    detect_tree_banner,
)
from src.vision.minimap import ArrowEstimate, wrap_180
from src.vision.yolo_openvino import OpenVinoYoloDetector

TEMPLATES_DIR = PROJECT_ROOT / "assets" / "templates"


@lru_cache(maxsize=6)
def _load_gray_template(name: str) -> np.ndarray | None:
    path = TEMPLATES_DIR / name
    if not path.exists():
        return None
    return imread_unicode(path, flags=cv2.IMREAD_GRAYSCALE)


def _detect_gather_button(iz_bgr: np.ndarray) -> tuple[float, float] | None:
    """Detect the '采集' button using box + tight text template matching."""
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


class Harvester:
    """Executes close-range IBVS trunk alignment, pick-crop gathering, and tree chopping."""

    def __init__(
        self,
        roi_cfg: dict[str, Any],
        agent_cfg: dict[str, Any],
        session: Any,
        interact_yolo: OpenVinoYoloDetector | None = None,
    ):
        self.roi_cfg = roi_cfg
        self.agent_cfg = agent_cfg
        self.session = session
        self.interact_yolo = interact_yolo
        self.close_aim_until = 0.0
        self.close_cooldown_until = 0.0
        self.close_sweep_dir = 1.0

    def find_interact_tap(self, iz_bgr: np.ndarray) -> tuple[float, float] | None:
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

    def pick_crop_and_wait(
        self,
        ctrl: Any,
        touch: TouchHarness,
        frame: np.ndarray,
        tap_xy: tuple[float, float],
        hp_history: deque[tuple[float, float]],
        hp_critical_thres: float,
        combat_handler: CombatHandler,
        stop_cb: Callable[[], bool],
    ) -> tuple[str, CombatState | None, np.ndarray | None]:
        gcfg = self.agent_cfg["gather"]
        touch.stop_joystick()
        time.sleep(0.10)
        print(f"[GatherLoop] Pick button detected at ({tap_xy[0]:.3f}, {tap_xy[1]:.3f}), tapping...")
        if gcfg.get("save_debug_screenshots", False):
            imwrite_unicode(PROJECT_ROOT / "logs" / "live_last_event.png", frame)
        touch.tap_norm(tap_xy[0], tap_xy[1], hold_ms=int(gcfg.get("gather_hold_ms", 85)))
        self.session.gathered_count += 1
        self.session.consecutive_rescues = 0

        wait_deadline = time.perf_counter() + float(gcfg.get("post_gather_wait_sec", 2.8))
        if sleep_interruptible(0.35, stop_cb):
            return "STOP", None, None
        while not stop_cb() and time.perf_counter() < wait_deadline:
            if ctrl.post_screencap().wait().succeeded:
                f_wait = ctrl.cached_image
                mm_wait, _ = crop_norm_roi(f_wait, self.roi_cfg["rois"]["minimap"])
                c_wait = detect_combat_state(
                    f_wait, mm_wait, self.roi_cfg, hp_history, now=time.perf_counter()
                )
                if combat_handler.is_active_threat(c_wait, hp_critical_thres):
                    return "COMBAT", c_wait, f_wait
                iz_now, _ = crop_norm_roi(f_wait, self.roi_cfg["rois"]["interact_zone"])
                if not _is_gathering_in_progress(iz_now):
                    break
            if sleep_interruptible(0.15, stop_cb):
                return "STOP", None, None
        return "DONE", None, None

    def chop_tree_burst(
        self,
        ctrl: Any,
        touch: TouchHarness,
        frame: np.ndarray,
        hp_history: deque[tuple[float, float]],
        hp_critical_thres: float,
        persimmon_only: bool,
        gather_hold_ms: int,
        combat_handler: CombatHandler,
        stop_cb: Callable[[], bool],
    ) -> tuple[str, CombatState | None, np.ndarray | None]:
        """Step close until axe highlights (or melee step completes), then chop until banner clears."""
        gcfg = self.agent_cfg["gather"]
        cur_frame = frame

        # Banner often appears at ~2.5m outer range; step forward in slices until axe icon highlights or 0.42s elapses
        if not detect_chop_ready_axe(cur_frame):
            touch.set_joystick(0.0, -0.55)
            for _ in range(3):
                if sleep_interruptible(0.14, stop_cb):
                    touch.stop_joystick()
                    return "NOT_FELLED", None, cur_frame
                if ctrl.post_screencap().wait().succeeded:
                    cur_frame = ctrl.cached_image
                    if detect_chop_ready_axe(cur_frame):
                        break

        touch.stop_joystick()
        time.sleep(0.10)
        if ctrl.post_screencap().wait().succeeded:
            cur_frame = ctrl.cached_image

        btn_key = "axe_button" if gcfg.get("chop_use_axe_button", False) else "fist_button"
        chop_btn = self.roi_cfg["rois"][btn_key]
        taps = max(6, int(gcfg.get("chop_taps_per_burst", 6)))
        print(f"[GatherLoop] Persimmon chop! Tapping {btn_key} ({chop_btn['x']}, {chop_btn['y']}) x{taps}")
        if gcfg.get("save_debug_screenshots", False):
            imwrite_unicode(PROJECT_ROOT / "logs" / "live_last_event.png", cur_frame)

        nudge_angles = [0.0, -14.0, 28.0]
        for attempt, nudge in enumerate(nudge_angles):
            if stop_cb():
                break
            if attempt > 0:
                trunk_dx = detect_persimmon_trunk_offset(cur_frame)
                if trunk_dx is not None and abs(trunk_dx) > 0.08:
                    touch.aim_screen_dx(trunk_dx)
                elif abs(nudge) > 1.0:
                    touch.look_delta_deg(nudge, fine=True)

            for _ in range(taps):
                if stop_cb():
                    break
                touch.tap_norm(chop_btn["x"], chop_btn["y"], hold_ms=gather_hold_ms)
                if sleep_interruptible(0.35, stop_cb):
                    break
            if sleep_interruptible(0.25, stop_cb):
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
                if combat_handler.is_active_threat(c_state, hp_critical_thres):
                    return "COMBAT", c_state, cur_frame
                iz_chk, _ = crop_norm_roi(cur_frame, self.roi_cfg["rois"]["interact_zone"])
                if not detect_tree_banner(iz_chk, persimmon_only=persimmon_only):
                    print(f"[GatherLoop] Tree felled on burst #{attempt + 1}!")
                    return "FELLED", None, cur_frame

        return "NOT_FELLED", None, cur_frame

    def aim_close_range(
        self,
        touch: TouchHarness,
        frame: np.ndarray,
        arrow: ArrowEstimate,
        dist_px: float,
        err_deg: float,
        now: float,
        frames: int,
        stop_cb: Callable[[], bool],
    ) -> float:
        """Close-range (dist <= 14px) alignment and IBVS trunk lock."""
        if abs(err_deg) > 22.0:
            touch.stop_joystick()
            turned_deg = touch.look_delta_deg(err_deg)
            if abs(err_deg) > 75.0 and not stop_cb():
                turned_deg += touch.look_delta_deg(err_deg - turned_deg)
            return wrap_180(arrow.angle_deg + turned_deg)

        if abs(err_deg) > 12.0:
            turned_deg = touch.look_delta_deg(err_deg, fine=True)
            touch.set_joystick(0.0, -0.22)
            return wrap_180(arrow.angle_deg + turned_deg)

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
            return expected_angle

        turned_deg = touch.look_delta_deg(err_deg, fine=True)
        expected_angle = wrap_180(arrow.angle_deg + turned_deg)
        if dist_px <= 6.5 and now >= self.close_cooldown_until:
            self.close_aim_until = now + 1.2
            self.close_cooldown_until = now + 2.6
        if now < self.close_aim_until:
            touch.stop_joystick()
            sweep_turn = touch.look_delta_deg(16.0 * self.close_sweep_dir, fine=True)
            expected_angle = wrap_180(expected_angle + sweep_turn)
            if frames % 3 == 0:
                self.close_sweep_dir *= -1.0
            sleep_interruptible(0.06, stop_cb)
        else:
            touch.set_joystick(0.0, -0.45 if dist_px <= 6.5 else -0.60)
        return expected_angle

    def blind_commit_or_sweep(
        self,
        touch: TouchHarness,
        frame: np.ndarray,
        arrow: ArrowEstimate | None,
        expected_angle: float | None,
        last_close_t: float,
        now: float,
        frames: int,
    ) -> float | None:
        """Finish final step-in or sweep horizontally when close target slides under minimap arrow."""
        trunk_dx = detect_persimmon_trunk_offset(frame)
        if trunk_dx is not None and abs(trunk_dx) <= 0.28:
            turned_deg = touch.aim_screen_dx(trunk_dx) if abs(trunk_dx) > 0.08 else 0.0
            touch.set_joystick(0.0, -0.50 if abs(trunk_dx) <= 0.22 else -0.22)
        elif (now - last_close_t) <= 1.25:
            touch.set_joystick(0.0, -0.52)
            turned_deg = 0.0
        else:
            touch.stop_joystick()
            turned_deg = touch.look_delta_deg(18.0 * self.close_sweep_dir, fine=True)
            if frames % 3 == 0:
                self.close_sweep_dir *= -1.0
        if arrow is not None:
            expected_angle = wrap_180(arrow.angle_deg + turned_deg)
        if frames % 5 == 1:
            print("[GatherLoop] close-range IBVS commit/sweep for persimmon trunk...")
        return expected_angle
