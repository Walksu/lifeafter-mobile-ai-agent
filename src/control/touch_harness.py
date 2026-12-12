"""Safe multi-touch harness for MaaFramework AdbController (Maatouch)."""

from __future__ import annotations

import random
import time
from typing import Any, Callable

from maa.controller import Controller


class TouchHarness:
    """Manages isolated contact slots: contact=0 (left joystick), contact=1 (camera/taps)."""

    def __init__(self, controller: Controller, roi_cfg: dict[str, Any], dev_cfg: dict[str, Any]):
        self.ctrl = controller
        self.rois = roi_cfg.get("rois", {})
        self.joy = self.rois["joystick"]
        self.cam = self.rois["camera_swipe"]
        self.calib = dev_cfg["camera_calibration"]
        self.damping = dev_cfg["control_damping"]

        self._w = 1600
        self._h = 720
        self._joy_active = False

    def sync_dimensions(self, width: int, height: int) -> None:
        self._w = width
        self._h = height

    @staticmethod
    def _jitter(val: int, px: int = 3) -> int:
        return val + random.randint(-px, px)

    def _norm_to_px(self, xn: float, yn: float) -> tuple[int, int]:
        x = max(0, min(self._w - 1, int(round(xn * self._w))))
        y = max(0, min(self._h - 1, int(round(yn * self._h))))
        return x, y

    def set_joystick(self, dx_norm: float, dy_norm: float) -> None:
        """Drive floating left joystick using 3-stage origin lock (dx/dy in [-1, 1])."""
        cx, cy = self._norm_to_px(self.joy["cx"], self.joy["cy"])
        rx = self.joy["push_radius_x"] * self._w
        ry = self.joy["push_radius_y"] * self._h
        tx = max(8, min(self._w - 8, int(round(cx + dx_norm * rx)) + random.randint(-2, 2)))
        ty = max(8, min(self._h - 8, int(round(cy + dy_norm * ry)) + random.randint(-2, 2)))

        if not self._joy_active:
            self.ctrl.post_touch_down(self._jitter(cx, 2), self._jitter(cy, 2), contact=0).wait()
            time.sleep(self.damping["joystick_origin_hold_ms"] / 1000.0)
            self._joy_active = True

        self.ctrl.post_touch_move(tx, ty, contact=0).wait()

    def stop_joystick(self) -> None:
        if self._joy_active:
            self.ctrl.post_touch_up(contact=0).wait()
            self._joy_active = False

    def look_delta_deg(self, delta_deg: float, fine: bool = False) -> float:
        """Apply damped horizontal camera turn (contact=1). Returns estimated degrees turned."""
        deadzone = float(
            self.damping.get("fine_deadzone_deg", 4.0) if fine else self.damping["deadzone_deg"]
        )
        if abs(delta_deg) <= deadzone:
            return 0.0

        px_per_deg = float(self.calib["px_per_deg"])
        p_gain = float(self.damping.get("fine_p_gain", 0.65) if fine else self.damping["p_gain"])
        min_step = int(
            self.damping.get("fine_min_swipe_px", 16) if fine else self.damping.get("min_swipe_px", 45)
        )
        max_step = int(self.damping["max_swipe_px_per_step"])

        raw_px = delta_deg * px_per_deg * p_gain
        mag = max(min_step, min(max_step, int(round(abs(raw_px)))))
        dx = mag if delta_deg > 0 else -mag

        cx, cy = self._norm_to_px(self.cam["cx"], self.cam["cy"])
        cx = self._jitter(cx, 6)
        cy = self._jitter(cy, 6)
        steps = max(4 if fine else 6, min(10, abs(dx) // 8 if fine else abs(dx) // 10))

        self.ctrl.post_touch_down(cx, cy, contact=1).wait()
        try:
            for i in range(1, steps + 1):
                nx = max(10, min(self._w - 10, cx + int(round(dx * (i / steps)))))
                self.ctrl.post_touch_move(nx, cy, contact=1).wait()
                time.sleep(0.012)
        finally:
            self.ctrl.post_touch_up(contact=1).wait()

        settle_ms = float(self.damping.get("fine_post_turn_settle_ms", 35) if fine else self.damping["post_turn_settle_ms"])
        time.sleep(settle_ms / 1000.0)
        return float(dx / px_per_deg)

    def fine_look_delta_deg(self, delta_deg: float) -> float:
        """Close-range small-angle horizontal turn using the fine deadzone (~4 deg)."""
        return self.look_delta_deg(delta_deg, fine=True)

    def aim_screen_dx(self, dx_norm: float, half_fov_deg: float = 36.0) -> float:
        """IBVS fine horizontal aim from normalized screen offset dx_norm in [-1.0, 1.0]."""
        clamped = max(-1.0, min(1.0, float(dx_norm)))
        return self.look_delta_deg(clamped * half_fov_deg, fine=True)

    def tap_roi(self, roi_name: str, hold_ms: int = 55) -> bool:
        """Tap a named point ROI from game_roi.yaml if present."""
        roi = self.rois.get(roi_name)
        if not roi or "x" not in roi or "y" not in roi:
            return False
        self.tap_norm(float(roi["x"]), float(roi["y"]), hold_ms=hold_ms)
        return True

    def flee_sprint(
        self,
        jump_roi: dict[str, float] | None = None,
        duration_sec: float = 2.5,
        stop_cb: Callable[[], bool] | None = None,
    ) -> None:
        """Emergency ~165-deg turn + jump + sprint to break enemy/animal aggro."""
        self.stop_joystick()
        if stop_cb and stop_cb():
            return
        time.sleep(0.05)
        for _ in range(3):
            if stop_cb and stop_cb():
                return
            self.look_delta_deg(85.0)
            time.sleep(0.04)
        j_roi = jump_roi or self.rois.get("jump_button")
        if j_roi and not (stop_cb and stop_cb()):
            self.tap_norm(j_roi["x"], j_roi["y"], hold_ms=60)
        self.set_joystick(0.0, -1.0)
        deadline = time.perf_counter() + max(0.5, duration_sec)
        while time.perf_counter() < deadline:
            if stop_cb and stop_cb():
                break
            time.sleep(min(0.15, max(0.01, deadline - time.perf_counter())))
        self.stop_joystick()

    def tap_norm(self, xn: float, yn: float, hold_ms: int = 55) -> None:
        """Tap normalized coordinate on contact=1."""
        x, y = self._norm_to_px(xn, yn)
        x, y = self._jitter(x, 4), self._jitter(y, 4)
        self.ctrl.post_touch_down(x, y, contact=1).wait()
        try:
            time.sleep(max(20, hold_ms) / 1000.0)
        finally:
            self.ctrl.post_touch_up(contact=1).wait()

    def swipe_norm(self, x1: float, y1: float, x2: float, y2: float, duration_ms: int = 240) -> None:
        """Swipe between normalized coordinates on contact=1."""
        px1, py1 = self._norm_to_px(x1, y1)
        px2, py2 = self._norm_to_px(x2, y2)
        self.ctrl.post_swipe(px1, py1, px2, py2, duration_ms, contact=1).wait()

    def release_all(self) -> None:
        """Force-release both fingers so character never gets stuck running."""
        for contact in (0, 1):
            try:
                self.ctrl.post_touch_up(contact=contact).wait()
            except Exception:
                pass
        self._joy_active = False
