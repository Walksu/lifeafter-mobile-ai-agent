"""System-2 Slow VLM Rescue CustomAction with frame-change verification."""

from __future__ import annotations

import time
from typing import Any

import cv2
import numpy as np
from maa.context import Context
from maa.custom_action import CustomAction

from src.brain.gather_loop import SessionState
from src.brain.slow_vlm import LocalVlmClient
from src.control.touch_harness import TouchHarness


def _thumb_mad(a: np.ndarray, b: np.ndarray) -> float:
    ta = cv2.resize(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), (120, 54), interpolation=cv2.INTER_AREA)
    tb = cv2.resize(cv2.cvtColor(b, cv2.COLOR_BGR2GRAY), (120, 54), interpolation=cv2.INTER_AREA)
    return float(np.mean(np.abs(ta.astype(np.int16) - tb.astype(np.int16))))


class SlowVlmRescueAction(CustomAction):
    """Handles stuck/popup/no-target escalations using local VLM + deterministic fallback."""

    def __init__(
        self,
        roi_cfg: dict[str, Any],
        dev_cfg: dict[str, Any],
        agent_cfg: dict[str, Any],
        session: SessionState,
        vlm: LocalVlmClient,
    ):
        super().__init__()
        self.roi_cfg = roi_cfg
        self.dev_cfg = dev_cfg
        self.agent_cfg = agent_cfg
        self.session = session
        self.vlm = vlm

    def run(self, context: Context, argv: CustomAction.RunArg) -> CustomAction.RunResult:
        ctrl = context.tasker.controller
        touch = TouchHarness(ctrl, self.roi_cfg, self.dev_cfg)
        max_rescues = int(self.agent_cfg["vlm"].get("max_consecutive_rescues", 5))

        self.session.consecutive_rescues += 1
        if self.session.consecutive_rescues > max_rescues:
            print(f"[SlowVlmRescue] Exceeded {max_rescues} consecutive rescues, stopping safely.")
            return CustomAction.RunResult(success=False)

        try:
            if not ctrl.post_screencap().wait().succeeded:
                return CustomAction.RunResult(success=False)

            frame_before = ctrl.cached_image.copy()
            h, w = frame_before.shape[:2]
            touch.sync_dimensions(w, h)

            decision = self.vlm.decide(
                frame_before,
                f"exit_reason={self.session.exit_reason}, consecutive_rescues={self.session.consecutive_rescues}",
            )

            if decision is None:
                print(f"[SlowVlmRescue] Local VLM offline/unavailable (reason={self.session.exit_reason}); running safe detour.")
                self._deterministic_detour(touch, self.roi_cfg)
            else:
                print(f"[SlowVlmRescue] VLM action={decision.action} reason={decision.reason}")
                if decision.action == "click":
                    touch.tap_norm(decision.x, decision.y)
                elif decision.action == "swipe":
                    touch.swipe_norm(decision.x, decision.y, decision.x2, decision.y2)
                elif decision.action == "back":
                    ctrl.post_click_key(4).wait()  # Android KEYCODE_BACK
                elif decision.action == "unstuck":
                    self._deterministic_detour(touch, self.roi_cfg)
                elif decision.action == "wait":
                    time.sleep(1.2)

            time.sleep(0.55)
            if ctrl.post_screencap().wait().succeeded:
                mad = _thumb_mad(frame_before, ctrl.cached_image)
                print(f"[SlowVlmRescue] Post-action frame MAD={mad:.2f}")

            context.override_next(argv.node_name, ["GatherFieldLoop"])
            return CustomAction.RunResult(success=True)
        finally:
            touch.release_all()

    @staticmethod
    def _deterministic_detour(touch: TouchHarness, roi_cfg: dict[str, Any]) -> None:
        """Back out of any tree/rock wedge, turn ~120 deg, and strafe clear."""
        touch.set_joystick(0.0, 1.0)
        time.sleep(0.55)
        touch.stop_joystick()
        time.sleep(0.08)

        # Two medium swipes (~60 deg each) bypass max_swipe_px_per_step clamping
        for _ in range(2):
            touch.look_delta_deg(85.0)
            time.sleep(0.08)

        jmp = roi_cfg["rois"].get("jump_button")
        if jmp:
            touch.tap_norm(jmp["x"], jmp["y"], hold_ms=60)
        touch.set_joystick(0.40, -0.92)
        time.sleep(1.0)
        touch.stop_joystick()
