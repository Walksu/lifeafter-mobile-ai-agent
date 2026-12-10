"""Fast deterministic 2D dialog triage before escalating to SlowVlmRescue."""

from __future__ import annotations

import time
from typing import Any

from maa.context import Context
from maa.custom_action import CustomAction

from src.brain.gather_loop import SessionState
from src.control.touch_harness import TouchHarness
from src.vision.hud import detect_known_dialog


class DialogTriageAction(CustomAction):
    """Handles known deterministic 2D popups/revive/bag-full before calling VLM."""

    def __init__(
        self,
        roi_cfg: dict[str, Any],
        dev_cfg: dict[str, Any],
        session: SessionState,
    ):
        super().__init__()
        self.roi_cfg = roi_cfg
        self.dev_cfg = dev_cfg
        self.session = session

    def run(self, context: Context, argv: CustomAction.RunArg) -> CustomAction.RunResult:
        if self.session.stop_requested or context.tasker.stopping:
            self.session.exit_reason = "USER_STOP"
            context.override_next(argv.node_name, ["StopGatherSafely"])
            return CustomAction.RunResult(success=True)

        ctrl = context.tasker.controller
        touch = TouchHarness(ctrl, self.roi_cfg, self.dev_cfg)

        try:
            if not ctrl.post_screencap().wait().succeeded:
                context.override_next(argv.node_name, ["SlowVlmRescue"])
                return CustomAction.RunResult(success=True)

            frame = ctrl.cached_image
            h, w = frame.shape[:2]
            touch.sync_dimensions(w, h)

            hit = detect_known_dialog(frame)
            if hit is not None:
                print(
                    f"[DialogTriage] Matched {hit.kind} ({hit.template_name}, score={hit.score:.2f})"
                )
                self.session.dialog_triage_hits += 1
                if hit.kind == "bag_full":
                    self.session.exit_reason = "BAG_FULL"
                    context.override_next(argv.node_name, ["StopGatherSafely"])
                    return CustomAction.RunResult(success=True)

                if hit.tap_norm is not None:
                    touch.tap_norm(hit.tap_norm[0], hit.tap_norm[1])
                    time.sleep(0.5)
                    self.session.consecutive_rescues = 0
                    context.override_next(argv.node_name, ["GatherFieldLoop"])
                    return CustomAction.RunResult(success=True)

            # No deterministic 2D dialog found -> hand over to System-2 VLM / detour
            context.override_next(argv.node_name, ["SlowVlmRescue"])
            return CustomAction.RunResult(success=True)
        finally:
            touch.release_all()
