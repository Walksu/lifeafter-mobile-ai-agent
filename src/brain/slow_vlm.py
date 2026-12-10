"""Local small/7B VLM client supporting native UI-TARS action syntax and JSON fallback."""

from __future__ import annotations

import base64
import json
import re
from dataclasses import dataclass
from typing import Any

import cv2
import httpx
import numpy as np

UI_TARS_PROMPT = (
    "You are a GUI agent for the mobile game LifeAfter (明日之后). "
    "Given a screenshot and exit reason, output Thought and Action using ONLY one of:\n"
    "Action: click(start_box='<|box_start|>(x,y)<|box_end|>')\n"
    "Action: drag(start_box='<|box_start|>(x1,y1)<|box_end|>', end_box='<|box_start|>(x2,y2)<|box_end|>')\n"
    "Action: press_back()\n"
    "Action: wait()\n"
    "Action: finished()\n"
    "Coordinates are normalized in [0, 1000] relative to image width/height."
)

JSON_SYSTEM_PROMPT = (
    "You are a mobile game UI rescue assistant for LifeAfter (明日之后). "
    "Identify any blocking popup, death/revive prompt, full bag dialog, or obstacle, and respond with STRICT JSON only: "
    '{"action": "click|swipe|back|unstuck|wait|done", '
    '"x": 0.5, "y": 0.5, "x2": 0.5, "y2": 0.5, "reason": "short reason"}. '
    "All coordinates MUST be normalized floats in [0.0, 1.0]."
)


@dataclass
class VlmDecision:
    action: str
    x: float = 0.5
    y: float = 0.5
    x2: float = 0.5
    y2: float = 0.5
    reason: str = ""


def _norm_coord(v: float) -> float:
    """Normalize either [0, 1] float or [0, 1000] UI-TARS integer coordinate into [0.0, 1.0]."""
    val = float(v)
    if val > 1.0:
        val = val / 1000.0
    return max(0.0, min(1.0, val))


class LocalVlmClient:
    """Calls a local OpenAI-compatible multimodal endpoint (7B Q4 fits 12GB Arc B580)."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8080/v1",
        model: str = "ui-tars-1.5-7b",
        prompt_style: str = "ui_tars",
        timeout_sec: float = 15.0,
        max_side: int = 960,
    ):
        self.endpoint = f"{base_url.rstrip('/')}/chat/completions"
        self.model = model
        self.prompt_style = prompt_style
        self.timeout_sec = timeout_sec
        self.max_side = max_side

    def _encode_jpeg_b64(self, bgr_img: np.ndarray) -> str:
        h, w = bgr_img.shape[:2]
        if max(h, w) > self.max_side:
            scale = self.max_side / max(h, w)
            bgr_img = cv2.resize(bgr_img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", bgr_img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ok:
            raise RuntimeError("Failed to encode screenshot for VLM.")
        return base64.b64encode(buf.tobytes()).decode("ascii")

    @staticmethod
    def _parse_ui_tars_action(raw_text: str) -> VlmDecision | None:
        """Parse native UI-TARS Action: click/drag/press_back/wait/finished strings."""
        thought_match = re.search(r"Thought:\s*(.+?)(?:\n|Action:|$)", raw_text, re.DOTALL)
        reason = thought_match.group(1).strip()[:120] if thought_match else ""

        if re.search(r"Action:\s*press_back\s*\(", raw_text, re.IGNORECASE):
            return VlmDecision(action="back", reason=reason or "ui_tars press_back")
        if re.search(r"Action:\s*wait\s*\(", raw_text, re.IGNORECASE):
            return VlmDecision(action="wait", reason=reason or "ui_tars wait")
        if re.search(r"Action:\s*finished\s*\(", raw_text, re.IGNORECASE):
            return VlmDecision(action="done", reason=reason or "ui_tars finished")

        drag_m = re.search(
            r"Action:\s*(?:drag|swipe)\s*\([^)]*?\(\s*([0-9.]+)\s*,\s*([0-9.]+)\s*\)"
            r"[^)]*?\(\s*([0-9.]+)\s*,\s*([0-9.]+)\s*\)",
            raw_text,
            re.IGNORECASE,
        )
        if drag_m:
            return VlmDecision(
                action="swipe",
                x=_norm_coord(float(drag_m.group(1))),
                y=_norm_coord(float(drag_m.group(2))),
                x2=_norm_coord(float(drag_m.group(3))),
                y2=_norm_coord(float(drag_m.group(4))),
                reason=reason or "ui_tars drag",
            )

        click_m = re.search(
            r"Action:\s*click\s*\([^)]*?\(\s*([0-9.]+)\s*,\s*([0-9.]+)\s*\)",
            raw_text,
            re.IGNORECASE,
        )
        if click_m:
            return VlmDecision(
                action="click",
                x=_norm_coord(float(click_m.group(1))),
                y=_norm_coord(float(click_m.group(2))),
                reason=reason or "ui_tars click",
            )
        return None

    @staticmethod
    def _parse_decision(raw_text: str) -> VlmDecision | None:
        """Parse either native UI-TARS action lines or JSON rescue responses."""
        tars = LocalVlmClient._parse_ui_tars_action(raw_text)
        if tars is not None:
            return tars

        match = re.search(r"\{.*\}", raw_text, re.DOTALL)
        if not match:
            return None
        try:
            data: dict[str, Any] = json.loads(match.group(0))
        except json.JSONDecodeError:
            return None
        action = str(data.get("action", "")).lower().strip()
        if action not in {"click", "swipe", "back", "unstuck", "wait", "done"}:
            return None
        return VlmDecision(
            action=action,
            x=_norm_coord(float(data.get("x", 0.5))),
            y=_norm_coord(float(data.get("y", 0.5))),
            x2=_norm_coord(float(data.get("x2", 0.5))),
            y2=_norm_coord(float(data.get("y2", 0.5))),
            reason=str(data.get("reason", ""))[:120],
        )

    def decide(self, bgr_img: np.ndarray, context_note: str) -> VlmDecision | None:
        """Query local VLM server; returns None cleanly if offline or unparseable."""
        b64 = self._encode_jpeg_b64(bgr_img)
        sys_prompt = UI_TARS_PROMPT if self.prompt_style == "ui_tars" else JSON_SYSTEM_PROMPT
        payload = {
            "model": self.model,
            "temperature": 0.1,
            "max_tokens": 200,
            "messages": [
                {"role": "system", "content": sys_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": f"Context: {context_note}"},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                    ],
                },
            ],
        }
        try:
            timeout = httpx.Timeout(timeout=self.timeout_sec, connect=0.4)
            with httpx.Client(timeout=timeout) as client:
                resp = client.post(self.endpoint, json=payload)
                resp.raise_for_status()
                content = resp.json()["choices"][0]["message"]["content"]
            return self._parse_decision(content)
        except Exception:
            return None
