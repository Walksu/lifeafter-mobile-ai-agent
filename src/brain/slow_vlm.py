"""Local small-VLM client (OpenAI-compatible API: llama.cpp / Ollama / OpenVINO server)."""

from __future__ import annotations

import base64
import json
import re
from dataclasses import dataclass
from typing import Any

import cv2
import httpx
import numpy as np

SYSTEM_PROMPT = (
    "You are a mobile game UI rescue assistant for LifeAfter (明日之后). "
    "Given a 16:9/20:9 screenshot, identify any blocking popup, death/revive prompt, full bag dialog, "
    "or obstacle, and respond with STRICT JSON only (no markdown): "
    '{"action": "click|swipe|back|unstuck|wait|done", '
    '"x": 0.5, "y": 0.5, "x2": 0.5, "y2": 0.5, "reason": "short reason"}. '
    "All coordinates x, y, x2, y2 MUST be normalized floats in [0.0, 1.0]."
)


@dataclass
class VlmDecision:
    action: str
    x: float = 0.5
    y: float = 0.5
    x2: float = 0.5
    y2: float = 0.5
    reason: str = ""


class LocalVlmClient:
    """Calls a local OpenAI-compatible multimodal endpoint for System-2 rescue."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8080/v1",
        model: str = "ui-tars-2b",
        timeout_sec: float = 15.0,
        max_side: int = 960,
    ):
        self.endpoint = f"{base_url.rstrip('/')}/chat/completions"
        self.model = model
        self.timeout_sec = timeout_sec
        self.max_side = max_side

    def _encode_jpeg_b64(self, bgr_img: np.ndarray) -> str:
        h, w = bgr_img.shape[:2]
        if max(h, w) > self.max_side:
            scale = self.max_side / max(h, w)
            bgr_img = cv2.resize(bgr_img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", bgr_img, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
        if not ok:
            raise RuntimeError("Failed to encode screenshot for VLM.")
        return base64.b64encode(buf.tobytes()).decode("ascii")

    @staticmethod
    def _parse_decision(raw_text: str) -> VlmDecision | None:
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
            x=max(0.0, min(1.0, float(data.get("x", 0.5)))),
            y=max(0.0, min(1.0, float(data.get("y", 0.5)))),
            x2=max(0.0, min(1.0, float(data.get("x2", 0.5)))),
            y2=max(0.0, min(1.0, float(data.get("y2", 0.5)))),
            reason=str(data.get("reason", ""))[:120],
        )

    def decide(self, bgr_img: np.ndarray, context_note: str) -> VlmDecision | None:
        """Query local VLM server; returns None cleanly if offline or unparseable."""
        b64 = self._encode_jpeg_b64(bgr_img)
        payload = {
            "model": self.model,
            "temperature": 0.1,
            "max_tokens": 160,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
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
