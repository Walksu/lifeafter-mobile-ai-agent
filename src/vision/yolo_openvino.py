"""OpenVINO-accelerated YOLOv8/v11 detector for Intel Arc GPU / CPU."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import openvino as ov


@dataclass
class Detection:
    cls_id: int
    cls_name: str
    conf: float
    xyxy: tuple[float, float, float, float]  # pixel coords inside input image

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.xyxy
        return (x1 + x2) * 0.5, (y1 + y2) * 0.5


def _letterbox(img: np.ndarray, new_size: int) -> tuple[np.ndarray, float, tuple[float, float]]:
    h, w = img.shape[:2]
    scale = min(new_size / w, new_size / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    dw = (new_size - nw) / 2.0
    dh = (new_size - nh) / 2.0
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return padded, scale, (dw, dh)


class OpenVinoYoloDetector:
    """Fast OpenVINO runtime wrapper for YOLOv8/v11 models exported as IR (.xml) or ONNX."""

    def __init__(
        self,
        model_path: str | Path,
        class_names: Sequence[str],
        device: str = "AUTO:GPU,CPU",
        imgsz: int = 256,
        conf_thres: float = 0.40,
        iou_thres: float = 0.45,
    ):
        self.model_path = Path(model_path)
        self.class_names = list(class_names)
        self.imgsz = imgsz
        self.conf_thres = conf_thres
        self.iou_thres = iou_thres

        core = ov.Core()
        model = core.read_model(str(self.model_path))
        self.compiled = core.compile_model(model, device_name=device)
        self.input_layer = self.compiled.input(0)
        self.output_layer = self.compiled.output(0)

    def predict(self, bgr_img: np.ndarray) -> list[Detection]:
        padded, scale, (dw, dh) = _letterbox(bgr_img, self.imgsz)
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        blob = np.transpose(rgb, (2, 0, 1)).astype(np.float32) / 255.0
        blob = np.expand_dims(blob, axis=0)

        raw_out = self.compiled([blob])[self.output_layer]
        # YOLOv8/v11 output shape: [1, 4 + num_classes, num_boxes] -> [num_boxes, 4 + num_classes]
        preds = np.squeeze(raw_out, axis=0).T
        if preds.shape[1] <= 4:
            return []

        boxes_xywh = preds[:, :4]
        class_scores = preds[:, 4:]
        cls_ids = np.argmax(class_scores, axis=1)
        confs = class_scores[np.arange(len(preds)), cls_ids]

        keep = confs >= self.conf_thres
        if not np.any(keep):
            return []

        boxes_xywh = boxes_xywh[keep]
        confs = confs[keep]
        cls_ids = cls_ids[keep]

        # Convert xywh -> xyxy in original crop pixel coordinates
        ih, iw = bgr_img.shape[:2]
        cx, cy, bw, bh = boxes_xywh[:, 0], boxes_xywh[:, 1], boxes_xywh[:, 2], boxes_xywh[:, 3]
        x1 = np.clip((cx - bw * 0.5 - dw) / scale, 0, iw)
        y1 = np.clip((cy - bh * 0.5 - dh) / scale, 0, ih)
        x2 = np.clip((cx + bw * 0.5 - dw) / scale, 0, iw)
        y2 = np.clip((cy + bh * 0.5 - dh) / scale, 0, ih)

        nms_boxes = np.stack([x1, y1, x2 - x1, y2 - y1], axis=1).tolist()
        indices = cv2.dnn.NMSBoxes(nms_boxes, confs.tolist(), self.conf_thres, self.iou_thres)
        if len(indices) == 0:
            return []

        results: list[Detection] = []
        for idx in np.array(indices).flatten():
            cid = int(cls_ids[idx])
            name = self.class_names[cid] if cid < len(self.class_names) else str(cid)
            results.append(
                Detection(
                    cls_id=cid,
                    cls_name=name,
                    conf=float(confs[idx]),
                    xyxy=(float(x1[idx]), float(y1[idx]), float(x2[idx]), float(y2[idx])),
                )
            )
        return results
