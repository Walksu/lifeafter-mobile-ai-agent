"""Auto-label captured minimap frames into YOLO format using icon templates + color checks."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import yaml

from src.common.io_utils import PROJECT_ROOT, imread_unicode, imwrite_unicode

CLASSES = ["crop_plant", "danger_monster", "wood_stone"]
COLORS = [(0, 255, 0), (0, 0, 255), (255, 200, 0)]


def _extract_templates(mm_dir: Path) -> dict[str, np.ndarray]:
    mm250 = imread_unicode(mm_dir / "mm_00250.png")
    tmpl_dir = PROJECT_ROOT / "assets" / "templates"
    tmpl_dir.mkdir(parents=True, exist_ok=True)

    templates = {
        "crop_plant": mm250[112:126, 60:74],
        "danger_monster": mm250[85:106, 78:98],
        "wood_stone": mm250[132:153, 46:67],
    }
    for name, img in templates.items():
        imwrite_unicode(tmpl_dir / f"mm_{name}.png", img)
    return templates


def _detect_template_boxes(
    img_bgr: np.ndarray,
    tmpl_bgr: np.ndarray,
    cls_id: int,
    thres: float,
    color_check: str | None = None,
) -> list[tuple[int, int, int, int, int, float]]:
    """Return list of (cls_id, x1, y1, x2, y2, score) inside circular radar."""
    h, w = img_bgr.shape[:2]
    th, tw = tmpl_bgr.shape[:2]
    res = cv2.matchTemplate(img_bgr, tmpl_bgr, cv2.TM_CCOEFF_NORMED)

    ys, xs = np.where(res >= thres)
    if len(xs) == 0:
        return []

    boxes = []
    scores = []
    cx_img, cy_img = w * 0.5, h * 0.5
    max_r = 0.43 * min(h, w)

    for x, y in zip(xs.tolist(), ys.tolist()):
        bx = x + tw * 0.5
        by = y + th * 0.5
        if np.hypot(bx - cx_img, by - cy_img) > max_r:
            continue
        if color_check == "green_crop":
            patch = img_bgr[y : y + th, x : x + tw]
            hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
            green_ratio = float(
                np.mean((hsv[:, :, 0] >= 24) & (hsv[:, :, 0] <= 66) & (hsv[:, :, 1] >= 55) & (hsv[:, :, 2] >= 120))
            )
            if green_ratio < 0.30:
                continue
        elif color_check == "red_danger":
            patch = img_bgr[y : y + th, x : x + tw]
            hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
            red_hue = (hsv[:, :, 0] <= 12) | (hsv[:, :, 0] >= 165)
            red_ratio = float(np.mean(red_hue & (hsv[:, :, 1] >= 55) & (hsv[:, :, 2] >= 85)))
            if red_ratio < 0.05:
                continue
        boxes.append([x, y, tw, th])
        scores.append(float(res[y, x]))

    if not boxes:
        return []
    keep = cv2.dnn.NMSBoxes(boxes, scores, thres, 0.35)
    out = []
    for idx in np.array(keep).flatten():
        x, y, bw, bh = boxes[idx]
        out.append((cls_id, x, y, x + bw, y + bh, scores[idx]))
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Auto-label minimap icons for YOLO")
    parser.add_argument(
        "--mm-dir",
        type=Path,
        default=None,
        help="Minimap image folder (defaults to latest gather_real_*)",
    )
    args = parser.parse_args()

    if args.mm_dir is None:
        dirs = sorted((PROJECT_ROOT / "datasets" / "minimap").glob("gather_real_*"))
        if not dirs:
            raise FileNotFoundError("No gather_real_* minimap folders found.")
        mm_dir = dirs[-1]
    else:
        mm_dir = args.mm_dir

    templates = _extract_templates(mm_dir)
    files = sorted(mm_dir.glob("*.png"))

    out_root = PROJECT_ROOT / "datasets" / "yolo_minimap"
    for split in ("train", "val"):
        (out_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_root / "labels" / split).mkdir(parents=True, exist_ok=True)

    counts = {c: 0 for c in CLASSES}
    labeled_samples: list[tuple[Path, list[tuple[int, int, int, int, int, float]]]] = []

    for idx, f in enumerate(files):
        im = imread_unicode(f)
        h, w = im.shape[:2]
        dets: list[tuple[int, int, int, int, int, float]] = []
        dets.extend(_detect_template_boxes(im, templates["crop_plant"], 0, 0.67, color_check="green_crop"))
        dets.extend(_detect_template_boxes(im, templates["danger_monster"], 1, 0.62, color_check="red_danger"))
        dets.extend(_detect_template_boxes(im, templates["wood_stone"], 2, 0.64))

        # Block-wise split (every 7th chunk of 10 frames -> val) to avoid temporal leakage
        split = "val" if (idx // 10) % 7 == 6 else "train"
        img_out = out_root / "images" / split / f.name
        lbl_out = out_root / "labels" / split / f"{f.stem}.txt"

        # Copy via imwrite_unicode / shutil
        img_out.write_bytes(f.read_bytes())

        lines = []
        for cid, x1, y1, x2, y2, _ in dets:
            counts[CLASSES[cid]] += 1
            xc = ((x1 + x2) * 0.5) / w
            yc = ((y1 + y2) * 0.5) / h
            bw = (x2 - x1) / w
            bh = (y2 - y1) / h
            lines.append(f"{cid} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
        lbl_out.write_text("\n".join(lines), encoding="utf-8")

        if dets:
            labeled_samples.append((f, dets))

    data_yaml = {
        "path": str(out_root),
        "train": "images/train",
        "val": "images/val",
        "names": {i: name for i, name in enumerate(CLASSES)},
    }
    with (out_root / "data.yaml").open("w", encoding="utf-8") as fp:
        yaml.safe_dump(data_yaml, fp, allow_unicode=True, sort_keys=False)

    print(f"[autolabel] Processed {len(files)} frames -> {out_root}")
    print(f"[autolabel] Positive frames={len(labeled_samples)}, box counts={counts}")

    if labeled_samples:
        picks = np.linspace(0, len(labeled_samples) - 1, min(24, len(labeled_samples)), dtype=int)
        vis_list = []
        for k in picks:
            fp, dets = labeled_samples[k]
            im = imread_unicode(fp)
            for cid, x1, y1, x2, y2, _ in dets:
                cv2.rectangle(im, (x1, y1), (x2, y2), COLORS[cid], 1)
            cv2.putText(im, fp.stem[-4:], (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1)
            vis_list.append(im)
        ih, iw = vis_list[0].shape[:2]
        cols = 6
        rows = (len(vis_list) + cols - 1) // cols
        canvas = np.zeros((rows * ih, cols * iw, 3), dtype=np.uint8)
        for i, vim in enumerate(vis_list):
            r, c = divmod(i, cols)
            canvas[r * ih : (r + 1) * ih, c * iw : (c + 1) * iw] = vim
        imwrite_unicode(PROJECT_ROOT / "logs" / "autolabel_verify_grid.png", canvas)
        print("[autolabel] Saved logs/autolabel_verify_grid.png")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
