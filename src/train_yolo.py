"""Train a lightweight YOLOv8n detector locally and export to OpenVINO IR."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO

from src.common.io_utils import PROJECT_ROOT

MODELS_DIR = PROJECT_ROOT / "models"


def main() -> int:
    parser = argparse.ArgumentParser(description="Train YOLOv8n and export to OpenVINO IR")
    parser.add_argument("--data", type=Path, required=True, help="Path to YOLO data.yaml")
    parser.add_argument("--epochs", type=int, default=30, help="Training epochs")
    parser.add_argument("--imgsz", type=int, default=256, help="Input resolution")
    parser.add_argument("--batch", type=int, default=32, help="Batch size")
    parser.add_argument("--name", type=str, default="minimap", help="Output model folder prefix")
    args = parser.parse_args()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    base_weights = MODELS_DIR / "yolov8n.pt"
    model = YOLO(str(base_weights))

    runs_dir = PROJECT_ROOT / "logs" / "yolo_runs"
    results = model.train(
        data=str(args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=str(runs_dir),
        name=args.name,
        exist_ok=True,
        device="cpu",
        workers=0,
        plots=False,
    )

    best_pt = Path(results.save_dir) / "weights" / "best.pt"
    exported_dir = Path(YOLO(str(best_pt)).export(format="openvino", imgsz=args.imgsz, half=False))

    target_dir = MODELS_DIR / f"{args.name}_ov"
    if target_dir.exists():
        shutil.rmtree(target_dir)
    shutil.copytree(exported_dir, target_dir)
    # Normalize file names inside target_dir to best.xml / best.bin if needed
    for xml_f in target_dir.glob("*.xml"):
        if xml_f.name != "best.xml":
            shutil.move(str(xml_f), str(target_dir / "best.xml"))
    for bin_f in target_dir.glob("*.bin"):
        if bin_f.name != "best.bin":
            shutil.move(str(bin_f), str(target_dir / "best.bin"))

    print(f"[train] Exported OpenVINO model -> {target_dir / 'best.xml'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
