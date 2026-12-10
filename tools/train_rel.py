"""Train the exhaust -> rocket relation model (YOLO11s-pose) on data/yolo_rel (tools/make_relation_dataset.py).

Keypoints: 0 nozzle (body tail), 1 nose. Rotation augmentation over the full circle: the relation must hold
for any flight direction (seen from below, flying away, turning downrange), and must come from the exhaust's
own appearance, not from "the rocket is usually above its flame".
usage: train_rel.py [--epochs 80] [--name rel_640]
"""
import argparse
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--name", default="rel_640")
    ap.add_argument("--batch", type=int, default=16)
    a = ap.parse_args()
    model = YOLO(str(ROOT / "weights" / "yolo11s-pose.pt"))
    model.train(
        data=str(ROOT / "data" / "yolo_rel" / "rel.yaml"), project=str(ROOT / "runs"), name=a.name, exist_ok=True,
        epochs=a.epochs, imgsz=640, batch=a.batch, workers=3, patience=30, seed=0,
        optimizer="AdamW", lr0=0.001, cos_lr=True, warmup_epochs=3,
        degrees=180.0, fliplr=0.5, flipud=0.0, translate=0.15, scale=0.5, shear=0.0, perspective=0.0,
        mosaic=0.5, close_mosaic=10, mixup=0.0,
        hsv_h=0.015, hsv_s=0.5, hsv_v=0.45, plots=True, val=True, amp=True,
    )


if __name__ == "__main__":
    main()
