"""Train the rotated-box (OBB) rocket detector on data/yolo_obb (made by tools/make_obb_dataset.py).

usage: train_obb.py [--epochs 30] [--imgsz 960] [--batch 12] [--name obb_960]
Starts from YOLO11s-OBB (DOTA-pretrained). Same photometric / geometric augmentation as the seg model,
minus copy-paste (needs segments).
"""
import argparse
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--name", default="obb_960")
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    model = YOLO(str(ROOT / "weights" / "yolo11s-obb.pt"))
    model.train(
        data=str(ROOT / "data" / "yolo_obb" / "obb.yaml"), project=str(ROOT / "runs"), name=a.name, exist_ok=True,
        epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, workers=a.workers, patience=30, seed=0,
        optimizer="AdamW", lr0=0.001, cos_lr=True, warmup_epochs=2,
        fliplr=0.5, flipud=0.0, degrees=12.0, translate=0.15, scale=0.6, shear=0.0, perspective=0.0,
        mosaic=1.0, close_mosaic=10, mixup=0.0, hsv_h=0.015, hsv_s=0.5, hsv_v=0.45,
        plots=True, val=True, amp=True,
    )


if __name__ == "__main__":
    main()
