"""Train the YOLO-seg rocket model.

usage: train.py <split> [--model yolo11s-seg.pt] [--epochs 60] [--imgsz 960] [--batch 12] [--data yaml] [--lr0 0.001]
  split: foldA / foldB (cross-segment validation) or all (final model; val = every 10th frame)
"""
import argparse
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("split")
    ap.add_argument("--model", default="yolo11s-seg.pt")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--name", default="")
    ap.add_argument("--workers", type=int, default=3, help="dataloader workers (WSL has ~15 GB RAM; each ~1.5 GB)")
    ap.add_argument("--data", default="", help="dataset yaml (default data/yolo/<split>.yaml)")
    ap.add_argument("--lr0", type=float, default=0.001)
    ap.add_argument("--close-mosaic", type=int, default=10, help="last N epochs without mosaic")
    a = ap.parse_args()
    w = ROOT / "weights" / a.model
    model = YOLO(str(w) if w.exists() else a.model)
    model.train(
        data=a.data or str(ROOT / "data" / "yolo" / f"{a.split}.yaml"),
        project=str(ROOT / "runs"), name=a.name or f"{Path(a.model).stem}_{a.split}_{a.imgsz}", exist_ok=True,
        epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, workers=a.workers, patience=25, seed=0,
        optimizer="AdamW", lr0=a.lr0, cos_lr=True, warmup_epochs=2,
        # geometry: small online rotation jitter; large rotations (tilted / sideways / inverted rockets) come from the
        # offline rotated copies of tools/make_rot_dataset.py (v3r), so upright rockets keep their natural share
        fliplr=0.5, flipud=0.0, degrees=12.0, translate=0.15, scale=0.6, shear=0.0, perspective=0.0,
        mosaic=1.0, close_mosaic=a.close_mosaic, mixup=0.0, copy_paste=0.3,
        # photometric (on top of the offline backlight augmentation)
        hsv_h=0.015, hsv_s=0.5, hsv_v=0.45,
        overlap_mask=True, mask_ratio=4, plots=True, val=True, amp=True,
    )


if __name__ == "__main__":
    main()
