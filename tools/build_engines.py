"""Build the TensorRT engines for THIS machine (optional, about 3x faster than the .pt weights).

Engines are tied to the GPU model, driver and TensorRT version, so they are not shipped; the repository has the
portable .pt weights. This exports, next to them in weights/:
  rocket_seg_v3r2_full.engine  (544x960, full frame)   rocket_seg_v3r2_roi.engine  (640x640, tracked region)
  rocket_obb_full.engine     (544x960)               rocket_obb_roi.engine     (640x640)
  rocket_rel.engine          (640x640)
rocketrt.run / rocketrt.app pick them up automatically (rocketrt/paths.py). Needs: pip install onnx onnxslim tensorrt-cu12
usage: python tools/build_engines.py [--force]
"""
import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
W = ROOT / "weights"
JOBS = [  # (source .pt, engine name, input size, task)
    ("rocket_seg_v3r2.pt", "rocket_seg_v3r2_full", (544, 960), "segment"),
    ("rocket_seg_v3r2.pt", "rocket_seg_v3r2_roi", 640, "segment"),
    ("rocket_obb.pt", "rocket_obb_full", (544, 960), "obb"),
    ("rocket_obb.pt", "rocket_obb_roi", 640, "obb"),
    ("rocket_rel.pt", "rocket_rel", 640, "pose"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="rebuild engines that already exist")
    a = ap.parse_args()
    import torch
    if not torch.cuda.is_available():
        sys.exit("TensorRT engines need an NVIDIA GPU (CUDA). Without one, rocketrt runs on the .pt weights.")
    from ultralytics import YOLO
    for src, name, imgsz, task in JOBS:
        eng = W / f"{name}.engine"
        if eng.exists() and not a.force:
            print(f"{eng.name}: exists (use --force to rebuild)")
            continue
        tmp = W / f"{name}.pt"                      # export writes <stem>.engine next to the .pt
        made = not tmp.exists()
        if made:
            shutil.copy(W / src, tmp)
        try:
            print(f"building {eng.name} ({imgsz}) ...", flush=True)
            out = YOLO(str(tmp), task=task).export(format="engine", imgsz=imgsz, half=True, device=0, verbose=False)
            print(f"  -> {out}")
        finally:
            if made:
                tmp.unlink(missing_ok=True)
            (W / f"{name}.onnx").unlink(missing_ok=True)
    print("done. rocketrt now uses the engines automatically.")


if __name__ == "__main__":
    main()
