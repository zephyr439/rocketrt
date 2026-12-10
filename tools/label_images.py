"""Auto-label the collected still images (rocket bodies) for review.

usage: label_images.py [--root data/rocket_images] [--families a,b]
For each positive image:
  1. candidate boxes: Grounding DINO "rocket" (zero-shot) + the current rocket model
  2. SAM 2.1 (image mode) mask inside each candidate box
  3. exhaust plume trimmed off (rocketrt.geometry.split_plume), tiny / duplicate masks dropped
Outputs data/rocket_images/labels/<family>/<name>.json (instance polygons) and per-family review sheets
in data/rocket_images/_review/<family>.jpg. Negative images get empty labels (pure background).
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from gdino import GDino  # noqa: E402
from rocketrt.detector import RocketDetector  # noqa: E402
from rocketrt.geometry import LazyGray, axis_from_points, split_plume  # noqa: E402


def iou(a, b):
    inter = np.logical_and(a, b).sum()
    return inter / max(1, np.logical_or(a, b).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT / "data" / "rocket_images"))
    ap.add_argument("--families", default="")
    a = ap.parse_args()
    from ultralytics import SAM
    root = Path(a.root)
    sam = SAM(str(ROOT / "weights" / "sam2.1_l.pt"))
    gd = GDino()
    det = RocketDetector(str(ROOT / "weights" / "rocket_seg.pt"), conf=0.3, backend="ultra")
    fams = sorted(p for p in (root / "pos").iterdir() if p.is_dir())
    if a.families:
        fams = [f for f in fams if f.name in a.families.split(",")]
    (root / "_review").mkdir(exist_ok=True)
    ex = root / "EXCLUDE_heldout.txt"
    held = {l.strip() for l in ex.read_text().splitlines() if l.strip() and not l.startswith("#")} if ex.exists() else set()
    for fam in fams:
        out_dir = root / "labels" / fam.name
        out_dir.mkdir(parents=True, exist_ok=True)
        tiles = []
        for img_p in sorted(p for p in fam.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")):
            if str(img_p.relative_to(root)) in held:
                continue
            im = cv2.imread(str(img_p))
            if im is None:
                continue
            sc = 1600 / max(im.shape[:2])                       # same size export_v2 writes (labels are normalised)
            if sc < 1:
                im = cv2.resize(im, (int(im.shape[1] * sc), int(im.shape[0] * sc)), interpolation=cv2.INTER_AREA)
            h, w = im.shape[:2]
            boxes = []
            for (x0, y0, x1, y1), sc, lab in gd(Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)), ["rocket"], box_thr=0.3):
                if (x1 - x0) * (y1 - y0) < 0.9 * w * h:          # skip "whole image" boxes
                    boxes.append([x0, y0, x1, y1])
            for d in det(im, LazyGray(im)):
                if d.kind != "plume":
                    boxes.append(d.box.tolist())
            masks = []
            if boxes:
                r = sam(im, bboxes=boxes, verbose=False)[0]
                if r.masks is not None:
                    for m in r.masks.data.cpu().numpy().astype(bool):
                        if m.sum() < 80:
                            continue
                        ys, xs = np.nonzero(m)
                        pts = np.stack([xs, ys], 1).astype(np.float32)
                        ax = axis_from_points(pts[:: max(1, len(pts) // 4000)])
                        if ax is None:
                            continue
                        body, kind = split_plume(pts, LazyGray(im), ax)
                        if kind == "plume":
                            continue
                        if kind == "trimmed":
                            m = np.zeros_like(m)
                            q = body.astype(int)
                            m[q[:, 1], q[:, 0]] = True
                            m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)).astype(bool)
                        if m.mean() > 0.6:                        # mask covering most of the image: not a body
                            continue
                        if any(iou(m, o) > 0.5 for o in masks):
                            continue
                        masks.append(m)
            polys = []
            vis = im.copy()
            for m in masks:
                cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                c = max(cs, key=cv2.contourArea)
                c = cv2.approxPolyDP(c, 1.0, True).reshape(-1, 2)
                if len(c) >= 3:
                    polys.append((c / [w, h]).round(5).tolist())
                    cv2.polylines(vis, [c.astype(np.int32)], True, (0, 255, 255), max(2, w // 400))
            (out_dir / f"{img_p.stem}.json").write_text(json.dumps({"image": str(img_p.relative_to(ROOT)), "w": w, "h": h, "polys": polys}))
            t = cv2.resize(vis, (240, int(240 * h / w)))[:240]
            t = cv2.copyMakeBorder(t, 0, 240 - t.shape[0], 0, 0, cv2.BORDER_CONSTANT)
            cv2.putText(t, f"{img_p.stem[:18]} n={len(polys)}", (3, 12), 0, 0.38, (0, 0, 255), 1)
            tiles.append(t)
        if tiles:
            rows = [np.hstack(tiles[k:k + 8] + [np.zeros_like(tiles[0])] * (8 - len(tiles[k:k + 8]))) for k in range(0, len(tiles), 8)]
            cv2.imwrite(str(root / "_review" / f"{fam.name}.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 80])
        print(f"{fam.name}: {len(tiles)} images labelled", flush=True)


if __name__ == "__main__":
    main()
