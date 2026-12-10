"""Convert the YOLO-seg datasets (data/yolo + data/yolo2) into a YOLO-OBB dataset (data/yolo_obb).

Each body polygon becomes its minimum-area rotated rectangle ("0 x1 y1 x2 y2 x3 y3 x4 y4", normalised), i.e.
a box that follows the rocket's tilt instead of an axis-aligned box. No new annotation: the outlines that
SAM2 / review produced are reused. Image files are symlinked; names are prefixed per source list so that
identical file names from different datasets cannot collide. Train / val lists mirror data/yolo2.
usage: make_obb_dataset.py
"""
import os
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "yolo_obb"


def obb_line(line, w, h):
    v = (np.array(line.split()[1:], np.float32).reshape(-1, 2) * np.array([w, h], np.float32)).astype(np.float32)
    if len(v) < 3:
        return None
    (cx, cy), (bw, bh), ang = cv2.minAreaRect(v)
    bw, bh = max(bw, 2.0), max(bh, 2.0)                 # tiny rockets: at least 2 px across
    q = cv2.boxPoints(((cx, cy), (bw, bh), ang)) / [w, h]
    q = np.clip(q, 0, 1)
    return "0 " + " ".join(f"{x:.5f}" for x in q.reshape(-1))


def prefix(p: str):
    if "/data/yolo2/aug/" in p:
        return "na_"
    if "/data/yolo2/" in p:
        return "n_"
    if "/data/yolo/aug/" in p:
        return "oa_"
    return "o_"


def main():
    for d in ("images", "labels"):
        (OUT / d).mkdir(parents=True, exist_ok=True)
    sizes = {}
    for split in ("train", "val"):
        src = (ROOT / "data" / "yolo2" / f"{split}.txt").read_text().split()
        out = []
        for p in src:
            name = prefix(p) + Path(p).stem
            img = OUT / "images" / f"{name}.jpg"
            if not img.exists():
                os.symlink(os.path.realpath(p), img)
                lab = Path(p.replace("/images/", "/labels/")).with_suffix(".txt")
                if p not in sizes:
                    im = cv2.imread(p)
                    sizes[p] = im.shape[:2] if im is not None else None
                if sizes[p] is None:
                    img.unlink()
                    continue
                h, w = sizes[p]
                lines = [obb_line(l, w, h) for l in lab.read_text().splitlines() if l.strip()] if lab.exists() else []
                (OUT / "labels" / f"{name}.txt").write_text("".join(l + "\n" for l in lines if l))
            out.append(str(img))
        (OUT / f"{split}.txt").write_text("\n".join(out) + "\n")
        print(split, len(out))
    (OUT / "obb.yaml").write_text(f"path: {OUT}\ntrain: {OUT / 'train.txt'}\nval: {OUT / 'val.txt'}\nnames:\n  0: rocket\n")


if __name__ == "__main__":
    main()
