"""Export reviewed masks to a YOLO-seg dataset.

  data/yolo/images/<source>_<stem>.jpg  -> symlink to the frame
  data/yolo/labels/<source>_<stem>.txt  -> "0 x1 y1 x2 y2 ..." (normalised polygon), empty = background frame
  data/yolo/<split>.yaml + <split>_{train,val}.txt

Splits are by whole segment, so neighbouring frames never leak between train and val.
Long videos are subsampled (STRIDE) because consecutive frames are near-duplicates.
"""
import json
from pathlib import Path

import cv2
import numpy as np
from ultralytics.data.converter import merge_multi_segment

ROOT = Path(__file__).resolve().parents[1]
Y = ROOT / "data" / "yolo"
STRIDE = {"qf01": 2, "qf06": 2}
MIN_AREA = 12  # px; drop specks
SPLITS = {
    # name: val segments (everything else is train)
    "foldA": ["qf06_0", "1_2", "2_0"],
    "foldB": ["qf01_0", "1_0", "1_1", "2_1", "3_0"],
    "all": [],
}


def clean_mask(m):
    """Keep the main body plus fragments that belong to it (e.g. a rocket split by a tower arm).

    A fragment is kept if it is at least 10% of the largest component and sits inside the main
    component's bbox widened by 50% across and 30% along. Stray specks in the plume or glare are dropped.
    """
    n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    if n <= 2:
        return m
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    x, y, w, h, a = st[k]
    ex, ey = 0.5 * w + 2, 0.3 * h + 2
    keep = np.zeros(n, bool)
    keep[k] = True
    for j in range(1, n):
        if j == k:
            continue
        xj, yj, wj, hj, aj = st[j]
        cx, cy = xj + wj / 2, yj + hj / 2
        if aj >= 0.1 * a and x - ex <= cx <= x + w + ex and y - ey <= cy <= y + h + ey:
            keep[j] = True
    return keep[lab]


def mask_to_polygon(m):
    h, w = m.shape
    cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    segs = []
    for c in cnts:
        if cv2.contourArea(c) < MIN_AREA:
            continue
        c = cv2.approxPolyDP(c, 0.7, True).reshape(-1, 2).astype(np.float32)
        if len(c) >= 3:
            segs.append(c / np.array([w, h], np.float32))
    if not segs:
        return None
    if len(segs) > 1:
        segs = [np.concatenate(merge_multi_segment([s.reshape(-1, 2) for s in segs]), axis=0)]
    return np.clip(segs[0], 0, 1)


def main():
    (Y / "images").mkdir(parents=True, exist_ok=True)
    (Y / "labels").mkdir(parents=True, exist_ok=True)
    segs = json.loads((ROOT / "data" / "segments.json").read_text())
    by_seg, stats = {}, {}
    for s in segs:
        meta_p = ROOT / "data" / "auto_masks" / f"{s['id']}.json"
        if not meta_p.exists():
            print("skip (no masks):", s["id"])
            continue
        meta = json.loads(meta_p.read_text())
        stride = STRIDE.get(s["source"], 1)
        items, pos = [], 0
        for k, rec in enumerate(meta):
            if k % stride:
                continue
            if rec.get("skip"):
                continue
            f = Path(rec["frame"])
            name = f"{s['source']}_{f.stem}"
            img_link = Y / "images" / f"{name}.jpg"
            if not img_link.exists():
                img_link.symlink_to(ROOT / f)
            m = cv2.imread(str(ROOT / "data" / "auto_masks" / s["source"] / f"{f.stem}.png"), cv2.IMREAD_GRAYSCALE) > 0
            poly = mask_to_polygon(clean_mask(m)) if m.any() else None
            line = "" if poly is None else "0 " + " ".join(f"{v:.5f}" for v in poly.reshape(-1)) + "\n"
            (Y / "labels" / f"{name}.txt").write_text(line)
            pos += poly is not None
            items.append(str(img_link))
        by_seg[s["id"]] = items
        stats[s["id"]] = (len(items), pos)
    for name, val in SPLITS.items():
        tr = [p for k, v in by_seg.items() if k not in val for p in v]
        va = [p for k, v in by_seg.items() if k in val for p in v] or tr[::10]
        (Y / f"{name}_train.txt").write_text("\n".join(tr) + "\n")
        (Y / f"{name}_val.txt").write_text("\n".join(va) + "\n")
        (Y / f"{name}.yaml").write_text(
            f"path: {Y}\ntrain: {Y / f'{name}_train.txt'}\nval: {Y / f'{name}_val.txt'}\nnames:\n  0: rocket\n")
        print(f"{name}: train {len(tr)}  val {len(va)}")
    for k, (n, p) in stats.items():
        print(f"  {k:8s} {n:4d} images, {p:4d} with rocket, {n - p:4d} background")


if __name__ == "__main__":
    main()
