"""Review sheets for the exhaust auto-labels (data/exh_labels): body polygons cyan, exhaust orange.

usage: review_exhaust.py <out_dir> [--only substr] [--every 1] [--flag ellipse|alone|body|none] [--per 16]
Tiles (480x270) carry an index "k" and the image name; bad labels are listed by name in
data/exh_labels/REJECT.txt (one name per line, '#' comments), which the v3 export honours.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from label_exhaust import body_polys  # noqa: E402

LAB = ROOT / "data" / "exh_labels"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--only", default="")
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--flag", default="")
    ap.add_argument("--per", type=int, default=16)
    ap.add_argument("--crop", action="store_true", help="zoom on the labels (small / far rockets)")
    ap.add_argument("--names", default="", help="comma list of label names (spot check)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in LAB.glob("*.json") if a.only in p.stem)
    if a.names:
        files = [LAB / f"{n}.json" for n in a.names.split(",") if (LAB / f"{n}.json").exists()]
    recs = []
    for p in files:
        d = json.loads(p.read_text())
        f = d["flags"]
        if a.flag == "none" and d["polys"]:
            continue
        if a.flag and a.flag != "none" and not any(a.flag in x for x in f):
            continue
        recs.append((p.stem, d))
    recs = recs[::a.every]
    tiles, names, sheet = [], [], 0
    index = {}

    def flush():
        nonlocal tiles, names, sheet
        if not tiles:
            return
        cols = 4
        tiles += [np.zeros_like(tiles[0])] * ((cols - len(tiles) % cols) % cols)
        img = np.vstack([np.hstack(tiles[r:r + cols]) for r in range(0, len(tiles), cols)])
        cv2.imwrite(str(out / f"sheet_{sheet:03d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        index[f"sheet_{sheet:03d}"] = names
        sheet += 1
        tiles, names = [], []

    for name, d in recs:
        im = cv2.imread(d["image"])
        if im is None:
            continue
        H, W = im.shape[:2]
        lw = max(2, W // 500)
        bodies = body_polys(Path(d["image"]), W, H)
        for p in bodies:
            cv2.polylines(im, [p.astype(np.int32)], True, (255, 255, 0), lw)
        pts_all = [p for p in bodies]
        for poly, fl in zip(d["polys"], d["flags"]):
            q = (np.array(poly, np.float32).reshape(-1, 2) * [W, H]).astype(np.int32)
            cv2.polylines(im, [q], True, (0, 140, 255) if "ellipse" not in fl else (255, 0, 255), lw)
            pts_all.append(q.astype(np.float32))
        if a.crop and pts_all:
            P = np.concatenate(pts_all)
            c = P.mean(0)
            side = max(160.0, 2.5 * float(max(np.ptp(P[:, 0]), np.ptp(P[:, 1]))))
            x0, y0 = int(np.clip(c[0] - side * 0.89, 0, max(0, W - 1))), int(np.clip(c[1] - side / 2, 0, max(0, H - 1)))
            x1, y1 = int(min(W, x0 + side * 1.78)), int(min(H, y0 + side))
            im = im[y0:y1, x0:x1]
        t = cv2.resize(im, (480, 270))
        k = len(names)
        cv2.putText(t, f"{k} {name[-28:]}", (3, 16), 0, 0.45, (0, 0, 255), 1, cv2.LINE_AA)
        tiles.append(t)
        names.append(name)
        if len(tiles) == a.per:
            flush()
    flush()
    (out / "index.json").write_text(json.dumps(index, indent=0))
    print(len(recs), "labels,", sheet, "sheets ->", out)


if __name__ == "__main__":
    main()
