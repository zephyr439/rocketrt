"""Overlay auto masks for visual review.

For each segment it writes outputs/review/<seg>_sheet.jpg. Each tile shows the full frame with the
mask tinted red and its bbox, plus a zoomed inset of the bbox region. Tile titles: segment index,
area, and a '!' flag when the area jumps more than 40% from the previous frame (a likely drift).
usage: review_masks.py [segment_id ...] [--n 20]
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "review"
TW = 420  # tile width


def tile(frame_path, mask_path, title):
    im = cv2.imread(str(ROOT / frame_path))
    m = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE) > 0
    ov = im.copy()
    ov[m] = (0.45 * ov[m] + 0.55 * np.array([0, 0, 255])).astype(np.uint8)
    cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(ov, cnts, -1, (0, 255, 255), max(1, im.shape[1] // 640))
    s = TW / im.shape[1]
    full = cv2.resize(ov, (TW, int(im.shape[0] * s)))
    if m.any():
        ys, xs = np.nonzero(m)
        x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
        cv2.rectangle(full, (int(x0 * s), int(y0 * s)), (int(x1 * s), int(y1 * s)), (0, 255, 0), 1)
        # zoom inset of bbox with margin, drawn on the raw frame (contour only) so edges are visible
        pad = int(0.25 * max(x1 - x0, y1 - y0)) + 8
        X0, Y0 = max(0, x0 - pad), max(0, y0 - pad)
        X1, Y1 = min(im.shape[1], x1 + pad), min(im.shape[0], y1 + pad)
        raw = im.copy()
        cv2.drawContours(raw, cnts, -1, (0, 255, 255), 1)
        crop = raw[Y0:Y1, X0:X1]
        ih = full.shape[0]
        iw = max(1, int(crop.shape[1] * ih / max(1, crop.shape[0])))
        inset = cv2.resize(crop, (min(iw, TW // 2), ih), interpolation=cv2.INTER_NEAREST)
    else:
        inset = np.zeros((full.shape[0], 60, 3), np.uint8)
    t = np.hstack([full, inset])
    bar = np.zeros((18, t.shape[1], 3), np.uint8)
    cv2.putText(bar, title, (3, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([bar, t])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("segs", nargs="*")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--frames", type=str, default="", help="comma-separated in-segment indices to show")
    ap.add_argument("--segments", default=str(ROOT / "data" / "segments.json"))
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    segs = {s["id"]: s for s in json.loads(Path(a.segments).read_text())}
    for sid in a.segs or sorted(k for k in segs if (ROOT / "data" / "auto_masks" / f"{k}.json").exists()):
        meta = json.loads((ROOT / "data" / "auto_masks" / f"{sid}.json").read_text())
        n = len(meta)
        flags = set()
        for i in range(1, n):
            p, c = meta[i - 1]["area"], meta[i]["area"]
            if (p == 0) != (c == 0) or (p and c and max(p, c) / min(p, c) > 1.4):
                flags.add(i)
        if a.frames:
            picks = [int(x) for x in a.frames.split(",")]
        else:
            picks = sorted(set(int(round(i * (n - 1) / (a.n - 1))) for i in range(a.n)) | set(sorted(flags)[:8]))
        src = segs[sid]["source"]
        tiles = []
        for i in picks:
            f = meta[i]["frame"]
            title = f"{sid}#{i} area={meta[i]['area']}{' !' if i in flags else ''}{' SKIP' if meta[i].get('skip') else ''}"
            tiles.append(tile(f, ROOT / "data" / "auto_masks" / src / f"{Path(f).stem}.png", title))
        W = max(t.shape[1] for t in tiles)
        tiles = [np.pad(t, ((0, 0), (0, W - t.shape[1]), (0, 0))) for t in tiles]
        cols = 4
        rows = [np.hstack(tiles[k:k + cols] + [np.zeros_like(tiles[0])] * (cols - len(tiles[k:k + cols])))
                for k in range(0, len(tiles), cols)]
        cv2.imwrite(str(OUT / f"{sid}_sheet.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
        print(f"{sid}: {n} frames, {sum(1 for x in meta if x['area'])} non-empty, flagged jumps at {sorted(flags)[:30]}")


if __name__ == "__main__":
    main()
