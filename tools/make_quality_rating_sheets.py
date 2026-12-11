"""Blind rating sheets for the subject-quality / backlight-severity reference (client feedback 2026-12-11: rank shots
the way a human director picks them -- clarity and observable detail of the target; graded backlight).

Frames: the single-box frames of the backlight test videos (outputs/backlight/tune/labels_meta.json, ~9 per video,
spread over time), the normally lit videos (tune/normal_meta.json, 10 per video, manifest windows left out) and the
three channels of the client's screenshot (wall A at 1:23; not marked). Shuffled, so every sheet mixes scenes.
Each tile: the full frame with the target box + a magnified crop of the target; nothing about any verdict.

-> outputs/backlight/ratings/sheets/R###.jpg, manifest.json (tile id -> video, t, box in 1920x1080 pixels)"""
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from make_backlight_grid import ALL  # noqa: E402
from make_backlight_wall import FONTS, TileReader  # noqa: E402

OUT = ROOT / "outputs/backlight/ratings"
T = ROOT / "outputs/backlight/tune"
FW, FH, CS, BAR = 480, 270, 270, 28
ANCHORS = [("Progress 96", 83.0, [946.7, 251.8, 1058.4, 996.8]), ("Mars 2020", 18.73, [765.9, 25.3, 881.9, 813.5]),
           ("Artemis II", 35.2, [902.8, 355.7, 949.3, 770.8])]


def spread(rows, k):
    rows = sorted(rows, key=lambda r: r["t"])
    if len(rows) <= k:
        return rows
    return [rows[int((j + 0.5) * len(rows) / k)] for j in range(k)]


def tile(im, box, tid, font):
    if im.shape[:2] != (1080, 1920):
        im = cv2.resize(im, (1920, 1080), interpolation=cv2.INTER_AREA)
    full = cv2.resize(im, (FW, FH), interpolation=cv2.INTER_AREA)
    x0, y0, x1, y1 = [v / 4 for v in box]
    cv2.rectangle(full, (int(x0) - 2, int(y0) - 2), (int(x1) + 2, int(y1) + 2), (255, 255, 0), 1)
    bx0, by0, bx1, by1 = box
    s = max(1.25 * max(bx1 - bx0, by1 - by0), 96)
    cx, cy = (bx0 + bx1) / 2, (by0 + by1) / 2
    pad = int(s) + 4
    big = cv2.copyMakeBorder(im, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    a, b = int(cx - s / 2) + pad, int(cy - s / 2) + pad
    crop = cv2.resize(big[b:b + int(s), a:a + int(s)], (CS, CS),
                      interpolation=cv2.INTER_AREA if s >= CS else cv2.INTER_CUBIC)
    t = np.hstack([full, np.full((FH, 4, 3), 25, np.uint8), crop])
    t = cv2.copyMakeBorder(t, 0, BAR, 0, 0, cv2.BORDER_CONSTANT, value=(25, 25, 25))
    p = Image.fromarray(t[..., ::-1])
    ImageDraw.Draw(p).text((8, FH + 2), tid, font=font, fill=(255, 255, 255))
    return np.asarray(p)[..., ::-1]


def main():
    (OUT / "sheets").mkdir(parents=True, exist_ok=True)
    font = ImageFont.truetype(next(str(f) for f in FONTS if f.exists()), 22)
    L = json.loads((T / "labels_meta.json").read_text())
    N = json.loads((T / "normal_meta.json").read_text())
    items = []
    byv = {}
    for r in L:
        if r["box"]:
            byv.setdefault(r["video"], []).append(r)
    for v, rs in byv.items():
        items += [("label", v, r["t"], [x * 4 for x in r["box"]]) for r in spread(rs, 9)]
    byn = {}
    for r in N:
        if r["box"] and not r["excluded"]:
            byn.setdefault(r["video"], []).append(r)
    for v, rs in byn.items():
        items += [("normal", v, r["t"], [x * 4 for x in r["box"]]) for r in spread(rs, 10)]
    items += [("label", v, t, b) for v, t, b in ANCHORS]
    random.Random(20261211).shuffle(items)
    items = items[: len(items) // 12 * 12] if len(items) % 12 > 6 else items
    files = dict(ALL)
    readers = {}
    manifest, tiles = {}, []
    for i, (src, v, t, box) in enumerate(items):
        tid = f"R{i // 12:03d}-{i % 12:02d}"
        if src == "label":
            rd = readers.setdefault(v, TileReader([(f, 0, None) for f in files[v]]))
            im = rd.frame(t)
        else:
            cap = cv2.VideoCapture(str(ROOT / "data/test_normal" / v))
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * (cap.get(cv2.CAP_PROP_FPS) or 25))))
            ok, im = cap.read()
            im = im if ok else None
        if im is None:
            print("missing", v, t)
            continue
        tiles.append(tile(im, box, tid, font))
        manifest[tid] = {"src": src, "video": v, "t": t, "box": box}
    ids = list(manifest)
    for s in range(0, len(ids), 12):
        chunk = tiles[s:s + 12]
        while len(chunk) % 2:
            chunk.append(np.zeros_like(chunk[0]))
        sheet = np.vstack([np.hstack([chunk[k], np.full((chunk[k].shape[0], 8, 3), 0, np.uint8), chunk[k + 1]])
                           for k in range(0, len(chunk), 2)])
        cv2.imwrite(str(OUT / "sheets" / f"R{s // 12:03d}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=0))
    print("tiles", len(manifest), "sheets", (len(ids) + 11) // 12)


if __name__ == "__main__":
    main()
