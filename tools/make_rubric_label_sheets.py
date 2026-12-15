"""Blind AI labelling with two separate rubrics (client 2026-12-14: a dark rocket in a grey overcast sky "is not
backlight, but the subject is clearly darker than its surroundings, so the picture is poor; given a choice I would
pick another"; user: pure backlight in one rubric, how well the picture shows the rocket in another, then a total).

Frames: sky frames whose rocket box is at least 15 % of the picture height (smaller boxes are not judged):
  - the demo frame labels (outputs/backlight/demo_labels, part D, scene sky, box on the body);
  - the two rating batches (sky shots);
  - extra frames from the 2026-12-14 demo for videos with fewer than MIN_PER_VIDEO such frames above (spread over
    their judged spans, boxes from tools/fill_sky_boxes.py).
Each tile = the full frame with the box + a magnified crop of the box (as in the earlier batches), under a neutral id;
tiles are shuffled over the sheets; nothing of the machine's results is shown.

-> outputs/backlight/rubric_labels/sheets/S###.jpg, manifest.json {tile id: {set, video, src id, box, path}},
   frames/<id>.jpg for the extra frames
usage: python tools/make_rubric_label_sheets.py"""
import collections
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from eval_demo_labels import consensus, labels  # noqa: E402
from fit_quality import shots  # noqa: E402
from make_backlight_wall import FONTS  # noqa: E402
from make_demo_label_sheets import sheet  # noqa: E402
from make_quality_rating_sheets import tile  # noqa: E402

OUT = ROOT / "outputs/backlight/rubric_labels"
PER_SHEET = 12
MIN_FRAC = 0.15
MIN_PER_VIDEO = 12


def size(b):
    return max(b[2] - b[0], b[3] - b[1]) / 1080.0


def items():
    out = []
    D = ROOT / "outputs/backlight/demo_labels"
    man = json.loads((D / "manifest.json").read_text())
    C = consensus(labels())
    for k, m in man.items():
        c = C.get(k)
        if m["part"] != "D" or not m["box"] or not c or c["scene"] != "S" or c["box"] not in ("ok", "loose"):
            continue
        if size(m["box"]) >= MIN_FRAC:
            out.append({"set": "DM", "video": m["video"], "src_id": k, "box": m["box"], "path": str(D / "frames" / f"{k}.jpg"),
                        "src": m["src"], "t": m["t"]})
    for s in shots():
        if not s["sky"] or s["check"] == "client example":
            continue
        b = s["box"][0] if isinstance(s["box"][0], (list, tuple)) else s["box"]
        if size(b) >= MIN_FRAC:
            out.append({"set": "R2" if "ratings2" in str(s["path"]) else "R1", "video": s["video"], "src_id": s["id"],
                        "box": list(b), "path": str(s["path"])})
    # extra frames from the current demo for under-represented videos
    have = collections.Counter(it["video"] for it in out)
    segs = json.loads((ROOT / "outputs/backlight/sky_segments_boxed.json").read_text())
    boxes = json.loads((ROOT / "outputs/backlight/sky_demo/boxes_filled.json").read_text())
    (OUT / "frames").mkdir(parents=True, exist_ok=True)
    for title, ss in segs.items():
        if title.startswith("_") or have[title] >= MIN_PER_VIDEO:
            continue
        cand = []
        for f, t0, t1 in ss:
            cap = cv2.VideoCapture(str(ROOT / f))
            fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            sc = 1920.0 / cap.get(cv2.CAP_PROP_FRAME_WIDTH)
            for i in range(int(t0 * fps + 1e-6), int(t1 * fps + 1e-6) + 1, int(fps)):     # one per second
                b = boxes[f].get(str(i))
                if b and size([v * sc for v in b[:4]]) >= MIN_FRAC:
                    cand.append((f, i, [v * sc for v in b[:4]], fps))
        need = MIN_PER_VIDEO - have[title]
        pick = [cand[int((j + 0.5) * len(cand) / need)] for j in range(need)] if len(cand) > need else cand
        for f, i, b, fps in pick:
            cap = cv2.VideoCapture(str(ROOT / f))
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, im = cap.read()
            if not ok:
                continue
            if im.shape[:2] != (1080, 1920):
                im = cv2.resize(im, (1920, 1080), interpolation=cv2.INTER_AREA)
            sid = f"N_{Path(f).parent.name}_{i}"
            p = OUT / "frames" / f"{sid}.jpg"
            cv2.imwrite(str(p), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
            out.append({"set": "NV", "video": title, "src_id": sid, "box": [round(v, 1) for v in b], "path": str(p),
                        "src": f, "t": round(i / fps, 3)})
    return out


def main():
    its = items()
    rng = random.Random(20261214)
    rng.shuffle(its)
    font = ImageFont.truetype(next(str(f) for f in FONTS if f.exists()), 18)
    (OUT / "sheets").mkdir(parents=True, exist_ok=True)
    man = {}
    for n in range(0, len(its), PER_SHEET):
        tiles = []
        for j, it in enumerate(its[n:n + PER_SHEET]):
            tid = f"U{n // PER_SHEET:03d}-{j:02d}"
            im = cv2.imread(it["path"])
            tiles.append(tile(im, it["box"], tid, font))
            man[tid] = it
        cv2.imwrite(str(OUT / "sheets" / f"S{n // PER_SHEET:03d}.jpg"), sheet(tiles), [cv2.IMWRITE_JPEG_QUALITY, 92])
    (OUT / "manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=1))
    c = collections.Counter(it["set"] for it in its)
    print(f"{len(its)} tiles on {(len(its) + PER_SHEET - 1) // PER_SHEET} sheets: {dict(c)}; videos {len(set(it['video'] for it in its))}")


if __name__ == "__main__":
    main()
