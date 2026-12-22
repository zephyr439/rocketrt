"""Final check on a blind test set (user 2026-12-15: test_web4, first and only use): frames for AI rubric labelling.
One frame per second of every clip where our tracking system held the rocket body (rocketrt.run --log; stands in for
the client's YOLO) and the box is at least MIN_FRAC of the picture height (the negative list), at most PER_CLIP per
clip spread over it; tiles as in tools/make_rubric_label_sheets.py, shuffled, no machine output shown. The labellers
also mark the scene (sky only or not), since the client's judge runs on sky frames only.
usage: make_blind_rubric_sheets.py --clips data/test_web4 --logs outputs/backlight/blind4/tracklogs --out outputs/backlight/blind4
       --windows data/bl_dev5/windows.json: the videos listed there (any container), only frames inside their windows
       (source seconds); --prefix / --seed for a new set"""
import argparse
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from make_backlight_wall import FONTS  # noqa: E402
from make_demo_label_sheets import sheet  # noqa: E402
from make_quality_rating_sheets import tile  # noqa: E402

MIN_FRAC = 0.15
PER_CLIP = 40
PER_SHEET = 12


def held_boxes(log):
    rows = {}
    for r in map(json.loads, open(log)):
        if r.get("status") == "LOCKED" and r.get("mode") == "body" and r.get("obb"):
            o = np.asarray(r["obb"], np.float32)
            rows[r["i"]] = [float(o[:, 0].min()), float(o[:, 1].min()), float(o[:, 0].max()), float(o[:, 1].max())]
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", required=True)
    ap.add_argument("--logs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--windows", default="", help="windows.json {name: {file, windows: [{start, end}]}}")
    ap.add_argument("--prefix", default="V", help="tile id prefix")
    ap.add_argument("--seed", type=int, default=20261215)
    ap.add_argument("--min-frac", type=float, default=MIN_FRAC, help="smallest box long side / picture height")
    a = ap.parse_args()
    out = Path(a.out)
    (out / "frames").mkdir(parents=True, exist_ok=True)
    (out / "sheets").mkdir(parents=True, exist_ok=True)
    items = []
    if a.windows:
        W = json.loads(Path(a.windows).read_text())
        clips = [(Path(a.clips) / w["file"], [(x["start"], x["end"]) for x in w["windows"]]) for _, w in sorted(W.items())]
    else:
        clips = [(c, None) for c in sorted(Path(a.clips).glob("*/clip*.mp4"))]
    for clip, wins in clips:
        log = Path(a.logs) / f"{clip.parent.name}__{clip.stem}.jsonl"
        if not log.exists():
            print("no log", log)
            continue
        boxes = held_boxes(log)
        cap = cv2.VideoCapture(str(clip))
        fps, w, h = cap.get(cv2.CAP_PROP_FPS) or 25.0, cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cand = [i for i in range(0, n, max(1, round(fps))) if i in boxes
                and max(boxes[i][2] - boxes[i][0], boxes[i][3] - boxes[i][1]) >= a.min_frac * min(w, h)
                and (wins is None or any(t0 <= i / fps <= t1 for t0, t1 in wins))]
        if len(cand) > PER_CLIP:
            cand = [cand[int((j + 0.5) * len(cand) / PER_CLIP)] for j in range(PER_CLIP)]
        s = (1920.0 / w, 1080.0 / h) * 2             # the frame is stretched to 1920x1080: x and y scale apart (4:3 clips)
        for i in cand:
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, im = cap.read()
            if not ok:
                continue
            if im.shape[:2] != (1080, 1920):
                im = cv2.resize(im, (1920, 1080), interpolation=cv2.INTER_AREA if w > 1920 else cv2.INTER_CUBIC)
            sid = f"{clip.parent.name}__{clip.stem}__{i}"
            p = out / "frames" / f"{sid}.jpg"
            cv2.imwrite(str(p), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
            items.append({"clip": f"{clip.parent.name}/{clip.name}", "video": clip.parent.name, "frame": i,
                          "t": round(i / fps, 3), "box": [round(v * k, 1) for v, k in zip(boxes[i], s)], "path": str(p)})
        print(f"{clip.parent.name}/{clip.name}: {len(boxes)} held frames, {len(cand)} sampled", flush=True)
    random.Random(a.seed).shuffle(items)
    font = ImageFont.truetype(next(str(f) for f in FONTS if f.exists()), 18)
    man = {}
    for n in range(0, len(items), PER_SHEET):
        tiles = []
        for j, it in enumerate(items[n:n + PER_SHEET]):
            tid = f"{a.prefix}{n // PER_SHEET:03d}-{j:02d}"
            tiles.append(tile(cv2.imread(it["path"]), it["box"], tid, font))
            man[tid] = it
        cv2.imwrite(str(out / "sheets" / f"{a.prefix}{n // PER_SHEET:03d}.jpg"), sheet(tiles), [cv2.IMWRITE_JPEG_QUALITY, 92])
    (out / "manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=1))
    print(f"{len(items)} tiles on {(len(items) + PER_SHEET - 1) // PER_SHEET} sheets")


if __name__ == "__main__":
    main()
