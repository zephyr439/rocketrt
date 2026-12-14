"""Blind AI labelling of the client demo, frame by frame (user 2026-12-13: label every moment of the demo videos for
clarity and for whether it is the wanted scene, then measure the machine against it and find why it fails).

Frames
  D  the sky-only demo (outputs/backlight/sky_demo/wall_{A,B}.jsonl): every tile's source frames, one per second of
     source time (consecutive frames at 25 fps are near copies), with the box the demo used (our tracker standing in
     for the client's YOLO; no box = the demo did not judge that frame);
  P  the earlier full-length demo, the parts NOT in the sky demo (rocket spans of outputs/backlight/rocket_segments.json
     outside the sky spans): one frame every 2 s (0.5 s for the short client clips) -- checks the sky-only cut.
Each tile = the full frame with the box (left) + a magnified crop of the box (right), as in the earlier rating
batches; tiles without a box show a 2x crop of the picture centre and the words NO BOX. Tiles are shuffled over the
sheets (seeded); the sheets show nothing of the machine's results.
Also a reference sheet R000.jpg: 12 shots of the second rating batch with the three raters' median scores printed,
for every labeller to calibrate on.

-> outputs/backlight/demo_labels/sheets/L###.jpg, R000.jpg, manifest.json {tile id: {...}}, frames/<id>.jpg (1080p,
   for re-measuring the judge on exactly the labelled picture)

usage: make_demo_label_sheets.py [--step 1.0] [--prev-step 2.0]"""
import argparse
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
from make_backlight_live_mosaic import tracker_box  # noqa: E402
from make_backlight_wall import FONTS  # noqa: E402
from make_quality_rating_sheets import BAR, CS, FH, FW, tile  # noqa: E402

OUT = ROOT / "outputs/backlight/demo_labels"
PER_SHEET = 12


def nobox_tile(im, tid, font):
    if im.shape[:2] != (1080, 1920):
        im = cv2.resize(im, (1920, 1080), interpolation=cv2.INTER_AREA)
    full = cv2.resize(im, (FW, FH), interpolation=cv2.INTER_AREA)
    c = im[540 - 270:540 + 270, 960 - 270:960 + 270]                 # picture centre, 540 px -> CS: about 2x of `full`
    crop = cv2.resize(c, (CS, CS), interpolation=cv2.INTER_AREA)
    t = np.hstack([full, np.full((FH, 4, 3), 25, np.uint8), crop])
    t = cv2.copyMakeBorder(t, 0, BAR, 0, 0, cv2.BORDER_CONSTANT, value=(25, 25, 25))
    p = Image.fromarray(t[..., ::-1])
    d = ImageDraw.Draw(p)
    d.text((8, FH + 2), tid + "   NO BOX (centre crop)", font=font, fill=(255, 200, 120))
    return np.asarray(p)[..., ::-1]


def sheet(tiles):
    blank = np.zeros_like(tiles[0])
    tiles = tiles + [blank] * (-len(tiles) % 2)
    rows = [np.hstack([tiles[i], np.full((tiles[i].shape[0], 8, 3), 0, np.uint8), tiles[i + 1]])
            for i in range(0, len(tiles), 2)]
    return np.vstack([np.vstack([r, np.zeros((6, r.shape[1], 3), np.uint8)]) for r in rows])


def grab(path, times):
    """{t: 1080p frame} for the times in this file (frame index int(t * fps), sequential reads)"""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    out, pos = {}, -1
    for t in sorted(times):
        want = int(t * fps + 1e-6)
        if want < pos or want - pos > 60:
            cap.set(cv2.CAP_PROP_POS_FRAMES, want)
            pos = want - 1
        im = None
        while pos < want:
            ok, im = cap.read()
            if not ok:
                im = None
                break
            pos += 1
        if im is not None:
            if im.shape[:2] != (1080, 1920):
                im = cv2.resize(im, (1920, 1080), interpolation=cv2.INTER_AREA)
            out[t] = im
    cap.release()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", type=float, default=1.0)
    ap.add_argument("--prev-step", type=float, default=2.0)
    a = ap.parse_args()
    for d in ("sheets", "frames"):
        (OUT / d).mkdir(parents=True, exist_ok=True)
    font = ImageFont.truetype(next(str(f) for f in FONTS if f.exists()), 22)

    # D: the sky demo, one frame per second of source time per video
    seen = {}
    for w in "AB":
        for line in open(ROOT / f"outputs/backlight/sky_demo/wall_{w}.jsonl"):
            r = json.loads(line)
            seen.setdefault((r["video"], r["src"]), {})[r["src_t"]] = r
    items = []
    for (video, src), d in seen.items():
        last = -9.0
        for t in sorted(d):
            if t >= last + a.step - 1e-6:
                r = d[t]
                items.append({"part": "D", "video": video, "src": src, "t": t, "box": r.get("box"),
                              "machine": {k: r.get(k) for k in ("score", "level", "quality", "issue")} if r.get("box") else None})
                last = t
    # P: rocket spans outside the sky spans (the earlier full-length demo)
    rocket = json.loads((ROOT / "outputs/backlight/rocket_segments.json").read_text())
    sky = json.loads((ROOT / "outputs/backlight/sky_segments.json").read_text())
    for video, spans in rocket.items():
        if video.startswith("_"):
            continue
        step = 0.5 if video.startswith("客户") else a.prev_step
        for src, t0, t1 in spans:
            sk = [(s0, s1) for p, s0, s1 in sky.get(video, []) if Path(p).name == Path(src).name]
            for t in np.arange(t0 + step / 2, t1, step):
                t = round(float(t), 2)
                if any(s0 - 0.5 <= t <= s1 + 0.5 for s0, s1 in sk):
                    continue
                items.append({"part": "P", "video": video, "src": src, "t": t,
                              "box": tracker_box(ROOT / src, t, 1920), "machine": None})
    print(f"{sum(i['part'] == 'D' for i in items)} demo frames, {sum(i['part'] == 'P' for i in items)} earlier-demo frames")

    random.Random(20261213).shuffle(items)
    byfile = {}
    for i, it in enumerate(items):
        it["id"] = f"L{i // PER_SHEET:03d}-{i % PER_SHEET:02d}"
        byfile.setdefault(it["src"], []).append(it)
    tiles = {}
    for n, (src, its) in enumerate(byfile.items()):
        ims = grab(ROOT / src, [it["t"] for it in its])
        for it in its:
            im = ims.get(it["t"])
            if im is None:
                print("  no frame:", src, it["t"])
                continue
            cv2.imwrite(str(OUT / "frames" / f"{it['id']}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
            tiles[it["id"]] = tile(im, it["box"], it["id"], font) if it["box"] else nobox_tile(im, it["id"], font)
        print(f"  decoded {n + 1}/{len(byfile)} files", flush=True)
    items = [it for it in items if it["id"] in tiles]
    ids = [it["id"] for it in items]
    for s in range(0, len(ids), PER_SHEET):
        cv2.imwrite(str(OUT / "sheets" / f"{ids[s][:4]}.jpg"), sheet([tiles[i] for i in ids[s:s + PER_SHEET]]),
                    [cv2.IMWRITE_JPEG_QUALITY, 88])
    (OUT / "manifest.json").write_text(json.dumps({it["id"]: {k: v for k, v in it.items() if k != "id"} for it in items},
                                                  ensure_ascii=False, indent=0))
    print(f"{len(items)} tiles on {(len(ids) + PER_SHEET - 1) // PER_SHEET} sheets")

    # reference sheet: rating batch 2 shots with the median of the three raters
    man = json.loads((ROOT / "outputs/backlight/ratings2/manifest.json").read_text())
    R = [json.loads((ROOT / f"outputs/backlight/ratings2/rater_{x}.json").read_text()) for x in "ABC"]
    med = {k: {f: int(np.median([r[k][f] for r in R])) for f in ("q", "bl", "glare")} for k in man if all(k in r for r in R)}
    notes = {k: " / ".join(r[k].get("note", "") for r in R) for k in med}
    pick, used = [], set()
    want = [("q", 9), ("q", 8), ("q", 7), ("q", 6), ("q", 5), ("q", 4), ("q", 3), ("q", 2), ("q", 1), ("bl", 3), ("glare", 2), ("blur", 1)]
    for f, v in want:
        cands = [k for k in med if k not in used and (("blur" in notes[k] or "soft" in notes[k]) if f == "blur" else med[k][f] == v)]
        if cands:
            k = sorted(cands)[len(cands) // 2]
            pick.append(k); used.add(k)
    ref = []
    for k in pick:
        p = ROOT / "outputs/backlight/ratings2/frames" / f"{k}.jpg"
        im = cv2.imread(str(p))
        if im is None:
            continue
        m = med[k]
        ref.append(tile(im, man[k]["box"], f"REF  q {m['q']}  bl {m['bl']}  glare {m['glare']}", font))
    if ref:
        cv2.imwrite(str(OUT / "sheets" / "R000.jpg"), sheet(ref), [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(f"reference sheet: {len(ref)} shots", [(k, med[k]) for k in pick])


if __name__ == "__main__":
    main()
