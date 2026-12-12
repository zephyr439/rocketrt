"""Second blind rating batch: sky-only shots (client 2026-12-12: the judge runs only once the rocket is in the sky;
large strong light sources and lens flare are negative cases too). Frames marked sky-only (S) by both labellers
(tools/sky_only.py), up to PER_VIDEO per video spread over time, not within 1.5 s of a shot already rated in batch 1.
Object box (stands in for the client's YOLO box): development videos -- the axis-aligned box of the full tracker's
fresh body detection in that frame (outputs/backlight/tracklogs: status LOCKED, body, no missed frames; the plain
single-frame detector misses most distant rockets in the sky); normally lit videos -- the single-frame detector. Same tile layout as
batch 1 (full frame with box + magnified crop), shuffled.

-> outputs/backlight/ratings2/sheets/Q###.jpg, manifest.json, frames/ (1080p, for re-measuring)"""
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from make_backlight_grid import ALL  # noqa: E402
from make_backlight_wall import FONTS, TileReader  # noqa: E402
from make_quality_rating_sheets import tile  # noqa: E402
from sky_only import D as SKY_DIR, SkyMarks  # noqa: E402

OUT = ROOT / "outputs/backlight/ratings2"
PER_VIDEO = 14
# client-group example of a negative case (君琪 2026-12-12: large strong light source and lens flare), cut from the chat
# screenshot (651x360), scaled to 1080p; not marked on the sheet
EXTRA = [("君琪 shuttle flare", ROOT / "outputs/backlight/client_feedback/junqi_shuttle_flare.png", (365, 172, 398, 212))]
_LOGS = {}


def tracker_box(path, t):
    """axis-aligned box (1920x1080 pixels) of the tracker's fresh body detection at time t in this file, or None"""
    path = Path(path)
    log = ROOT / "outputs/backlight/tracklogs" / f"{path.parent.name}__{path.stem}.jsonl"
    if log not in _LOGS:
        cap = cv2.VideoCapture(str(path))
        fps, w = cap.get(cv2.CAP_PROP_FPS) or 25.0, cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        rows = {}
        if log.exists():
            for line in open(log):
                r = json.loads(line)
                if r.get("status") == "LOCKED" and r.get("det_kind") == "body" and r.get("miss", 1) == 0 and r.get("obb"):
                    rows[r["i"]] = np.asarray(r["obb"], np.float32) * (1920.0 / w)
        _LOGS[log] = (fps, rows)
    fps, rows = _LOGS[log]
    i = int(t * fps)
    for j in (i, i - 1, i + 1):
        if j in rows:
            o = rows[j]
            return [float(o[:, 0].min()), float(o[:, 1].min()), float(o[:, 0].max()), float(o[:, 1].max())]
    return None


def dev_file_time(rd, t):
    for p, _, t0, t1 in rd.segs:
        if t < t1 - t0:
            return p, t0 + t
        t -= t1 - t0
    return rd.segs[-1][0], rd.segs[-1][3]


def main():
    (OUT / "sheets").mkdir(parents=True, exist_ok=True)
    (OUT / "frames").mkdir(exist_ok=True)
    font = ImageFont.truetype(next(str(f) for f in FONTS if f.exists()), 22)
    from rocketrt.targets import OurRocketTargets
    det = OurRocketTargets()
    sky = SkyMarks()
    man = json.loads((SKY_DIR / "manifest.json").read_text())
    rated = json.loads((ROOT / "outputs/backlight/ratings/manifest.json").read_text())
    rated_t = {}
    for m in rated.values():
        rated_t.setdefault(m["video"], []).append(m["t"])
    files = dict(ALL)
    cand = {}
    for k, m in man.items():
        if sky.mark(m["video"], m["t"]) == "S" and not any(abs(m["t"] - t) < 1.5 for t in rated_t.get(m["video"], [])):
            cand.setdefault((m["video"], m["src"]), []).append(m["t"])
    items = []
    for (v, src), ts in sorted(cand.items()):
        ts.sort()
        rd = TileReader([(f, 0, None) for f in files[v]]) if src == "dev" else None
        picked = []
        # walk the candidates spread over time, keep the ones the detector finds a box in
        k = 4
        order = [ts[j] for r in range(k) for j in range(r, len(ts), k)]      # spread first, then fill in
        for t in order:
            if len(picked) >= PER_VIDEO:
                break
            if src == "dev":
                im = rd.frame(t)
            else:
                cap = cv2.VideoCapture(str(ROOT / "data/test_normal" / v))
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * (cap.get(cv2.CAP_PROP_FPS) or 25))))
                ok, im = cap.read()
                im = im if ok else None
            if im is None:
                continue
            if im.shape[:2] != (1080, 1920):
                im = cv2.resize(im, (1920, 1080), interpolation=cv2.INTER_AREA)
            if src == "dev":
                box = tracker_box(*dev_file_time(rd, t))
            else:
                b = [x for x in det(im) if x.kind != "attached"][:1]
                box = list(b[0].box) if b else None
            if box and min(box[2] - box[0], box[3] - box[1]) >= 2:
                picked.append((v, src, t, [round(float(x), 1) for x in box], im))
        items += picked
        print(v, src, len(ts), "sky frames ->", len(picked), flush=True)
    for name, path, b in EXTRA:
        im0 = cv2.imread(str(path))
        sx, sy = 1920 / im0.shape[1], 1080 / im0.shape[0]
        items.append((name, "client", 0.0, [b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy],
                      cv2.resize(im0, (1920, 1080), interpolation=cv2.INTER_CUBIC)))
    random.Random(20261212).shuffle(items)
    manifest, tiles = {}, []
    for i, (v, src, t, box, im) in enumerate(items):
        tid = f"Q{i // 12:03d}-{i % 12:02d}"
        tiles.append(tile(im, box, tid, font))
        cv2.imwrite(str(OUT / "frames" / f"{tid}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
        manifest[tid] = {"src": src, "video": v, "t": t, "box": box}
    for s in range(0, len(tiles), 12):
        chunk = tiles[s:s + 12]
        while len(chunk) % 2:
            chunk.append(np.zeros_like(chunk[0]))
        sheet = np.vstack([np.hstack([chunk[k], np.zeros((chunk[k].shape[0], 8, 3), np.uint8), chunk[k + 1]])
                           for k in range(0, len(chunk), 2)])
        cv2.imwrite(str(OUT / "sheets" / f"Q{s // 12:03d}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=0))
    print("tiles", len(manifest), "sheets", (len(manifest) + 11) // 12)


if __name__ == "__main__":
    main()
