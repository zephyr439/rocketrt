"""Side-by-side monitor wall at real speed: the same videos twice, left with the object box of a plain single-frame
detector (stands in for the client's YOLO: one axis-aligned box per frame, nothing when it misses), right with the
full rocketrt tracking system (rotated box from detection + tracking + exhaust reasoning + lock-on). Both boxes go
into the same backlight judge (rocketrt.backlight). Videos are split into pages of rows x cols per side; a page
lasts as long as its longest video (shorter ones loop, the tracker restarts on each loop).

usage: make_backlight_compare.py --page 0 [--pages-of 15] [--segments rocket_segments.json] [--out page0.mp4]
  by default only the time spans with a rocket on screen are played (tools/find_rocket_segments.py)
  per-frame records (both versions) go next to the video as .jsonl for counting
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from make_backlight_grid import ALL, LEVEL_COL, LEVEL_ZH  # noqa: E402
from make_backlight_wall import FONTS, TileReader  # noqa: E402
from rocketrt.backlight import TYPES_ZH, Target, analyze  # noqa: E402

FFMPEG = str(Path(sys.executable).parent / "ffmpeg")
FPS = 25
SHAPE = (1080, 1920)          # every frame is brought to 1080p (all sources are 16:9); the engines are fixed-size


def source_time(rd, tl):
    """(video file, time in that file) shown at page time tl (same mapping as TileReader.frame)."""
    t = tl % rd.total
    for p, fps, t0, t1 in rd.segs:
        if t < t1 - t0:
            return str(Path(p).relative_to(ROOT)), t0 + t
        t -= t1 - t0
    p, fps, t0, t1 = rd.segs[-1]
    return str(Path(p).relative_to(ROOT)), t1


def make_pipeline(det, fb, rel, lockon):
    from rocketrt.pipeline import Pipeline
    p = Pipeline(det, fallback=fb, relation=rel, tracker="hybrid", lockon=lockon, show_inset=False)
    p.reset(SHAPE[::-1], FPS)
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--page", type=int, default=0)
    ap.add_argument("--pages-of", type=int, default=15)
    ap.add_argument("--cols", type=int, default=3)
    ap.add_argument("--out", default="")
    ap.add_argument("--max-seconds", type=float, default=0, help="cut the page short (testing)")
    ap.add_argument("--min-seconds", type=float, default=8.0, help="a page lasts at least this long (short clips loop)")
    ap.add_argument("--start", type=float, default=0, help="render from this page time (s); trackers are warmed up "
                    "on the 2 s before it, so a page can be rendered in parts in parallel and joined")
    ap.add_argument("--end", type=float, default=0, help="render up to this page time (s)")
    ap.add_argument("--segments", default=str(ROOT / "outputs/backlight/rocket_segments.json"),
                    help="rocket-on-screen spans per video ('' = whole videos)")
    a = ap.parse_args()
    from rocketrt.detector import RocketDetector
    from rocketrt.paths import lockon_weights, obb_weights, relation_weights, seg_weights
    from rocketrt.relation import RelationModel
    from rocketrt.targets import OurRocketTargets

    segs = json.loads(Path(a.segments).read_text()) if a.segments else None
    if segs is not None:      # only the time spans with a rocket on screen (tools/find_rocket_segments.py)
        vids = [(title, [(ROOT / f, t0, t1) for f, t0, t1 in segs[title]]) for title, _ in ALL if segs.get(title)]
    else:
        vids = [(title, [(f, 0, None) for f in files]) for title, files in ALL]
    vids = sorted(vids, key=lambda v: -TileReader(v[1]).total)                               # longest first
    page = vids[a.page * a.pages_of:(a.page + 1) * a.pages_of]
    out = Path(a.out or ROOT / f"outputs/backlight/compare/page{a.page}.mp4")
    out.parent.mkdir(parents=True, exist_ok=True)
    cols, rows = a.cols, (a.pages_of + a.cols - 1) // a.cols          # fixed layout: every part has the same size
    TW = 1920 // (2 * cols) // 2 * 2
    TH = TW * 9 // 16 // 2 * 2
    BAR, HEAD = 26, 50
    W, H = 2 * cols * TW, HEAD + rows * (TH + BAR)
    H += H % 2
    font = next(str(f) for f in FONTS if f.exists())
    f_title, f_stat, f_head, f_small = (ImageFont.truetype(font, s) for s in (14, 15, 19, 14))

    single = OurRocketTargets()                                        # left: one box per frame, no memory
    det = RocketDetector(str(seg_weights()), frame_shape=SHAPE)        # right: the tracking system
    fb = RocketDetector(str(obb_weights()), frame_shape=SHAPE) if obb_weights() else None
    rel = RelationModel(str(relation_weights())) if relation_weights() else None
    lk = str(lockon_weights()) if lockon_weights() else None
    readers = [TileReader(sg) for _, sg in page]
    pipes = [make_pipeline(det, fb, rel, lk) for _ in page]
    last_t = [-1.0] * len(page)
    dur = max(a.min_seconds, max(r.total for r in readers))
    if a.max_seconds:
        dur = min(dur, a.max_seconds)
    n_out = int((min(dur, a.end) if a.end else dur) * FPS)
    k0 = int(a.start * FPS)
    for k in range(max(0, k0 - 2 * FPS), k0):          # warm-up: trackers see the 2 s before the start
        for i, rd in enumerate(readers):
            tl = (k / FPS) % rd.total
            if tl < last_t[i]:
                pipes[i] = make_pipeline(det, fb, rel, lk)
            last_t[i] = tl
            im = rd.frame(k / FPS)
            if im is not None:
                if im.shape[:2] != SHAPE:
                    im = cv2.resize(im, SHAPE[::-1], interpolation=cv2.INTER_AREA)
                pipes[i].step(int(tl * FPS), im)
    enc = subprocess.Popen([FFMPEG, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
                            "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "24", "-preset", "medium",
                            "-pix_fmt", "yuv420p", str(out)], stdin=subprocess.PIPE)
    logf = open(out.with_suffix(".jsonl"), "w")
    t_start = time.time()
    for k in range(k0, n_out):
        t = k / FPS
        canvas = np.zeros((H, W, 3), np.uint8)
        texts = []
        for i, ((title, _), rd) in enumerate(zip(page, readers)):
            tl = t % rd.total
            if tl < last_t[i]:                                           # looped: the tracker starts over
                pipes[i] = make_pipeline(det, fb, rel, lk)
            last_t[i] = tl
            im = rd.frame(t)
            if im is None:
                continue
            if im.shape[:2] != SHAPE:
                im = cv2.resize(im, SHAPE[::-1], interpolation=cv2.INTER_AREA)
            # left: single-frame detector box
            sb = [x for x in single(im) if x.kind != "attached"][:1]
            r_l = analyze(im, [Target(box=x.box) for x in sb])
            # right: tracker's rotated box
            _, rec = pipes[i].step(int(tl * FPS), im.copy())            # it draws on the frame it gets
            obb = np.array(rec["obb"], np.float32) if "obb" in rec and rec["status"] != "SEARCH" else None
            tb = [Target(box=(*obb.min(0), *obb.max(0)), poly=obb)] if obb is not None else []
            r_r = analyze(im, tb)
            src, src_t = source_time(rd, tl)
            logf.write(json.dumps({"k": k, "video": title, "t": round(tl, 2), "src": src, "src_t": round(src_t, 3),
                                   "single": {"box": [round(float(v), 1) for v in sb[0].box] if sb else None, "score": round(r_l.score, 3), "level": r_l.level},
                                   "track": {"obb": None if obb is None else np.round(obb, 1).tolist(), "status": rec["status"],
                                             "score": round(r_r.score, 3), "level": r_r.level}}, ensure_ascii=False) + "\n")
            for side, res, boxes in ((0, r_l, sb), (1, r_r, obb)):
                c0 = side * cols * TW + (i % cols) * TW
                r0 = HEAD + (i // cols) * (TH + BAR)
                s = TW / SHAPE[1]
                tile = cv2.resize(im, (TW, TH), interpolation=cv2.INTER_AREA)
                if side == 0 and boxes:
                    x0, y0, x1, y1 = (np.array(boxes[0].box) * s).astype(int)
                    cv2.rectangle(tile, (x0, y0), (x1, y1), (255, 220, 0), 1)
                if side == 1 and boxes is not None:
                    cv2.polylines(tile, [np.round(boxes * s).astype(np.int32)], True, (60, 255, 60), 1, cv2.LINE_AA)
                    if "nose" in rec:
                        cv2.circle(tile, tuple(int(v * s) for v in rec["nose"]), 2, (0, 0, 255), -1)
                lv = res.level
                col = LEVEL_COL[lv]
                cv2.rectangle(tile, (2, 2), (int(f_title.getlength(title)) + 10, 20), (18, 18, 18), -1)
                cv2.rectangle(tile, (0, 0), (TW - 1, TH - 1), col, 2 + lv)
                block = np.full((TH + BAR, TW, 3), 18, np.uint8)
                block[:TH] = tile
                canvas[r0:r0 + TH + BAR, c0:c0 + TW] = block
                has = (bool(boxes) if side == 0 else boxes is not None)
                typ = TYPES_ZH.get(res.cue, res.cue) if lv >= 1 else ""
                texts += [((c0 + 6, r0 + 3), title, f_title, (255, 255, 255)),
                          ((c0 + 5, r0 + TH + 4), f"{LEVEL_ZH[lv]} {res.score:.2f} {typ}", f_stat, col[::-1]),
                          ((c0 + TW - 52, r0 + TH + 6), "有框" if has else "无框", f_small,
                           (190, 190, 190) if has else (120, 160, 255))]
        cv2.line(canvas, (cols * TW, HEAD - 4), (cols * TW, H), (255, 255, 255), 2)
        pim = Image.fromarray(canvas[..., ::-1])
        d = ImageDraw.Draw(pim)
        d.text((10, 6), "左：单帧检测的正矩形框（模拟客户 YOLO，一帧一个框，漏检就没有框）", font=f_head, fill=(255, 220, 120))
        d.text((cols * TW + 10, 6), "右：本项目完整跟踪系统的旋转框（检测 + 跟踪 + 尾焰推算）", font=f_head, fill=(140, 255, 140))
        x = 10
        for lv in range(4):
            d.rectangle([x, 31, x + 12, 43], fill=LEVEL_COL[lv][::-1])
            d.text((x + 16, 28), LEVEL_ZH[lv], font=f_small, fill=(230, 230, 230))
            x += 70
        d.text((x + 10, 28), f"第 {a.page + 1} 页 · 原速播放 · 两边是同一帧，只是目标框来源不同；逆光判别完全一样", font=f_small, fill=(210, 210, 210))
        for xy, txt, fnt, fill in texts:
            d.text(xy, txt, font=fnt, fill=fill)
        enc.stdin.write(np.ascontiguousarray(np.asarray(pim)[..., ::-1]).tobytes())
        if (k + 1 - k0) % 250 == 0:
            el = time.time() - t_start
            done = k + 1 - k0
            print(f"  {done}/{n_out - k0} frames, {el / done:.2f} s per frame, about {el / done * (n_out - k - 1) / 60:.0f} min left", flush=True)
    enc.stdin.close()
    enc.wait()
    logf.close()
    print(out)


if __name__ == "__main__":
    main()
