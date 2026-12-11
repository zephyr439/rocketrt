"""Monitor wall rendered straight from the videos: every tile shows the frame, the object box of a plain single-frame
detector (stands in for the client's YOLO: one axis-aligned box per frame, nothing when it misses), the backlight
verdict, and the MEASURED time of the backlight judgement of that very frame (rocketrt.backlight.analyze on the
1080p frame, one CPU thread, the detector not included). Only the rocket-on-screen spans are played
(tools/find_rocket_segments.py); videos are ordered longest first, shorter ones loop. No tracker, so it is light.

usage: make_backlight_live_mosaic.py --videos 0-15 --cols 4 --rows 4 --out wall_A.mp4
  --videos: indices into the longest-first list (printed at start), e.g. 0-15 or 16-25,27,28
  --rows:   pad the grid to this many rows (black), so walls of different sizes can be joined
  per-frame records (box, level, score, judge ms) go next to the video as .jsonl"""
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
from make_backlight_compare import SHAPE, source_time  # noqa: E402
from make_backlight_grid import ALL, LEVEL_COL, LEVEL_ZH  # noqa: E402
from make_backlight_wall import FONTS, TileReader  # noqa: E402
from rocketrt.backlight import TYPES_ZH, Target, analyze  # noqa: E402

FFMPEG = str(Path(sys.executable).parent / "ffmpeg")
FPS = 25
TW, TH, BAR, HEAD = 480, 270, 26, 50


def parse_idx(s):
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b) + 1)) if b else [int(a)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", required=True)
    ap.add_argument("--cols", type=int, default=4)
    ap.add_argument("--rows", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-seconds", type=float, default=8.0)
    ap.add_argument("--max-seconds", type=float, default=0, help="cut short (testing)")
    ap.add_argument("--segments", default=str(ROOT / "outputs/backlight/rocket_segments.json"))
    a = ap.parse_args()
    cv2.setNumThreads(1)                   # same condition as the speed numbers in the README (one CPU thread)
    from rocketrt.targets import OurRocketTargets

    segs = json.loads(Path(a.segments).read_text())
    vids = [(title, [(ROOT / f, t0, t1) for f, t0, t1 in segs[title]]) for title, _ in ALL if segs.get(title)]
    vids = sorted(vids, key=lambda v: -TileReader(v[1]).total)
    page = [vids[i] for i in parse_idx(a.videos)]
    print("videos:", ", ".join(t for t, _ in page), flush=True)
    readers = [TileReader(sg) for _, sg in page]
    rows = max(a.rows, (len(page) + a.cols - 1) // a.cols)
    W, H = a.cols * TW, HEAD + rows * (TH + BAR)
    H += H % 2
    dur = max(a.min_seconds, max(r.total for r in readers))
    if a.max_seconds:
        dur = min(dur, a.max_seconds)
    n_out = int(dur * FPS)
    font = next(str(f) for f in FONTS if f.exists())
    f_head, f_title, f_stat, f_small = (ImageFont.truetype(font, s) for s in (19, 14, 15, 14))
    single = OurRocketTargets()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    enc = subprocess.Popen([FFMPEG, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
                            "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "22", "-preset", "medium",
                            "-pix_fmt", "yuv420p", str(out)], stdin=subprocess.PIPE)
    logf = open(out.with_suffix(".jsonl"), "w")
    sums = np.zeros(len(page))
    cnts = np.zeros(len(page))
    qema = [None] * len(page)                  # smoothed quality per tile, only for the "director's pick" badge
    t_start = time.time()
    for k in range(n_out):
        t = k / FPS
        canvas = np.zeros((H, W, 3), np.uint8)
        texts, total_ms, n_judged = [], 0.0, 0
        placed = []
        for i, ((title, _), rd) in enumerate(zip(page, readers)):
            im = rd.frame(t)
            if im is None:
                continue
            if im.shape[:2] != SHAPE:
                im = cv2.resize(im, SHAPE[::-1], interpolation=cv2.INTER_AREA)
            sb = [x for x in single(im) if x.kind != "attached"][:1]
            t0 = time.perf_counter()
            res = analyze(im, [Target(box=x.box) for x in sb])            # the judgement, as the client would call it
            ms = (time.perf_counter() - t0) * 1000
            sums[i] += ms
            cnts[i] += 1
            total_ms += ms
            n_judged += 1
            src, src_t = source_time(rd, t % rd.total)
            logf.write(json.dumps({"k": k, "video": title, "src": src, "src_t": round(src_t, 3),
                                   "box": [round(float(v), 1) for v in sb[0].box] if sb else None,
                                   "score": round(res.score, 3), "conf": round(res.conf, 3), "level": res.level,
                                   "quality": None if res.quality is None else round(res.quality, 3), "issue": res.issue,
                                   "ms": round(ms, 3)},
                                  ensure_ascii=False) + "\n")
            c0, r0 = (i % a.cols) * TW, HEAD + (i // a.cols) * (TH + BAR)
            s = TW / SHAPE[1]
            tile = cv2.resize(im, (TW, TH), interpolation=cv2.INTER_AREA)
            if sb:
                x0, y0, x1, y1 = (np.array(sb[0].box) * s).astype(int)
                cv2.rectangle(tile, (x0, y0), (x1, y1), (255, 220, 0), 1)
            lv = res.level
            col = LEVEL_COL[lv]
            cv2.rectangle(tile, (2, 2), (int(f_title.getlength(title)) + 10, 20), (18, 18, 18), -1)
            cv2.rectangle(tile, (0, 0), (TW - 1, TH - 1), col, 2 + lv)
            block = np.full((TH + BAR, TW, 3), 18, np.uint8)
            block[:TH] = tile
            canvas[r0:r0 + TH + BAR, c0:c0 + TW] = block
            typ = TYPES_ZH.get(res.cue, res.cue) if lv >= 1 else ""
            tm = f"{ms:.1f} ms（均 {sums[i] / cnts[i]:.1f}）"
            if res.quality is not None:
                qema[i] = res.quality if qema[i] is None else 0.8 * qema[i] + 0.2 * res.quality
                qtxt = f"画质 {10 * res.quality:.1f}" + (f" {res.issue_zh}" if res.issue else "")
            else:
                qema[i] = None
                qtxt = "画质 -"
            bl_txt = f"{LEVEL_ZH[lv]} {res.score:.2f} {typ}"
            placed.append((i, c0, r0))
            has = "有框" if sb else "无框"
            texts += [((c0 + 6, r0 + 3), title, f_title, (255, 255, 255)),
                      ((c0 + 5, r0 + TH + 4), bl_txt, f_stat, col[::-1]),
                      ((c0 + 12 + int(f_stat.getlength(bl_txt)), r0 + TH + 5), qtxt, f_small, (140, 255, 170)),
                      ((c0 + TW - 40 - int(f_small.getlength(tm)) - 10, r0 + TH + 6), tm, f_small, (150, 230, 255)),
                      ((c0 + TW - 38, r0 + TH + 6), has, f_small, (190, 190, 190) if sb else (120, 160, 255))]
        qs = [(qema[i], i, c0, r0) for i, c0, r0 in placed if qema[i] is not None]
        best = max(qs) if qs else None
        if best:                                   # the shot the quality score would put on air
            _, bi, c0, r0 = best
            cv2.rectangle(canvas, (c0 + TW - 92, r0 + 2), (c0 + TW - 3, r0 + 22), (0, 200, 255), -1)
        pim = Image.fromarray(canvas[..., ::-1])
        d = ImageDraw.Draw(pim)
        d.text((10, 4), f"逆光程度 + 画质 · 原图 + 单帧检测的正矩形框（模拟客户 YOLO）· 原速，{len(page)} 路同时播放 · "
                        "画质 = 目标可观测度 0–10（按 3 个 AI 评分员的盲评拟合）· 右下角是这一帧判别的实测耗时",
               font=f_head, fill=(255, 230, 140))
        if best:
            d.text((best[2] + TW - 86, best[3] + 3), "画质最佳", font=f_small, fill=(0, 0, 0))
        x = 10
        for lv in range(4):
            d.rectangle([x, 31, x + 12, 43], fill=LEVEL_COL[lv][::-1])
            d.text((x + 16, 28), LEVEL_ZH[lv], font=f_small, fill=(230, 230, 230))
            x += 70
        d.text((x + 10, 28), "逆光程度 ≥0.5 逆光，≥0.9 强逆光 · 无框 = 检测器这一帧没找到 · 橙色角标 = 画质最高的一路",
               font=f_small, fill=(200, 200, 200))
        summ = (f"本帧 {n_judged} 路判别合计 {total_ms:.1f} ms · CPU 单线程，每路按 1080p 原图送入，"
                "耗时不含目标检测")
        d.text((W - 10 - int(f_small.getlength(summ)), 28), summ, font=f_small, fill=(150, 230, 255))
        for xy, txt, fnt, fill in texts:
            d.text(xy, txt, font=fnt, fill=fill)
        enc.stdin.write(np.ascontiguousarray(np.asarray(pim)[..., ::-1]).tobytes())
        if (k + 1) % 250 == 0:
            el = time.time() - t_start
            print(f"  {k + 1}/{n_out} frames, {el / (k + 1):.2f} s per frame, about {el / (k + 1) * (n_out - k - 1) / 60:.0f} min left, "
                  f"judge mean {sums.sum() / max(1, cnts.sum()):.2f} ms", flush=True)
    enc.stdin.close()
    enc.wait()
    logf.close()
    print(out, f"{n_out / FPS:.1f} s, {W}x{H}, judge mean {sums.sum() / max(1, cnts.sum()):.2f} ms over {int(cnts.sum())} judgements")


if __name__ == "__main__":
    main()
