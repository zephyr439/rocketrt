"""Side by side, same frames, same single-frame detector box (stands in for the client's YOLO): left judges every
frame (rocketrt.backlight.analyze), right uses the decimated per-channel judge (ChannelJudge(every=5): a full
judgement on one frame in 5, the others reuse it, score smoothed). Every tile shows the MEASURED time of that frame's
call (one CPU thread, 1080p frame, the detector not included) and its running mean; the header shows the totals.
The 12 channels of the right side are staggered (ChannelJudge offset) so the load is even over the 5 frames.

usage: make_backlight_decimation_compare.py [--titles "客户 1" ...] [--seconds 40] [--every 5] --out cmp.mp4"""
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
from make_backlight_compare import SHAPE  # noqa: E402
from make_backlight_grid import ALL, LEVEL_COL, LEVEL_ZH  # noqa: E402
from make_backlight_wall import FONTS, TileReader  # noqa: E402
from rocketrt.backlight import TYPES_ZH, ChannelJudge, analyze, level_of, targets_from_boxes  # noqa: E402

FFMPEG = str(Path(sys.executable).parent / "ffmpeg")
FPS = 25
COLS, ROWS = 3, 4
TW, TH, BAR, HEAD = 320, 180, 38, 72
TITLES = ["客户 1", "客户 2", "客户 3", "Artemis II", "Starship IFT-2", "Nuri", "Progress 96 升空", "Terrier", "H3",
          "Delta II", "Roman 降落", "Ariane 5"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--titles", nargs="+", default=TITLES)
    ap.add_argument("--seconds", type=float, default=40)
    ap.add_argument("--every", type=int, default=5)
    ap.add_argument("--out", required=True)
    ap.add_argument("--segments", default=str(ROOT / "outputs/backlight/rocket_segments.json"))
    a = ap.parse_args()
    cv2.setNumThreads(1)                   # same condition as the speed numbers in the README (one CPU thread)
    from rocketrt.targets import OurRocketTargets

    segs = json.loads(Path(a.segments).read_text())
    known = {t for t, _ in ALL}
    page = [(t, [(ROOT / f, t0, t1) for f, t0, t1 in segs[t]]) for t in a.titles if t in known and segs.get(t)]
    print("videos:", ", ".join(t for t, _ in page), flush=True)
    readers = [TileReader(sg) for _, sg in page]
    judges = [ChannelJudge(every=a.every, offset=i) for i in range(len(page))]
    W, H = 2 * COLS * TW, HEAD + ROWS * (TH + BAR)
    H += H % 2
    n_out = int(a.seconds * FPS)
    font = next(str(f) for f in FONTS if f.exists())
    f_head, f_title, f_stat, f_small = (ImageFont.truetype(font, s) for s in (18, 13, 14, 13))
    single = OurRocketTargets()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    enc = subprocess.Popen([FFMPEG, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
                            "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "22", "-preset", "medium",
                            "-pix_fmt", "yuv420p", str(out)], stdin=subprocess.PIPE)
    logf = open(out.with_suffix(".jsonl"), "w")
    sums = np.zeros((2, len(page)))
    cnts = np.zeros(len(page))
    t_start = time.time()
    for k in range(n_out):
        t = k / FPS
        canvas = np.zeros((H, W, 3), np.uint8)
        texts, tot = [], [0.0, 0.0]
        for i, ((title, _), rd) in enumerate(zip(page, readers)):
            im = rd.frame(t)
            if im is None:
                continue
            if im.shape[:2] != SHAPE:
                im = cv2.resize(im, SHAPE[::-1], interpolation=cv2.INTER_AREA)
            boxes = [x.box for x in single(im) if x.kind != "attached"][:1]
            t0 = time.perf_counter()
            r_l = analyze(im, targets_from_boxes(boxes, im.shape))             # left: every frame
            ms_l = (time.perf_counter() - t0) * 1000
            n_before, fresh = judges[i].n, judges[i].last is None
            t0 = time.perf_counter()
            _, ema, r_r = judges[i].update(im, boxes)                           # right: decimated + smoothed
            ms_r = (time.perf_counter() - t0) * 1000
            judged = fresh or n_before % a.every == 0                         # same test as ChannelJudge.update
            cnts[i] += 1
            for s, ms in ((0, ms_l), (1, ms_r)):
                sums[s, i] += ms
                tot[s] += ms
            logf.write(json.dumps({"k": k, "video": title, "box": [round(float(v), 1) for v in boxes[0]] if boxes else None,
                                   "every_frame": {"score": round(r_l.score, 3), "level": r_l.level, "ms": round(ms_l, 3)},
                                   "decimated": {"judged": judged, "ema": round(ema, 3), "level": level_of(ema)[0],
                                                 "ms": round(ms_r, 3)}}, ensure_ascii=False) + "\n")
            s = TW / SHAPE[1]
            tile0 = cv2.resize(im, (TW, TH), interpolation=cv2.INTER_AREA)
            if boxes:
                x0, y0, x1, y1 = (np.array(boxes[0]) * s).astype(int)
                cv2.rectangle(tile0, (x0, y0), (x1, y1), (255, 220, 0), 1)
            for side in (0, 1):
                lv, sc = (r_l.level, r_l.score) if side == 0 else (level_of(ema)[0], ema)
                cue = (r_l if side == 0 else r_r).cue
                col = LEVEL_COL[lv]
                tile = tile0.copy()
                cv2.rectangle(tile, (2, 2), (int(f_title.getlength(title)) + 10, 19), (18, 18, 18), -1)
                cv2.rectangle(tile, (0, 0), (TW - 1, TH - 1), col, 2 + lv)
                c0, r0 = side * COLS * TW + (i % COLS) * TW, HEAD + (i // COLS) * (TH + BAR)
                block = np.full((TH + BAR, TW, 3), 18, np.uint8)
                block[:TH] = tile
                canvas[r0:r0 + TH + BAR, c0:c0 + TW] = block
                typ = TYPES_ZH.get(cue, cue) if lv >= 1 else ""
                verdict = f"{LEVEL_ZH[lv]} {sc:.2f} {typ}" if side == 0 else f"{LEVEL_ZH[lv]} {sc:.2f}（平滑）{typ}"
                if side == 0:
                    tm, tcol = f"本帧判别 {ms_l:.1f} ms · 平均 {sums[0, i] / cnts[i]:.2f} ms", (150, 230, 255)
                elif judged:
                    tm, tcol = f"本帧判别 {ms_r:.1f} ms · 平均 {sums[1, i] / cnts[i]:.2f} ms", (150, 230, 255)
                else:
                    tm, tcol = f"本帧沿用 {ms_r:.2f} ms · 平均 {sums[1, i] / cnts[i]:.2f} ms", (150, 150, 150)
                texts += [((c0 + 5, r0 + 3), title, f_title, (255, 255, 255)),
                          ((c0 + 5, r0 + TH + 2), verdict, f_stat, col[::-1]),
                          ((c0 + TW - 34, r0 + TH + 3), "有框" if boxes else "无框", f_small,
                           (190, 190, 190) if boxes else (120, 160, 255)),
                          ((c0 + 5, r0 + TH + 20), tm, f_small, tcol)]
        n = len(page)
        cv2.line(canvas, (COLS * TW, 0), (COLS * TW, H), (255, 255, 255), 2)
        pim = Image.fromarray(canvas[..., ::-1])
        d = ImageDraw.Draw(pim)
        d.text((10, 4), "左：逐帧判断（优化后），每帧都完整判一次", font=f_head, fill=(255, 220, 120))
        d.text((COLS * TW + 10, 4), f"右：降频 ChannelJudge(every={a.every})，每 {a.every} 帧判 1 次，其余帧沿用 + 平滑",
               font=f_head, fill=(140, 255, 140))
        for side in (0, 1):
            x0 = side * COLS * TW + 10
            d.text((x0, 28), f"本帧 {n} 路合计 {tot[side]:5.1f} ms · 平均每路每帧 {sums[side].sum() / max(1, cnts.sum()):.2f} ms",
                   font=f_stat, fill=(150, 230, 255))
            x = x0
            for lv in range(4):
                d.rectangle([x, 53, x + 11, 64], fill=LEVEL_COL[lv][::-1])
                d.text((x + 15, 50), LEVEL_ZH[lv], font=f_small, fill=(230, 230, 230))
                x += 64
            note = ("CPU 单线程，1080p 原图，耗时不含目标检测" if side == 0 else
                    f"{n} 路的判断帧互相错开，CPU 负载均匀")
            d.text((x + 6, 50), note, font=f_small, fill=(200, 200, 200))
        for xy, txt, fnt, fill in texts:
            d.text(xy, txt, font=fnt, fill=fill)
        enc.stdin.write(np.ascontiguousarray(np.asarray(pim)[..., ::-1]).tobytes())
        if (k + 1) % 250 == 0:
            el = time.time() - t_start
            print(f"  {k + 1}/{n_out} frames, {el / (k + 1):.2f} s per frame, mean per channel per frame: every frame "
                  f"{sums[0].sum() / cnts.sum():.2f} ms, decimated {sums[1].sum() / cnts.sum():.2f} ms", flush=True)
    enc.stdin.close()
    enc.wait()
    logf.close()
    n = len(page)
    print(out, f"{n_out / FPS:.1f} s, {W}x{H}; mean per channel per frame: every frame {sums[0].sum() / cnts.sum():.2f} ms, "
          f"decimated {sums[1].sum() / cnts.sum():.2f} ms")


if __name__ == "__main__":
    main()
