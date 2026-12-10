"""3x3 monitor wall: nine videos playing at once, each judged backlit / normal frame by frame (rocketrt.backlight),
as a director's multi-camera view would be. Every tile: the picture, the object box (our detector standing in for
the client's YOLO), verdict + score + type, CPU time of the judgement, and a 10 s history strip.

usage: make_backlight_wall.py [--videos V1 V2 ... V9] [--targets ours|none|yolo:W] [--out wall.mp4] [--seconds 40]
                              [--font font.ttc]
  --videos   up to 9 videos (looped to --seconds); default: the demo set below (local data/ clips)
  --targets  where the object box comes from: ours (our rocket model, GPU; stands in for the client's YOLO),
             yolo:WEIGHTS (any ultralytics model), none (no box)
  --font     a font with Chinese glyphs (default: first found of msyh / Noto CJK / WenQuanYi)
"""
import argparse
import collections
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rocketrt.backlight import TYPES_ZH, Target, analyze  # noqa: E402
from rocketrt.targets import make_targets  # noqa: E402

FONTS = [Path.home() / ".fonts/msyh.ttc", Path("C:/Windows/Fonts/msyh.ttc"), Path("/mnt/c/Windows/Fonts/msyh.ttc"),
         Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"), Path("/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc"),
         Path("/usr/share/fonts/truetype/wqy/wqy-microhei.ttc"), Path("/System/Library/Fonts/PingFang.ttc")]
FFMPEG = str(Path(sys.executable).parent / "ffmpeg")
TW, TH, HEAD, FPS = 640, 360, 56, 25
SEEN, UNSEEN, FIXED = "调规则时用过", "从没见过", "没见过·漏判后补了规则"
D = ROOT / "data"
TILES = [  # (title, tag, [(video, start s, end s or None)])
    ("客户素材 1-3", SEEN, [(D / f"clips/{c}.mp4", 0, None) for c in ("1_0", "1_1", "1_2", "2_0", "2_1", "3_0")]),
    ("千帆极轨 01", SEEN, [(D / "clips/qf01_0.mp4", 0, None)]),
    ("千帆极轨 06", SEEN, [(D / "clips/qf06_0.mp4", 0, None)]),
    ("Artemis II 日出发射台", SEEN, [(D / "test_web/artemis2_sls_sun_pad/clip.mp4", 0, 40)]),
    ("Antares 日照雾化", SEEN, [(D / "test_web/antares_oa8_sun_haze/clip.mp4", 0, 40)]),
    ("Progress 96 日落", SEEN, [(D / "test_web2/progress96_soyuz_baikonur_sunset/clip.mp4", 40, 80)]),
    ("Nuri 低太阳角", UNSEEN, [(D / "test_web3/nuri_kslv2_flight1_naro_low_sun.webm", 0, 40)]),
    ("Starship IFT-2 日出", UNSEEN, [(D / "test_web3/starship_ift2_starbase_sunrise_nasa.webm", 15, 55)]),
    ("CRS-21 日出 / 日落", FIXED, [(D / "test_web3/crs21_falcon9_pad_sunset_sunrise_drone.mp4", 7, 37)]),
]


class TileReader:
    """Frames of a list of video segments played one after another and looped, sampled at FPS."""

    def __init__(self, segs):
        self.segs = []
        for p, t0, t1 in segs:
            cap = cv2.VideoCapture(str(p))
            fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            dur = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps
            cap.release()
            self.segs.append((str(p), fps, t0, min(t1, dur) if t1 else dur))
        self.total = sum(t1 - t0 for _, _, t0, t1 in self.segs)
        self.cap, self.cur, self.pos, self.last = None, None, -1, None

    def frame(self, t):
        t = t % self.total
        for k, (p, fps, t0, t1) in enumerate(self.segs):
            if t < t1 - t0:
                want = int((t0 + t) * fps)
                break
            t -= t1 - t0
        if self.cur != k or want < self.pos:
            if self.cap is not None:
                self.cap.release()
            self.cap = cv2.VideoCapture(p)
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, want)
            self.cur, self.pos = k, want - 1
        while self.pos < want:
            ok, im = self.cap.read()
            if not ok:
                return self.last
            self.pos += 1
            self.last = im
        return self.last


def fit(im):
    h, w = im.shape[:2]
    s = min(TW / w, TH / h)
    nw, nh = int(round(w * s)), int(round(h * s))
    out = np.zeros((TH, TW, 3), np.uint8)
    x0, y0 = (TW - nw) // 2, (TH - nh) // 2
    out[y0:y0 + nh, x0:x0 + nw] = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA)
    return out, s, x0, y0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "outputs/backlight/wall/backlight_wall.mp4"))
    ap.add_argument("--seconds", type=float, default=40.0)
    ap.add_argument("--videos", nargs="*", default=None)
    ap.add_argument("--targets", default="ours")
    ap.add_argument("--font", default="")
    a = ap.parse_args()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    tiles = [(Path(v).stem, "", [(Path(v), 0, None)]) for v in a.videos[:9]] if a.videos else TILES
    font = a.font or next((str(f) for f in FONTS if f.exists()), None)
    if font is None:
        sys.exit("no font with Chinese glyphs found; pass --font")
    tg = make_targets(a.targets)
    readers = [TileReader(s) for _, _, s in tiles]
    hist = [collections.deque(maxlen=10 * FPS) for _ in tiles]
    stats = [collections.Counter() for _ in tiles]
    f_title, f_small, f_status, f_head = (ImageFont.truetype(font, s) for s in (21, 15, 22, 22))
    W, H = 3 * TW, HEAD + 3 * TH
    enc = subprocess.Popen([FFMPEG, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
                            "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "20", "-preset", "medium",
                            "-pix_fmt", "yuv420p", a.out], stdin=subprocess.PIPE)
    n_out = int(a.seconds * FPS)
    t_start = time.time()
    for k in range(n_out):
        canvas = np.zeros((H, W, 3), np.uint8)
        texts = []
        for i, ((title, tag, _), rd) in enumerate(zip(tiles, readers)):
            im = rd.frame(k / FPS)
            r0, c0 = HEAD + (i // 3) * TH, (i % 3) * TW
            if im is None:
                continue
            boxes = [t for t in tg(im) if t.kind != "attached"][:1]          # stands in for the client's YOLO box
            t1 = time.perf_counter()
            b = analyze(im, [Target(box=t.box) for t in boxes])             # the judgement: picture + box, CPU
            ms = (time.perf_counter() - t1) * 1e3
            lit = b.score >= 0.5
            hist[i].append(lit)
            stats[i]["backlit" if lit else "normal"] += 1
            tile, s, x0, y0 = fit(im)
            for t in boxes:
                bx = np.array(t.box) * s + [x0, y0, x0, y0]
                cv2.rectangle(tile, (int(bx[0]), int(bx[1])), (int(bx[2]), int(bx[3])), (255, 220, 0), 2)
            col = (40, 40, 235) if lit else (60, 200, 60)
            cv2.rectangle(tile, (0, TH - 40), (TW, TH), (15, 15, 15), -1)
            hs = list(hist[i])                                               # last 10 s, newest on the right
            strip = np.zeros((6, 10 * FPS, 3), np.uint8)
            for j, v in enumerate(hs):
                strip[:, 10 * FPS - len(hs) + j] = (40, 40, 235) if v else (60, 200, 60)
            tile[TH - 6:TH] = cv2.resize(strip, (TW, 6), interpolation=cv2.INTER_NEAREST)
            cv2.rectangle(tile, (0, 0), (TW - 1, TH - 7), col, 5 if lit else 2)
            tagtxt = f"【{tag}】" if tag else ""
            lw = int(f_title.getlength(title) + (f_small.getlength(tagtxt) if tag else 0) + 24)
            cv2.rectangle(tile, (6, 6), (6 + lw, 38), (15, 15, 15), -1)
            canvas[r0:r0 + TH, c0:c0 + TW] = tile
            status = (f"逆光  {b.score:.2f}  {TYPES_ZH.get(b.cue, b.cue)}" if lit else f"正常  {b.score:.2f}")
            texts += [((c0 + 12, r0 + 8), title, f_title, (255, 255, 255)),
                      ((c0 + 20 + int(f_title.getlength(title)), r0 + 13), tagtxt, f_small,
                       (150, 220, 255) if tag == SEEN else (255, 200, 120)),
                      ((c0 + 12, r0 + TH - 37), status, f_status, col[::-1]),
                      ((c0 + TW - 150, r0 + TH - 32), f"判别 {ms:.1f} ms", f_small, (200, 200, 200))]
        pim = Image.fromarray(canvas[..., ::-1])
        d = ImageDraw.Draw(pim)
        d.text((16, 14), "多机位逆光判别 · 输入：原图 + 目标框  →  is_backlit()  · CPU 单线程", font=f_head, fill=(255, 255, 255))
        d.text((W - 760, 16), "红框 = 判为逆光   绿框 = 正常   分数 0~1，≥0.5 为逆光   底条 = 最近 10 秒",
               font=f_small, fill=(210, 210, 210))
        for xy, txt, font, fill in texts:
            d.text(xy, txt, font=font, fill=fill)
        enc.stdin.write(np.ascontiguousarray(np.asarray(pim)[..., ::-1]).tobytes())
        if (k + 1) % 100 == 0:
            print(f"  {k + 1}/{n_out} frames, {(time.time() - t_start) / (k + 1):.2f} s per output frame", flush=True)
    enc.stdin.close()
    enc.wait()
    for (title, tag, _), c in zip(tiles, stats):
        tot = sum(c.values())
        print(f"{title:22s} {tag:12s} backlit {100 * c['backlit'] / max(1, tot):5.1f}% of {tot} frames")
    print(a.out)


if __name__ == "__main__":
    main()
