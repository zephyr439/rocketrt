"""Mosaic of single tiles cut out of comparison parts (tools/make_backlight_compare.py --pages-of 4 --cols 2): each part
is 1920 wide, its LEFT half holds 2 x 2 tiles with the single-frame detector box (the client's YOLO case). Any tiles
can be picked and laid out in a new grid; every part loops until the longest one ends.

usage: make_backlight_mosaic.py --tiles part4.mp4:0 part4.mp4:1 ... --cols 4 --out mosaic.mp4
  tile index 0..3 = top-left, top-right, bottom-left, bottom-right of the part's left half"""
import argparse
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from make_backlight_grid import LEVEL_COL, LEVEL_ZH  # noqa: E402
from make_backlight_wall import FONTS  # noqa: E402

FFMPEG = str(Path(sys.executable).parent / "ffmpeg")
HEAD_IN, HEAD = 50, 46           # header height of a part / of the mosaic
TW, TB = 480, 296                # tile width, tile height including its status bar (in a 4-videos part)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiles", nargs="+", required=True, help="part.mp4:index")
    ap.add_argument("--cols", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    specs = [(t.rsplit(":", 1)[0], int(t.rsplit(":", 1)[1])) for t in a.tiles]
    files = sorted({f for f, _ in specs})
    caps = {f: cv2.VideoCapture(f) for f in files}
    fps = caps[files[0]].get(cv2.CAP_PROP_FPS) or 25
    n = max(int(c.get(cv2.CAP_PROP_FRAME_COUNT)) for c in caps.values())
    rows = (len(specs) + a.cols - 1) // a.cols
    W, H = a.cols * TW, HEAD + rows * TB
    H += H % 2
    fpath = next(str(f) for f in FONTS if f.exists())
    font, small = ImageFont.truetype(fpath, 20), ImageFont.truetype(fpath, 15)
    head = Image.new("RGB", (W, HEAD), (0, 0, 0))
    d = ImageDraw.Draw(head)
    d.text((10, 10), f"逆光判别 · 原图 + 单帧检测的正矩形框（模拟客户 YOLO）· 原速，{len(specs)} 路同时播放",
           font=font, fill=(255, 230, 140))
    x = W - 560
    for lv in range(4):
        d.rectangle([x, 16, x + 12, 28], fill=LEVEL_COL[lv][::-1])
        d.text((x + 16, 13), LEVEL_ZH[lv], font=small, fill=(230, 230, 230))
        x += 75
    d.text((x, 13), "无框 = 检测器这一帧没找到", font=small, fill=(200, 200, 200))
    head = np.asarray(head)[..., ::-1]
    enc = subprocess.Popen([FFMPEG, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(fps),
                            "-i", "-", "-c:v", "libx264", "-crf", "22", "-preset", "medium", "-pix_fmt", "yuv420p", a.out],
                           stdin=subprocess.PIPE)
    last = {}
    for k in range(n):
        frames = {}
        for f, c in caps.items():
            ok, fr = c.read()
            if not ok:                                         # shorter part: start it again
                c.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, fr = c.read()
            if ok:
                last[f] = fr
            frames[f] = last.get(f)
        canvas = np.zeros((H, W, 3), np.uint8)
        canvas[:HEAD] = head
        for j, (f, i) in enumerate(specs):
            fr = frames[f]
            if fr is None:
                continue
            y0, x0 = HEAD_IN + (i // 2) * TB, (i % 2) * TW
            r0, c0 = HEAD + (j // a.cols) * TB, (j % a.cols) * TW
            canvas[r0:r0 + TB, c0:c0 + TW] = fr[y0:y0 + TB, x0:x0 + TW]
        enc.stdin.write(canvas.tobytes())
    enc.stdin.close()
    enc.wait()
    print(a.out, f"{n / fps:.1f} s, {W}x{H}, {len(specs)} tiles")


if __name__ == "__main__":
    main()
