"""Render a frame (or a crop of it) with a labelled pixel grid, for reading off prompt coordinates.

usage: grid_view.py <frame.jpg> <out.jpg> [x0 y0 x1 y1] [--step N]
"""
import argparse

from PIL import Image, ImageDraw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("crop", nargs="*", type=int)
    ap.add_argument("--step", type=int, default=0)
    ap.add_argument("--width", type=int, default=1400, help="output width")
    a = ap.parse_args()
    im = Image.open(a.src).convert("RGB")
    x0, y0, x1, y1 = a.crop if len(a.crop) == 4 else (0, 0, im.width, im.height)
    im = im.crop((x0, y0, x1, y1))
    s = a.width / im.width
    im = im.resize((a.width, int(im.height * s)))
    step = a.step or max(10, int(round((x1 - x0) / 12 / 10)) * 10)
    d = ImageDraw.Draw(im)
    for gx in range((x0 // step + 1) * step, x1, step):
        X = (gx - x0) * s
        d.line([(X, 0), (X, im.height)], fill=(255, 0, 255), width=1)
        d.text((X + 2, 2), str(gx), fill=(255, 255, 0))
    for gy in range((y0 // step + 1) * step, y1, step):
        Y = (gy - y0) * s
        d.line([(0, Y), (im.width, Y)], fill=(255, 0, 255), width=1)
        d.text((2, Y + 2), str(gy), fill=(255, 255, 0))
    im.save(a.out, quality=90)


if __name__ == "__main__":
    main()
