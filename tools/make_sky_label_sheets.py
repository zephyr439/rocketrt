"""Sheets for marking which frames show the rocket against sky only (client 2026-12-12: backlight is judged only once
the rocket is in the sky -- the product starts the judge after a set time, so ground, towers and water need not be
handled). One frame every 2 s of every development video (0.5 s for the short client clips) and of the normally lit
videos, in time order, 36 per sheet, captioned with an id, the video and the time. test_web4 (blind set) is never
touched.

Marks: S = only sky / clouds (plus the rocket, its plume, contrail, sun, flare, overlays)
       H = sky with only a distant horizon / coastline / sea strip at the frame edge, nothing near the rocket
       G = ground, sea, pad, tower, buildings, trees ... clearly in view (launch phase)
       X = not a usable camera shot (graphic, black, onboard view, rocket nowhere)
-> outputs/backlight/sky_labels/sheets/K###.jpg, manifest.json (id -> video, src, t)"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from make_backlight_grid import ALL  # noqa: E402
from make_backlight_wall import FONTS, TileReader  # noqa: E402

OUT = ROOT / "outputs/backlight/sky_labels"
TW, TH, CAP, COLS, PER = 320, 180, 22, 6, 36


def frames():
    for title, files in ALL:
        rd = TileReader([(f, 0, None) for f in files])
        step = 0.5 if rd.total < 15 else 2.0
        t = step / 2
        while t < rd.total:
            yield title, "dev", round(t, 2), rd.frame(t)
            t += step
    for f in sorted((ROOT / "data/test_normal").iterdir()):
        if f.suffix == ".md":
            continue
        cap = cv2.VideoCapture(str(f))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        dur = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps
        t = 1.0
        while t < dur:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps)))
            ok, im = cap.read()
            yield f.name, "normal", round(t, 2), im if ok else None
            t += 2.0


def main():
    (OUT / "sheets").mkdir(parents=True, exist_ok=True)
    font = ImageFont.truetype(next(str(f) for f in FONTS if f.exists()), 15)
    manifest, tiles = {}, []

    def flush():
        if not tiles:
            return
        sid = len(manifest_sheets)
        while len(tiles) % COLS:
            tiles.append(np.zeros_like(tiles[0]))
        sheet = np.vstack([np.hstack(tiles[k:k + COLS]) for k in range(0, len(tiles), COLS)])
        cv2.imwrite(str(OUT / "sheets" / f"K{sid:03d}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
        manifest_sheets.append(sid)
        tiles.clear()

    manifest_sheets = []
    for video, src, t, im in frames():
        if im is None:
            continue
        if len(tiles) == PER:
            flush()
        tid = f"K{len(manifest_sheets):03d}-{len(tiles):02d}"
        th = cv2.resize(im, (TW, TH), interpolation=cv2.INTER_AREA)
        th = cv2.copyMakeBorder(th, 0, CAP, 0, 2, cv2.BORDER_CONSTANT, value=(25, 25, 25))
        p = Image.fromarray(th[..., ::-1])
        name = video if src == "dev" else video.split("_")[0] + "_" + video.split("_")[1]
        ImageDraw.Draw(p).text((4, TH + 2), f"{tid}  {name[:18]}  {t:.1f}s", font=font, fill=(255, 255, 255))
        tiles.append(np.asarray(p)[..., ::-1])
        manifest[tid] = {"video": video, "src": src, "t": t}
    flush()
    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=0))
    print("frames", len(manifest), "sheets", len(manifest_sheets))


if __name__ == "__main__":
    main()
