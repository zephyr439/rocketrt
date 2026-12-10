"""Run Grounding DINO on a few frames per segment and save an overlay contact sheet."""
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).parent))
from gdino import GDino  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "probe"
COLORS = {"rocket": (255, 40, 40), "flame": (255, 200, 0), "tower": (0, 200, 255)}


def color(name):
    for k, c in COLORS.items():
        if k in name:
            return c
    return (200, 200, 200)


def main(per_seg=6, labels=("rocket", "rocket exhaust flame", "launch tower")):
    OUT.mkdir(parents=True, exist_ok=True)
    det = GDino()
    segs = json.loads((ROOT / "data" / "segments.json").read_text())
    tiles, log = [], {}
    for s in segs:
        fr = s["frames"]
        picks = [fr[int(i * (len(fr) - 1) / (per_seg - 1))] for i in range(per_seg)]
        for p in picks:
            im = Image.open(ROOT / p).convert("RGB")
            dets = det(im, list(labels))
            log[p] = dets
            d = ImageDraw.Draw(im)
            lw = max(2, im.width // 300)
            for (x0, y0, x1, y1), sc, n in dets:
                d.rectangle([x0, y0, x1, y1], outline=color(n), width=lw)
                d.text((x0 + 3, y0 + 3), f"{n} {sc:.2f}", fill=color(n))
            tiles.append(im.resize((480, int(480 * im.height / im.width))))
    (OUT / "gdino_dets.json").write_text(json.dumps(log, indent=1, ensure_ascii=False))
    # one sheet per 2 segments for readability
    per_sheet = per_seg * 2
    for k in range(0, len(tiles), per_sheet):
        chunk = tiles[k:k + per_sheet]
        h = max(t.height for t in chunk)
        sheet = Image.new("RGB", (480 * per_seg, h * 2))
        for i, t in enumerate(chunk):
            sheet.paste(t, ((i % per_seg) * 480, (i // per_seg) * h))
        sheet.save(OUT / f"gdino_sheet_{k // per_sheet}.jpg", quality=88)
    print("saved", OUT)


if __name__ == "__main__":
    main()
