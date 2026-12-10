"""Scan data/frames/* and split each source into continuous segments.

A segment is a run of consecutive frame indices: one continuous shot that a
tracker or SAM2 video propagation can run on. Output: data/segments.json
"""
import json
import re
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
FRAMES = ROOT / "data" / "frames"
FPS = {"1": 25, "2": 25, "3": 30, "qf01": 30, "qf06": 25}  # 1/2/3: source fps unknown, nominal


def main():
    segs = []
    for src in sorted(p for p in FRAMES.iterdir() if p.is_dir()):
        files = sorted(src.glob("frame_*.jpg"))
        idx = [int(re.search(r"frame_(\d+)", f.name).group(1)) for f in files]
        w, h = Image.open(files[0]).size
        start = 0
        for i in range(1, len(idx) + 1):
            if i == len(idx) or idx[i] != idx[i - 1] + 1:
                run = files[start:i]
                segs.append({
                    "id": f"{src.name}_{len([s for s in segs if s['source'] == src.name]):d}",
                    "source": src.name,
                    "first": idx[start], "last": idx[i - 1], "n": len(run),
                    "width": w, "height": h, "fps": FPS.get(src.name, 25),
                    "frames": [str(f.relative_to(ROOT)) for f in run],
                })
                start = i
    out = ROOT / "data" / "segments.json"
    out.write_text(json.dumps(segs, indent=1, ensure_ascii=False))
    for s in segs:
        print(f"{s['id']:8s} {s['n']:4d} frames  {s['width']}x{s['height']}  [{s['first']}..{s['last']}]")


if __name__ == "__main__":
    main()
