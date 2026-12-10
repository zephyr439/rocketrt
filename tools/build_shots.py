"""Split extracted frame folders into shots (camera cuts), dropping black title cards.

usage: build_shots.py <out_segments.json> <frames_dir> [<frames_dir> ...] [--fps 10]
Each shot becomes a segment in the same format as data/segments.json, so the SAM2 / review / export
tools work unchanged. Shots shorter than --min-len frames are skipped.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rocketrt.exposure import SceneCut  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--min-len", type=int, default=8)
    a = ap.parse_args()
    segs = []
    for d in a.dirs:
        d = Path(d).resolve()
        files = sorted(d.glob("frame_*.jpg"))
        cut = SceneCut()
        shots, cur = [], []
        for f in files:
            im = cv2.imread(str(f))
            thumb = cv2.resize(im, (64, 36), interpolation=cv2.INTER_AREA)
            black = float(thumb.mean()) < 18                 # title card / black frame between camera views
            is_cut = cut(thumb)
            if black or is_cut:
                if len(cur) >= a.min_len:
                    shots.append(cur)
                cur = [] if black else [f]
                continue
            cur.append(f)
        if len(cur) >= a.min_len:
            shots.append(cur)
        h, w = cv2.imread(str(files[0])).shape[:2]
        for k, sh in enumerate(shots):
            idx = [int(p.stem.split("_")[1]) for p in sh]
            segs.append({"id": f"{d.name}_{k}", "source": d.name, "first": idx[0], "last": idx[-1], "n": len(sh),
                         "width": w, "height": h, "fps": a.fps, "frames": [str(p.relative_to(ROOT)) for p in sh]})
        print(f"{d.name}: {len(files)} frames -> {len(shots)} shots: " + ", ".join(f"{len(s)}" for s in shots))
    Path(a.out).write_text(json.dumps(segs, indent=1))


if __name__ == "__main__":
    main()
