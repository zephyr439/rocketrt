"""Zero-shot baseline: Grounding DINO 'rocket' box per frame, written in rocketrt log format.

The axis is taken as the box's vertical centre line (no geometry, no tracking). This is what an
off-the-shelf open-vocabulary detector gives you without any task-specific work.
usage: baseline_gdino.py [--stride 3] [--segs ...]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from gdino import GDino  # noqa: E402

SEGS = ["1_0", "1_1", "1_2", "2_0", "2_1", "3_0", "qf01_0", "qf06_0"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--segs", default=",".join(SEGS))
    ap.add_argument("--thr", type=float, default=0.3)
    a = ap.parse_args()
    out = ROOT / "outputs" / "baseline_gdino"
    out.mkdir(parents=True, exist_ok=True)
    det = GDino()
    segs = {s["id"]: s for s in json.loads((ROOT / "data" / "segments.json").read_text())}
    for sid in a.segs.split(","):
        with open(out / f"{sid}.jsonl", "w") as f:
            for i, fr in enumerate(segs[sid]["frames"]):
                if i % a.stride:
                    continue
                im = Image.open(ROOT / fr).convert("RGB")
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                ds = [d for d in det(im, ["rocket"], box_thr=a.thr) if "rocket" in d[2]]
                torch.cuda.synchronize()
                ms = 1e3 * (time.perf_counter() - t0)
                rec = {"i": i, "status": "SEARCH", "score": 0.0, "scene": -1, "t": {"total": round(ms, 1)}}
                if ds:
                    (x0, y0, x1, y1), sc, _ = max(ds, key=lambda d: d[1])
                    cx = (x0 + x1) / 2
                    rec.update(status="LOCKED", score=round(sc, 3), nose=[cx, y0], tail=[cx, y1], width=x1 - x0,
                               obb=[[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
                f.write(json.dumps(rec) + "\n")
        print(sid, "done", flush=True)


if __name__ == "__main__":
    main()
