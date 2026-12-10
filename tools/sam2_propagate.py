"""Propagate rocket-body masks through each segment with SAM2 (ultralytics), seeded by data/seeds.json.

Each seed starts a forward run that lasts until the next seed. If the first seed is not at frame 0,
a backward run (reversed clip) covers the frames before it. A seed with box=null marks frames
from there on as 'no rocket'.

Outputs:
  data/auto_masks/<source>/<frame_stem>.png   binary mask (0/255), full resolution
  data/auto_masks/<segment_id>.json           per-frame bbox / area / run-id
usage: sam2_propagate.py [segment_id ...]   (default: all)
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics.models.sam import SAM2VideoPredictor

ROOT = Path(__file__).resolve().parents[1]
FFMPEG = str(Path(sys.executable).parent / "ffmpeg")
WEIGHTS = ROOT / "weights" / "sam2.1_l.pt"
OUT = ROOT / "data" / "auto_masks"


def make_clip(frames, fps, out, reverse=False):
    """Encode a contiguous frame run (paths relative to ROOT) into a near-lossless mp4."""
    first = Path(frames[0])
    start = int(first.stem.split("_")[1])
    pattern = str(ROOT / first.parent / "frame_%06d.jpg")
    vf = ["-vf", "reverse"] if reverse else []
    cmd = [FFMPEG, "-v", "error", "-y", "-framerate", str(fps), "-start_number", str(start), "-i", pattern,
           "-frames:v", str(len(frames)), *vf, "-c:v", "libx264", "-crf", "8", "-pix_fmt", "yuv420p", str(out)]
    subprocess.run(cmd, check=True)


def run_clip(pred, clip, box):
    masks = []
    for r in pred(source=str(clip), bboxes=[box], stream=True):
        if r.masks is None or len(r.masks.data) == 0:
            masks.append(None)
        else:
            masks.append(r.masks.data[0].cpu().numpy().astype(bool))
    pred.inference_state = {}  # reset video state between clips
    return masks


def mask_info(m):
    if m is None or not m.any():
        return None
    ys, xs = np.nonzero(m)
    return {"bbox": [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1], "area": int(m.sum())}


def main(only, seg_file=None, seed_file=None):
    segs = {s["id"]: s for s in json.loads(Path(seg_file or ROOT / "data" / "segments.json").read_text())}
    seeds = json.loads(Path(seed_file or ROOT / "data" / "seeds.json").read_text())
    pred = SAM2VideoPredictor(overrides=dict(conf=0.25, task="segment", mode="predict", imgsz=1024,
                                             model=str(WEIGHTS), half=True, verbose=False, save=False))
    for sid in (only or [k for k in seeds if not k.startswith("_")]):
        if not seeds.get(sid):
            print(f"{sid}: no seeds, skipped", flush=True)
            continue
        seg, sd = segs[sid], sorted(seeds[sid], key=lambda x: x["frame"])
        frames, n = seg["frames"], seg["n"]
        result = [None] * n
        run_of = [-1] * n
        skip = [False] * n
        runs = []  # (start, end_exclusive, box, reverse, skip)
        if sd[0]["frame"] > 0 and sd[0].get("box") and sd[0].get("back_to") is None:   # back_to already covers it
            runs.append((0, sd[0]["frame"] + 1, sd[0]["box"], True, False))
        for k, s in enumerate(sd):
            end = sd[k + 1]["frame"] if k + 1 < len(sd) else n
            runs.append((s["frame"], end, s.get("box"), False, bool(s.get("skip"))))
        # optional backward runs: {"frame": f, "box": ..., "back_to": b} also covers b..f by reverse propagation
        runs += [(s["back_to"], s["frame"] + 1, s["box"], True, False) for s in sd if s.get("back_to") is not None]
        with tempfile.TemporaryDirectory() as td:
            for ri, (a, b, box, rev, sk) in enumerate(runs):
                if box is None:
                    for i in range(a, b):
                        run_of[i], skip[i] = ri, sk
                    print(f"  {sid} run{ri} frames {a}-{b - 1}: {'skip (not visible)' if sk else 'no rocket'}", flush=True)
                    continue
                clip = Path(td) / f"run{ri}.mp4"
                make_clip(frames[a:b], seg["fps"], clip, reverse=rev)
                ms = run_clip(pred, clip, box)
                if rev:
                    ms = ms[::-1]
                for i, m in zip(range(a, b), ms):
                    # a backward run fills frames left uncovered (-1) or explicitly marked as 'no rocket'
                    if rev and run_of[i] != -1 and result[i] is not None and result[i].any():
                        continue
                    result[i], run_of[i] = m, ri
                    skip[i] = False
                print(f"  {sid} run{ri} frames {a}-{b - 1} {'(rev)' if rev else ''}: {sum(m is not None and m.any() for m in ms)}/{len(ms)} non-empty", flush=True)
        odir = OUT / seg["source"]
        odir.mkdir(parents=True, exist_ok=True)
        meta = []
        for i, (f, m) in enumerate(zip(frames, result)):
            stem = Path(f).stem
            h, w = seg["height"], seg["width"]
            mm = np.zeros((h, w), np.uint8) if m is None else cv2.resize(m.astype(np.uint8) * 255, (w, h), interpolation=cv2.INTER_NEAREST)
            cv2.imwrite(str(odir / f"{stem}.png"), mm)
            meta.append({"i": i, "frame": f, "run": run_of[i], "skip": skip[i],
                         **(mask_info(mm > 0) or {"bbox": None, "area": 0})})
        (OUT / f"{sid}.json").write_text(json.dumps(meta, indent=0))
        torch.cuda.empty_cache()
        print(f"{sid}: done, {sum(1 for x in meta if x['area'] > 0)}/{n} frames with mask", flush=True)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("segs", nargs="*")
    ap.add_argument("--segments", default=None)
    ap.add_argument("--seeds", default=None)
    a = ap.parse_args()
    main(a.segs, a.segments, a.seeds)
