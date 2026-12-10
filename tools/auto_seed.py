"""Propose SAM2 seeds per shot from confident detections of the current model (to be reviewed by hand).

usage: auto_seed.py <segments.json> <out_seeds.json> [--min-score 0.75] [--spacing 25]
For every shot: run the detector on each frame; frames whose best body detection scores >= min-score
become anchors (at least `spacing` frames apart). The first anchor also back-propagates to the shot
start. Shots with no anchor get an empty list and are reported, so they can be seeded manually.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rocketrt.detector import RocketDetector  # noqa: E402
from rocketrt.geometry import LazyGray  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("segments")
    ap.add_argument("out")
    ap.add_argument("--min-score", type=float, default=0.75)
    ap.add_argument("--spacing", type=int, default=25)
    ap.add_argument("--weights", default="", help="seg model (default: rocketrt.paths.seg_weights())")
    a = ap.parse_args()
    segs = json.loads(Path(a.segments).read_text())
    from rocketrt.paths import seg_weights
    det = RocketDetector(a.weights or str(seg_weights()), frame_shape=(1080, 1920), conf=0.3)
    det.warmup((1080, 1920, 3))
    seeds, report = {"_doc": "auto-proposed from the current model; review before use"}, []
    for s in segs:
        anchors, scores = [], []
        last = -10 ** 9
        for i, f in enumerate(s["frames"]):
            im = cv2.imread(str(ROOT / f))
            ds = [d for d in det(im, LazyGray(im)) if d.kind != "plume"]
            best = max(ds, key=lambda d: d.score) if ds else None
            scores.append(0.0 if best is None else best.score)
            if best is not None and best.score >= a.min_score and i - last >= a.spacing:
                ob = best.axis.obb
                box = [int(ob[:, 0].min()) - 2, int(ob[:, 1].min()) - 2, int(ob[:, 0].max()) + 2, int(ob[:, 1].max()) + 2]
                anchors.append({"frame": i, "box": box, "score": round(best.score, 2)})
                last = i
        if anchors and anchors[0]["frame"] > 0:
            anchors[0]["back_to"] = 0
        seeds[s["id"]] = anchors
        sc = np.array(scores)
        report.append(f"{s['id']:18s} n={s['n']:5d} anchors={len(anchors):3d}  frames with det>=0.5: {100 * (sc >= 0.5).mean():5.1f}%")
        print(report[-1], flush=True)
    Path(a.out).write_text(json.dumps(seeds, indent=1))


if __name__ == "__main__":
    main()
