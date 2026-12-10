"""Candidate seed boxes for ground-truth shots, for manual selection (evaluation GT, not training).

usage: propose_seeds.py <segments.json> <out_candidates.json> <sheet_dir> [--per-shot 4]
For a few frames per shot, candidates come from Grounding DINO ("rocket", zero-shot, independent of our
model) and from the current rocket model. Every candidate gets an id "<frame>:<k>" drawn on a review
sheet (one row per shot, frames left to right), so seeds can be picked by id and fixed by hand.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from gdino import GDino  # noqa: E402
from rocketrt.detector import RocketDetector  # noqa: E402
from rocketrt.geometry import LazyGray  # noqa: E402

COL = {"gd": (255, 160, 0), "m": (0, 255, 0)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("segments")
    ap.add_argument("out")
    ap.add_argument("sheets")
    ap.add_argument("--per-shot", type=int, default=4)
    ap.add_argument("--weights", default="", help="seg model (default: rocketrt.paths.seg_weights())")
    a = ap.parse_args()
    segs = json.loads(Path(a.segments).read_text())
    gd = GDino()
    from rocketrt.paths import seg_weights
    det = RocketDetector(a.weights or str(seg_weights()), frame_shape=(1080, 1920), conf=0.3)
    det.warmup((1080, 1920, 3))
    Path(a.sheets).mkdir(parents=True, exist_ok=True)
    cands, rows, src_rows = {}, [], {}
    for s in segs:
        n = s["n"]
        idx = sorted(set(int(round(k * (n - 1) / max(1, a.per_shot - 1))) for k in range(a.per_shot)))
        cands[s["id"]] = {}
        tiles = []
        for i in idx:
            im = cv2.imread(str(ROOT / s["frames"][i]))
            cs = []
            for b, sc, _ in gd(Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)), ["rocket"], box_thr=0.25):
                if (b[2] - b[0]) * (b[3] - b[1]) < 0.8 * im.shape[0] * im.shape[1]:
                    cs.append(("gd", [int(v) for v in b], round(sc, 2)))
            for d in det(im, LazyGray(im)):
                if d.kind != "plume":
                    ob = d.axis.obb
                    cs.append(("m", [int(ob[:, 0].min()), int(ob[:, 1].min()), int(ob[:, 0].max()), int(ob[:, 1].max())], round(d.score, 2)))
            cands[s["id"]][i] = [{"id": f"{i}:{k}", "src": c[0], "box": c[1], "score": c[2]} for k, c in enumerate(cs)]
            vis = im.copy()
            for k, (src, b, sc) in enumerate(cs):
                cv2.rectangle(vis, (b[0], b[1]), (b[2], b[3]), COL[src], 3)
                cv2.putText(vis, f"{k}{src}{sc:.2f}", (b[0], max(30, b[1] - 6)), 0, 1.1, COL[src], 3)
            t = cv2.resize(vis, (480, 270))
            cv2.putText(t, f"{s['id'].replace('t2_', '').replace('t3_', '')}#{i}", (4, 18), 0, 0.6, (0, 0, 255), 2)
            tiles.append(t)
        tiles += [np.zeros_like(tiles[0])] * (a.per_shot - len(tiles))
        src_rows.setdefault(s["source"], []).append(np.hstack(tiles))
        print(s["id"], {i: len(v) for i, v in cands[s["id"]].items()}, flush=True)
    for src, rs in src_rows.items():
        for k in range(0, len(rs), 7):
            cv2.imwrite(str(Path(a.sheets) / f"{src}_{k // 7}.jpg"), np.vstack(rs[k:k + 7]), [cv2.IMWRITE_JPEG_QUALITY, 85])
    Path(a.out).write_text(json.dumps(cands, indent=1))


if __name__ == "__main__":
    main()
