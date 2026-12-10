"""Candidate EXHAUST seed boxes for the training shots, for manual selection (exhaust class of the v3 model).

usage: propose_exhaust.py <segments.json> <out_candidates.json> <sheet_dir> [--every 30] [--ids a,b]
Every `--every`-th frame of each segment gets candidates from
  gd : Grounding DINO, prompt "rocket exhaust flame" (zero-shot, independent of our rules)
  f  : the rule-based flame finder (bright + warm blobs, relaxed thresholds)
  g  : the faint-glow finder (warmer / brighter than the local surroundings), whole frame
and the reviewed BODY mask box (b, white) for context. Each candidate has an id "<frame>:<k>" on the sheet
(tiles 640x360, 3 per row), so seeds can be picked by id and corrected by hand.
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
from rocketrt.flame import find_flames, find_glow  # noqa: E402

COL = {"gd": (255, 160, 0), "f": (0, 220, 255), "g": (255, 0, 255), "b": (255, 255, 255)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("segments")
    ap.add_argument("out")
    ap.add_argument("sheets")
    ap.add_argument("--every", type=int, default=30)
    ap.add_argument("--ids", default="")
    a = ap.parse_args()
    segs = json.loads(Path(a.segments).read_text())
    only = set(filter(None, a.ids.split(",")))
    gd = GDino()
    Path(a.sheets).mkdir(parents=True, exist_ok=True)
    out = json.loads(Path(a.out).read_text()) if Path(a.out).exists() else {}
    for s in segs:
        if only and s["id"] not in only:
            continue
        meta_p = ROOT / "data" / "auto_masks" / f"{s['id']}.json"
        meta = json.loads(meta_p.read_text()) if meta_p.exists() else None
        idx = list(range(0, s["n"], a.every))
        if idx[-1] != s["n"] - 1:
            idx.append(s["n"] - 1)
        cands, tiles = {}, []
        for i in idx:
            im = cv2.imread(str(ROOT / s["frames"][i]))
            H, W = im.shape[:2]
            cs = []
            for b, sc, _ in gd(Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)), ["rocket exhaust flame"], box_thr=0.2):
                if (b[2] - b[0]) * (b[3] - b[1]) < 0.5 * H * W:
                    cs.append(("gd", [int(v) for v in b], round(float(sc), 2)))
            for d in find_flames(im, None, max_side=640, max_n=3, relaxed=True):
                cs.append(("f", [int(v) for v in d.box], round(float(d.warm), 2)))
            for d in find_glow(im, (0, 0, W, H), max_side=480, max_n=2):
                cs.append(("g", [int(v) for v in d.box], round(float(d.warm), 2)))
            body = None
            if meta is not None and i < len(meta) and meta[i].get("bbox") and not meta[i].get("skip"):
                body = meta[i]["bbox"]
            cands[i] = {"cands": [{"id": f"{i}:{k}", "src": c[0], "box": c[1], "score": c[2]} for k, c in enumerate(cs)],
                        "body": body}
            vis = im.copy()
            lw = max(2, W // 640)
            if body:
                cv2.rectangle(vis, tuple(body[:2]), tuple(body[2:]), COL["b"], lw)
            for k, (src, b, sc) in enumerate(cs):
                cv2.rectangle(vis, (b[0], b[1]), (b[2], b[3]), COL[src], lw)
                cv2.putText(vis, f"{k}{src}", (b[0], max(20, b[1] - 4)), 0, 0.5 * lw, COL[src], lw)
            t = cv2.resize(vis, (640, 360))
            cv2.putText(t, f"{s['id']}#{i}", (4, 20), 0, 0.7, (0, 0, 255), 2)
            tiles.append(t)
        out[s["id"]] = {str(k): v for k, v in cands.items()}
        for k in range(0, len(tiles), 9):
            grp = tiles[k:k + 9]
            grp += [np.zeros_like(grp[0])] * ((3 - len(grp) % 3) % 3)
            sheet = np.vstack([np.hstack(grp[r:r + 3]) for r in range(0, len(grp), 3)])
            cv2.imwrite(str(Path(a.sheets) / f"{s['id']}_{k // 9}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
        print(s["id"], len(idx), "frames", sum(len(v["cands"]) for v in cands.values()), "cands", flush=True)
        Path(a.out).write_text(json.dumps(out, indent=0))


if __name__ == "__main__":
    main()
