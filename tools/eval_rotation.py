"""Rotation benchmark: does the detector recognise a rocket that is tilted / sideways / inverted?

Held-out data only (test_web2, never used for training; SAM 2 ground-truth masks). For sampled frames with a visible
rocket, a square region around it (side 4 rocket lengths, at least 256 px; what the tracker's ROI looks at) is
rotated together with the ground-truth mask by each test angle and run through the detector in ROI mode.
Per angle: detected = a body detection (score >= 0.25) centred within half a rocket length of the truth;
hit = detected and rotated-box IoU >= 0.5 with the truth's minimum-area rectangle.
usage: eval_rotation.py --weights W [--angles 0,30,60,90,135,180] [--n 240] [--out file.json]
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))


def samples(n, min_len=20, seed=0):
    from eval_t2 import load_gt
    segs = json.loads((ROOT / "data" / "segments_t2.json").read_text())
    frames = {}
    for s in segs:
        for j, fp in enumerate(s["frames"]):
            frames[(s["source"], int(Path(fp).stem.split("_")[1]))] = ROOT / fp
    gt = load_gt(segs)
    items = []
    for src, d in gt.items():
        for idx, (kind, mpath, _) in d.items():
            if kind == "visible" and (src, idx) in frames and Path(mpath).exists():
                items.append((src, idx, frames[(src, idx)], Path(mpath)))
    rng = np.random.default_rng(seed)
    by_src = {}
    for it in items:
        by_src.setdefault(it[0], []).append(it)
    out = []
    per = max(1, n // max(1, len(by_src)))
    for src, lst in sorted(by_src.items()):
        lst = sorted(lst, key=lambda t: t[1])
        pick = lst if len(lst) <= per else [lst[int(k)] for k in np.linspace(0, len(lst) - 1, per)]
        out += pick
    return out


def obb_iou(p1, p2, shape):
    a = np.zeros(shape, np.uint8)
    b = np.zeros(shape, np.uint8)
    cv2.fillPoly(a, [np.round(p1).astype(np.int32)], 1)
    cv2.fillPoly(b, [np.round(p2).astype(np.int32)], 1)
    inter = np.logical_and(a, b).sum()
    uni = np.logical_or(a, b).sum()
    return inter / uni if uni else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--angles", default="0,30,60,90,135,180")
    ap.add_argument("--n", type=int, default=240)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    from rocketrt.detector import RocketDetector
    from rocketrt.geometry import LazyGray
    det = RocketDetector(a.weights, frame_shape=(1080, 1920))
    angles = [float(x) for x in a.angles.split(",")]
    res = {ang: {"n": 0, "det": 0, "hit": 0, "score": []} for ang in angles}
    used = 0
    for src, idx, fp, mp in samples(a.n):
        img = cv2.imread(str(fp))
        m = cv2.imread(str(mp), 0)
        if img is None or m is None:
            continue
        if m.shape[:2] != img.shape[:2]:
            m = cv2.resize(m, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        ys, xs = np.nonzero(m > 0)
        if len(xs) < 20:
            continue
        pts = np.stack([xs, ys], 1).astype(np.float32)
        (cx, cy), (w, h), _ = cv2.minAreaRect(pts)
        L = max(w, h)
        if L < 20:
            continue
        side = int(max(4 * L, 256))
        pad = side
        big = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REFLECT_101)
        bm = cv2.copyMakeBorder(m, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
        x0, y0 = int(cx) + pad - side // 2, int(cy) + pad - side // 2
        crop, cm = big[y0:y0 + side, x0:x0 + side], bm[y0:y0 + side, x0:x0 + side]
        used += 1
        for ang in angles:
            M = cv2.getRotationMatrix2D((side / 2, side / 2), ang, 1.0)
            rc = cv2.warpAffine(crop, M, (side, side), borderMode=cv2.BORDER_REFLECT_101)
            rm = cv2.warpAffine(cm, M, (side, side), flags=cv2.INTER_NEAREST, borderValue=0)
            ys, xs = np.nonzero(rm > 0)
            g = cv2.boxPoints(cv2.minAreaRect(np.stack([xs, ys], 1).astype(np.float32)))
            gc = g.mean(0)
            r = res[ang]
            r["n"] += 1
            best, bscore = None, 0.0
            for d in det(rc, LazyGray(rc), (0, 0, side, side)):
                if d.kind == "plume":
                    continue
                if np.linalg.norm(d.axis.center - gc) < 0.5 * L and d.score > bscore:
                    best, bscore = d, d.score
            r["score"].append(bscore)
            if best is not None and bscore >= 0.25:
                r["det"] += 1
                if obb_iou(best.axis.obb, g, (side, side)) >= 0.5:
                    r["hit"] += 1
    print(f"weights {a.weights}  frames {used} (test_web2, held-out)")
    out = {}
    for ang, r in res.items():
        n = max(r["n"], 1)
        out[ang] = {"n": r["n"], "detected": r["det"] / n, "hit": r["hit"] / n, "mean_score": float(np.mean(r["score"])) if r["score"] else 0}
        print(f"  rotated {ang:5.0f} deg: detected {100 * r['det'] / n:5.1f}%   hit (IoU>=.5) {100 * r['hit'] / n:5.1f}%   mean score {out[ang]['mean_score']:.2f}")
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
