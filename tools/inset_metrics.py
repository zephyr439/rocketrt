"""Lock-on inset quality from a run log: where the target sits in the inset and how much it jumps.

usage: inset_metrics.py <log.jsonl> [--w 1920 --h 1080] [--from i0 --to i1]
Per frame: r = (target centre - actual crop centre) / view half (|r| = 1 at the inset edge).
Reports: jitter = median / p95 frame-to-frame change of r (x100, % of half view), edge = share of frames with the
target box beyond 85% of the half view, offset = median |r|; and the source jitter (2nd difference of the target
centre on screen, px) as a measure of how shaky the original footage is.
"""
import argparse
import json

import numpy as np


def load(p):
    return [json.loads(l) for l in open(p)]


def metrics(R, w, h, i0=0, i1=10 ** 9, pad=False):
    rs, edge, src = [], [], []
    prev_c = []
    for r in R:
        if not (i0 <= r["i"] <= i1) or "inset_c" not in r or "obb" not in r or r["status"] == "SEARCH":
            rs.append(None); prev_c = []
            continue
        half = r["inset"]; side = min(2 * half, h, w)
        if pad:
            side = min(2 * half, max(h, w)); cx, cy = r["inset_c"]
        else:
            cx = np.clip(r["inset_c"][0] - side / 2, 0, w - side) + side / 2
            cy = np.clip(r["inset_c"][1] - side / 2, 0, h - side) + side / 2
        o = np.array(r["obb"]); lo, hi = o.min(0), o.max(0); tc = (lo + hi) / 2
        rr = (tc - [cx, cy]) / (side / 2)
        rs.append(rr)
        far = max(abs(hi[0] - cx), abs(lo[0] - cx), abs(hi[1] - cy), abs(lo[1] - cy)) / (side / 2)
        edge.append(far > 0.85)
        prev_c.append(tc)
        if len(prev_c) >= 3:
            src.append(float(np.linalg.norm(prev_c[-1] - 2 * prev_c[-2] + prev_c[-3])))
    d = [float(np.linalg.norm(b - a)) for a, b in zip(rs, rs[1:]) if a is not None and b is not None]
    off = [float(np.linalg.norm(x)) for x in rs if x is not None]
    if not d:
        return None
    return dict(n=len(off), jitter_med=100 * np.median(d), jitter_p95=100 * np.percentile(d, 95),
                offset_med=float(np.median(off)), edge=100 * float(np.mean(edge)), src_jitter_med=float(np.median(src)) if src else 0.0,
                src_jitter_p95=float(np.percentile(src, 95)) if src else 0.0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--w", type=int, default=1920)
    ap.add_argument("--h", type=int, default=1080)
    ap.add_argument("--from", dest="i0", type=int, default=0)
    ap.add_argument("--to", dest="i1", type=int, default=10 ** 9)
    ap.add_argument("--pad", action="store_true", help="view may extend past the frame (InsetView v3)")
    a = ap.parse_args()
    for p in a.logs:
        m = metrics(load(p), a.w, a.h, a.i0, a.i1, a.pad)
        print(p.split("/")[-1][:40], "" if m is None else "  ".join(f"{k} {v:.2f}" if isinstance(v, float) else f"{k} {v}" for k, v in m.items()))
