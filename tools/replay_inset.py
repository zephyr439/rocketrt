"""Replay the lock-on inset (render.InsetView) over a logged run, without re-running detection / tracking.

Track states are rebuilt from the per-frame log (box, axis, status; the flame box and the predicted path are not
logged, so plume framing and lost-mode gliding are approximate). Reports how well the target is framed:
occupancy = target half-extent / view half (nominal 0.5; > 1 = the rocket overflows the inset), share of frames with
the target box outside the view, zoom reversals per minute (pumping) and the pixel shake inside the inset.
usage: replay_inset.py <video> <log.jsonl> [--from i0 --to i1] [--cls InsetView]
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rocketrt import render  # noqa: E402
from rocketrt.geometry import Axis  # noqa: E402
from rocketrt.tracker import TrackState  # noqa: E402


def state(r):
    if "obb" not in r or r["status"] == "SEARCH":
        return TrackState("SEARCH")
    ax = Axis(nose=np.array(r["nose"], float), tail=np.array(r["tail"], float), width=float(r.get("width", 6.0)),
              obb=np.array(r["obb"], np.float32), source=r.get("guide", "mask"))
    return TrackState(r["status"], ax, r.get("score", 0.5), r.get("miss", 0))


def replay(video, log, cls="InsetView", i0=0, i1=10 ** 9):
    R = {r["i"]: r for r in map(json.loads, open(log))}
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    view = getattr(render, cls)(fps)
    win = cv2.createHanningWindow((128, 128), cv2.CV_32F)
    occ, out, halves, shake = [], [], [], []
    prev, i = None, 0
    while True:
        ok, f = cap.read()
        if not ok or i > i1:
            break
        r = R.get(i)
        if r is None or i < i0:
            i += 1
            continue
        st = state(r)
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        res = view.update(st, g) if isinstance(view, render.InsetView) else view.update(st)
        if res is not None and isinstance(view, render.InsetViewV1):
            view.stabilise(g)
        if res is None:
            prev = None
            i += 1
            continue
        c, half = view.c, view.half
        halves.append(half)
        if st.axis is not None:
            o = st.axis.obb
            lo, hi = o.min(0), o.max(0)
            occ.append(float(max(hi - lo)) / 2 / half)
            out.append(bool(np.any(lo < c - half) or np.any(hi > c + half)))
        # pixel shake of the central half of the inset (padded view)
        side = int(min(2 * half, max(f.shape[:2])))
        big = cv2.copyMakeBorder(f, side, side, side, side, cv2.BORDER_CONSTANT, value=(24, 24, 24))
        x0, y0 = int(round(c[0] - side / 2)) + side, int(round(c[1] - side / 2)) + side
        q = side // 4
        cur = (cv2.resize(cv2.cvtColor(big[y0 + q:y0 + side - q, x0 + q:x0 + side - q], cv2.COLOR_BGR2GRAY), (128, 128),
                          interpolation=cv2.INTER_AREA).astype(np.float32), side)
        if prev is not None and abs(prev[1] - cur[1]) <= 2:
            (dx, dy), resp = cv2.phaseCorrelate(prev[0], cur[0], win)
            if resp > 0.05:
                shake.append(100.0 * np.hypot(dx, dy) / 256.0)
        prev = cur
        i += 1
    h = np.array(halves)
    d = np.diff(np.log(h)) if len(h) > 1 else np.zeros(1)
    sig = np.sign(np.where(np.abs(d) > 0.004, d, 0))
    sig = sig[sig != 0]
    rev = int(np.sum(sig[1:] != sig[:-1])) if len(sig) > 1 else 0
    a = np.array(occ)
    return dict(frames=len(h), occ_med=float(np.median(a)), occ_p99=float(np.percentile(a, 99)), occ_max=float(a.max()),
                out_pct=100.0 * float(np.mean(out)), over90_pct=100.0 * float(np.mean(a > 0.9)),
                zoom_rev_per_min=rev / (len(h) / fps / 60.0), shake_p90=float(np.percentile(shake, 90)) if shake else 0.0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("log")
    ap.add_argument("--from", dest="i0", type=int, default=0)
    ap.add_argument("--to", dest="i1", type=int, default=10 ** 9)
    ap.add_argument("--cls", default="InsetView")
    a = ap.parse_args()
    m = replay(a.video, a.log, a.cls, a.i0, a.i1)
    print("  ".join(f"{k} {v:.2f}" if isinstance(v, float) else f"{k} {v}" for k, v in m.items()))
