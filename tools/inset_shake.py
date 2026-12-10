"""Visual shake of the lock-on inset, measured on the actual pixels (not on the detection box).

For consecutive frames, the central half of the inset crop (where the target is) is cut from the video at the
logged view centre / size, resized to 128 px, and phase-correlated with the previous one: the residual image
motion inside the inset, in % of the inset side per frame. usage: inset_shake.py <video> <log.jsonl> [...]
"""
import json
import sys

import cv2
import numpy as np


def shake(video, log, i0=0, i1=10 ** 9, pad=False):
    R = {r["i"]: r for r in map(json.loads, open(log))}
    cap = cv2.VideoCapture(video)
    win = cv2.createHanningWindow((128, 128), cv2.CV_32F)
    prev, out, i = None, [], 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        r = R.get(i)
        cur = None
        if r is not None and i0 <= i <= i1 and "inset_c" in r and "inset" in r:
            h, w = f.shape[:2]
            if pad:
                side = int(min(2 * r["inset"], max(h, w)))
                x0, y0 = int(round(r["inset_c"][0] - side / 2)), int(round(r["inset_c"][1] - side / 2))
                big = cv2.copyMakeBorder(f, side, side, side, side, cv2.BORDER_CONSTANT, value=(24, 24, 24))
                x0, y0 = x0 + side, y0 + side
                src = big
            else:
                side = int(min(2 * r["inset"], h, w))
                x0 = int(np.clip(r["inset_c"][0] - side / 2, 0, w - side)); y0 = int(np.clip(r["inset_c"][1] - side / 2, 0, h - side))
                src = f
            q = side // 4
            g = cv2.cvtColor(src[y0 + q:y0 + side - q, x0 + q:x0 + side - q], cv2.COLOR_BGR2GRAY)
            cur = (cv2.resize(g, (128, 128), interpolation=cv2.INTER_AREA).astype(np.float32), side)
        if cur is not None and prev is not None and abs(prev[1] - cur[1]) <= 2:
            (dx, dy), resp = cv2.phaseCorrelate(prev[0], cur[0], win)
            if resp > 0.05:
                out.append(100.0 * np.hypot(dx, dy) / 128.0 * 0.5)   # % of the full inset side
        prev = cur
        i += 1
    a = np.array(out)
    return dict(n=len(a), med=float(np.median(a)), p90=float(np.percentile(a, 90)), p99=float(np.percentile(a, 99)),
                over2=float(100 * np.mean(a > 2.0)))


if __name__ == "__main__":
    pad = "--pad" in sys.argv
    args = [x for x in sys.argv[1:] if x != "--pad"]
    v = args[0]
    for lg in args[1:]:
        m = shake(v, lg, pad=pad)
        print(lg.split("/")[-2] + "/" + lg.split("/")[-1][:30], "  ".join(f"{k} {x:.2f}" if isinstance(x, float) else f"{k} {x}" for k, x in m.items()))
