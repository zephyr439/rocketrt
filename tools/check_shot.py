"""Self-check of the shipped shot judgement (rocketrt/shot.py): replays clips through judge_shot + CloudWatch exactly as
a caller would, prints the speed and compares the warnings with a list of known passages.
usage: check_shot.py <clips.json> [--every-s 0.1667]    clips.json: [{"clip", "log" (tracker log), "events": [[start, end, contact], ...],
"windows": [[start, end], ...]}, ...], seconds of the clip"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "threads;1")
import cv2
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from make_blind_rubric_sheets import held_boxes
from rocketrt.cloud import CloudWatch
from rocketrt.shot import judge_shot


def replay(a):
    """[(t, score, warning, occluded, clear, since)] (clear None: no box or too small, not judged) and the time per judged
    picture; one clip, one decoder"""
    job, every = a
    cv2.setNumThreads(1)
    boxes, cap = held_boxes(job["log"]), cv2.VideoCapture(job["clip"])
    fps, i, nxt, w, rows, ms = cap.get(cv2.CAP_PROP_FPS) or 25.0, 0, 0.0, CloudWatch(), [], []
    cuts = sorted(job.get("cuts", []))
    while cap.grab():
        t = i / fps
        while cuts and t >= cuts[0] - 1e-3:
            cuts.pop(0)
            w.reset()
        if t >= nxt - 1e-6:
            nxt = t + every
            b = boxes.get(i)
            if b is not None:
                ok, im = cap.retrieve()
                t0 = time.perf_counter()
                s = judge_shot(im, b)
                st = w.update(s.imaging.raw if s.judged else None, t)
                ms.append(1e3 * (time.perf_counter() - t0))
                rows.append((t, st.score, st.warning, s.cloud.occluded, s.imaging.clear, st.since))
            else:
                st = w.update(None, t)
                rows.append((t, 0.0, st.warning, None, None, st.since))
        i += 1
    cap.release()
    return rows, float(np.median(ms)) if ms else np.nan


def score(job, rows):
    """(judged minutes inside the windows, false warnings, [delay or None per passage])"""
    inw = [r for r in rows if any(a <= r[0] <= b for a, b in job["windows"])]
    on, last = [], None
    for r in inw:
        if r[2] and r[5] != last:
            last = r[5]
            on.append([r[0], r[0]])
        elif r[2]:
            on[-1][1] = r[0]
    hit, near = [], []
    for a, b, c in job["events"]:
        near.append((a - 0.5, b + 1.5))
        if c is None or not any(a <= r[0] <= b and r[4] is not None for r in inw):
            continue
        g = [x[0] for x in on if x[1] >= c - 0.5 and x[0] <= b + 0.3]
        hit.append(g[0] - c if g else None)
    false = [x for x in on if not any(p <= x[1] and x[0] <= q for p, q in near)]
    return sum(r[4] is not None for r in inw), false, hit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clips")
    ap.add_argument("--every-s", type=float, default=1 / 6)
    ap.add_argument("--quiet", action="store_true", help="counts only (blind sets)")
    ap.add_argument("--out", help="save the per-picture rows (json)")
    a = ap.parse_args()
    jobs = json.loads(Path(a.clips).read_text())
    with Pool(5) as p:
        R = p.map(replay, [(j, a.every_s) for j in jobs], chunksize=1)
    n, F, H = 0, [], []
    for j, (rows, _) in zip(jobs, R):
        k, f, h = score(j, rows)
        n, F, H = n + k, F + [(j["clip"], round(x[0], 1)) for x in f], H + h
        if not a.quiet and (f or None in h):
            print(Path(j["clip"]).parent.name, Path(j["clip"]).name, "false at", [round(x[0], 1) for x in f], "delays", h)
    mins, d = n * a.every_s / 60, [x for x in H if x is not None]
    print(f"{len(jobs)} clips, {mins:.1f} judged minutes; false warnings {len(F)} = {len(F) / max(mins, 1e-9):.2f} per minute; "
          f"passages warned {len(d)} of {len(H)}" + (f", delay after contact median {np.median(d):+.2f} s, 80 % within {np.quantile(d, .8):+.2f} s" if d else ""))
    print(f"judge_shot + CloudWatch: median {np.nanmedian([m for _, m in R]):.1f} ms per judged picture, one thread (5 running side by side)")
    if a.out:
        Path(a.out).write_text(json.dumps([dict(clip=j["clip"], rows=[[None if isinstance(v, float) and v != v else v for v in map(lambda q: q.item() if hasattr(q, "item") else q, r)] for r in rows]) for j, (rows, _) in zip(jobs, R)]))


if __name__ == "__main__":
    main()
