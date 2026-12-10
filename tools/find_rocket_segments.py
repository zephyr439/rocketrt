"""Time spans of each video where a rocket is actually on screen (drops title cards, black frames, text slides,
on-board views and empty sky): our detector at 5 frames per second, a 3 s sliding presence vote, short gaps bridged,
short spans dropped.  usage: find_rocket_segments.py [--out outputs/backlight/rocket_segments.json]"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from make_backlight_grid import ALL  # noqa: E402
from rocketrt.targets import OurRocketTargets  # noqa: E402

STEP = 0.2          # s between samples
WIN = 3.0           # presence vote window (s)
VOTE = 0.3          # fraction of samples in the window with a rocket
GAP = 1.5           # bridge gaps shorter than this (s)
MIN_SPAN = 3.0      # drop spans shorter than this (s)
TRACKED = {}
EDITS = json.loads((ROOT / "outputs/backlight/rocket_segments_edits.json").read_text()) \
    if (ROOT / "outputs/backlight/rocket_segments_edits.json").exists() else {}


def _win_mean(x, w):
    """Centred moving average with the same length as x (window clipped at the ends)."""
    c = np.concatenate([[0.0], np.cumsum(x)])
    i = np.arange(len(x))
    lo, hi = np.maximum(0, i - w // 2), np.minimum(len(x), i + w // 2 + 1)
    return (c[hi] - c[lo]) / (hi - lo)


def spans_of(times, present, dur):
    if not len(times):
        return []
    x = present.astype(float)
    vote = _win_mean(x, max(1, int(round(WIN / STEP)))) >= VOTE
    vote &= _win_mean(x, 11) > 0                          # within 1 s of a detection
    out, start = [], None
    for t, v in zip(times, vote):
        if v and start is None:
            start = t
        if not v and start is not None:
            out.append([start, t]); start = None
    if start is not None:
        out.append([start, times[-1] + STEP])
    merged = []
    for s in out:
        if merged and s[0] - merged[-1][1] < GAP:
            merged[-1][1] = s[1]
        else:
            merged.append(s)
    return [[round(a, 2), round(b, 2)] for a, b in merged if b - a >= min(MIN_SPAN, 0.5 * dur)]   # short clips: half


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "outputs/backlight/rocket_segments.json"))
    a = ap.parse_args()
    tg = OurRocketTargets()
    # times where the full tracking system had the rocket BODY locked (outputs/backlight/tracklogs, rocketrt.run --log
    # on every video): it keeps hold of a backlit body where the single-frame detector misses it
    for title, fs in ALL:
        for f in fs:
            log = ROOT / "outputs/backlight/tracklogs" / f"{f.parent.name}__{f.stem}.jsonl"
            if not log.exists():
                continue
            fps = cv2.VideoCapture(str(f)).get(cv2.CAP_PROP_FPS) or 25.0
            for line in open(log):
                r = json.loads(line)
                if r.get("status") == "LOCKED" and r.get("mode") == "body" and "obb" in r:
                    TRACKED.setdefault(str(f), []).append(r["i"] / fps)
    res = {}
    for title, files in ALL:
        segs = []
        for f in files:
            cap = cv2.VideoCapture(str(f))
            fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            step = max(1, int(round(STEP * fps)))
            times, pres, cards, i = [], [], [], 0
            while True:
                if not cap.grab():
                    break
                if i % step == 0:
                    ok, im = cap.retrieve()
                    if ok:
                        if im.shape[:2] != (1080, 1920):
                            im = cv2.resize(im, (1920, 1080), interpolation=cv2.INTER_AREA)
                        times.append(i / fps)
                        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
                        # black frame or a title / text card: almost all black, no mid tones, no colour
                        # (a night scene is dark too, but has dim structure and coloured lights)
                        cards.append(float((g < 25).mean()) >= 0.75 and float(((g >= 25) & (g < 200)).mean()) < 0.03
                                     and cv2.mean(cv2.cvtColor(im, cv2.COLOR_BGR2HSV))[1] < 20)
                        pres.append(any(t.kind != "attached" for t in tg(im)) and not cards[-1])
                i += 1
            dur = i / fps
            pres = np.array(pres, bool)
            for tt in TRACKED.get(str(f), []):                  # the tracking system saw it there too
                j = int(round(tt / STEP))
                if 0 <= j < len(pres):
                    pres[j] = True
            for j, c in enumerate(cards):
                if c:
                    pres[j] = False                          # even if the tracker coasted through it
            sp = spans_of(np.array(times), pres, dur)
            for t, c in zip(times, cards):                   # never bridge over a card
                if c:
                    sp = [x for s0, s1 in sp for x in ([[s0, min(s1, t - STEP)]] if s0 < t - STEP else []) +
                          ([[max(s0, t + STEP), s1]] if s1 > t + STEP else []) if s0 <= t <= s1] + \
                         [[s0, s1] for s0, s1 in sp if not (s0 <= t <= s1)]
                    sp = sorted(sp)
            sp = [[round(a, 2), round(b, 2)] for a, b in sp if b - a >= min(MIN_SPAN, 0.5 * dur)]
            segs += [[str(f.relative_to(ROOT)), s, min(e, dur)] for s, e in sp]
        for f_rel, t0, t1 in EDITS.get(title, {}).get("exclude", []):      # hand corrections after review
            out = []
            for f, s0, s1 in segs:
                if f != f_rel or s1 <= t0 or s0 >= t1:
                    out.append([f, s0, s1]); continue
                if s0 < t0: out.append([f, s0, t0])
                if s1 > t1: out.append([f, t1, s1])
            segs = out
        segs += [list(x) for x in EDITS.get(title, {}).get("include", [])]
        segs = sorted(segs, key=lambda x: (x[0], x[1]))
        res[title] = segs
        print(f"{title:18s} kept {sum(e - s for _, s, e in segs):6.1f} s in {len(segs)} spans", flush=True)
    Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print(a.out)


if __name__ == "__main__":
    main()
