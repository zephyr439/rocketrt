"""Sky-only spans of every video, for the client demo (client 2026-12-12: the backlight judge runs only once the rocket
is in the sky; ground, pad, towers and water are never judged).

A moment of a video is kept when
  - the sky marks say sky only on BOTH sides of it (tools/sky_only.py: two AI labellers, one frame every 2 s, 0.5 s
    for the short client clips), and
  - a rocket is on screen: the rocket spans of tools/find_rocket_segments.py for the backlight test videos; for the
    normally lit videos (data/test_normal) the tracker holding the rocket body (rocketrt.run --log, the same 3-s
    presence vote as there).
Spans shorter than --min-seconds are dropped. Two sky samples 2 s apart could hide a cut to a ground shot and back:
every such gap with >= 2 shot cuts in the tracker log is listed and drawn to a check sheet (one frame of each shot in
between). Windows can be cut out by hand in outputs/backlight/sky_segments_edits.json {title: [[file, t0, t1], ...]}
(keys starting with "_" are notes). The sky marks say nothing about whether the rocket has lifted off: the first frame
of every span was checked by eye, and a rollout shot framed against the sky (客户 2) is cut out there.

usage: make_sky_segments.py [--min-seconds 2] [--out outputs/backlight/sky_segments.json]
writes {title: [[file, t0, t1], ...]} (the format of rocket_segments.json) and "_normal": [titles of normal videos]"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from make_backlight_grid import ALL  # noqa: E402
from sky_only import SkyMarks  # noqa: E402

STEP = 0.2
LOGS = ROOT / "outputs/backlight/tracklogs"
NORMAL = {  # normally lit launch videos (data/test_normal) -> tile title
    "ariane5_va249_kourou_daytime_pad_tracking.webm": "Ariane 5 VA249",
    "atlasv_ldcm_vandenberg_daytime_liftoff_tracking.webm": "Atlas V LDCM",
    "falcon9_ax1_lc39a_daytime_wide_liftoff.mp4": "Falcon 9 Ax-1",
    "falcon9_crs12_lc39a_daytime_liftoff_tracking.webm": "Falcon 9 CRS-12",
    "falcon9_crs14_slc40_daytime_liftoff_tracking.webm": "Falcon 9 CRS-14",
    "falcon9_crs19_slc40_daytime_drone_tracking.webm": "Falcon 9 CRS-19",
    "falcon9_nrol69_slc40_daytime_launch_booster_landing.webm": "Falcon 9 NROL-69",
    "longmarch3b_beidou3_xichang_daytime_overcast_liftoff.webm": "长征三号乙",
    "shuttle_sts114_lc39b_daytime_liftoff_tracking_sd.ogv": "STS-114",
}


def log_of(f):
    f = Path(f)
    return LOGS / f"{f.parent.name}__{f.stem}.jsonl"


def read_log(f):
    """{frame index: record} of the tracker log of video file f ({} when there is none)"""
    p = log_of(f)
    return {r["i"]: r for r in map(json.loads, open(p))} if p.exists() else {}


def spans(keep, times):
    out, start = [], None
    for t, k in zip(times, keep):
        if k and start is None:
            start = t
        if not k and start is not None:
            out.append([start, t - STEP]); start = None
    if start is not None:
        out.append([start, times[-1]])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-seconds", type=float, default=2.0)
    ap.add_argument("--out", default=str(ROOT / "outputs/backlight/sky_segments.json"))
    a = ap.parse_args()
    from find_rocket_segments import spans_of
    sky = SkyMarks()
    rocket = json.loads((ROOT / "outputs/backlight/rocket_segments.json").read_text())
    edits_p = ROOT / "outputs/backlight/sky_segments_edits.json"
    edits = json.loads(edits_p.read_text()) if edits_p.exists() else {}
    vids = [(t, fs, None) for t, fs in ALL] + [(NORMAL[f.name], [f], f.name) for f in sorted((ROOT / "data/test_normal").iterdir())
                                               if f.name in NORMAL]
    res, normal, check = {}, [], []
    for title, files, key in vids:
        segs = []
        for f in files:
            cap = cv2.VideoCapture(str(f))
            fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            dur = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps
            cap.release()
            times = np.arange(0.0, dur - 1e-6, STEP)
            mark = (lambda t: sky.mark(key, t)) if key else (lambda t: sky.mark(title, t, src=f))
            is_sky = np.array([mark(t) == "S" for t in times])
            log = read_log(f)
            if key:                                            # normal video: the tracker holds the rocket body
                held = np.zeros(len(times), bool)
                for i, r in log.items():
                    if r.get("status") == "LOCKED" and r.get("mode") == "body" and r.get("obb"):
                        j = int(round(i / fps / STEP))
                        if 0 <= j < len(held):
                            held[j] = True
                on = np.zeros(len(times), bool)
                for s0, s1 in spans_of(times, held, dur):
                    on |= (times >= s0) & (times <= s1)
            else:
                rs = [(s0, s1) for p, s0, s1 in rocket.get(title, []) if Path(p).name == Path(f).name]
                on = np.array([any(s0 <= t <= s1 for s0, s1 in rs) for t in times])
            for f_rel, x0, x1 in edits.get(title, []):
                if Path(f_rel).name == Path(f).name:
                    is_sky &= ~((times >= x0) & (times <= x1))
            for s0, s1 in spans(is_sky & on, times):
                if s1 - s0 + STEP < a.min_seconds:
                    continue
                segs.append([str(Path(f).relative_to(ROOT)), round(float(s0), 2), round(float(min(s1 + STEP, dur)), 2)])
                # shot cuts inside the span (the tracker resets at every cut and counts them in "scene")
                scene = {i: r.get("scene") for i, r in log.items()}
                i0, i1 = int(s0 * fps), int(min(s1 + STEP, dur) * fps)
                cuts = [i for i in range(i0 + 1, i1) if i in scene and i - 1 in scene and scene[i] != scene[i - 1]]
                gap = 2.0 if not title.startswith("客户") else 0.5
                for c0, c1 in zip(cuts, cuts[1:]):
                    if (c1 - c0) / fps < gap:                  # a shot that may fall between two sky samples
                        check.append((title, f, (c0 + c1) / 2 / fps))
        if segs:
            res[title] = segs
            if key:
                normal.append(title)
    res["_normal"] = normal
    Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1))
    for t, s in res.items():
        if not t.startswith("_"):
            print(f"{t:18s} {sum(x[2] - x[1] for x in s):6.1f} s in {len(s)} span(s)" + ("  (normally lit)" if t in normal else ""))
    print(f"{len(check)} short shot(s) between two sky samples to check")
    if check:
        tiles = []
        for title, f, t in check:
            cap = cv2.VideoCapture(str(f))
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
            ok, im = cap.read()
            if ok:
                im = cv2.resize(im, (480, 270))
                cv2.putText(im, f"{title[:14]} {t:.1f}s", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                tiles.append(im)
        while len(tiles) % 4:
            tiles.append(np.zeros_like(tiles[0]))
        sheet = np.vstack([np.hstack(tiles[k:k + 4]) for k in range(0, len(tiles), 4)])
        cv2.imwrite(str(Path(a.out).with_name("sky_segments_check.jpg")), sheet)
        for c in check:
            print("  check:", c[0], Path(c[1]).name, f"{c[2]:.1f} s")


if __name__ == "__main__":
    main()
