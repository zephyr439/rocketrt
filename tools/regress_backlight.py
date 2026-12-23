"""Regression check of the backlight judge: run a judge module over all development data, save every per-frame result,
and compare two such runs (what got better, what got worse, which frames / clips changed).

Suites (development data only; test_web8 .. test_web14 and data/photo_set1 .. photo_set4 were the blind tests of 2026-12-17 .. 12-20 and
are development data since, sets w8 .. w14 and p1 .. p4 = still photos with the collector's approximate body boxes;
2026-12-23: c1 / b1 = data/cloud_web1 / cloud_blind1, 33 launches picked for cloud; w16 = 20 random Chinese
launches (blind test of 2026-12-23), w16b = 8 with light behind the rocket, night1 = 14 night launches; w17a / w17b = the second such
blind test, 20 random launches + 4):
  labels  AI-labelled sky frames (the labellers are AI models, not humans): rubric_labels, dev5, dev6, test_web5/6/7/8
          (outputs/backlight/{rubric_labels, dev5, dev6, blind56/w5, blind56/w6, blind7/w7, blind8/w8}); scene S, box on the body,
          box >= 15 % of the picture height; categories as in tools/eval_clear_cases.py
  clips   every tracked development clip (dev5, dev6, test_web5/6/7/8 windows, tracker logs under outputs/backlight),
          ~6 judged frames per second as ChannelJudge judges them (box = the tracker's body box; a frame without a box
          or with a box < 15 % restarts the smoothing). Each clip is smoothed with the module's own ChannelJudge
          (feed), so a change of the smoothing is measured as well: yes/no and level changes per minute, the level
          shown in night clips (only the rocket's own flame is bright: must stay green), the smoothed yes/no at the
          labelled frames
  demo    the sky demo's judged frames (outputs/backlight/sky_demo/wall_*.jsonl, 30,689 frames)
  tune    normal-lit videos, the old blind labels (B / N / S), the guard videos (tools/backlight_tune_eval.py --sky)
  exposure the labelled sky frames again with the exposure changed in linear light (sRGB ~ gamma 2.2) by x0.7 and x1.4
          (about half a stop down / up; darker keeps saturated pixels saturated -- the sun stays clipped). A camera may
          expose the same scene that much differently; labels as recorded (a much brighter sky may read paler to a
          person, so read the x1.4 false alarms as a stress test, not as accuracy)

usage:
  regress_backlight.py snapshot [--module rocketrt/backlight.py] --out snap.pkl [--suites labels,clips,demo,tune,exposure] [--only w8]
  regress_backlight.py compare base.pkl new.pkl [--speed] [--list 12] [--only w8]
"""
import argparse
import collections
import datetime
import hashlib
import json
import pickle
import sys
import tempfile
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT)]         # ROOT: a module copy finds the rocketrt package (body network)
from backlight_tune_eval import load  # noqa: E402
from eval_clear_cases import category, per_rater, vote  # noqa: E402

B = ROOT / "outputs/backlight"
LABEL_SETS = {"rubric_labels": B / "rubric_labels", "dev5": B / "dev5", "dev6": B / "dev6", "w5": B / "blind56/w5",
              "w6": B / "blind56/w6", "w7": B / "blind7/w7", "w8": B / "blind8/w8", "w9": B / "blind9/w9", "w10": B / "blind10/w10", "w11": B / "blind11/w11",
              "w12": B / "blind12/w12", "p1": B / "blind12/p1",
              "w13": B / "blind13/w13", "p2": B / "blind13/p2", "p3": B / "blind14/p3", "p4": B / "blind15/p4", "w14": B / "blind15/w14",
              "c1": B / "blind16/c1", "b1": B / "blind16/b1", "w16": B / "blind17/w16", "w16b": B / "blind17/w16b", "night1": B / "round26/night1",
              "w17a": B / "blind18/w17a", "w17b": B / "blind18/w17b"}
CLIP_DIRS = {"dev5": "bl_dev5_clips", "dev6": "bl_dev6_clips", "w5": "test_web5_clips", "w6": "test_web6_clips",
             "w7": "test_web7_clips", "w8": "test_web8_clips", "w9": "test_web9_clips", "w10": "test_web10_clips", "w11": "test_web11_clips", "w12": "test_web12_clips", "w13": "test_web13_clips", "w14": "test_web14_clips", "c1": "cloud_web1_clips", "b1": "cloud_blind1_clips", "w16": "test_web16_clips", "w16b": "test_web16b_clips", "night1": "night_dev_clips", "w17a": "test_web17a_clips", "w17b": "test_web17b_clips"}
TRACKLOGS = {"bl_dev5_clips": B / "dev5/tracklogs", "bl_dev6_clips": B / "dev6/tracklogs",
             "test_web5_clips": B / "blind56/tracklogs5", "test_web6_clips": B / "blind56/tracklogs6",
             "test_web7_clips": B / "blind7/tracklogs", "test_web8_clips": B / "blind8/tracklogs", "test_web9_clips": B / "blind9/tracklogs", "test_web10_clips": B / "blind10/tracklogs", "test_web11_clips": B / "blind11/tracklogs", "test_web12_clips": B / "blind12/tracklogs", "test_web13_clips": B / "blind13/tracklogs", "test_web14_clips": B / "blind15/tracklogs",
             "cloud_web1_clips": B / "cloud/tracklogs_web1", "cloud_blind1_clips": B / "cloud/blind1/tracklogs",
             "test_web16_clips": B / "blind17/tracklogs", "test_web16b_clips": B / "blind17/tracklogs_w16b", "night_dev_clips": B / "round26/tracklogs_night1",
             "test_web17a_clips": B / "blind18/tracklogs_w17a", "test_web17b_clips": B / "blind18/tracklogs_w17b"}
# night clips: dark sky, the only strong light is the rocket's own flame (and the moon) -> the shown level should stay
# green (client: the own flame is never backlight). Looked at 2026-12-17. Not included: test_web7 Soyuz VS15 / VS16
# "nightflame" -- Arianespace's 3-D flight animation, not camera footage (they slipped into test_web7).
NIGHT = {"data/bl_dev6_clips/cn_cz2f_shenzhou18_night", "data/bl_dev6_clips/cn_cz2f_shenzhou15_nightmoon",
         "data/bl_dev6_clips/intl_pslv_c53_dsseo_darkdusk", "data/bl_dev6_clips/us_shuttle_sts104_night",
         "data/test_web7_clips/us_falcon9_bandwagon5_predawn"}
JUDGE_FPS = 6.0          # judged frames per second in the clip replay (ChannelJudge every=5 at 25-30 fps: 5-6 per second)
MIN_FRAC = 0.15
_MODS = {}


def _mod(path):
    if path not in _MODS:
        cv2.setNumThreads(1)
        _MODS[path] = load(path)
    return _MODS[path]


def _res(r):
    """compact per-frame result"""
    if not r.judged:
        return None
    return (float(r.conf), float(r.score), r.cue)


# ---------------------------------------------------------------- jobs (one process each)
def job_labels(a):
    mp, items = a
    M = _mod(mp)
    out = {}
    for key, it in items:
        im = cv2.imread(it["path"])
        if max(it["box"][2] - it["box"][0], it["box"][3] - it["box"][1]) < MIN_FRAC * im.shape[0]:
            continue                                        # under the 15 % size rule
        r = M.analyze(im, [M.Target(box=it["box"])], min_box_frac=0)
        out[key] = dict(it, res=_res(r))
    return "labels", out


def tracker_boxes(log):
    out = {}
    for r in map(json.loads, open(log)):
        if r.get("status") == "LOCKED" and r.get("mode") == "body" and r.get("obb"):
            o = np.asarray(r["obb"], np.float32)
            out[r["i"]] = [float(o[:, 0].min()), float(o[:, 1].min()), float(o[:, 0].max()), float(o[:, 1].max())]
    return out


def job_clip(a):
    mp, clip, log = a
    M = _mod(mp)
    R = tracker_boxes(log)
    cap = cv2.VideoCapture(str(ROOT / clip))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(round(fps / JUDGE_FPS)))
    seq, i = [], -1
    while True:
        ok, fr = cap.read()
        i += 1
        if not ok:
            break
        if i % step:
            continue
        b = R.get(i)
        if b is None or max(b[2] - b[0], b[3] - b[1]) < MIN_FRAC * fr.shape[0]:
            seq.append((i, None, None))
            continue
        seq.append((i, b, _res(M.analyze(fr, [M.Target(box=b)], min_box_frac=0))))
    return "clips", {clip: {"fps": fps, "step": step, "seq": seq}}


def job_demo(a):
    mp, src, recs = a
    M = _mod(mp)
    recs = sorted(recs, key=lambda r: r["src_t"])
    cap = cv2.VideoCapture(str(ROOT / src))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, recs[0]["src_t"] - 1.0) * 1000)
    out, i = {}, 0
    while i < len(recs):
        ok, fr = cap.read()
        if not ok:
            break
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        while i < len(recs) and recs[i]["src_t"] <= t + 0.5 / fps:
            r = recs[i]
            i += 1
            if abs(r["src_t"] - t) > 1.0 / fps:
                continue
            out[(src, round(r["src_t"], 3))] = dict(video=r["video"], logged=r["conf"],
                                                     res=_res(M.analyze(fr, [M.Target(box=[v * fr.shape[1] / 1920.0 for v in r["box"]])])))   # logged on a 1920 wide picture (fixed 2026-12-23)
    return "demo", out


EXPO_GAINS = (0.7, 1.4)
_LIN = ((np.arange(256) / 255.0) ** 2.2).astype(np.float32)
EXPO_LUT = {g: (np.clip(_LIN * g, 0, 1) ** (1 / 2.2) * 255 + 0.5).astype(np.uint8) for g in EXPO_GAINS}


def exposed(im, g):
    """the picture with the exposure changed by g in linear light; darker keeps saturated pixels (>= 250) saturated"""
    x = EXPO_LUT[g][im]
    return np.where(im >= 250, im, x) if g < 1 else x


def job_exposure(a):
    mp, items = a
    M = _mod(mp)
    out = {}
    for key, it in items:
        im = cv2.imread(it["path"])
        if max(it["box"][2] - it["box"][0], it["box"][3] - it["box"][1]) < MIN_FRAC * im.shape[0]:
            continue
        out[key] = dict(set=it["set"], video=it["video"], cat=it["cat"],
                        res={g: _res(M.analyze(exposed(im, g), [M.Target(box=it["box"])], min_box_frac=0))
                             for g in EXPO_GAINS})
    return "exposure", out


def job_tune(a):
    mp, name = a
    from backlight_tune_eval import run, sky_keep
    rs = run(_mod(mp), name, sky_keep(name))
    keep = ("video", "excluded", "label", "level", "conf", "cue", "skip", "t")
    return "tune", {name: [{k: r.get(k) for k in keep} for r in rs]}


# ---------------------------------------------------------------- snapshot
def label_items(only=None):
    items = []
    for nm, d in LABEL_SETS.items():
        if only and nm not in only:
            continue
        man = json.loads((d / "manifest.json").read_text())
        for k, rr in per_rater(d).items():
            if "A" not in rr or "B" not in rr:
                continue
            rs = list(rr.values())
            if vote([x["box"] for x in rs]) != "ok" or vote([x.get("scene", "S") for x in rs]) != "S":
                continue
            it = man[k]
            p = Path(it["path"])
            p = p if p.is_absolute() else ROOT / p
            li = [x["light"] for x in rs]
            clip = f"data/{CLIP_DIRS[nm]}/{it['clip']}" if nm in CLIP_DIRS and "clip" in it else None
            items.append(((nm, k), {"set": nm, "video": it.get("video"), "path": str(p), "box": it["box"],
                                    "cat": category(rs), "light": li, "dark": [x["dark"] for x in rs],
                                    "med_light": float(np.median(li)), "clip": clip, "frame": it.get("frame")}))
    return items


def snapshot(a):
    mp = str(Path(a.module).resolve())
    suites = a.suites.split(",")
    jobs = []
    only = a.only.split(",") if a.only else None
    if "labels" in suites:
        items = label_items(only)
        jobs += [(job_labels, (mp, items[j::24])) for j in range(24)]
    if "clips" in suites:
        for d, L in TRACKLOGS.items():
            if only and d not in {CLIP_DIRS.get(n) for n in only}:
                continue
            for log in sorted(L.glob("*.jsonl")):
                folder, stem = log.stem.rsplit("__", 1)          # folder names may contain "__" (e.g. name__f2)
                clip = f"data/{d}/{folder}/{stem}.mp4"
                if (ROOT / clip).exists():
                    jobs.append((job_clip, (mp, clip, log)))
    if "demo" in suites:
        by = collections.defaultdict(list)
        for p in sorted((B / "sky_demo").glob("wall_*.jsonl")):
            for line in open(p):
                r = json.loads(line)
                if r.get("box") and r.get("conf") is not None:
                    by[r["src"]].append(r)
        jobs += [(job_demo, (mp, s, rs)) for s, rs in by.items()]
    if "tune" in suites:
        jobs += [(job_tune, (mp, n)) for n in ("guard", "normal", "labels")]
    if "exposure" in suites:
        items = label_items(only)
        jobs += [(job_exposure, (mp, items[j::24])) for j in range(24)]
    snap = {"module": mp, "source": Path(mp).read_text(), "md5": hashlib.md5(Path(mp).read_bytes()).hexdigest(),
            "date": datetime.datetime.now().isoformat(timespec="seconds"), "labels": {}, "clips": {}, "demo": {},
            "tune": {}, "exposure": {}}
    t0 = time.time()
    jobs.sort(key=lambda j: j[0] is not job_tune)          # the long serial ones first
    with Pool(a.procs) as pool:
        for suite, part in pool.imap_unordered(_call, jobs):
            snap[suite].update(part)
    smooth(snap, load(mp))
    pickle.dump(snap, open(a.out, "wb"))
    print(f"snapshot {a.out}: module {mp} (md5 {snap['md5'][:8]}), labels {len(snap['labels'])}, clips {len(snap['clips'])}"
          f" ({sum(len(c['seq']) for c in snap['clips'].values())} sampled frames), demo {len(snap['demo'])}, tune "
          f"{ {k: len(v) for k, v in snap['tune'].items()} }, exposure {len(snap['exposure'])}, {time.time() - t0:.0f} s")


def _call(j):
    return j[0](j[1])


def smooth(snap, M):
    """the module's own ChannelJudge over every clip: per sampled frame (on, ema, shown level or None) or None (not
    judged)"""
    for c in snap["clips"].values():
        J = M.ChannelJudge(every=1)
        out = []
        for i, b, res in c["seq"]:
            if res is None:
                J.feed(M.Backlight(score=None, cue=None, judged=False, skip="no_box" if b is None else "box_small"))
                out.append(None)
            else:
                J.feed(M.Backlight(score=res[1], cue=res[2], conf=res[0]))
                out.append((bool(J.on), float(J.ema), getattr(J, "lv", None)))   # lv: the module's shown level
        c["smooth"] = out
    snap["levels"] = [x[0] for x in M.LEVELS]


# ---------------------------------------------------------------- compare
def level(score, bounds):
    for lv, hi in enumerate(bounds):
        if score < hi:
            return lv
    return len(bounds) - 1


def shown_level(on, ema, bounds):
    lv = level(ema, bounds)
    return max(2, lv) if on else min(1, lv)


def clip_stats(snap, sel=None):
    """judged minutes, yes/no and level changes, shown-level shares, raw-level shares over the selected clips"""
    bounds = snap["levels"]
    n = flips = lchanges = 0
    minutes = 0.0
    shown = collections.Counter()
    raw = collections.Counter()
    for clip, c in snap["clips"].items():
        if sel and not sel(clip):
            continue
        prev = None
        for (i, b, res), sm in zip(c["seq"], c["smooth"]):
            if sm is None:
                prev = None
                continue
            n += 1
            minutes += c["step"] / c["fps"] / 60.0
            lv = sm[2] if len(sm) > 2 and sm[2] is not None else shown_level(sm[0], sm[1], bounds)
            shown[lv] += 1
            raw[min(1, level(res[1], bounds)) if res[1] < 0.5 else 2] += 1
            if prev is not None:
                flips += prev[0] != sm[0]
                lchanges += prev[1] != lv
            prev = (sm[0], lv)
    return dict(n=n, minutes=minutes, flips=flips, lchanges=lchanges, shown=shown, raw=raw)


def smoothed_at_labels(snap):
    """{label key: smoothed yes/no at the labelled frame} (the sampled frame at or just before it, same clip)"""
    idx = {}
    for clip, c in snap["clips"].items():
        idx[clip] = (c, [s[0] for s in c["seq"]])
    out = {}
    for key, it in snap["labels"].items():
        if not it.get("clip") or it["clip"] not in idx:
            continue
        c, fr = idx[it["clip"]]
        j = int(np.searchsorted(fr, it["frame"], side="right")) - 1
        if j < 0 or it["frame"] - fr[j] >= c["step"]:
            continue
        sm = c["smooth"][j]
        if sm is not None:
            out[key] = sm[0]
    return out


WANT = {"strong": True, "clear_bl": True, "clear_no": False, "dim_no": False}
CATN = ["strong", "clear_bl", "border", "dim_no", "clear_no"]
# sub-scenes (client 2026-12-18: evaluate the hard scene types on their own), by the scene hint the collectors put in
# the video / folder name (their eye, not a judge measurement)
SUBSCENES = {
    "white/grey overcast, snow, fog, haze": r"overcast|snow|fog|whitehaze|whitesky|palesky|greyhaze|_haze|washout|whitecloud",
    "deep-blue / violet twilight": r"twilight|dusk|predawn|bluedawn|violet|darksilhouette|lavender|tealsky|gaofen302_dawnglow|lsar01b_dawnglow",
    "sunrise / sunset glow": r"sunrise|sunset|dawnglow|eveningglow|goldenhaze|goldhaze|salmonhaze|beigehaze|sunglow|dawnhaze",
    "sun / glare in the picture": r"sunglare|suntransit|sunflare|sunbehind|glare|sunbeside|sunhalo",
    "blue sky": r"bluesky|seabluesky|frontlit",
}


def pct(a, b):
    return f"{100 * a / b:5.1f}%" if b else "   - "


def restrict(S, only):
    """keep only the label sets / clips of the named sets (e.g. w8)"""
    dirs = tuple(f"data/{CLIP_DIRS[n]}/" for n in only if n in CLIP_DIRS)
    S["labels"] = {k: v for k, v in S["labels"].items() if v["set"] in only}
    S["clips"] = {k: v for k, v in S["clips"].items() if k.startswith(dirs)}
    S["demo"], S["tune"] = {}, {}
    S["exposure"] = {k: v for k, v in S.get("exposure", {}).items() if v["set"] in only}
    return S


def compare(a):
    A, Bn = pickle.load(open(a.base, "rb")), pickle.load(open(a.new, "rb"))
    if a.only:
        A, Bn = restrict(A, a.only.split(",")), restrict(Bn, a.only.split(","))
    print(f"base {a.base}: {A['module']} md5 {A['md5'][:8]} ({A['date']})")
    print(f"new  {a.new}: {Bn['module']} md5 {Bn['md5'][:8]} ({Bn['date']})")
    summ = []

    # ---- labelled frames
    if A["labels"] and Bn["labels"]:
        keys = sorted(set(A["labels"]) & set(Bn["labels"]))
        on = lambda S, k: S["labels"][k]["res"] is not None and S["labels"][k]["res"][0] >= 0.5
        print(f"\n== labelled sky frames ({len(keys)} common; AI labellers): frames judged backlit, base -> new")
        for c in CATN:
            ks = [k for k in keys if A["labels"][k]["cat"] == c]
            na, nb = sum(on(A, k) for k in ks), sum(on(Bn, k) for k in ks)
            print(f"  {c:9s} n {len(ks):5d}   {na:4d} {pct(na, len(ks))}  ->  {nb:4d} {pct(nb, len(ks))}")
            if c in WANT and ks:
                summ.append((f"labels {c} {'hit' if WANT[c] else 'false alarm'}", na, nb, len(ks), WANT[c]))
        ch = collections.Counter()
        for k in keys:
            if on(A, k) != on(Bn, k):
                it = A["labels"][k]
                good = None if it["cat"] not in WANT else (on(Bn, k) == WANT[it["cat"]])
                ch[("better" if good else "worse" if good is False else "border", it["cat"], it["set"], it["video"],
                    "ON" if on(Bn, k) else "off")] += 1
        print(f"  changed frames: {sum(ch.values())}")
        for x, n in sorted(ch.items(), key=lambda kv: (kv[0][0], -kv[1]))[:a.list * 3]:
            print(f"    {x[0]:6s} {x[1]:9s} {x[2]:13s} {str(x[3])[:44]:44s} -> {x[4]:3s} {n}")
        # level calibration: shown level vs the labellers' median light
        for S, nm in ((A, "base"), (Bn, "new")):
            bounds = S.get("levels", [0.2, 0.5, 0.9, 9.9])
            m = collections.Counter()
            for k in keys:
                r = S["labels"][k]["res"]
                if r is not None:
                    m[(int(round(S["labels"][k]["med_light"] + 1e-9)), level(r[1], bounds))] += 1
            print(f"  {nm}: labellers' median light (rows) x judged level (cols)")
            for li in range(4):
                tot = sum(m[(li, lv)] for lv in range(4))
                if tot:
                    print(f"    light {li}: n {tot:4d}  " + "  ".join(f"L{lv} {pct(m[(li, lv)], tot)}" for lv in range(4)))

    # ---- clips
    if A["clips"] and Bn["clips"]:
        common = set(A["clips"]) & set(Bn["clips"])
        print(f"\n== development clips ({len(common)}), ~{JUDGE_FPS:.0f} judged frames per second, tracker box")
        nf = sum(1 for c in common for s in A["clips"][c]["seq"] if s[2] is not None)
        changed = []
        for c in sorted(common):
            sa, sb = A["clips"][c]["seq"], Bn["clips"][c]["seq"]
            up = sum(1 for x, y in zip(sa, sb) if x[2] and y[2] and x[2][0] < .5 <= y[2][0])
            dn = sum(1 for x, y in zip(sa, sb) if x[2] and y[2] and y[2][0] < .5 <= x[2][0])
            if up or dn:
                changed.append((up + dn, c, up, dn))
        print(f"  judged frames {nf}; per-frame yes/no changed on {sum(x[0] for x in changed)} in {len(changed)} clips")
        for _, c, up, dn in sorted(changed, reverse=True)[:a.list]:
            print(f"    {c[5:80]:76s} +{up} -{dn}")
        for nm, sel in (("all clips", lambda c: c in common),
                        ("night clips", lambda c: c in common and str(Path(c).parent) in NIGHT),
                        ("other clips", lambda c: c in common and str(Path(c).parent) not in NIGHT)):
            sa, sb = clip_stats(A, sel), clip_stats(Bn, sel)
            print(f"  {nm}: {sa['n']} judged frames, {sa['minutes']:.1f} min")
            for S, s in (("base", sa), ("new", sb)):
                sh, rw = s["shown"], s["raw"]
                print(f"    {S:4s} shown green {pct(sh[0], s['n'])} yellow {pct(sh[1], s['n'])} backlit "
                      f"{pct(sh[2] + sh[3], s['n'])} | per frame green {pct(rw[0], s['n'])} yellow {pct(rw[1], s['n'])} "
                      f"backlit {pct(rw[2], s['n'])} | yes/no changes {s['flips'] / max(s['minutes'], 1e-9):4.1f}/min, "
                      f"level changes {s['lchanges'] / max(s['minutes'], 1e-9):4.1f}/min")
            if nm == "night clips":
                summ.append(("night clips shown yellow", sa["shown"][1], sb["shown"][1], sa["n"], False))
                summ.append(("night clips shown backlit", sa["shown"][2] + sa["shown"][3], sb["shown"][2] + sb["shown"][3],
                             sa["n"], False))
            if nm == "all clips":
                summ.append(("yes/no changes per min", sa["flips"] / sa["minutes"], sb["flips"] / sb["minutes"], None, False))
                summ.append(("level changes per min", sa["lchanges"] / sa["minutes"], sb["lchanges"] / sb["minutes"], None,
                             False))
        if A["labels"] and Bn["labels"]:
            ma, mb = smoothed_at_labels(A), smoothed_at_labels(Bn)
            keys = sorted(set(ma) & set(mb))
            print(f"  smoothed yes/no at the labelled frames ({len(keys)} found in the clips; what the screen shows):")
            for c in CATN:
                ks = [k for k in keys if A["labels"][k]["cat"] == c]
                na, nb = sum(ma[k] for k in ks), sum(mb[k] for k in ks)
                print(f"    {c:9s} n {len(ks):5d}   {na:4d} {pct(na, len(ks))}  ->  {nb:4d} {pct(nb, len(ks))}")
                if c in WANT and ks:
                    summ.append((f"shown {c} {'hit' if WANT[c] else 'false alarm'}", na, nb, len(ks), WANT[c]))

    # ---- sub-scenes (labelled frames)
    if A["labels"] and Bn["labels"]:
        import re
        keys = sorted(set(A["labels"]) & set(Bn["labels"]))
        on = lambda S, k: S["labels"][k]["res"] is not None and S["labels"][k]["res"][0] >= 0.5
        print("\n== sub-scenes (collectors' scene hint in the video name), labelled frames judged backlit, base -> new")
        for nm, pat in SUBSCENES.items():
            ks = [k for k in keys if A["labels"][k]["video"] and re.search(pat, str(A["labels"][k]["video"]), re.I)]
            if not ks:
                continue
            nv = len({A["labels"][k]["video"] for k in ks})
            parts = []
            for c in ("strong", "border", "dim_no", "clear_no"):
                kc = [k for k in ks if A["labels"][k]["cat"] == c]
                if kc:
                    parts.append(f"{c} {sum(on(A, k) for k in kc)} -> {sum(on(Bn, k) for k in kc)} /{len(kc)}")
            print(f"  {nm:38s} {len(ks):4d} frames {nv:3d} videos: " + ", ".join(parts))

    # ---- demo
    if A["demo"] and Bn["demo"]:
        keys = sorted(set(A["demo"]) & set(Bn["demo"]))
        on = lambda S, k: S["demo"][k]["res"] is not None and S["demo"][k]["res"][0] >= 0.5
        ch = collections.Counter((A["demo"][k]["video"], "ON" if on(Bn, k) else "off") for k in keys if on(A, k) != on(Bn, k))
        print(f"\n== sky demo frames ({len(keys)}): yes/no changed on {sum(ch.values())}; backlit "
              f"{sum(on(A, k) for k in keys)} -> {sum(on(Bn, k) for k in keys)}")
        for x, n in ch.most_common(a.list):
            print(f"    {x[0][:50]:50s} -> {x[1]:3s} {n}")

    # ---- tune
    if A["tune"] and Bn["tune"]:
        print("\n== normal-lit videos, old blind labels, guard (sky frames; per-frame level >= 2 = backlit)")
        bk = lambda rs: (sum(r["level"] >= 2 for r in rs), len(rs))
        for S, nm in ((A, "base"), (Bn, "new")):
            N = [r for r in S["tune"]["normal"] if r["level"] is not None and not r["excluded"]]
            L = collections.defaultdict(list)
            for r in S["tune"]["labels"]:
                if r["level"] is not None:
                    L[r["label"]].append(r)
            from backlight_tune_eval import GUARD_BL
            G = [r for r in S["tune"]["guard"] if r["level"] is not None and r["video"] in GUARD_BL]
            nb, gb, lb, ln, ls = bk(N), bk(G), bk(L["B"]), bk(L["N"]), bk(L["S"])
            print(f"  {nm:4s} normal videos backlit {nb[0]}/{nb[1]} {pct(*nb)} | blind B {pct(*lb)} N {pct(*ln)} S "
                  f"{pct(*ls)} | guard {pct(*gb)}")
            if nm == "base":
                base_t = (nb, lb, ln, gb)
            else:
                summ.append(("normal videos false alarm", base_t[0][0], nb[0], nb[1], False))
                summ.append(("old blind B hit", base_t[1][0], lb[0], lb[1], True))
                summ.append(("old blind N false alarm", base_t[2][0], ln[0], ln[1], False))
                summ.append(("guard hit", base_t[3][0], gb[0], gb[1], True))

    # ---- exposure
    if A.get("exposure") and Bn.get("exposure"):
        keys = sorted(set(A["exposure"]) & set(Bn["exposure"]))
        print(f"\n== exposure changed by x0.7 / x1.4 ({len(keys)} labelled sky frames; labels as recorded): judged backlit, base -> new")
        for g in EXPO_GAINS:
            on = lambda S, k: S["exposure"][k]["res"][g] is not None and S["exposure"][k]["res"][g][0] >= 0.5
            for c in CATN:
                ks = [k for k in keys if A["exposure"][k]["cat"] == c]
                if not ks:
                    continue
                na, nb = sum(on(A, k) for k in ks), sum(on(Bn, k) for k in ks)
                print(f"  x{g} {c:9s} n {len(ks):5d}   {na:4d} {pct(na, len(ks))}  ->  {nb:4d} {pct(nb, len(ks))}")
                if c in ("strong", "clear_no", "dim_no"):
                    summ.append((f"x{g} {c} {'hit' if WANT[c] else 'false alarm'}", na, nb, len(ks), WANT[c]))

    if a.speed:
        speed(A, Bn)

    print("\n== summary (base -> new)")
    for nm, va, vb, n, up in summ:
        d = vb - va
        tag = "same" if abs(d) < 1e-9 else ("better" if (d > 0) == up else "WORSE")
        if n:
            print(f"  {nm:30s} {va:6} -> {vb:6} of {n:5d}  ({pct(va, n)} -> {pct(vb, n)})  {tag}")
        else:
            print(f"  {nm:30s} {va:6.2f} -> {vb:6.2f}  {tag}")


def speed(A, Bn):
    td = Path(tempfile.mkdtemp(dir=ROOT / "outputs/backlight/regress"))
    mods = []
    for j, S in enumerate((A, Bn)):
        p = td / f"m{j}.py"
        p.write_text(S["source"])
        mods.append(load(str(p)))
    cv2.setNumThreads(1)
    items = sorted(A["labels"].values(), key=lambda r: r["path"])[::5][:400]
    frames = [(cv2.imread(r["path"]), r["box"]) for r in items]
    ts = [[], []]
    for rnd in range(4):
        order = (0, 1) if rnd % 2 == 0 else (1, 0)
        for j in order:
            M = mods[j]
            for im, b in frames:
                t0 = time.perf_counter()
                M.analyze(im, [M.Target(box=b)])
                ts[j].append(time.perf_counter() - t0)
    print(f"\n== speed ({len(frames)} preloaded frames x 4 alternating rounds, one thread): base median "
          f"{1000 * np.median(ts[0]):.2f} ms, new {1000 * np.median(ts[1]):.2f} ms")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("snapshot")
    s.add_argument("--module", default=str(ROOT / "rocketrt/backlight.py"))
    s.add_argument("--out", required=True)
    s.add_argument("--suites", default="labels,clips,demo,tune,exposure")
    s.add_argument("--procs", type=int, default=12)
    s.add_argument("--only", default="", help="only these label sets and their clips, e.g. w8")
    c = sp.add_parser("compare")
    c.add_argument("base")
    c.add_argument("new")
    c.add_argument("--speed", action="store_true")
    c.add_argument("--list", type=int, default=12)
    c.add_argument("--only", default="", help="compare only these label sets and their clips, e.g. w8")
    a = ap.parse_args()
    snapshot(a) if a.cmd == "snapshot" else compare(a)


if __name__ == "__main__":
    main()
