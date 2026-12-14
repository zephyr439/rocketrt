"""Machine vs the blind AI labels of the demo frames (tools/make_demo_label_sheets.py; labellers A and B, and C on
the frames where they disagree).

  measure [--module rocketrt/backlight.py] [--out machine.pkl]
      run the judge on every labelled 1080p frame with the box the demo used -> {tile id: result}
  report [--machine machine.pkl]
      label agreement, scene check, backlight confusion, quality ranking, the largest disagreements by cause

Consensus: q = mean of the labellers, bl = median (>= 2 backlit, 1 slight), scene / box = majority (A, B agree, else
C's vote decides when there is one)."""
import argparse
import collections
import importlib.util
import json
import pickle
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "outputs/backlight/demo_labels"


def load_module(path):
    spec = importlib.util.spec_from_file_location("blmod_" + Path(path).stem, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def measure(module, out):
    import cv2
    cv2.setNumThreads(1)
    BL = load_module(module)
    man = json.loads((D / "manifest.json").read_text())
    res = {}
    for n, (tid, m) in enumerate(man.items()):
        if not m["box"]:
            continue
        im = cv2.imread(str(D / "frames" / f"{tid}.jpg"))
        r = BL.analyze(im, [BL.Target(box=m["box"])])
        res[tid] = {"score": r.score, "level": r.level, "cue": r.cue, "conf": r.conf, "quality": r.quality,
                    "issue": r.issue, "qfactors": r.qfactors, "cues": r.cues,
                    "feats": {k: v for k, v in r.feats.items() if isinstance(v, (int, float, bool, str))}}
        if (n + 1) % 200 == 0:
            print(f"  {n + 1}/{len(man)}", flush=True)
    pickle.dump(res, open(out, "wb"))
    print(f"{len(res)} frames judged -> {out}")


def labels():
    """{tile id: {rater: label}}"""
    out = collections.defaultdict(dict)
    for p in sorted((D / "labels").glob("*_*.json")):
        rater = p.stem.split("_")[0]
        for k, v in json.loads(p.read_text()).items():
            out[k][rater] = v
    return out


def vote(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None
    c = collections.Counter(vals).most_common()
    if len(c) > 1 and c[0][1] == c[1][1]:
        return None
    return c[0][0]


def consensus(L):
    out = {}
    for k, rs in L.items():
        ab = [rs[r] for r in ("A", "B") if r in rs]
        allr = list(rs.values())
        if len(ab) < 2:
            continue
        num = lambda f, rr: [x[f] for x in rr if isinstance(x.get(f), (int, float))]
        q = num("q", allr)
        bl = num("bl", allr)
        out[k] = {"q": float(np.mean(q)) if q else None, "q_ab": num("q", ab),
                  "bl": float(np.median(bl)) if bl else None, "bl_ab": num("bl", ab),
                  "glare": float(np.median(num("glare", allr))) if num("glare", allr) else None,
                  "sharp": float(np.mean(num("sharp", allr))) if num("sharp", allr) else None,
                  "vis": float(np.mean(num("vis", allr))) if num("vis", allr) else None,
                  "scene": vote([x.get("scene") for x in allr]), "scene_ab": [x.get("scene") for x in ab],
                  "box": vote([x.get("box") for x in allr]), "box_ab": [x.get("box") for x in ab],
                  "notes": [x.get("note", "") for x in allr], "n": len(allr)}
    return out


def spearman(a, b):
    from scipy.stats import spearmanr
    return float(spearmanr(a, b).correlation) if len(a) > 2 else float("nan")


def report(machine_p):
    man = json.loads((D / "manifest.json").read_text())
    L = labels()
    C = consensus(L)
    M = pickle.load(open(machine_p, "rb")) if Path(machine_p).exists() else {}
    normal = set(json.loads((ROOT / "outputs/backlight/sky_segments.json").read_text()).get("_normal", []))
    ids = [k for k in man if k in C]
    print(f"labelled {len(ids)} of {len(man)} tiles ({sum(C[k]['n'] >= 3 for k in ids)} with a third labeller)")

    # labeller agreement
    pa = [(C[k]["q_ab"][0], C[k]["q_ab"][1]) for k in ids if len(C[k]["q_ab"]) == 2]
    ba = [(C[k]["bl_ab"][0] >= 2, C[k]["bl_ab"][1] >= 2) for k in ids if len(C[k]["bl_ab"]) == 2]
    sa = [C[k]["scene_ab"][0] == C[k]["scene_ab"][1] for k in ids]
    print(f"A vs B: q Spearman {spearman(*zip(*pa)):.2f}, |dq| mean {np.mean([abs(a - b) for a, b in pa]):.2f}; "
          f"backlit yes/no agree {100 * np.mean([a == b for a, b in ba]):.0f}%; scene agree {100 * np.mean(sa):.0f}%")

    # scene check
    print("\n== scene (wanted = S: in flight, sky and clouds only)")
    for part, name in (("D", "sky demo"), ("P", "cut from the demo")):
        ks = [k for k in ids if man[k]["part"] == part]
        c = collections.Counter(C[k]["scene"] for k in ks)
        print(f"  {name:18s} n {len(ks):4d}  " + "  ".join(f"{s}:{c[s]}" for s in "SHGPTN") + f"  undecided:{c[None]}")
    bad = collections.Counter(man[k]["video"] for k in ids if man[k]["part"] == "D" and C[k]["scene"] in ("G", "P", "T"))
    print("  demo frames labelled not sky (G/P/T) by video:", dict(bad.most_common()))
    miss = collections.Counter(man[k]["video"] for k in ids if man[k]["part"] == "P" and C[k]["scene"] == "S")
    print("  cut frames labelled S by video:", dict(miss.most_common()))

    # box check (demo)
    dk = [k for k in ids if man[k]["part"] == "D"]
    c = collections.Counter(C[k]["box"] for k in dk)
    print("\n== box on the demo frames:", dict(c.most_common()))
    nb = [k for k in dk if not man[k]["box"]]
    print(f"  no-box frames {len(nb)}: rocket visible (vis >= 1.5) in {sum((C[k]['vis'] or 0) >= 1.5 for k in nb)}")
    bb = collections.Counter(man[k]["video"] for k in dk if C[k]["box"] in ("off", "flame"))
    print("  box off / on the flame by video:", dict(bb.most_common()))

    if not M:
        return
    # backlight on demo frames judged by the machine (box present)
    jk = [k for k in dk if k in M and C[k]["bl"] is not None]
    def conf_table(ks, title):
        t = collections.Counter((min(int(round(C[k]["bl"] + 1e-9)), 3) if C[k]["bl"] is not None else None, M[k]["level"]) for k in ks)
        print(f"\n== backlight {title}: rows = labels bl (median 0..3), cols = machine level 0..3   n {len(ks)}")
        for b in range(4):
            print(f"  bl {b}: " + " ".join(f"{t[(b, l)]:5d}" for l in range(4)))
        yb = [C[k]["bl"] >= 2 for k in ks]
        mb = [M[k]["level"] >= 2 for k in ks]
        tp = sum(a and b for a, b in zip(yb, mb)); fp = sum(b and not a for a, b in zip(yb, mb)); fn = sum(a and not b for a, b in zip(yb, mb))
        n0 = [C[k]["bl"] < 1 for k in ks]
        fa0 = sum(b and a for a, b in zip(n0, mb))
        print(f"  backlit (labels bl >= 2): {sum(yb)}  recall {100 * tp / max(1, tp + fn):.0f}%  precision {100 * tp / max(1, tp + fp):.0f}%"
              f"  | labels bl 0 judged backlit {fa0}/{sum(n0)} ({100 * fa0 / max(1, sum(n0)):.0f}%)")
    conf_table(jk, "all judged demo frames")
    conf_table([k for k in jk if C[k]["box"] == "ok"], "box ok only")
    conf_table([k for k in jk if man[k]["video"] in normal], "normally lit videos")

    # quality
    qk = [k for k in jk if C[k]["q"] is not None and M[k]["quality"] is not None]
    mq = np.array([M[k]["quality"] * 10 for k in qk]); hq = np.array([C[k]["q"] for k in qk])
    print(f"\n== quality (machine 0..10 vs labels mean q): n {len(qk)}  Spearman {spearman(mq, hq):.2f}  "
          f"box ok only {spearman([M[k]['quality'] for k in qk if C[k]['box'] == 'ok'], [C[k]['q'] for k in qk if C[k]['box'] == 'ok']):.2f}")
    by = collections.defaultdict(list)
    for k in qk:
        by[man[k]["video"]].append(k)
    print("  per video: n, labels q mean, machine q mean, within-video Spearman")
    for v, ks in sorted(by.items(), key=lambda x: -len(x[1])):
        a = [C[k]["q"] for k in ks]; b = [M[k]["quality"] * 10 for k in ks]
        print(f"    {v:18s} {len(ks):4d}  {np.mean(a):4.1f}  {np.mean(b):4.1f}  {spearman(a, b):5.2f}")
    # over-rated / under-rated
    from numpy.polynomial import polynomial as P
    cf = P.polyfit(mq, hq, 1)
    resid = hq - P.polyval(mq, cf)
    order = np.argsort(resid)
    print("\n  machine far ABOVE labels (labels lower than the machine suggests):")
    for i in order[:25]:
        k = qk[i]
        print(f"    {k} {man[k]['video']:16s} t {man[k]['t']:6.1f}  machine {mq[i]:4.1f}  labels {hq[i]:4.1f}  sharp {C[k]['sharp']}  box {C[k]['box']}  | {' / '.join(C[k]['notes'])}")
    print("  machine far BELOW labels:")
    for i in order[::-1][:15]:
        k = qk[i]
        print(f"    {k} {man[k]['video']:16s} t {man[k]['t']:6.1f}  machine {mq[i]:4.1f}  labels {hq[i]:4.1f}  sharp {C[k]['sharp']}  box {C[k]['box']}  issue {M[k]['issue']} | {' / '.join(C[k]['notes'])}")
    # blur
    for s in (0, 1, 2):
        ks = [k for k in qk if C[k]["sharp"] is not None and round(C[k]["sharp"]) == s]
        if ks:
            print(f"  labels sharp {s}: n {len(ks):4d}  labels q {np.mean([C[k]['q'] for k in ks]):4.1f}  machine q {np.mean([M[k]['quality'] * 10 for k in ks]):4.1f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["measure", "report"])
    ap.add_argument("--module", default=str(ROOT / "rocketrt/backlight.py"))
    ap.add_argument("--machine", default=str(D / "machine.pkl"))
    a = ap.parse_args()
    if a.cmd == "measure":
        measure(a.module, a.machine)
    else:
        report(a.machine)


if __name__ == "__main__":
    main()
