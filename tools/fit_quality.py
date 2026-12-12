"""Fit / check the subject quality, its main-issue references and the graded backlight severity of a backlight module
on BOTH blind rating batches (three AI raters -- vision subagents, not people -- per shot):
  batch 1  outputs/backlight/ratings   330 shots of all phases (pad, lift-off, flight), q 0..10, bl 0..3
  batch 2  outputs/backlight/ratings2  169 sky-only shots (client 2026-12-12: the judge runs only once the rocket is
           in the sky), q, bl and glare 0..2 (large strong light / lens flare)
Shots where >= 2 raters noted that the box misses the rocket are left out; the client group's examples are only
checked. Held-out numbers: leave one whole video out at a time. The client's use is sky-only, so every number is
also given on the sky-only shots (tools/sky_only.py marks for batch 1, all of batch 2).

usage: fit_quality.py [module.py]          report (module as is + leave-one-video-out refit)
       fit_quality.py [module.py] --fit    also print the constants for QUALITY / QUALITY_REF / SEVERITY
"""
import argparse
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from backlight_tune_eval import load  # noqa: E402
from fit_subject_quality import fit_wl, logistic_product, pair_acc  # noqa: E402
from sky_only import SkyMarks  # noqa: E402

MISS = re.compile(r"\bbox\b|no rocket|misses|missed|empty|not in")
CLIENT_CHANNELS = {("Progress 96", 83.0): "client ch1", ("Mars 2020", 18.73): "client ch8", ("Artemis II", 35.2): "client ch12"}


def shots():
    sky = SkyMarks()
    out = []
    for d in ("ratings", "ratings2"):
        base = ROOT / "outputs/backlight" / d
        man = json.loads((base / "manifest.json").read_text())
        X = [json.loads((base / f"rater_{k}.json").read_text()) for k in "ABC"]
        for i, m in man.items():
            if sum(bool(MISS.search(x[i]["note"].lower())) for x in X) >= 2:
                continue
            gl = np.mean([x[i]["glare"] for x in X]) if "glare" in X[0][i] else np.nan
            out.append({"id": i, "video": m["video"], "path": base / "frames" / f"{i}.jpg", "box": m["box"],
                        "q": np.mean([x[i]["q"] for x in X]), "bl": np.mean([x[i]["bl"] for x in X]), "glare": gl,
                        "sky": d == "ratings2" or sky.mark(m["video"], m["t"]) == "S",
                        "check": "client example" if m["src"] == "client" else CLIENT_CHANNELS.get((m["video"], m["t"]))})
    return out


def report(tag, p, y, vid, mask):
    return (f"{tag}: all {spearmanr(p, y)[0]:.3f} / pairs {100 * pair_acc(p, y, vid):.1f} %   sky-only "
            f"{spearmanr(p[mask], y[mask])[0]:.3f} / pairs {100 * pair_acc(p[mask], y[mask], vid[mask]):.1f} %")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("module", nargs="?", default=str(ROOT / "rocketrt/backlight.py"))
    ap.add_argument("--fit", action="store_true")
    a = ap.parse_args()
    cv2.setNumThreads(1)
    BL = load(a.module)
    S = shots()
    res = [BL.analyze(cv2.imread(str(s["path"])), BL.targets_from_boxes(s["box"])) for s in S]
    fit_idx = [k for k, s in enumerate(S) if s["check"] != "client example"]
    F = [S[k] for k in fit_idx]
    R = [res[k] for k in fit_idx]
    vid = np.array([s["video"] for s in F]); q = np.array([s["q"] for s in F]); bl = np.array([s["bl"] for s in F])
    sky = np.array([s["sky"] for s in F])
    print(f"{len(F)} rated shots ({int(sky.sum())} sky-only) from {len(set(vid))} videos")
    qq = np.array([10 * r.quality for r in R]); sc = np.array([r.score for r in R])
    print(report("module quality ~ raters", qq, q, vid, sky))
    print(report("module backlight score ~ raters' backlight", sc, bl, vid, sky))
    yes = sc >= 0.5
    for tag, m in (("all", np.ones(len(F), bool)), ("sky-only", sky)):
        print(f"  yes/no {tag}: raters' backlit (mean >= 1.5) caught {100 * yes[m & (bl >= 1.5)].mean():.1f} % of "
              f"{int((m & (bl >= 1.5)).sum())}; raters' normal (<= 0.5) judged backlit {100 * yes[m & (bl <= 0.5)].mean():.1f} %"
              f" of {int((m & (bl <= 0.5)).sum())}")
    for s, r in zip(S, res):
        if s["check"]:
            print(f"  {s['check']:14s} {s['video'][:18]:18s} backlight {r.score:.2f} quality {10 * r.quality:.1f} {r.issue_zh:10s}"
                  f" | raters q {s['q']:.1f} bl {s['bl']:.1f}" + (f" glare {s['glare']:.1f}" if s['glare'] == s['glare'] else ""))
    Xin = np.array([[fx(r.feats) for fx, *_ in BL.QUALITY.values()] for r in R], float)
    p = np.zeros(len(q))
    for v in np.unique(vid):
        tr, te = vid != v, vid == v
        th, mu, sd = fit_wl(Xin[tr], q[tr], positive=True)
        p[te] = logistic_product(th, (Xin[te] - mu) / sd)
    print(report(f"refit {'+'.join(BL.QUALITY)}, leave-one-video-out", p, q, vid, sky))
    if a.fit:
        th, mu, sd = fit_wl(Xin, q, positive=True)
        n = len(BL.QUALITY)
        print("QUALITY constants (mean, sd, a, c):")
        for k, m_, s_, a_, c_ in zip(BL.QUALITY, mu, sd, th[:n], th[n:2 * n]):
            print(f'    "{k}": {m_:.4f}, {s_:.4f}, {a_:.4f}, {c_:.4f}')
        print(f"QUALITY_SCALE = {th[-1]:.4f}")
        Z = (Xin - mu) / sd
        lg = -np.log1p(np.exp(-np.clip(th[:n] * (Z - th[n:2 * n]), -30, 30)))
        print("QUALITY_REF =", {k: round(float(np.median(lg[q >= 7, j])), 3) for j, k in enumerate(BL.QUALITY)})
        qin = np.clip(logistic_product(th, Z), 0, 10)
        cols = [[r.conf for r in R], [BL._sun_at(r.feats) for r in R]]
        names = ["conf", "sun_at"]
        if hasattr(BL, "_glare_at"):
            cols.append([BL._glare_at(r.feats) for r in R]); names.append("glare")
        cols.append(qin); names.append("quality")
        Sx = np.array(cols, float).T
        m_, s_ = Sx.mean(0), Sx.std(0) + 1e-9
        A = (Sx - m_) / s_
        w = np.linalg.solve(A.T @ A + 10 * np.eye(A.shape[1]), A.T @ (bl - bl.mean()))
        print(f"SEVERITY inputs {names}: mu {np.round(m_, 4).tolist()} sd {np.round(s_, 4).tolist()} "
              f"w {np.round(w, 4).tolist()} b {bl.mean():.4f}")


if __name__ == "__main__":
    main()
