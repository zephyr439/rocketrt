"""Fit / check the subject-quality model and the graded backlight score of rocketrt.backlight against the blind ratings
(client feedback 2026-12-11: rank shots like a human director -- clarity and observable detail of the target;
backlight graded so that a sun right at the object reads far worse than a body slightly darker than a glowing sky).

Ratings: tools/make_quality_rating_sheets.py made 28 sheets (330 shots: the backlight test videos, the normally lit
videos, the client's three channels unmarked); three AI raters (independent vision subagents, not people) scored each shot blind -- q 0..10 (how well the target's
shape and detail can be seen) and bl 0..3 (backlight severity; the rocket's own flame never counts).
outputs/backlight/ratings/rater_{A,B,C}.json, frames/ (1080p), manifest.json. Shots where >= 2 raters noted that the
box misses the rocket are left out (detector errors).

usage: fit_subject_quality.py            report: rater agreement, the module's numbers, leave-one-video-out refit
       fit_subject_quality.py --fit      also print the constants for QUALITY / SEVERITY (fit on all shots)
"""
import argparse
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import minimize
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import rocketrt.backlight as BL  # noqa: E402

R = ROOT / "outputs/backlight/ratings"
ANCHORS = {"Progress 96": 83.0, "Mars 2020": 18.73, "Artemis II": 35.2}      # the client's channels 1, 8, 12


def load():
    M = json.loads((R / "manifest.json").read_text())
    X = {k: json.loads((R / f"rater_{k}.json").read_text()) for k in "ABC"}
    miss = {i for i in M if sum(bool(re.search(r"\bbox\b|no rocket|misses|missed|empty|not in", X[k][i]["note"].lower()))
                                for k in "ABC") >= 2}
    ids = [i for i in sorted(M) if i not in miss]
    q = np.array([np.mean([X[k][i]["q"] for k in "ABC"]) for i in ids])
    bl = np.array([np.mean([X[k][i]["bl"] for k in "ABC"]) for i in ids])
    return M, X, ids, q, bl, miss


def pair_acc(p, y, vid, gap=1.0):
    A, P = y[:, None] - y[None, :], p[:, None] - p[None, :]
    m = (np.abs(A) >= gap) & (vid[:, None] != vid[None, :]) & np.triu(np.ones_like(A, bool), 1)
    return float(((A * P) > 0)[m].mean())


def logistic_product(th, Z):
    n = Z.shape[1]
    z = 1 / (1 + np.exp(-np.clip(th[:n] * (Z - th[n:2 * n]), -30, 30)))
    return 10 * np.prod(z, axis=1) * th[-1]


def fit_wl(X, y, lam=1e-3, restarts=6, positive=False):
    """q = 10 s prod_k logistic(a_k (z_k - c_k)), z = standardised inputs; least squares, analytic gradient.
    positive: slopes a_k >= 0 (inputs oriented so that larger = better -> every factor acts in its intended direction)"""
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = (X - mu) / sd
    n = Z.shape[1]

    def loss(th):
        a, c = th[:n], th[n:2 * n]
        z = 1 / (1 + np.exp(-np.clip(a * (Z - c), -30, 30)))
        P = np.prod(z, axis=1)
        pred = 10 * th[-1] * P
        r = pred - y
        w = (2 / len(y)) * r[:, None] * pred[:, None] * (1 - z)
        return ((r * r).mean() + lam * (a * a).sum(),
                np.r_[(w * (Z - c)).sum(0) + 2 * lam * a, (w * (-a)).sum(0), (2 / len(y)) * (r * 10 * P).sum()])

    best = None
    for s in range(restarts):
        rs = np.random.RandomState(s)
        bounds = [(0.0, None)] * n + [(None, None)] * (n + 1) if positive else None
        res = minimize(loss, np.r_[rs.uniform(0.5, 2, n), rs.uniform(-2.5, 0, n), 1.0], jac=True, method="L-BFGS-B",
                       bounds=bounds)
        if best is None or res.fun < best.fun:
            best = res
    return best.x, mu, sd


def inputs(feats):
    """the model inputs of rocketrt.backlight.QUALITY for one shot's features"""
    return [fx(feats) for fx, *_ in BL.QUALITY.values()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", action="store_true")
    a = ap.parse_args()
    cv2.setNumThreads(1)
    M, X, ids, q, bl, miss = load()
    vid = np.array([M[i]["video"] for i in ids])
    print(f"{len(M)} shots, {len(miss)} left out (box misses the rocket), {len(set(vid))} videos")
    for k in "ABC":
        o = [x for x in "ABC" if x != k]
        qk = np.array([X[k][i]["q"] for i in ids]); qo = np.mean([[X[x][i]["q"] for i in ids] for x in o], 0)
        bk = np.array([X[k][i]["bl"] for i in ids]); bo = np.mean([[X[x][i]["bl"] for i in ids] for x in o], 0)
        print(f"  rater {k} against the other two: quality Spearman {spearmanr(qk, qo)[0]:.3f}, "
              f"backlight {spearmanr(bk, bo)[0]:.3f}, cross-video pairs {100 * pair_acc(qk, qo, vid):.1f} %")
    res = [BL.analyze(cv2.imread(str(R / "frames" / f"{i}.jpg")), BL.targets_from_boxes(M[i]["box"])) for i in ids]
    qq = np.array([10 * r.quality for r in res]); sc = np.array([r.score for r in res])
    cf = np.array([r.conf for r in res])
    anc = {v: ids.index(next(i for i in ids if M[i]["video"] == v and M[i]["t"] == t)) for v, t in ANCHORS.items()}
    print(f"module (constants fitted on all shots): quality Spearman {spearmanr(qq, q)[0]:.3f}, cross-video pairs "
          f"{100 * pair_acc(qq, q, vid):.1f} %; backlight score {spearmanr(sc, bl)[0]:.3f} "
          f"(rule confidence alone {spearmanr(cf, bl)[0]:.3f}); score 1.00: {100 * np.mean(sc >= 0.995):.0f} % of shots "
          f"(confidence 1.00: {100 * np.mean(cf >= 0.995):.0f} %)")
    lv, rb = np.digitize(sc, [0.2, 0.5, 0.9]), np.clip(np.round(bl), 0, 3)
    lc = np.digitize(cf, [0.2, 0.5, 0.9])
    print(f"  level = raters' backlight (rounded): {100 * np.mean(lv == rb):.0f} %, within one step "
          f"{100 * np.mean(abs(lv - rb) <= 1):.0f} %   (rule confidence as before: {100 * np.mean(lc == rb):.0f} % / "
          f"{100 * np.mean(abs(lc - rb) <= 1):.0f} %)")
    for v, j in anc.items():
        r = res[j]
        print(f"  {v:12s} backlight {r.score:.2f} {BL.level_of(r.score)[1]:6s} quality {qq[j]:.1f} {r.issue_zh:8s} | "
              f"raters quality {q[j]:.1f} backlight {bl[j]:.1f}")
    # held-out check: refit with one whole video left out at a time
    Xin = np.array([inputs(r.feats) for r in res], float)
    p = np.zeros(len(q))
    for v in np.unique(vid):
        tr, te = vid != v, vid == v
        th, mu, sd = fit_wl(Xin[tr], q[tr])
        p[te] = logistic_product(th, (Xin[te] - mu) / sd)
    big = (np.abs(q[:, None] - q[None, :]) >= 3) & (vid[:, None] != vid[None, :])
    print(f"leave-one-video-out refit: quality Spearman {spearmanr(p, q)[0]:.3f}, cross-video pairs "
          f"{100 * pair_acc(p, q, vid):.1f} % ({100 * (((q[:, None] - q[None, :]) * (p[:, None] - p[None, :])) > 0)[big].mean():.1f} %"
          f" when the raters differ by >= 3); client channels 1 / 8 / 12: "
          + " / ".join(f"{p[anc[v]]:.1f}" for v in ANCHORS))
    if a.fit:
        th, mu, sd = fit_wl(Xin, q)
        n = len(BL.QUALITY)
        print("QUALITY constants (mean, sd, a, c):")
        for k, m_, s_, a_, c_ in zip(BL.QUALITY, mu, sd, th[:n], th[n:2 * n]):
            print(f"  {k:10s} {m_:.4f} {s_:.4f} {a_:.4f} {c_:.4f}")
        print(f"QUALITY_SCALE {th[-1]:.4f}")
        qin = np.clip(logistic_product(th, (Xin - mu) / sd), 0, 10)
        S = np.c_[cf, [BL._sun_at(r.feats) for r in res], qin]
        m_, s_ = S.mean(0), S.std(0) + 1e-9
        A = (S - m_) / s_
        w = np.linalg.solve(A.T @ A + 10 * np.eye(3), A.T @ (bl - bl.mean()))
        print(f"SEVERITY mu {np.round(m_, 4).tolist()} sd {np.round(s_, 4).tolist()} w {np.round(w, 4).tolist()} b {bl.mean():.4f}")


if __name__ == "__main__":
    main()
