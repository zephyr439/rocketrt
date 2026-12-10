"""Offline evaluation of COMBINED trackers: per frame, choose the rule-based or the particle-filter output.

Both trackers see the same detections, so their per-frame logs can be merged by a policy and scored against the
hard-phase GT (tools/gt_hard.py) without re-running the videos.
usage: combine_eval.py --rules outputs/v3c --pf outputs/pf3 [--names a,b]
Policies (shown box = any status but SEARCH):
  rules / pf          one tracker alone
  by_mode             rules while it follows an exhaust (PLUME / plume coast), the particle filter otherwise
  agree_pf            both show a box and agree -> pf; disagree -> the one LOCKED on a body, else rules;
                      only one shows a box -> that one
  rules_gated         rules, but no box where the particle filter sees nothing (SEARCH) and rules only coasts
  oracle              per frame the better of the two (upper bound, needs the GT)
"""
import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from eval_hard import CLIPS  # noqa: E402
from gt_hard import evaluate  # noqa: E402


def load(p):
    R = {}
    for l in open(p):
        r = json.loads(l)
        R[r["i"]] = r
    return R


def shown(r):
    return r is not None and "obb" in r and r["status"] != "SEARCH"


def centre(r):
    o = np.array(r["obb"], float)
    return (o.min(0) + o.max(0)) / 2, max(float(max(o.max(0) - o.min(0))), 20.0)


def agree(a, b):
    ca, sa = centre(a)
    cb, sb = centre(b)
    return float(np.linalg.norm(ca - cb)) < 0.6 * max(sa, sb)


def pick(policy, a, b):
    """a = rules record, b = pf record; returns the record to use."""
    if policy == "rules":
        return a
    if policy == "pf":
        return b
    if policy == "by_mode":
        return a if a is not None and a.get("mode") == "plume" else b
    if policy == "agree_pf":
        sa, sb = shown(a), shown(b)
        if sa and sb:
            if agree(a, b):
                return b
            if b["status"] == "LOCKED" and a["status"] != "LOCKED":
                return b
            return a
        return a if sa else b
    if policy == "hybrid":
        sa, sb = shown(a), shown(b)
        if a is not None and a.get("mode") == "plume" and sa:
            return a if sb else b               # rules' exhaust geometry, but only where the filter sees a target
        if sb and b["status"] == "LOCKED":
            return b
        if sa and a["status"] == "LOCKED":
            return a
        return b if sb else a
    if policy == "hybrid2":
        # as hybrid, but an exhaust-only box claimed by ONE tracker while the other sees nothing is not shown
        sa, sb = shown(a), shown(b)
        if a is not None and a.get("mode") == "plume" and sa:
            return a if sb else b
        if sb and b["status"] == "LOCKED":
            return b
        if sa and a["status"] == "LOCKED":
            return a
        if sb and not sa and b.get("mode") == "plume":
            return a
        return b if sb else a
    if policy == "rules_gated":
        if shown(a) and not shown(b) and a["status"] == "COAST":
            return b
        return a
    raise ValueError(policy)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rules", required=True)
    ap.add_argument("--pf", required=True)
    ap.add_argument("--names", default="")
    ap.add_argument("--dump", default="", help="policy:outdir -- write merged logs for every *.jsonl in --rules")
    a = ap.parse_args()
    if a.dump:
        pol, outd = a.dump.split(":")
        Path(outd).mkdir(parents=True, exist_ok=True)
        for lp in sorted(Path(a.rules).glob("*.jsonl")):
            pb = Path(a.pf) / lp.name
            if not pb.exists():
                continue
            ra, rb = load(lp), load(pb)
            with open(Path(outd) / lp.name, "w") as f:
                for i in sorted(set(ra) | set(rb)):
                    r = pick(pol, ra.get(i), rb.get(i))
                    if r is not None:
                        f.write(json.dumps(r) + "\n")
        print("merged logs ->", outd)
        return
    names = [n for n in (a.names.split(",") if a.names else CLIPS) if (ROOT / "data" / "gt_hard" / f"{n}.json").exists()]
    policies = ["rules", "pf", "by_mode", "agree_pf", "rules_gated", "hybrid", "hybrid2"]
    tot = {p: {} for p in policies}
    with tempfile.TemporaryDirectory() as td:
        for n in names:
            ra, rb = load(Path(a.rules) / f"{CLIPS[n]}.jsonl"), load(Path(a.pf) / f"{CLIPS[n]}.jsonl")
            for pol in policies:
                out = Path(td) / f"{pol}_{n}.jsonl"
                with open(out, "w") as f:
                    for i in sorted(set(ra) | set(rb)):
                        r = pick(pol, ra.get(i), rb.get(i))
                        if r is not None:
                            f.write(json.dumps(r) + "\n")
                res = evaluate(n, str(out))
                for cat, m in res.items():
                    t = tot[pol].setdefault(cat, {"n": 0, "shown": 0, "hit": 0, "wrong": 0})
                    for k in t:
                        t[k] += m[k]
    print(f"{'policy':12s} | {'body hit':>8s} {'wrong':>6s} | {'exh hit':>8s} {'wrong':>6s} | {'unseen hit':>10s} | {'empty false':>11s}")
    for pol in policies:
        t = tot[pol]
        f = lambda c, k: 100.0 * t[c][k] / max(t[c]["n"], 1) if c in t else float("nan")
        print(f"{pol:12s} | {f('body', 'hit'):7.1f}% {f('body', 'wrong'):5.1f}% | {f('exhaust', 'hit'):7.1f}% {f('exhaust', 'wrong'):5.1f}% | "
              f"{f('unseen', 'hit'):9.1f}% | {f('empty', 'shown'):10.1f}%")


if __name__ == "__main__":
    main()
