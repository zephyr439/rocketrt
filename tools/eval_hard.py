"""Hard-phase evaluation over all clips with ground truth in data/gt_hard (tools/gt_hard.py).

usage: eval_hard.py --logs outputs/test_web_v3 [--names psyche1,...] [--tag NAME]
For each clip, the pipeline log <logs>/<clip>.jsonl is compared with the GT at the sampled frames:
  body / exhaust / unseen frames: shown (a box is on screen), hit (the GT point lies in the box, +25% margin),
                                  wrong (a box far away: > max(10% of the frame, 1.5 box sizes)), err_med
                                  (median distance box centre -> GT point, as a fraction of the frame height)
  empty frames:                   false box rate
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from gt_hard import evaluate  # noqa: E402

CLIPS = {"psyche1": "psyche_falconheavy_overexposed_clip", "psyche2": "psyche_falconheavy_overexposed_clip2",
         "mars1": "mars2020_atlasv_glare_clip", "mars2": "mars2020_atlasv_glare_clip2",
         "nrol": "nrol91_deltaivheavy_washout_clip", "antares": "antares_oa8_sun_haze_clip",
         "roman": "roman_falconheavy_sunrise_clip"}
HELD_OUT = {"mars1", "mars2", "nrol"}      # never used for training


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", required=True)
    ap.add_argument("--names", default="")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    names = [n for n in (a.names.split(",") if a.names else CLIPS) if (ROOT / "data" / "gt_hard" / f"{n}.json").exists()]
    tot = {}
    rows = {}
    for n in names:
        log = Path(a.logs) / f"{CLIPS[n]}.jsonl"
        if not log.exists():
            print(n, "no log", log); continue
        r = evaluate(n, str(log))
        rows[n] = r
        for cat, m in r.items():
            t = tot.setdefault(cat, {"n": 0, "shown": 0, "hit": 0, "wrong": 0})
            for k in t:
                t[k] += m[k]
    def fmt(m, cat):
        if cat == "empty":
            return f"n {m['n']:4d}  false box {m['shown'] / max(m['n'], 1):6.1%}"
        return (f"n {m['n']:4d}  shown {m['shown'] / max(m['n'], 1):6.1%}  hit {m['hit'] / max(m['n'], 1):6.1%}  "
                f"wrong {m['wrong'] / max(m['n'], 1):6.1%}" + (f"  err {m['err_med']}" if m.get("err_med") is not None else ""))
    for n, r in rows.items():
        print(f"== {n}{' (held-out)' if n in HELD_OUT else ''}")
        for cat in ("body", "exhaust", "unseen", "empty"):
            if cat in r:
                print(f"   {cat:8s} {fmt(r[cat], cat)}")
    print("== ALL")
    for cat in ("body", "exhaust", "unseen", "empty"):
        if cat in tot:
            print(f"   {cat:8s} {fmt(tot[cat], cat)}")
    if a.tag:
        out = ROOT / "outputs" / "gt_hard_eval"
        out.mkdir(parents=True, exist_ok=True)
        (out / f"{a.tag}.json").write_text(json.dumps({"rows": rows, "all": tot}, indent=1, default=int))


if __name__ == "__main__":
    main()
