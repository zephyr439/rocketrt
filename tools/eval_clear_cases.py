"""Backlight judge on the CLEAR cases only (user 2026-12-16: frames that are ambiguous to a person may go either way;
what matters is whether the judge separates clearly backlit from clearly not backlit).

Label sets: rubric labels of AI labellers (not humans) A and B, labeller C on their disagreements
(tools/make_blind_rubric_sheets.py, tools/make_disagree_sheets.py; definitions in README 2.4.4). Only sky frames
(scene S), box on the body, box long side >= 15 % of the picture height. Categories per frame:
  strong     every labeller light >= 2
  clear_bl   every labeller light >= 1 and median light >= 2
  clear_no   every labeller light == 0 and every labeller dark == 0   (lit body, nobody sees a dim subject)
  dim_no     every labeller light == 0, some dark >= 1                (poor light, no light source)
  border     the rest (median light 1, or labellers split between 0 and >= 1)
A frame counts as judged backlit when conf >= 0.5.

usage: eval_clear_cases.py [--module rocketrt/backlight.py] [--sets dev | blind56 | DIR,DIR...] [--rows out.pkl]
  dev      outputs/backlight/{rubric_labels, dev5, dev6}: the development label sets
  blind56  outputs/backlight/blind56/{w5, w6}: data/test_web5 + data/test_web6, used once as the blind test on
           2026-12-16 with the judge frozen at f5259d7 (README 2.4.8); development data from then on
  DIR      any folder with manifest.json and labels/<rater>_*.json"""
import argparse
import collections
import json
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from backlight_tune_eval import load  # noqa: E402

B = ROOT / "outputs/backlight"
SETS = {"dev": {"old": B / "rubric_labels", "dev5": B / "dev5", "dev6": B / "dev6"},
        "blind56": {"w5": B / "blind56/w5", "w6": B / "blind56/w6"}}
CATS = [("strong", "强逆光（每人都 >= 2）"), ("clear_bl", "明显逆光（中位 >= 2，没人标 0）"),
        ("border", "两可（中位 1，或有人 0 有人 >= 1）"), ("dim_no", "偏暗但无光源（全标 0，有人标偏暗）"),
        ("clear_no", "明确不逆光（全标 0，没人标偏暗）")]


def vote(vals):
    """majority value, None on a tie"""
    c = collections.Counter(vals).most_common()
    return c[0][0] if len(c) == 1 or c[0][1] > c[1][1] else None


def per_rater(d):
    """{tile: {rater: record}} from <d>/labels/<rater>_<chunk>.json"""
    L = collections.defaultdict(dict)
    for p in sorted((Path(d) / "labels").glob("*_*.json")):
        for k, v in json.loads(p.read_text()).items():
            L[k][p.stem.split("_")[0]] = v
    return L


def category(rs):
    li = [x["light"] for x in rs]
    dk = [x["dark"] for x in rs]
    if min(li) >= 2:
        return "strong"
    if min(li) >= 1 and np.median(li) >= 2:
        return "clear_bl"
    if max(li) == 0:
        return "clear_no" if max(dk) == 0 else "dim_no"
    return "border"


def evaluate(mod, sets):
    rows, left = {}, collections.Counter()
    for nm, d in sets.items():
        man = json.loads((d / "manifest.json").read_text())
        for k, rr in per_rater(d).items():
            if "A" not in rr or "B" not in rr:
                left[f"{nm} unlabelled"] += 1
                continue
            rs = list(rr.values())
            box, scene = vote([x["box"] for x in rs]), vote([x.get("scene", "S") for x in rs])
            if box != "ok" or scene != "S":
                left[f"{nm} {'box ' + str(box) if box != 'ok' else 'scene ' + str(scene)}"] += 1
                continue
            it = man[k]
            p = Path(it["path"])
            p = p if p.is_absolute() else ROOT / p
            im = cv2.imread(str(p))
            if max(it["box"][2] - it["box"][0], it["box"][3] - it["box"][1]) / im.shape[0] < 0.15:
                left[f"{nm} box < 15 %"] += 1
                continue
            r = mod.analyze(im, [mod.Target(box=it["box"])], min_box_frac=0)
            li = [x["light"] for x in rs]
            rows[(nm, k)] = {"set": nm, "video": it.get("video"), "path": str(p), "box": it["box"], "cat": category(rs),
                             "light": li, "dark": [x["dark"] for x in rs], "med_light": float(np.median(li)),
                             "notes": [x.get("note", "") for x in rs], "conf": r.conf, "cue": r.cue}
    return rows, left


def report(rows, left, names):
    print(f"{len(rows)} sky frames judged; left out: {dict(sorted(left.items()))}")
    groups = [(n,) for n in names] + ([tuple(names)] if len(names) > 1 else [])
    for g in groups:
        sel_all = [r for r in rows.values() if r["set"] in g]
        print("==", "+".join(g), f"({len(sel_all)} frames, {len({(r['set'], r['video']) for r in sel_all})} videos)")
        for c, label in CATS:
            sel = [r for r in sel_all if r["cat"] == c]
            if sel:
                n = sum(r["conf"] >= 0.5 for r in sel)
                print(f"  {label:34s} n {len(sel):4d}  判逆光 {n:4d}  {100 * n / len(sel):5.1f}%  "
                      f"videos {len({(r['set'], r['video']) for r in sel})}")
        ml = np.array([r["med_light"] for r in sel_all])
        mb = np.array([r["conf"] >= 0.5 for r in sel_all])
        f = lambda s: f"{100 * mb[s].mean():5.1f}% ({int(mb[s].sum())}/{int(s.sum())})" if s.any() else "-"
        print(f"  old-style: recall median>=1 {f(ml >= 1)}  >=2 {f(ml >= 2)}  false alarms median<1 {f(ml < 1)}")
    allr = list(rows.values())
    print("\n== errors on clear cases, by video (frames wrong / frames in category)")
    for c, want in (("strong", True), ("clear_bl", True), ("clear_no", False), ("dim_no", False)):
        tot = collections.Counter(r["video"] for r in allr if r["cat"] == c)
        bad = collections.Counter(r["video"] for r in allr if r["cat"] == c and (r["conf"] >= 0.5) != want)
        print(f"  {c}: " + (", ".join(f"{v} {n}/{tot[v]}" for v, n in bad.most_common()) or "none"))
    print("\n== rule behind the false alarms on clear_no:",
          dict(collections.Counter(r["cue"] for r in allr if r["cat"] == "clear_no" and r["conf"] >= 0.5)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--module", default=str(ROOT / "rocketrt/backlight.py"))
    ap.add_argument("--sets", default="dev")
    ap.add_argument("--rows", default="", help="save the per-frame rows (pickle) here")
    a = ap.parse_args()
    sets = SETS.get(a.sets) or {Path(d).name: Path(d).resolve() for d in a.sets.split(",")}
    cv2.setNumThreads(1)
    rows, left = evaluate(load(a.module), sets)
    print(f"module {a.module}")
    report(rows, left, list(sets))
    if a.rows:
        pickle.dump(rows, open(a.rows, "wb"))


if __name__ == "__main__":
    main()
