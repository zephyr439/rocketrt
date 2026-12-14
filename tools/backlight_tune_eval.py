"""Score a backlight module (any path) on the tuning cache: 480-wide thumbnails + object boxes of
  normal  -- the normally lit videos (data/test_normal, 2 fps, our detector box, manifest windows flagged)
  labels  -- the 1200 blind-labelled frames (B backlit / S slight / N normal / X cannot judge)
  guard   -- 1 frame per second of the 28 wall videos (rocket spans), with the level logged before the 2026-12-10 fixes
(outputs/backlight/tune/*_thumbs.npy, *_meta.json). --sky: only frames marked sky-only (tools/sky_only.py; client
2026-12-12: the judge runs only once the rocket is in the sky).

usage: backlight_tune_eval.py [module.py] [--sky] [--dump results.pkl]
"""
import collections
import importlib.util
import json
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
T = ROOT / "outputs/backlight/tune"
DEV = {"shuttle_sts114_lc39b_daytime_liftoff_tracking_sd.ogv", "falcon9_ax1_lc39a_daytime_wide_liftoff.mp4",
       "ariane5_va249_kourou_daytime_pad_tracking.webm", "falcon9_crs19_slc40_daytime_drone_tracking.webm",
       "longmarch3b_beidou3_xichang_daytime_overcast_liftoff.webm"}
# videos backlit (or slightly) nearly throughout by the blind labels: any drop of the backlit share is a loss
GUARD_BL = {"客户 1", "客户 2", "Artemis II", "Terrier", "Mars 2020 #2", "Ariane 5", "Roman 降落", "H3", "Roman", "Progress 96"}
cv2.setNumThreads(1)


def load(path):
    spec = importlib.util.spec_from_file_location("blmod_" + Path(path).stem, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def run(BL, name, keep=None):
    """analyze every cached frame (keep: optional list of booleans -- only those)"""
    th = np.load(T / f"{name}_thumbs.npy", mmap_mode="r")
    meta = json.loads((T / f"{name}_meta.json").read_text())
    out = []
    for i, m in enumerate(meta):
        if keep is not None and not keep[i]:
            continue
        im = np.ascontiguousarray(th[i, :m["h"]])
        t = BL.targets_from_boxes(m["box"]) if m["box"] else []
        r = BL.analyze(im, t)
        if not getattr(r, "judged", True):                      # negative list (no box, box too small)
            out.append(m | {"level": None, "skip": r.skip})
            continue
        out.append(m | {"level": r.level, "score": r.score, "conf": getattr(r, "conf", r.score), "cue": r.cue,
                        "feats": r.feats, "cues": r.cues, "quality": getattr(r, "quality", None)})
    return out


def sky_keep(name):
    from sky_only import SkyMarks
    sky = SkyMarks()
    meta = json.loads((T / f"{name}_meta.json").read_text())
    return [sky.mark(m["video"], m["t"], src=m.get("src") if name == "guard" else None) == "S" for m in meta]


def report(N, L, G):
    sk = lambda rs: collections.Counter(r.get("skip") for r in rs if r["level"] is None)
    print(f"not judged (negative list): normal {dict(sk(N))}  labels {dict(sk(L))}  guard {dict(sk(G))}")
    N, L, G = ([r for r in rs if r["level"] is not None] for rs in (N, L, G))
    bk = lambda rs: 100 * np.mean([r["level"] >= 2 for r in rs]) if rs else float("nan")
    nm = lambda rs: 100 * np.mean([r["level"] == 0 for r in rs]) if rs else float("nan")
    for part, sel in (("dev", lambda r: r["video"] in DEV), ("held", lambda r: r["video"] not in DEV), ("all", lambda r: True)):
        rs = [r for r in N if not r["excluded"] and sel(r)]
        print(f"normal videos {part:4s}: n {len(rs):4d}  normal {nm(rs):5.1f}%  backlit {bk(rs):5.1f}%")
    lab = collections.defaultdict(list)
    for r in L:
        lab[r["label"]].append(r)
    print(f"blind labels: B {len(lab['B'])} -> backlit {bk(lab['B']):5.1f}%   N {len(lab['N'])} -> backlit {bk(lab['N']):5.1f}% "
          f"normal {nm(lab['N']):5.1f}%   S {len(lab['S'])} -> backlit {bk(lab['S']):4.0f}%")
    print("normal-video false alarms by rule:", dict(collections.Counter(r["cue"] for r in N if not r["excluded"] and r["level"] >= 2).most_common()))
    print("rules on blind-label B hits:", dict(collections.Counter(r["cue"] for r in lab["B"] if r["level"] >= 2).most_common()))
    print("rules on blind-label N false alarms:", dict(collections.Counter(r["cue"] for r in lab["N"] if r["level"] >= 2).most_common()))
    pv = collections.defaultdict(list)
    for r in G:
        pv[r["video"]].append(r["level"] >= 2)
    gb = [x for v in GUARD_BL for x in pv.get(v, [])]
    print(f"guard: backlit-throughout videos {100 * np.mean(gb) if gb else float('nan'):5.1f}% ({len(gb)} frames)   per video: "
          + "  ".join(f"{v}:{100 * np.mean(x):.0f}%({len(x)})" for v, x in sorted(pv.items())))


def main():
    argv = sys.argv[1:]
    if "--dump" in argv:
        del argv[argv.index("--dump") + 1]
    a = [x for x in argv if not x.startswith("--")]
    path = a[0] if a else str(ROOT / "rocketrt/backlight.py")
    BL = load(path)
    sky = "--sky" in sys.argv
    res = {n: run(BL, n, sky_keep(n) if sky else None) for n in ("normal", "labels", "guard")}
    print(f"== {path}{'  (sky-only frames)' if sky else ''}")
    report(res["normal"], res["labels"], res["guard"])
    if "--dump" in sys.argv:
        pickle.dump(res, open(sys.argv[sys.argv.index("--dump") + 1], "wb"))


if __name__ == "__main__":
    main()
