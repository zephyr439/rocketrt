"""Backlight-routed recognition of a batch of pictures (rocketrt.router): each picture is first classified backlit /
normal, then sent to that branch's recognizer (or dropped).

usage: route_images.py INPUT [INPUT ...] --out DIR [--thr 0.5] [--backlit rocket|drop] [--normal rocket|drop]
                       [--every 1.0]
  INPUT      image files, folders (recursive) or videos (one frame every --every seconds)
  --backlit  what to do with backlit pictures: "rocket" = rocket recognizer with the backlit profile (default),
             "drop" = remove them (listed in the results, not recognised)
  --normal   same for normally lit pictures ("rocket" = normal profile)
Writes to DIR:
  results.jsonl      one line per picture: file, route, backlight score / type, dropped, detections (picture coords)
  results.csv        the same, one row per picture (best body only), opens in Excel
  backlit/ normal/   annotated pictures: route banner + recognised body (red outline, nose dot) and exhaust (orange)
  sheet_backlit_NN.jpg / sheet_normal_NN.jpg   contact sheets
Other recognizers: use rocketrt.router.BacklightRouter from Python with any callable as a branch.
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from classify_backlight import iter_inputs, write_sheets  # noqa: E402
from rocketrt.router import BacklightRouter  # noqa: E402


def annotate(im, r):
    vis = im.copy()
    h, w = vis.shape[:2]
    lw = max(2, w // 480)
    for d in (r.output or [])[::-1]:
        body = d["kind"] != "plume"
        col = (40, 40, 255) if body else (0, 160, 255)
        pts = np.asarray(d["polygon"] if d["polygon"] is not None else d["obb"], np.float32).round().astype(np.int32)
        cv2.polylines(vis, [pts], True, col, lw, cv2.LINE_AA)
        if body:
            cv2.circle(vis, tuple(int(v) for v in d["nose"]), 3 * lw, (0, 255, 255), -1)
            x0, y0 = int(d["box"][0]), int(d["box"][1])
            cv2.putText(vis, f"rocket {d['score']:.2f}", (x0, max(20, y0 - 8)), 0, 0.5 * lw, col, lw, cv2.LINE_AA)
    bh = max(30, h // 18)
    col = (60, 60, 255) if r.route == "backlit" else (90, 220, 90)
    cv2.rectangle(vis, (0, 0), (w, bh), (20, 20, 20), -1)
    nb = sum(d["kind"] != "plume" for d in (r.output or []))
    txt = (f"BACKLIT ({r.kind}) {r.score:.2f}" if r.route == "backlit" else f"NORMAL {r.score:.2f}") + \
          ("  -> dropped" if r.dropped else f"  -> {r.route} branch: {nb} rocket(s)")
    cv2.putText(vis, txt, (10, int(bh * 0.72)), 0, bh / 40, col, max(1, bh // 18), cv2.LINE_AA)
    return vis


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--backlit", default="rocket", choices=["rocket", "drop"])
    ap.add_argument("--normal", default="rocket", choices=["rocket", "drop"])
    ap.add_argument("--every", type=float, default=1.0)
    ap.add_argument("--targets", default="ours", help="where the object is, for the backlight judgement: ours | none | "
                    "yolo:WEIGHTS | labels:DIR (see tools/classify_backlight.py)")
    ap.add_argument("--max-sheet", type=int, default=240)
    a = ap.parse_args()
    out = Path(a.out)
    for d in ("backlit", "normal"):
        (out / d).mkdir(parents=True, exist_ok=True)
    router = BacklightRouter(backlit=None if a.backlit == "drop" else "rocket",
                             normal=None if a.normal == "drop" else "rocket", thr=a.thr, targets=a.targets)
    tiles = {"backlit": [], "normal": []}
    n = {"backlit": 0, "normal": 0}
    t0 = time.time()
    with open(out / "results.jsonl", "w") as fj, open(out / "results.csv", "w", newline="", encoding="utf-8-sig") as fc:
        wr = csv.writer(fc)
        wr.writerow(["file", "route", "backlight_score", "backlight_type", "type_zh", "dropped", "n_rockets",
                     "best_score", "x0", "y0", "x1", "y1", "nose_x", "nose_y", "tail_x", "tail_y"])
        for k, (name, im, _) in enumerate(iter_inputs(a.inputs, a.every)):
            r = router(im, name=name)
            n[r.route] += 1
            bodies = [d for d in (r.output or []) if d["kind"] != "plume"]
            fj.write(json.dumps({"file": name, "route": r.route, "backlight_score": r.score, "backlight_type": r.kind,
                                 "dropped": r.dropped, "detections": r.output}, ensure_ascii=False) + "\n")
            b = bodies[0] if bodies else None
            wr.writerow([name, r.route, f"{r.score:.3f}", r.kind, r.kind_zh, int(r.dropped), len(bodies)]
                        + ([f"{b['score']:.3f}", *b["box"], *b["nose"], *b["tail"]] if b else [""] * 9))
            vis = annotate(im, r)
            cv2.imwrite(str(out / r.route / (Path(name.replace("/", "__")).stem + ".jpg")), vis,
                        [cv2.IMWRITE_JPEG_QUALITY, 90])
            tiles[r.route].append(cv2.resize(vis, (320, int(vis.shape[0] * 320 / vis.shape[1])), interpolation=cv2.INTER_AREA))
            if (k + 1) % 200 == 0:
                print(f"  {k + 1} pictures, {(time.time() - t0) / (k + 1) * 1e3:.0f} ms each", flush=True)
    sheets = []
    for cls, ts in tiles.items():
        if ts:
            sel = sorted(set(np.linspace(0, len(ts) - 1, min(len(ts), a.max_sheet)).round().astype(int)))
            sheets += write_sheets([ts[i] for i in sel], out, cls)
    tot = n["backlit"] + n["normal"]
    print(f"{tot} pictures: backlit {n['backlit']} ({'dropped' if a.backlit == 'drop' else 'backlit branch'}), "
          f"normal {n['normal']} ({'dropped' if a.normal == 'drop' else 'normal branch'})  "
          f"{(time.time() - t0) / max(1, tot) * 1e3:.0f} ms per picture\n  {out / 'results.csv'}\n  "
          f"sheets: {', '.join(p.name for p in sheets)}")


if __name__ == "__main__":
    main()
