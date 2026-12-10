"""Drop exhaust auto-labels that are not luminous (data/exh_labels/*.json, in place).

An exhaust emits light: inside its outline it is clearly BRIGHTER or WARMER than its immediate
surroundings, even when it is a pale glow in cloud. Grounding DINO sometimes calls a dark structure
(water tower, lightning mast, silhouetted against a bright sky) a "rocket exhaust flame" once the rocket
has left the frame; those fail this test. Dropped polygons are kept under "dropped" for the record.
usage: filter_exhaust.py [--dry]
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT / "data" / "exh_labels"


def contrast(im, poly):
    H, W = im.shape[:2]
    q = (np.array(poly, np.float32).reshape(-1, 2) * [W, H]).astype(np.int32)
    m = np.zeros((H, W), np.uint8)
    cv2.fillPoly(m, [q], 1)
    a = int(m.sum())
    if a < 3:
        return -99.0, -99.0
    k = int(np.clip(0.5 * np.sqrt(a), 3, 60))
    ring = cv2.dilate(m, np.ones((2 * k + 1, 2 * k + 1), np.uint8)) & (1 - m)
    b, g, r = [c.astype(np.int16) for c in cv2.split(im)]
    v = np.maximum(np.maximum(r, g), b)
    warm = r - b
    inn, out = m.astype(bool), ring.astype(bool)
    if out.sum() < 3:
        return 99.0, 0.0
    cv_ = float(np.percentile(v[inn], 75) - np.median(v[out]))
    cw = float(np.median(warm[inn]) - np.median(warm[out]))
    return cv_, cw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    n = kept = dropped = 0
    for p in sorted(LAB.glob("*.json")):
        try:
            d = json.loads(p.read_text())
        except (json.JSONDecodeError, OSError):      # being written by a running labeller
            continue
        if not d["polys"] or d.get("filtered"):
            continue
        im = cv2.imread(d["image"])
        if im is None:
            continue
        keep = {k: [] for k in ("polys", "boxes", "score", "flags")}
        drop = d.get("dropped", [])
        for i, poly in enumerate(d["polys"]):
            cv_, cw = contrast(im, poly)
            ok = cv_ >= 6 or (cw >= 4 and cv_ >= -3)      # faint glow in cloud: cv ~6-8
            n += 1
            if ok:
                kept += 1
                for k in keep:
                    if i < len(d[k]):
                        keep[k].append(d[k][i])
            else:
                dropped += 1
                drop.append({"poly": poly, "flag": d["flags"][i], "cv": round(cv_, 1), "cw": round(cw, 1)})
        d.update(keep)
        d["dropped"], d["filtered"] = drop, True
        if not a.dry:
            p.write_text(json.dumps(d))
    print(f"{n} exhaust polygons: kept {kept}, dropped {dropped} (not luminous)")


if __name__ == "__main__":
    main()
