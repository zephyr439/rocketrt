"""Evaluate a rocketrt per-frame log against the SAM2-derived ground truth of a segment.

usage: eval_track.py <segment_id> <log.jsonl> [--json out.json]

Frame classes (from data/auto_masks/<seg>.json):
  visible  - GT mask present          -> lock rate, OBB IoU, centre / angle / nose errors
  hidden   - skip (inside sun, flare) -> does the tracker keep a prediction, and how far is it from
             the GT centre interpolated across the gap
  empty    - no rocket in frame       -> false lock rate
Errors are reported in pixels and normalised by GT rocket length (so scenes of different scale compare).
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from export_yolo import clean_mask  # noqa: E402


def gt_axis(m):
    ys, xs = np.nonzero(m)
    pts = np.stack([xs, ys], 1).astype(np.float32)
    c = pts.mean(0)
    if len(pts) < 5:
        return None
    _, ev = np.linalg.eigh(np.cov((pts - c).T))
    u = ev[:, 1]
    pr = (pts - c) @ u
    pe = (pts - c) @ np.array([-u[1], u[0]])
    e1, e2 = c + u * pr.min(), c + u * pr.max()
    nose, tail = (e1, e2) if e1[1] < e2[1] else (e2, e1)
    hw = max(1.0, float(np.percentile(np.abs(pe), 95)))
    d = (nose - tail) / (np.linalg.norm(nose - tail) + 1e-6)
    v = np.array([-d[1], d[0]])
    cc = (nose + tail) / 2
    L = float(np.linalg.norm(nose - tail))
    obb = np.array([cc + d * L / 2 + v * hw, cc + d * L / 2 - v * hw, cc - d * L / 2 - v * hw, cc - d * L / 2 + v * hw])
    return dict(center=cc, nose=nose, tail=tail, length=max(L, 1.0), obb=obb)


def poly_iou(a, b, shape):
    x0 = int(max(0, min(a[:, 0].min(), b[:, 0].min()) - 2))
    y0 = int(max(0, min(a[:, 1].min(), b[:, 1].min()) - 2))
    x1 = int(min(shape[1], max(a[:, 0].max(), b[:, 0].max()) + 2))
    y1 = int(min(shape[0], max(a[:, 1].max(), b[:, 1].max()) + 2))
    if x1 <= x0 or y1 <= y0:
        return 0.0
    ma = np.zeros((y1 - y0, x1 - x0), np.uint8)
    mb = ma.copy()
    cv2.fillPoly(ma, [np.round(a - [x0, y0]).astype(np.int32)], 1)
    cv2.fillPoly(mb, [np.round(b - [x0, y0]).astype(np.int32)], 1)
    inter = np.logical_and(ma, mb).sum()
    uni = np.logical_or(ma, mb).sum()
    return float(inter / uni) if uni else 0.0


def angle_err(u, v):
    a = np.degrees(np.arccos(np.clip(abs(np.dot(u, v)) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-9), 0, 1)))
    return float(a)


def evaluate(seg_id, log_path):
    seg = next(s for s in json.loads((ROOT / "data" / "segments.json").read_text()) if s["id"] == seg_id)
    meta = json.loads((ROOT / "data" / "auto_masks" / f"{seg_id}.json").read_text())
    logs = {r["i"]: r for r in map(json.loads, Path(log_path).read_text().splitlines())}
    shape = (seg["height"], seg["width"])
    gts = []
    for rec in meta:
        if rec.get("skip"):
            gts.append(("hidden", None))
            continue
        if not rec["area"]:
            gts.append(("empty", None))
            continue
        m = cv2.imread(str(ROOT / "data" / "auto_masks" / seg["source"] / f"{Path(rec['frame']).stem}.png"), 0) > 0
        g = gt_axis(clean_mask(m))
        gts.append(("visible", g) if g else ("empty", None))
    # interpolate GT centre across hidden gaps
    vis_idx = [i for i, (k, _) in enumerate(gts) if k == "visible"]
    interp = {}
    for i, (k, _) in enumerate(gts):
        if k != "hidden":
            continue
        prev = max([j for j in vis_idx if j < i], default=None)
        nxt = min([j for j in vis_idx if j > i], default=None)
        if prev is not None and nxt is not None:
            t = (i - prev) / (nxt - prev)
            interp[i] = ((1 - t) * gts[prev][1]["center"] + t * gts[nxt][1]["center"],
                         (1 - t) * gts[prev][1]["length"] + t * gts[nxt][1]["length"])

    R = {"visible": [], "hidden": [], "empty": []}
    for i, (k, g) in enumerate(gts):
        r = logs.get(i)
        if r is None:
            continue
        has = "nose" in r
        if k == "visible":
            row = {"locked": r["status"] == "LOCKED", "tracked": has, "scene": r["scene"]}
            if has:
                nose, tail = np.array(r["nose"]), np.array(r["tail"])
                c = (nose + tail) / 2
                row.update(iou=poly_iou(np.array(r["obb"]), g["obb"], shape),
                           cerr=float(np.linalg.norm(c - g["center"]) / g["length"]),
                           cerr_px=float(np.linalg.norm(c - g["center"])),
                           aerr=angle_err(nose - tail, g["nose"] - g["tail"]),
                           nerr=float(np.linalg.norm(nose - g["nose"]) / g["length"]))
            R["visible"].append(row)
        elif k == "hidden":
            row = {"tracked": has}
            if has and i in interp:
                c = (np.array(r["nose"]) + np.array(r["tail"])) / 2
                row["cerr"] = float(np.linalg.norm(c - interp[i][0]) / interp[i][1])
                row["cerr_px"] = float(np.linalg.norm(c - interp[i][0]))
            R["hidden"].append(row)
        else:
            R["empty"].append({"false_lock": r["status"] == "LOCKED"})

    def mean(rows, key, cond=lambda r: True):
        v = [r[key] for r in rows if key in r and cond(r)]
        return float(np.mean(v)) if v else None

    V = R["visible"]
    out = {
        "segment": seg_id,
        "n_visible": len(V), "n_hidden": len(R["hidden"]), "n_empty": len(R["empty"]),
        "lock_rate": mean(V, "locked"), "track_rate": mean(V, "tracked"),
        "obb_iou": mean(V, "iou"), "iou>=0.5": mean([{"x": r.get("iou", 0) >= 0.5} for r in V], "x"),
        "center_err_norm": mean(V, "cerr"), "center_err_px": mean(V, "cerr_px"),
        "angle_err_deg": mean(V, "aerr"), "nose_err_norm": mean(V, "nerr"),
        "hidden_tracked": mean(R["hidden"], "tracked"), "hidden_center_err_norm": mean(R["hidden"], "cerr"),
        "empty_false_lock": mean(R["empty"], "false_lock"),
    }
    lat = [r["t"]["total"] for i, r in sorted(logs.items()) if i >= 3]   # steady state (skip start-up)
    lat = lat or [r["t"]["total"] for r in logs.values()]
    out["latency_ms_mean"] = float(np.mean(lat))
    out["latency_ms_p95"] = float(np.percentile(lat, 95))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("seg")
    ap.add_argument("log")
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    out = evaluate(a.seg, a.log)
    print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in out.items()}, indent=1))
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
