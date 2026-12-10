"""Evaluate a model on the held-out test_web2 ground truth (data/segments_t2.json + data/auto_masks/t2_*).

usage: eval_t2.py --weights W --tag NAME [--sources a,b] [--video]

Two levels, both against the SAM2 ground truth of the body (plume excluded):
  detector   every GT frame through the model alone (full frame, conf 0.25):
             recall@0.5  = visible frames whose best detection has box IoU >= 0.5 with the GT box
             fp_empty    = empty frames (no rocket) with any detection >= 0.5
             fp_visible  = visible frames whose best detection is elsewhere (IoU < 0.1)
  pipeline   the whole video (5 fps frames re-encoded) through rocketrt.run, i.e. tracker + flame logic:
             shown       = visible frames with a box on screen; hit = shown with OBB IoU >= 0.5
             wrong       = visible frames whose box is on something else (centre error > 1 rocket length)
             false_box   = empty frames with a box on screen (any status but SEARCH)
             hidden_kept = frames where the rocket is present but not labelable (skip) and a box is still shown
Outputs outputs/<tag>/t2_metrics.json (+ per-source logs / videos).
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from eval_track import angle_err, gt_axis, poly_iou  # noqa: E402
from export_yolo import clean_mask  # noqa: E402

FFMPEG = str(Path(sys.executable).parent / "ffmpeg")
EXTRA = []   # extra rocketrt.run arguments (set from --run-args)


def box_iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def load_gt(segs):
    """{source: {frame_index: (kind, mask_path|None)}} with kind visible / hidden / empty."""
    gt, empty_frames = {}, {}
    seeds = json.loads((ROOT / "data" / "seeds_t2.json").read_text())
    for s in segs:
        sd = sorted(seeds.get(s["id"], []), key=lambda x: x["frame"])
        for k, x in enumerate(sd):
            if x.get("box") is None and not x.get("skip"):
                end = sd[k + 1]["frame"] if k + 1 < len(sd) else s["n"]
                for j in range(x["frame"], end):
                    empty_frames.setdefault(s["source"], set()).add(int(Path(s["frames"][j]).stem.split("_")[1]))
    for s in segs:
        mp = ROOT / "data" / "auto_masks" / f"{s['id']}.json"
        if not mp.exists():
            continue
        for rec in json.loads(mp.read_text()):
            f = Path(rec["frame"])
            idx = int(f.stem.split("_")[1])
            # every GT shot has the rocket in it: an empty mask means "present but not visible" (hidden),
            # unless the frame lies in an explicit null-seed range ("empty": rocket really absent)
            kind = "hidden" if rec.get("skip") else ("visible" if rec["area"] else ("empty" if idx in empty_frames.get(s["source"], set()) else "hidden"))
            gt.setdefault(s["source"], {})[idx] = (kind, ROOT / "data" / "auto_masks" / s["source"] / f"{f.stem}.png", rec.get("bbox"))
    return gt


def make_clip(src, fps=5):
    out = ROOT / "data" / "clips" / "t2" / f"{src}.mp4"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([FFMPEG, "-v", "error", "-y", "-framerate", str(fps), "-start_number", "0",
                        "-i", str(ROOT / "data" / "frames" / src / "frame_%06d.jpg"),
                        "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", str(out)], check=True)
    return out


def eval_detector(weights, gt):
    from rocketrt.detector import RocketDetector
    from rocketrt.geometry import LazyGray
    det = RocketDetector(str(weights), frame_shape=(1080, 1920), conf=0.25)
    det.warmup((1080, 1920, 3))
    res = {}
    for src, frames in gt.items():
        r = dict(vis=0, hit=0, fp_vis=0, emp=0, fp_emp=0)
        for idx, (kind, mpath, bbox) in sorted(frames.items()):
            if kind == "hidden":
                continue
            im = cv2.imread(str(ROOT / "data" / "frames" / src / f"frame_{idx:06d}.jpg"))
            ds = [d for d in det(im, LazyGray(im)) if d.kind != "plume"]
            if kind == "empty":
                r["emp"] += 1
                r["fp_emp"] += int(any(d.score >= 0.5 for d in ds))
                continue
            r["vis"] += 1
            if ds:
                best = max(ds, key=lambda d: d.score)
                ob = best.axis.obb
                b = [ob[:, 0].min(), ob[:, 1].min(), ob[:, 0].max(), ob[:, 1].max()]
                iou = box_iou(b, bbox)
                r["hit"] += int(iou >= 0.5)
                r["fp_vis"] += int(iou < 0.1)
        res[src] = r
    return res


def eval_pipeline(weights, gt, out_dir, video, reuse=False):
    res = {}
    for src, frames in gt.items():
        clip = make_clip(src)
        log = out_dir / f"{src}.jsonl"
        cmd = [sys.executable, "-m", "rocketrt.run", "--source", str(clip), "--weights", str(weights), "--log", str(log),
               *EXTRA]
        if video:
            cmd += ["--out", str(out_dir / f"{src}.mp4")]
        if not (reuse and log.exists()):
            subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        logs = {r["i"]: r for r in map(json.loads, log.read_text().splitlines())}
        r = dict(vis=0, shown=0, hit=0, wrong=0, iou=[], cerr=[], aerr=[], emp=0, false_box=0, hid=0, hidden_kept=0)
        for idx, (kind, mpath, bbox) in sorted(frames.items()):
            L = logs.get(idx)
            if L is None:
                continue
            shown = "obb" in L and L["status"] != "SEARCH"
            if kind == "empty":
                r["emp"] += 1
                r["false_box"] += shown
                continue
            if kind == "hidden":
                r["hid"] += 1
                r["hidden_kept"] += shown
                continue
            g = gt_axis(clean_mask(cv2.imread(str(mpath), 0) > 0))
            if g is None:
                continue
            r["vis"] += 1
            if not shown:
                continue
            r["shown"] += 1
            nose, tail = np.array(L["nose"]), np.array(L["tail"])
            iou = poly_iou(np.array(L["obb"]), g["obb"], (1080, 1920))
            ce = float(np.linalg.norm((nose + tail) / 2 - g["center"]) / g["length"])
            r["iou"].append(iou)
            r["cerr"].append(ce)
            r["aerr"].append(angle_err(nose - tail, g["nose"] - g["tail"]))
            r["hit"] += iou >= 0.5
            r["wrong"] += ce > 1.0
        for k in ("iou", "cerr", "aerr"):
            r[k] = float(np.mean(r[k])) if r[k] else None
        res[src] = r
        print(f"  pipeline {src}: {r}", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--sources", default="")
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--no-detector", action="store_true")
    ap.add_argument("--reuse", action="store_true", help="reuse existing per-source logs instead of re-running the pipeline")
    ap.add_argument("--run-args", default="", help="extra arguments for rocketrt.run, e.g. '--ablate NEAR_GUIDE'")
    a = ap.parse_args()
    EXTRA.extend(a.run_args.split())
    segs = json.loads((ROOT / "data" / "segments_t2.json").read_text())
    gt = load_gt(segs)
    if a.sources:
        gt = {k: v for k, v in gt.items() if k in a.sources.split(",")}
    out = ROOT / "outputs" / a.tag
    out.mkdir(parents=True, exist_ok=True)
    M = {"pipeline": eval_pipeline(a.weights, gt, out, a.video, a.reuse)}
    if not a.no_detector:
        M["detector"] = eval_detector(a.weights, gt)
    (out / "t2_metrics.json").write_text(json.dumps(M, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))

    def tot(d, k):
        return sum(v[k] for v in d.values())
    P = M["pipeline"]
    print(f"\n{'source':24s}  vis  shown   hit  wrong  meanIoU | empty false_box | hidden kept")
    for s, r in P.items():
        f = lambda x, n: f"{100 * x / n:5.1f}%" if n else "   -  "
        print(f"{s:24s} {r['vis']:4d} {f(r['shown'], r['vis'])} {f(r['hit'], r['vis'])} {f(r['wrong'], r['vis'])}  "
              f"{(r['iou'] or 0):.3f} | {r['emp']:5d} {f(r['false_box'], r['emp'])} | {r['hid']:5d} {f(r['hidden_kept'], r['hid'])}")
    V, E, H = tot(P, "vis"), tot(P, "emp"), tot(P, "hid")
    print(f"{'ALL':24s} {V:4d} {100 * tot(P, 'shown') / max(1, V):5.1f}% {100 * tot(P, 'hit') / max(1, V):5.1f}% "
          f"{100 * tot(P, 'wrong') / max(1, V):5.1f}%        | {E:5d} {100 * tot(P, 'false_box') / max(1, E):5.1f}% | {H:5d} {100 * tot(P, 'hidden_kept') / max(1, H):5.1f}%")
    if "detector" in M:
        D = M["detector"]
        print(f"\ndetector: recall@0.5 {100 * tot(D, 'hit') / max(1, tot(D, 'vis')):.1f}%  "
              f"wrong-best {100 * tot(D, 'fp_vis') / max(1, tot(D, 'vis')):.1f}%  "
              f"fp on empty {100 * tot(D, 'fp_emp') / max(1, tot(D, 'emp')):.1f}%  (vis {tot(D, 'vis')}, empty {tot(D, 'emp')})")


if __name__ == "__main__":
    main()
