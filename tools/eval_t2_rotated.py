"""End-to-end test for tilted / sideways flight: the held-out test_web2 videos ROTATED, through the whole pipeline.

Each 5-fps test_web2 sequence is rotated by --angle about the frame centre (same 1920x1080 canvas, border filled with
the frame's edge colour), together with its SAM 2 ground-truth masks; frames whose rotated mask keeps < 90 % of its
area (cut by the frame border) are not scored. Same metrics as tools/eval_t2.py: hit = OBB IoU >= 0.5, wrong =
centre error > 1 rocket length, over visible frames.
usage: eval_t2_rotated.py --angle 60 --tag rot60_v3 [--run-args "--weights weights/x.engine"] [--sources a,b]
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
from eval_t2 import load_gt  # noqa: E402
from eval_track import gt_axis, poly_iou  # noqa: E402
from export_yolo import clean_mask  # noqa: E402

FFMPEG = str(Path(sys.executable).parent / "ffmpeg")


def rot_matrix(angle, w=1920, h=1080):
    return cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)


def make_rotated_clip(src, angle, fps=5):
    out = ROOT / "outputs" / "rotclips" / f"{src}_r{int(angle)}.mp4"
    if out.exists():
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    frames = sorted((ROOT / "data" / "frames" / src).glob("frame_*.jpg"))
    first = cv2.imread(str(frames[0]))
    h, w = first.shape[:2]
    M = rot_matrix(angle, w, h)
    p = subprocess.Popen([FFMPEG, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
                          "-r", str(fps), "-i", "-", "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", str(out)],
                         stdin=subprocess.PIPE)
    for fp in frames:
        im = cv2.imread(str(fp))
        edge = np.concatenate([im[0], im[-1], im[:, 0], im[:, -1]]).reshape(-1, 3)
        fill = tuple(int(v) for v in np.median(edge, 0))
        p.stdin.write(cv2.warpAffine(im, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                                     borderValue=fill).tobytes())
    p.stdin.close()
    p.wait()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--angle", type=float, required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--sources", default="")
    ap.add_argument("--run-args", default="")
    a = ap.parse_args()
    segs = json.loads((ROOT / "data" / "segments_t2.json").read_text())
    gt = load_gt(segs)
    if a.sources:
        gt = {k: v for k, v in gt.items() if k in a.sources.split(",")}
    outd = ROOT / "outputs" / a.tag
    outd.mkdir(parents=True, exist_ok=True)
    M = rot_matrix(a.angle)
    tot = dict(vis=0, hit=0, wrong=0, shown=0)
    print(f"{'source':24s}  vis  shown   hit  wrong")
    for src, frames in sorted(gt.items()):
        clip = make_rotated_clip(src, a.angle)
        log = outd / f"{src}.jsonl"
        if not log.exists():
            subprocess.run([sys.executable, "-m", "rocketrt.run", "--source", str(clip), "--log", str(log),
                            *a.run_args.split()], cwd=ROOT, capture_output=True, text=True)
        L = {r["i"]: r for r in map(json.loads, log.read_text().splitlines())}
        r = dict(vis=0, hit=0, wrong=0, shown=0)
        for idx, (kind, mpath, _) in sorted(frames.items()):
            if kind != "visible" or idx not in L:
                continue
            m = cv2.imread(str(mpath), 0)
            if m is None or not m.any():
                continue
            mr = cv2.warpAffine(m, M, (1920, 1080), flags=cv2.INTER_NEAREST, borderValue=0)
            if (mr > 0).sum() < 0.9 * (m > 0).sum():
                continue                                  # cut by the frame border after rotation: not scored
            g = gt_axis(clean_mask(mr > 0))
            if g is None:
                continue
            r["vis"] += 1
            rec = L[idx]
            if "obb" not in rec or rec["status"] == "SEARCH":
                continue
            r["shown"] += 1
            nose, tail = np.array(rec["nose"]), np.array(rec["tail"])
            iou = poly_iou(np.array(rec["obb"]), g["obb"], (1080, 1920))
            ce = float(np.linalg.norm((nose + tail) / 2 - g["center"]) / g["length"])
            r["hit"] += iou >= 0.5
            r["wrong"] += ce > 1.0
        f = lambda k: f"{100 * r[k] / max(r['vis'], 1):5.1f}%"
        print(f"{src:24s} {r['vis']:4d} {f('shown')} {f('hit')} {f('wrong')}")
        for k in tot:
            tot[k] += r[k]
    f = lambda k: f"{100 * tot[k] / max(tot['vis'], 1):5.1f}%"
    print(f"{'ALL':24s} {tot['vis']:4d} {f('shown')} {f('hit')} {f('wrong')}")
    (outd / "summary.json").write_text(json.dumps(tot))


if __name__ == "__main__":
    main()
