"""Render every clip through the real-time pipeline and evaluate it against ground truth.

usage: run_all.py --weights W [--tag NAME] [--segs a,b,...] [--extra args for rocketrt.run]
Outputs: outputs/<tag>/<seg>.mp4, <seg>.jsonl, metrics.json, and a printed summary table.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from eval_track import evaluate  # noqa: E402

SEGS = ["1_0", "1_1", "1_2", "2_0", "2_1", "3_0", "qf01_0", "qf06_0"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--tag", default="demo")
    ap.add_argument("--segs", default=",".join(SEGS))
    ap.add_argument("--no-video", action="store_true")
    a, extra = ap.parse_known_args()
    out = ROOT / "outputs" / a.tag
    out.mkdir(parents=True, exist_ok=True)
    allm = {}
    for s in a.segs.split(","):
        clip = ROOT / "data" / "clips" / f"{s}.mp4"
        cmd = [sys.executable, "-m", "rocketrt.run", "--source", str(clip), "--weights", a.weights,
               "--log", str(out / f"{s}.jsonl"), *extra]
        if not a.no_video:
            cmd += ["--out", str(out / f"{s}.mp4")]
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        tail = [l for l in r.stdout.splitlines() if l.startswith("frames")]
        print(f"{s:8s} {tail[-1] if tail else r.stderr[-400:]}", flush=True)
        allm[s] = evaluate(s, out / f"{s}.jsonl")
    (out / "metrics.json").write_text(json.dumps(allm, indent=1))

    def f(v, pct=False):
        return "   -  " if v is None else (f"{100 * v:5.1f}%" if pct else f"{v:6.3f}")
    print("\nseg       n_vis  lock    IoU   IoU>=.5  ctr_err  ang_err  nose_err | n_hid  hid_trk  hid_err | n_emp  false_lock | lat_ms")
    for s, m in allm.items():
        print(f"{s:8s} {m['n_visible']:5d} {f(m['lock_rate'], 1)} {f(m['obb_iou'])} {f(m['iou>=0.5'], 1)}  {f(m['center_err_norm'])}"
              f"  {f(m['angle_err_deg'])}   {f(m['nose_err_norm'])}  | {m['n_hidden']:5d}  {f(m['hidden_tracked'], 1)}  "
              f"{f(m['hidden_center_err_norm'])} | {m['n_empty']:5d}  {f(m['empty_false_lock'], 1)}    | {m['latency_ms_mean']:5.1f}")


if __name__ == "__main__":
    main()
