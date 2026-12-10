"""Run rocketrt on every video in a folder (new, unlabelled test footage) and summarise.

usage: test_videos.py [folder=data/test] [--show] [--realtime] [--weights W]
Outputs: outputs/test/<name>.mp4 (rendered), <name>.jsonl (per-frame), and a summary table.
No ground truth here, so the summary reports what the tracker did: LOCKED (detected this frame),
COAST (predicted through a dropout), SEARCH (no target), and the scene-type mix.
"""
import argparse
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VIDEO_EXT = {".mp4", ".mov", ".mkv", ".avi", ".flv", ".ts", ".webm", ".m4v"}
SCENES = {0: "normal", 1: "hot", 2: "lowkey", 3: "glint"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", nargs="?", default=str(ROOT / "data" / "test"))
    ap.add_argument("--show", action="store_true", help="live window while processing")
    ap.add_argument("--realtime", action="store_true", help="feed at native fps, drop stale frames")
    ap.add_argument("--weights", default="")
    a = ap.parse_args()
    vids = sorted(p for p in Path(a.folder).iterdir() if p.suffix.lower() in VIDEO_EXT)
    if not vids:
        print(f"no videos in {a.folder}  (supported: {', '.join(sorted(VIDEO_EXT))})")
        return
    out = ROOT / "outputs" / "test"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for v in vids:
        stem = v.stem.replace(" ", "_")
        cmd = [sys.executable, "-m", "rocketrt.run", "--source", str(v), "--out", str(out / f"{stem}.mp4"),
               "--log", str(out / f"{stem}.jsonl")]
        if a.show:
            cmd.append("--show")
        if a.realtime:
            cmd.append("--realtime")
        if a.weights:
            cmd += ["--weights", a.weights]
        print(f"-> {v.name}", flush=True)
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        logp = out / f"{stem}.jsonl"
        if r.returncode != 0 or not logp.exists():
            print("   failed:", r.stderr.strip().splitlines()[-1] if r.stderr.strip() else r.returncode)
            continue
        L = [json.loads(l) for l in logp.read_text().splitlines()]
        st = Counter(x["status"] for x in L)
        sc = Counter(SCENES.get(x["scene"], "?") for x in L)
        lat = sorted(x["t"]["total"] for x in L[3:]) or [0]
        n = len(L)
        rows.append((v.name[:40], n, 100 * st["LOCKED"] / n, 100 * st["COAST"] / n, 100 * st["SEARCH"] / n,
                     lat[len(lat) // 2], lat[int(0.95 * (len(lat) - 1))],
                     " ".join(f"{k}:{100 * c / n:.0f}%" for k, c in sc.most_common())))
    print(f"\n{'video':40s} {'frames':>6s} {'locked':>7s} {'coast':>6s} {'search':>7s} {'p50ms':>6s} {'p95ms':>6s}  scenes")
    for r_ in rows:
        print(f"{r_[0]:40s} {r_[1]:6d} {r_[2]:6.1f}% {r_[3]:5.1f}% {r_[4]:6.1f}% {r_[5]:6.1f} {r_[6]:6.1f}  {r_[7]}")
    print(f"\nrendered videos: {out}")


if __name__ == "__main__":
    main()
