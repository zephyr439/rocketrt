"""Cut the useful windows of a collected set (windows.json, source seconds) into short clips for the tracker and the
label sheets: <out>/<name>/clip_w<k>.mp4 = window k with MARGIN s on each side (libx264 CRF 18, source size and fps,
no audio), and <out>/windows.json in the same format, file and windows in clip time.
usage: cut_windows.py data/bl_dev5 data/bl_dev5_clips"""
import json
import subprocess
import sys
from pathlib import Path

MARGIN = 3.0
FF = str(Path(sys.executable).parent / "ffmpeg")


def main():
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    W = json.loads((src / "windows.json").read_text())
    res = {}
    for name, it in sorted(W.items()):
        f = src / it["file"]
        d = out / name
        d.mkdir(parents=True, exist_ok=True)
        for k, w in enumerate(sorted(it["windows"], key=lambda x: x["start"])):
            t0 = max(0.0, w["start"] - MARGIN)
            dur = w["end"] + MARGIN - t0
            c = d / f"clip_w{k}.mp4"
            if not c.exists():
                subprocess.run([FF, "-v", "error", "-y", "-ss", f"{t0:.3f}", "-i", str(f), "-t", f"{dur:.3f}", "-an",
                                "-c:v", "libx264", "-crf", "18", "-preset", "medium", "-pix_fmt", "yuv420p",
                                str(c) + ".tmp.mp4"], check=True)
                (Path(str(c) + ".tmp.mp4")).rename(c)
            res[f"{name}__w{k}"] = {**{x: y for x, y in it.items() if x not in ("file", "windows")},
                                   "file": f"{name}/clip_w{k}.mp4", "src_file": it["file"], "src_t0": t0,
                                   "windows": [{"start": w["start"] - t0, "end": w["end"] - t0, "note": w.get("note", "")}]}
            print(name, k, f"{t0:.1f}+{dur:.1f}s", flush=True)
    (out / "windows.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print(len(res), "clips")


if __name__ == "__main__":
    main()
