"""v3r2 training list: a re-balanced subset of the v3r dataset (data/yolo4, tools/make_rot_dataset.py).

Why: v3r (one rotated copy per body image, angles uniform in 25-180 deg) recognises tilted / sideways rockets
(rotation benchmark 60 deg: 4 % -> 68 % detected) but lost some precision on upright footage (test_web2 hit 77.6 ->
75.0 %, a rocket on the pad cut by the frame edge segmented only down to the horizon; hard-GT flame phase 86.5 ->
76.1 %). Upright footage is still most of what the system sees, so here the rotated copies are thinned out and
weighted toward the tilts a real ascent shows (gravity turn 25-100 deg) rather than inverted views:
  keep probability by |angle|: 25-100 deg 0.6, 100-150 deg 0.3, 150-180 deg 0.3  (about 45 % of the copies)
Degraded copies (blur / low-res / JPEG) of the originals are all kept; those made from a rotated copy only if that
copy is kept. Images are not regenerated: data/yolo4/train5.txt lists the chosen files, v5.yaml uses val4.txt.
usage: make_rot_subset.py
"""
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
Y4 = ROOT / "data" / "yolo4"
KEEP = [(100, 0.6), (150, 0.3), (181, 0.3)]


def keep_p(ang):
    for hi, p in KEEP:
        if ang < hi:
            return p
    return 0.0


def main():
    rnd = random.Random(5)
    lines = [l.strip() for l in open(Y4 / "train4.txt") if l.strip()]
    orig, rot, deg = [], [], []
    for p in lines:
        n = Path(p).name
        if "/yolo4/" not in p:
            orig.append(p)
        elif n.startswith("d_"):
            deg.append(p)
        else:
            rot.append(p)
    kept_rot = {Path(p).stem for p in rot if rnd.random() < keep_p(int(re.match(r"r(\d+)_", Path(p).name).group(1)))}
    rot_k = [p for p in rot if Path(p).stem in kept_rot]
    deg_k = []
    for p in deg:
        m = re.match(r"d_[a-z_]+?_(r\d+_.*)$", Path(p).stem)
        if m is None or m.group(1) in kept_rot:
            deg_k.append(p)
    (Y4 / "train5.txt").write_text("\n".join(orig + rot_k + deg_k) + "\n")
    (Y4 / "v5.yaml").write_text(f"path: {Y4}\ntrain: {Y4 / 'train5.txt'}\nval: {Y4 / 'val4.txt'}\n"
                                "names:\n  0: rocket\n  1: exhaust\n")
    print(f"train5: {len(orig) + len(rot_k) + len(deg_k)} = originals {len(orig)} + rotated {len(rot_k)}/{len(rot)} "
          f"+ degraded {len(deg_k)}/{len(deg)}")


if __name__ == "__main__":
    main()
