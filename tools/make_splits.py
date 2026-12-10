"""Write YOLO split lists: base images + backlight-augmented copies (train only), split by segment."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
Y = ROOT / "data" / "yolo"
SPLITS = {
    "foldA": ["qf06_0", "1_2", "2_0"],
    "foldB": ["qf01_0", "1_0", "1_1", "2_1", "3_0"],
    "all": [],
}


def main():
    segs = json.loads((ROOT / "data" / "segments.json").read_text())
    name2seg = {f"{s['source']}_{Path(f).stem}": s["id"] for s in segs for f in s["frames"]}
    base = {}
    for p in sorted((Y / "images").glob("*.jpg")):
        base.setdefault(name2seg[p.stem], []).append(str(p))
    aug = {}
    for p in sorted((Y / "aug" / "images").glob("*.jpg")):
        aug.setdefault(name2seg[p.stem.rsplit("_bl", 1)[0]], []).append(str(p))
    for name, val in SPLITS.items():
        tr = [p for k in base if k not in val for p in base[k] + aug.get(k, [])]
        va = [p for k in base if k in val for p in base[k]] or [p for k in base for p in base[k][::10]]
        (Y / f"{name}_train.txt").write_text("\n".join(tr) + "\n")
        (Y / f"{name}_val.txt").write_text("\n".join(va) + "\n")
        (Y / f"{name}.yaml").write_text(
            f"path: {Y}\ntrain: {Y / f'{name}_train.txt'}\nval: {Y / f'{name}_val.txt'}\nnames:\n  0: rocket\n")
        print(f"{name:6s} train {len(tr):5d}  val {len(va):4d}   (val segments: {', '.join(val) or 'every 10th frame'})")


if __name__ == "__main__":
    main()
