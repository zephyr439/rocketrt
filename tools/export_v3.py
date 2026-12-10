"""Build the v3 training set (data/yolo3): the v2 set with a second class, the rocket EXHAUST.

  class 0  rocket body  (unchanged v2 labels)
  class 1  exhaust      (data/exh_labels, Grounding DINO + SAM 2, reviewed; REJECT.txt drops a frame)

Every entry of data/yolo2/{train,val}.txt is kept (same repeats, same backlight-augmented copies; a copy
gets the exhaust label of its source frame, the augmentation does not move anything). Images are symlinked
under unique names (prefix per source dataset). Frames whose exhaust label was rejected in review are left
out entirely: keeping them without the exhaust would teach "no exhaust here".
Extra exhaust-only frames (e.g. Psyche in cloud, whose odd frames were body-'skip' in v2) can be added
with --extra data/exh_extra.txt (one image path per line; their body label is empty).
usage: export_v3.py [--extra data/exh_extra.txt]
"""
import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from label_exhaust import label_path, source_of  # noqa: E402

Y3 = ROOT / "data" / "yolo3"
EXH = ROOT / "data" / "exh_labels"


def prefix(p: str):
    if "/data/yolo2/aug/" in p:
        return "na_"
    if "/data/yolo2/" in p:
        return "n_"
    if "/data/yolo/aug/" in p:
        return "oa_"
    if "/data/yolo/" in p:
        return "o_"
    return "x_"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extra", default="")
    a = ap.parse_args()
    for d in ("images", "labels"):
        (Y3 / d).mkdir(parents=True, exist_ok=True)
    rej_p = EXH / "REJECT.txt"
    reject = {l.split("#")[0].strip() for l in rej_p.read_text().splitlines()} - {""} if rej_p.exists() else set()
    stats = {"entries": 0, "with_exh": 0, "rejected": 0, "no_label": 0}
    for split in ("train", "val"):
        out = []
        for p in (ROOT / "data" / "yolo2" / f"{split}.txt").read_text().split():
            src = source_of(p)
            if src is None:
                continue
            name = prefix(p) + Path(p).stem
            body = label_path(Path(p))
            body_lines = [l for l in body.read_text().splitlines() if l.strip()] if body.exists() else []
            ex = EXH / f"{src.stem}.json"
            is_neg = Path(src).name.startswith("neg_")
            if src.stem in reject:
                stats["rejected"] += 1
                continue
            if not ex.exists() and not is_neg:
                stats["no_label"] += 1             # not labelled (should not happen): keep body only
                exh_lines = []
            else:
                d = json.loads(ex.read_text()) if ex.exists() else {"polys": []}
                exh_lines = ["1 " + " ".join(f"{v:.5f}" for v in poly) for poly in d["polys"]]
            img = Y3 / "images" / f"{name}.jpg"
            if not img.exists():
                os.symlink(os.path.realpath(p), img)
            (Y3 / "labels" / f"{name}.txt").write_text("".join(l + "\n" for l in body_lines + exh_lines))
            out.append(str(img))
            stats["entries"] += 1
            stats["with_exh"] += bool(exh_lines)
        if split == "train" and a.extra:
            for p in (ROOT / a.extra).read_text().split():
                src = Path(p if p.startswith("/") else ROOT / p)
                if src.stem in reject:
                    continue
                ex = EXH / f"{src.stem}.json"
                if not ex.exists():
                    continue
                d = json.loads(ex.read_text())
                name = "e_" + src.stem
                img = Y3 / "images" / f"{name}.jpg"
                if not img.exists():
                    os.symlink(os.path.realpath(src), img)
                (Y3 / "labels" / f"{name}.txt").write_text(
                    "".join("1 " + " ".join(f"{v:.5f}" for v in poly) + "\n" for poly in d["polys"]))
                out.append(str(img))
                stats["entries"] += 1
                stats["with_exh"] += bool(d["polys"])
        (Y3 / f"{split}.txt").write_text("\n".join(out) + "\n")
        print(split, len(out), flush=True)
    (Y3 / "v3.yaml").write_text(f"path: {Y3}\ntrain: {Y3 / 'train.txt'}\nval: {Y3 / 'val.txt'}\n"
                                f"names:\n  0: rocket\n  1: exhaust\n")
    print(stats)


if __name__ == "__main__":
    main()
