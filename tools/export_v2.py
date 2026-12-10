"""Build the v2 training set (data/yolo2): old data + test_web training shots + collected still images.

  old       data/yolo all_train / all_val lists and data/yolo/aug (unchanged, referenced in place)
  tw        reviewed SAM2 masks of the agreed test_web training clips (segments_tw.json), every STRIDE-th frame
  img_pos   data/rocket_images/labels/<family>/*.json (auto-labelled + reviewed), resized to <= 1600 px
  img_neg   data/rocket_images/neg/<kind>/*.jpg -> empty label (towers, chimneys, cranes, clocks, contrails ...)

Writes data/yolo2/{images,labels}/, train.txt / val.txt / v2.yaml and new_train.txt (the new images only,
for the offline backlight augmentation). The test_web2 videos are never touched.
val = every 10th tw frame (offset 5, not in train) + every 8th still image + the old val list.
usage: export_v2.py [--tw-stride 3] [--img-repeat 2] [--exclude-tw id,id]
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from export_yolo import clean_mask, mask_to_polygon  # noqa: E402

Y2 = ROOT / "data" / "yolo2"
IM = ROOT / "data" / "rocket_images"
MAX_SIDE = 1600


def put_image(src, name):
    """Resized copy (stills can be 6000 px; decoding those every epoch would starve the GPU)."""
    dst = Y2 / "images" / f"{name}.jpg"
    if not dst.exists():
        im = cv2.imread(str(src))
        if im is None:
            return None
        s = MAX_SIDE / max(im.shape[:2])
        if s < 1:
            im = cv2.resize(im, (int(im.shape[1] * s), int(im.shape[0] * s)), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(dst), im, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return dst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tw-stride", type=int, default=3)
    ap.add_argument("--img-repeat", type=int, default=2)
    ap.add_argument("--exclude-tw", default="")
    a = ap.parse_args()
    for d in ("images", "labels"):
        (Y2 / d).mkdir(parents=True, exist_ok=True)
    train, val, new_train, stats = [], [], [], {}

    # --- test_web training shots
    excl = set(filter(None, a.exclude_tw.split(",")))
    for s in json.loads((ROOT / "data" / "segments_tw.json").read_text()):
        mp = ROOT / "data" / "auto_masks" / f"{s['id']}.json"
        if s["id"] in excl or not mp.exists():
            print("tw skip:", s["id"])
            continue
        n_tr = n_va = n_pos = 0
        for k, rec in enumerate(json.loads(mp.read_text())):
            is_tr, is_va = k % a.tw_stride == 0, k % 10 == 5 and k % a.tw_stride != 0
            if rec.get("skip") or not (is_tr or is_va):
                continue
            f = Path(rec["frame"])
            name = f"{s['source']}_{f.stem}"
            img = Y2 / "images" / f"{name}.jpg"
            if not img.exists():
                img.symlink_to(ROOT / f)
            m = cv2.imread(str(ROOT / "data" / "auto_masks" / s["source"] / f"{f.stem}.png"), cv2.IMREAD_GRAYSCALE) > 0
            poly = mask_to_polygon(clean_mask(m)) if m.any() else None
            (Y2 / "labels" / f"{name}.txt").write_text(
                "" if poly is None else "0 " + " ".join(f"{v:.5f}" for v in poly.reshape(-1)) + "\n")
            n_pos += poly is not None
            if is_tr:
                train.append(str(img)); new_train.append(str(img)); n_tr += 1
            else:
                val.append(str(img)); n_va += 1
        stats[s["id"]] = (n_tr, n_va, n_pos)

    # --- still images: positives (reviewed polygons) and hard negatives
    excl_p = IM / "EXCLUDE_heldout.txt"     # same launches as the held-out test_web2 videos
    held = {l.strip() for l in excl_p.read_text().splitlines() if l.strip() and not l.startswith("#")} if excl_p.exists() else set()
    k = 0
    for lab in sorted((IM / "labels_rv").glob("*/*.json")):   # reviewed labels (towers / flames removed)
        d = json.loads(lab.read_text())
        if d.get("reject") or str(Path(d["image"]).relative_to("data/rocket_images")) in held:
            continue
        name = f"img_{lab.parent.name}_{lab.stem}"
        img = put_image(ROOT / d["image"], name)
        if img is None:
            continue
        lines = ["0 " + " ".join(f"{v:.5f}" for v in np.clip(np.array(p).reshape(-1), 0, 1)) for p in d["polys"]]
        (Y2 / "labels" / f"{name}.txt").write_text("".join(x + "\n" for x in lines))
        (val if k % 8 == 4 else train).extend([str(img)] * (1 if k % 8 == 4 else a.img_repeat))
        if k % 8 != 4:
            new_train.append(str(img))
        stats.setdefault("img_pos", [0, 0])[k % 8 == 4] += 1
        k += 1
    for p in sorted((IM / "neg").glob("*/*.jpg")):
        if str(p.relative_to(IM)) in held:
            continue
        name = f"neg_{p.parent.name}_{p.stem}"
        img = put_image(p, name)
        if img is None:
            continue
        (Y2 / "labels" / f"{name}.txt").write_text("")
        (val if k % 8 == 4 else train).extend([str(img)] * (1 if k % 8 == 4 else a.img_repeat))
        if k % 8 != 4:
            new_train.append(str(img))
        stats.setdefault("img_neg", [0, 0])[k % 8 == 4] += 1
        k += 1

    # --- old data, referenced in place
    old = ROOT / "data" / "yolo"
    train += (old / "all_train.txt").read_text().split()
    train += [str(p) for p in sorted((old / "aug" / "images").glob("*.jpg"))]
    val += (old / "all_val.txt").read_text().split()
    aug2 = sorted((Y2 / "aug" / "images").glob("*.jpg"))
    train += [str(p) for p in aug2]

    (Y2 / "train.txt").write_text("\n".join(train) + "\n")
    (Y2 / "val.txt").write_text("\n".join(val) + "\n")
    (Y2 / "new_train.txt").write_text("\n".join(new_train) + "\n")
    (Y2 / "v2.yaml").write_text(f"path: {Y2}\ntrain: {Y2 / 'train.txt'}\nval: {Y2 / 'val.txt'}\nnames:\n  0: rocket\n")
    for k_, v in stats.items():
        print(f"  {k_:16s} {v}")
    print(f"train {len(train)} (new aug {len(aug2)})  val {len(val)}  new_train {len(new_train)}")


if __name__ == "__main__":
    main()
