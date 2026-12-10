"""v3r3 training additions from test_web3 (unlocked for training by the user on 2026-12-10): real tilted /
sideways rockets (Starship IFT-2 gravity turn), a Falcon 9 beside a sun-lit tower mast (CRS-21 sunset: v3.3 locked
the mast), low-sun Nuri, and lit pads at night (Vega, Terrier, Shuttle lift-off).

  class 0  rocket body: reviewed SAM 2 masks (data/seeds_t3.json -> tools/sam2_propagate.py -> data/auto_masks),
           every --stride-th frame of each shot; frames marked skip (rocket there, body not visible) are left out
  class 1  exhaust: the current model's own exhaust masks on the frame (score >= --exh-conf, 0.25: at 0.4 visible flames were missed), minus the dilated body
           mask, parts under 30 px dropped (pseudo-labels; the exhaust is only a cue, the body is the target)
Rotated copies (tools/make_rot_dataset.rotate) with the v3r2 keep rule (tools/make_rot_subset.keep_p): drawn angle
uniform in 25-180 deg, kept with probability 0.6 / 0.3 / 0.3 for 25-100 / 100-150 / 150-180 deg.
Excluded shots (--exclude): frames whose masks failed review.
Output: data/yolo_t3/{images,labels}, train_t3.txt
usage: export_t3.py [--stride 2] [--exclude t3_x_1,t3_y_0] [--bad data/t3_bad_frames.txt]
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from export_yolo import clean_mask, mask_to_polygon  # noqa: E402
from make_rot_dataset import rotate  # noqa: E402
from make_rot_subset import keep_p  # noqa: E402

OUT = ROOT / "data" / "yolo_t3"


def exhaust_polys(model, im, body, conf):
    """Exhaust masks of the current model, minus the (dilated) body, as absolute polygons."""
    h, w = im.shape[:2]
    r = model.predict(im, imgsz=960, conf=conf, retina_masks=True, verbose=False, half=True)[0]
    out = []
    if r.masks is None:
        return out
    bd = cv2.dilate(body.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0 if body is not None else None
    for m, c in zip(r.masks.data.cpu().numpy(), r.boxes.cls.cpu().numpy()):
        if int(c) != 1:
            continue
        m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
        if bd is not None:
            m &= ~bd
        if m.sum() < 30:
            continue
        p = mask_to_polygon(clean_mask(m))
        if p is not None:
            out.append(np.asarray(p).reshape(-1, 2) * [w, h])
    return out


def write(img, labels, name):
    h, w = img.shape[:2]
    cv2.imwrite(str(OUT / "images" / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    lines = [f"{c} " + " ".join(f"{x:.5f} {y:.5f}" for x, y in np.clip(p / [w, h], 0, 1)) for c, p in labels]
    (OUT / "labels" / f"{name}.txt").write_text("".join(l + "\n" for l in lines))
    return str(OUT / "images" / f"{name}.jpg")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--exh-conf", type=float, default=0.25)
    ap.add_argument("--exclude", default="")
    ap.add_argument("--bad", default="", help="file with frame paths to leave out (failed mask review)")
    a = ap.parse_args()
    from ultralytics import YOLO
    from rocketrt.paths import seg_weights
    w = seg_weights()
    model = YOLO(str(w.with_name(w.name.replace("_full.engine", ".pt"))) if w.suffix == ".engine" else str(w))
    excl = set(filter(None, a.exclude.split(",")))
    bad = {l.strip() for l in open(a.bad) if l.strip() and not l.startswith("#")} if a.bad else set()
    for d in ("images", "labels"):
        (OUT / d).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(3)
    out, stats = [], {}
    for s in json.loads((ROOT / "data" / "segments_t3.json").read_text()):
        mp = ROOT / "data" / "auto_masks" / f"{s['id']}.json"
        if s["id"] in excl or not mp.exists():
            continue
        n = n_rot = 0
        for k, rec in enumerate(json.loads(mp.read_text())):
            if rec.get("skip") or k % a.stride or rec["frame"] in bad:
                continue
            f = Path(rec["frame"])
            im = cv2.imread(str(ROOT / f))
            m = cv2.imread(str(ROOT / "data" / "auto_masks" / s["source"] / f"{f.stem}.png"), cv2.IMREAD_GRAYSCALE)
            body = clean_mask(m > 0) if m is not None and m.any() else None
            labels = []
            if body is not None:
                p = mask_to_polygon(body)
                if p is not None:
                    labels.append((0, np.asarray(p).reshape(-1, 2) * [im.shape[1], im.shape[0]]))
            labels += [(1, p) for p in exhaust_polys(model, im, body, a.exh_conf)]
            name = f"t3_{s['source'][3:]}_{f.stem}"
            out.append(write(im, labels, name))
            n += 1
            if body is not None:
                ri, rl, ang = rotate(im, [(c, p / [im.shape[1], im.shape[0]]) for c, p in labels], rng)
                if ri is not None and rng.random() < keep_p(abs(int(ang))):
                    out.append(write(ri, rl, f"r{int(abs(ang)):03d}_{name}"))
                    n_rot += 1
        stats[s["id"]] = (n, n_rot)
        print(s["id"], n, n_rot, flush=True)
    (OUT / "train_t3.txt").write_text("\n".join(out) + "\n")
    print(f"train_t3: {len(out)} images ({sum(v[0] for v in stats.values())} frames + "
          f"{sum(v[1] for v in stats.values())} rotated)")


if __name__ == "__main__":
    main()
