"""v3r dataset: the v3 training set plus ROTATED copies (tilted / sideways / inverted rockets) and DEGRADED copies
(blur, low resolution, heavy compression). The original images are reused as they are (data/yolo3).

Why: 99.2 % of the v3 body labels are within 15 deg of vertical and training rotated only +-12 deg, so a rocket
that pitches over (gravity turn, seen from the side) was not recognised (rotation benchmark: 0 % detected at 60-135
deg). Blurred / low-resolution footage also failed.

- rotated copy: angle |a| in [25, 180] deg (random sign), around the main rocket's centre, same canvas size, border
  filled with the image's edge colour; every instance (body / exhaust) is re-rasterised and re-traced, instances cut
  by the frame border to < 40 % of their area are dropped; a copy whose main rocket keeps < 70 % is retried.
  One per body image, 40 % of exhaust-only images and negatives (so tilted structures appear as negatives too).
- degraded copy (2500, from originals and rotated copies): Gaussian blur / down-up scaling (x0.2-0.45) / JPEG
  quality 8-25 / scaling + JPEG + noise. Labels unchanged.
Output: data/yolo4/{images,labels}, train4.txt (v3 train + new), val4.txt (v3 val + rotated val copies), v4.yaml
usage: make_rot_dataset.py [--workers 4]
"""
import argparse
import random
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
Y3, Y4 = ROOT / "data" / "yolo3", ROOT / "data" / "yolo4"


def read_labels(img_path):
    lab = Path(str(img_path).replace("/images/", "/labels/")).with_suffix(".txt")
    out = []
    if lab.exists():
        for ln in lab.read_text().splitlines():
            v = ln.split()
            if len(v) >= 7:
                out.append((int(v[0]), np.array(v[1:], float).reshape(-1, 2)))
    return out


def write(img, labels, name, split):
    cv2.imwrite(str(Y4 / "images" / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    h, w = img.shape[:2]
    lines = []
    for c, pts in labels:
        q = np.clip(pts / [w, h], 0, 1)
        lines.append(f"{c} " + " ".join(f"{x:.5f} {y:.5f}" for x, y in q))
    (Y4 / "labels" / f"{name}.txt").write_text("".join(l + "\n" for l in lines))
    return str(Y4 / "images" / f"{name}.jpg"), split


def rotate(img, labels, rng):
    h, w = img.shape[:2]
    abs_pts = [(c, p * [w, h]) for c, p in labels]
    bodies = [p for c, p in abs_pts if c == 0]
    centre = np.concatenate(bodies).mean(0) if bodies else np.array([w / 2, h / 2])
    edge = np.concatenate([img[0], img[-1], img[:, 0], img[:, -1]]).reshape(-1, 3)
    fill = tuple(int(v) for v in np.median(edge, 0))
    for _ in range(6):
        ang = float(rng.uniform(25, 180)) * (1 if rng.random() < 0.5 else -1)
        M = cv2.getRotationMatrix2D((float(centre[0]), float(centre[1])), ang, 1.0)
        out_lab, ok = [], True
        for k, (c, p) in enumerate(abs_pts):
            m = np.zeros((h, w), np.uint8)
            cv2.fillPoly(m, [np.round(p).astype(np.int32)], 255)
            a0 = int((m > 0).sum())
            mr = cv2.warpAffine(m, M, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
            a1 = int((mr > 0).sum())
            if a0 == 0:
                continue
            if a1 < 0.4 * a0 or a1 < 30:
                if c == 0 and bodies and k == 0:
                    ok = False
                continue
            if c == 0 and a1 < 0.7 * a0:
                ok = False
            cs, _ = cv2.findContours(mr, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not cs:
                continue
            cnt = max(cs, key=cv2.contourArea)
            cnt = cv2.approxPolyDP(cnt, 1.0, True).reshape(-1, 2).astype(float)
            if len(cnt) >= 3:
                out_lab.append((c, cnt))
        if ok:
            ri = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=fill)
            return ri, out_lab, ang
    return None, None, None


def degrade(img, rng):
    h, w = img.shape[:2]
    kind = int(rng.integers(0, 4))
    s = max(w, h) / 1920.0
    if kind == 0:
        sig = float(rng.uniform(1.5, 4.0)) * max(s, 0.4)
        return cv2.GaussianBlur(img, (0, 0), sig), "blur"
    if kind == 1 or kind == 3:
        f = float(rng.uniform(0.2, 0.45))
        sm = cv2.resize(img, (max(16, int(w * f)), max(16, int(h * f))), interpolation=cv2.INTER_AREA)
        img = cv2.resize(sm, (w, h), interpolation=cv2.INTER_LINEAR)
        if kind == 1:
            return img, "lowres"
    q = int(rng.integers(8, 26))
    ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    img = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    if kind == 3:
        img = np.clip(img.astype(np.float32) + rng.normal(0, 6, img.shape), 0, 255).astype(np.uint8)
        return img, "lowres_jpeg_noise"
    return img, "jpeg"


def job(args):
    kind, path, split, seed = args
    rng = np.random.default_rng(seed)
    img = cv2.imread(path)
    if img is None:
        return None
    labels = read_labels(path)
    stem = Path(path).stem
    if kind == "rot":
        ri, rl, ang = rotate(img, labels, rng)
        if ri is None:
            return None
        return write(ri, rl, f"r{int(abs(ang)):03d}_{stem}", split)
    if kind == "deg":
        di, tag = degrade(img, rng)
        h, w = img.shape[:2]
        return write(di, [(c, pts * [w, h]) for c, pts in labels], f"d_{tag}_{stem}", split)   # write() normalises
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-degrade", type=int, default=2500)
    a = ap.parse_args()
    for d in ("images", "labels"):
        (Y4 / d).mkdir(parents=True, exist_ok=True)
    train = [l.strip() for l in open(Y3 / "train.txt") if l.strip()]
    val = [l.strip() for l in open(Y3 / "val.txt") if l.strip()]
    rnd = random.Random(0)
    jobs = []
    for i, p in enumerate(train):
        cls = {c for c, _ in read_labels(p)}
        if 0 in cls or rnd.random() < 0.4:
            jobs.append(("rot", p, "train", 1000 + i))
    for i, p in enumerate(val):
        if 0 in {c for c, _ in read_labels(p)}:
            jobs.append(("rot", p, "val", 900000 + i))
    print(f"rotated copies to make: {len(jobs)}", flush=True)
    with Pool(a.workers) as pool:
        made = [r for r in pool.imap_unordered(job, jobs, chunksize=16) if r is not None]
    rot_train = [p for p, s in made if s == "train"]
    rot_val = [p for p, s in made if s == "val"]
    print(f"rotated: train {len(rot_train)}, val {len(rot_val)}", flush=True)
    src = rnd.sample(train, a.n_degrade // 2) + rnd.sample(rot_train, a.n_degrade - a.n_degrade // 2)
    djobs = [("deg", p, "train", 2000000 + i) for i, p in enumerate(src)]
    with Pool(a.workers) as pool:
        deg = [r[0] for r in pool.imap_unordered(job, djobs, chunksize=16) if r is not None]
    print(f"degraded: {len(deg)}", flush=True)
    (Y4 / "train4.txt").write_text("\n".join(train + rot_train + deg) + "\n")
    (Y4 / "val4.txt").write_text("\n".join(val + rot_val) + "\n")
    (Y4 / "v4.yaml").write_text(f"path: {Y4}\ntrain: {Y4 / 'train4.txt'}\nval: {Y4 / 'val4.txt'}\nnames:\n  0: rocket\n  1: exhaust\n")
    print(f"train {len(train) + len(rot_train) + len(deg)} (v3 {len(train)} + rotated {len(rot_train)} + degraded {len(deg)}); "
          f"val {len(val) + len(rot_val)}", flush=True)


if __name__ == "__main__":
    main()
