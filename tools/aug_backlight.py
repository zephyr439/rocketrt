"""Offline backlight / overexposure augmentation for YOLO-seg training images.

Synthesises the failure modes in the client brief: a sun with bloom, starburst rays and lens-flare
ghosts; global over- or under-exposure; veiling glare (haze); silhouette tone curves (crushed
shadows, bright sky); specular glint speckle. About half of the suns are placed near the rocket to
imitate the hardest case. A sample is rejected if the sun washes out so much of the rocket that the
label would no longer be visible.

  data/yolo/aug/images/<name>_bl<k>.jpg  +  data/yolo/aug/labels/<name>_bl<k>.txt (copied label)
usage: aug_backlight.py [--copies 2] [--seed 0] [--root data/yolo] [--list images.txt]
"""
import argparse
import shutil
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
Y = ROOT / "data" / "yolo"


_LIN = ((np.arange(256, dtype=np.float32) / 255.0) ** 2.2).astype(np.float32)


def to_lin(img):
    return _LIN[img]


def to_srgb(lin):
    return (np.clip(lin, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)


def sun_layer(h, w, cx, cy, R, rng):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dx, dy = xx - cx, yy - cy
    r = np.sqrt(dx * dx + dy * dy) + 1e-3
    core = np.clip(1.5 * (1 - r / R), 0, 1.5)                    # saturated disc
    bloom = 1.0 / (1 + (r / (R * rng.uniform(1.5, 3.5))) ** 2)    # wide glow
    layer = core + rng.uniform(0.4, 0.9) * bloom
    if rng.random() < 0.7:                                        # starburst
        n = rng.choice([4, 6, 8])
        th0 = rng.uniform(0, np.pi)
        ang = np.arctan2(dy, dx)
        rays = np.zeros_like(r)
        for k in range(n):
            d = np.abs(np.angle(np.exp(1j * (ang - th0 - k * np.pi / n * 2))))
            rays += np.exp(-(d * r / (R * 0.12)) ** 2)
        layer += rng.uniform(0.3, 0.8) * rays * np.exp(-r / (R * rng.uniform(4, 9)))
    tint = np.array([1.0, rng.uniform(0.9, 1.0), rng.uniform(0.75, 1.0)], np.float32)  # BGR, warm-ish
    out = layer[..., None] * tint
    if rng.random() < 0.6:                                        # lens-flare ghosts along the optical axis
        for _ in range(rng.integers(2, 6)):
            t = rng.uniform(-1.2, 0.8)
            gx, gy = w / 2 + (w / 2 - cx) * t, h / 2 + (h / 2 - cy) * t
            gr = R * rng.uniform(0.2, 0.9)
            g = np.clip(1 - np.sqrt((xx - gx) ** 2 + (yy - gy) ** 2) / gr, 0, 1) ** 0.5
            col = rng.uniform(0.2, 1.0, 3).astype(np.float32)
            out += rng.uniform(0.05, 0.2) * g[..., None] * col
    return out


def augment(img, mask_bbox, rng):
    h, w = img.shape[:2]
    lin = to_lin(img)
    ops = []
    if rng.random() < 0.75:
        R = rng.uniform(0.03, 0.10) * max(h, w)
        if mask_bbox is not None and rng.random() < 0.5:
            x0, y0, x1, y1 = mask_bbox
            side = rng.choice([-1, 1])
            cx = (x1 + R * rng.uniform(1.0, 3.0)) if side > 0 else (x0 - R * rng.uniform(1.0, 3.0))
            cy = rng.uniform(y0 - R, y1)
        else:
            cx, cy = rng.uniform(0, w), rng.uniform(0, h * 0.7)
        f = min(1.0, 400.0 / max(h, w))           # the layer is smooth: render small, upsample
        hs, ws = max(8, int(h * f)), max(8, int(w * f))
        layer = sun_layer(hs, ws, cx * ws / w, cy * hs / h, R * f, rng)
        lin = lin + rng.uniform(0.8, 1.6) * cv2.resize(layer, (w, h), interpolation=cv2.INTER_LINEAR)
        ops.append("sun")
    if rng.random() < 0.4:
        lin = lin * (1 - (a := rng.uniform(0.1, 0.4))) + a * rng.uniform(0.7, 1.0)  # veiling glare
        ops.append("haze")
    ev = rng.choice([rng.uniform(-1.8, -0.6), rng.uniform(0.4, 1.4), 0.0], p=[0.35, 0.35, 0.3])
    lin = lin * 2.0 ** ev
    if ev:
        ops.append(f"ev{ev:+.1f}")
    out = to_srgb(lin)
    if rng.random() < 0.3:                                        # silhouette curve: crush shadows
        g = rng.uniform(1.4, 2.2)
        out = (255 * (out / 255.0) ** g).astype(np.uint8)
        ops.append("silh")
    if rng.random() < 0.15:                                       # specular glint speckle
        n = int(h * w * rng.uniform(2e-4, 1e-3))
        ys, xs = rng.integers(0, h, n), rng.integers(0, w, n)
        sp = np.zeros((h, w), np.float32)
        sp[ys, xs] = 1
        sp = cv2.GaussianBlur(sp, (0, 0), rng.uniform(0.8, 2.0)) * 40
        out = np.clip(out.astype(np.float32) + 255 * np.clip(sp, 0, 1)[..., None], 0, 255).astype(np.uint8)
        ops.append("glint")
    if rng.random() < 0.3:                                        # sensor noise + JPEG
        out = np.clip(out + rng.normal(0, rng.uniform(2, 6), out.shape), 0, 255).astype(np.uint8)
    return out, ops


def poly_mask(label_text, h, w):
    """Union of all instance polygons in a YOLO-seg label file."""
    m = np.zeros((h, w), np.uint8)
    for line in label_text.splitlines():
        if line.strip():
            v = np.array(line.split()[1:], np.float32).reshape(-1, 2) * [w, h]
            cv2.fillPoly(m, [v.astype(np.int32)], 1)
    return m.astype(bool)


def process(job):
    k_img, img_p, copies, seed, root = job
    rng = np.random.default_rng([seed, k_img])
    oi, ol = root / "aug" / "images", root / "aug" / "labels"
    n_ok = n_rej = 0
    if True:
        lab = (root / "labels" / f"{img_p.stem}.txt").read_text().strip()
        img = cv2.imread(str(img_p))
        h, w = img.shape[:2]
        m = poly_mask(lab, h, w) if lab else None
        bbox = None
        if m is not None and m.any():
            ys, xs = np.nonzero(m)
            bbox = (xs.min(), ys.min(), xs.max(), ys.max())
        for k in range(copies):
            for _ in range(4):
                out, ops = augment(img, bbox, rng)
                if m is None or (out[m].min(axis=1) >= 250).mean() < 0.5:  # rocket must stay mostly visible
                    break
                n_rej += 1
            else:
                continue
            name = f"{img_p.stem}_bl{k}"
            cv2.imwrite(str(oi / f"{name}.jpg"), out, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(75, 96))])
            (ol / f"{name}.txt").write_text(lab + ("\n" if lab else ""))
            n_ok += 1
    return n_ok, n_rej


def main():
    from multiprocessing import Pool
    ap = argparse.ArgumentParser()
    ap.add_argument("--copies", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--root", default=str(Y), help="dataset root with images/ and labels/")
    ap.add_argument("--list", default="", help="only augment the images named in this list file")
    a = ap.parse_args()
    root = Path(a.root)
    for d in (root / "aug" / "images", root / "aug" / "labels"):
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)
    imgs = ([Path(x) for x in Path(a.list).read_text().split()] if a.list
            else sorted((root / "images").glob("*.jpg")))
    jobs = [(i, p, a.copies, a.seed, root) for i, p in enumerate(imgs)]
    with Pool(a.workers) as pool:
        res = pool.map(process, jobs, chunksize=8)
    print(f"wrote {sum(r[0] for r in res)} augmented images ({sum(r[1] for r in res)} rejected retries)")


if __name__ == "__main__":
    main()
