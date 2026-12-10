"""Dataset for the exhaust -> rocket RELATION model (YOLO-pose): where is the rocket, given its exhaust?

The user's point: the exhaust always sits right behind the rocket, so a model should learn that spatial
relation and, when the body is invisible (cloud, glare, far away) but the exhaust is visible, infer where the
rocket is. One instance per rocket with a visible exhaust:
  box        = exhaust + body (the "rocket system", amodal: it includes the body even when it is not visible)
  keypoint 0 = nozzle (the body's tail, where the exhaust starts)
  keypoint 1 = nose
Source: frames where body AND exhaust are labelled (data/exh_labels "body" flags, reviewed), so the relation
is known. Each crop is written twice:
  - as is (keypoints visible, v=2);
  - with the BODY ERASED (inpainted), half of them with synthetic haze: the label is unchanged (v=1), so the
    model cannot look at the body and has to infer it from the exhaust (shape, brightness, expansion, smoke).
Plus negatives: crops around rockets standing on the pad (no exhaust -> no instance).
Crops are centred on the instance, side = 1.6x its extent, resized to 640 (like the runtime ROI around a
tracked exhaust). Train with rotation augmentation (any flight direction).
Output: data/yolo_rel/{images,labels}/, train.txt, val.txt, rel.yaml
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from label_exhaust import body_polys, source_of  # noqa: E402

OUT = ROOT / "data" / "yolo_rel"
EXH = ROOT / "data" / "exh_labels"
SZ = 640
rng = np.random.default_rng(0)


def poly_px(poly, W, H):
    return (np.array(poly, np.float32).reshape(-1, 2) * [W, H]).astype(np.float32)


def min_dist(a, b):
    a = a[:: max(1, len(a) // 60)]
    b = b[:: max(1, len(b) // 60)]
    return float(np.min(np.linalg.norm(a[:, None] - b[None], axis=2)))


def body_ends(P, E):
    """(nozzle/tail, nose) of body polygon P: the end closer to the exhaust E is the tail."""
    c = P.mean(0)
    ev, evec = np.linalg.eigh(np.cov((P - c).T))
    u = evec[:, 1]
    t = (P - c) @ u
    e1, e2 = c + u * t.min(), c + u * t.max()
    d1 = float(np.min(np.linalg.norm(E - e1, axis=1)))
    d2 = float(np.min(np.linalg.norm(E - e2, axis=1)))
    return (e1, e2) if d1 <= d2 else (e2, e1)


def crop(im, cx, cy, side):
    """Square crop (reflect-padded at the borders) resized to SZ; returns (img, scale, x0, y0)."""
    side = int(max(32, side))
    x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    H, W = im.shape[:2]
    pad = max(0, -x0, -y0, x0 + side - W, y0 + side - H)
    if pad:
        im = cv2.copyMakeBorder(im, pad, pad, pad, pad, cv2.BORDER_REFLECT)
    c = im[y0 + pad:y0 + pad + side, x0 + pad:x0 + pad + side]
    s = SZ / side
    return cv2.resize(c, (SZ, SZ), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR), s, x0, y0


def haze(img):
    a = float(rng.uniform(0.2, 0.5))
    col = np.array([rng.uniform(170, 235)] * 3, np.float32) + rng.uniform(-10, 10, 3)
    out = img.astype(np.float32) * (1 - a) + col * a
    sig = float(rng.uniform(0.0, 2.0))
    if sig > 0.3:
        out = cv2.GaussianBlur(out, (0, 0), sig)
    return np.clip(out, 0, 255).astype(np.uint8)


def main():
    for d in ("images", "labels"):
        (OUT / d).mkdir(parents=True, exist_ok=True)
    rej = {l.split("#")[0].strip() for l in (EXH / "REJECT.txt").read_text().splitlines()} - {""}
    train, val, n_inst, n_neg = [], [], 0, 0
    files = sorted(EXH.glob("*.json"))
    for fi, p in enumerate(files):
        if p.stem in rej:
            continue
        d = json.loads(p.read_text())
        img_path = Path(d["image"])
        im = cv2.imread(str(img_path))
        if im is None:
            continue
        H, W = im.shape[:2]
        bodies = body_polys(img_path, W, H)
        exh = [poly_px(q, W, H) for q, f in zip(d["polys"], d["flags"]) if f.startswith("body")]
        split = val if fi % 10 == 5 else train
        insts = []
        for E in exh:
            if not bodies:
                break
            k = int(np.argmin([min_dist(B, E) for B in bodies]))
            B = bodies[k]
            tail, nose = body_ends(B, E)
            U = np.concatenate([B, E])
            insts.append((B, E, tail, nose, U.min(0), U.max(0)))
        if not insts:
            # negatives: a rocket on the pad (body, no exhaust at all), some of them
            if bodies and not d["polys"] and rng.random() < 0.35:
                B = bodies[0]
                lo, hi = B.min(0), B.max(0)
                side = 1.6 * float(max(hi - lo)) * rng.uniform(1.0, 1.6)
                c, s, x0, y0 = crop(im, *((lo + hi) / 2), side)
                name = f"neg_{p.stem}"
                cv2.imwrite(str(OUT / "images" / f"{name}.jpg"), c, [cv2.IMWRITE_JPEG_QUALITY, 92])
                (OUT / "labels" / f"{name}.txt").write_text("")
                split.append(str(OUT / "images" / f"{name}.jpg"))
                n_neg += 1
            continue
        for ii, (B, E, tail, nose, lo, hi) in enumerate(insts):
            side = 1.6 * float(max(hi - lo))
            c, s, x0, y0 = crop(im, *((lo + hi) / 2), side)

            def to_c(pt):
                return (np.asarray(pt, np.float32) - [x0, y0]) * s / SZ

            def line(v):
                rows = []
                for (B2, E2, t2, n2, lo2, hi2) in insts:
                    a, b = to_c(lo2), to_c(hi2)
                    if (a < -0.02).any() or (b > 1.02).any():   # another rocket only partly in this crop
                        continue
                    a, b = np.clip(a, 0, 1), np.clip(b, 0, 1)
                    cxy, wh = (a + b) / 2, b - a
                    kt, kn = to_c(t2), to_c(n2)
                    rows.append(f"0 {cxy[0]:.5f} {cxy[1]:.5f} {wh[0]:.5f} {wh[1]:.5f} "
                                f"{kt[0]:.5f} {kt[1]:.5f} {v} {kn[0]:.5f} {kn[1]:.5f} {v}")
                return "".join(r + "\n" for r in rows)

            name = f"{p.stem}_{ii}"
            cv2.imwrite(str(OUT / "images" / f"{name}.jpg"), c, [cv2.IMWRITE_JPEG_QUALITY, 92])
            (OUT / "labels" / f"{name}.txt").write_text(line(2))
            split.append(str(OUT / "images" / f"{name}.jpg"))
            # body erased: every body in the crop is inpainted (the exhaust stays), label unchanged (v=1)
            m = np.zeros((SZ, SZ), np.uint8)
            for (B2, *_rest) in insts:
                q = ((B2 - [x0, y0]) * s).astype(np.int32)
                cv2.fillPoly(m, [q], 255)
            em = np.zeros((SZ, SZ), np.uint8)
            for (_b, E2, *_rest) in insts:
                cv2.fillPoly(em, [((E2 - [x0, y0]) * s).astype(np.int32)], 255)
            r = max(3, int(0.004 * SZ + 0.15 * np.sqrt(max(1, m.sum() / 255) / 10)))
            m = cv2.dilate(m, np.ones((2 * r + 1, 2 * r + 1), np.uint8)) & ~em
            ci = cv2.inpaint(c, m, 7, cv2.INPAINT_TELEA)
            if rng.random() < 0.5:
                ci = haze(ci)
            cv2.imwrite(str(OUT / "images" / f"{name}_erased.jpg"), ci, [cv2.IMWRITE_JPEG_QUALITY, 92])
            (OUT / "labels" / f"{name}_erased.txt").write_text(line(1))
            split.append(str(OUT / "images" / f"{name}_erased.jpg"))
            n_inst += 1
    (OUT / "train.txt").write_text("\n".join(train) + "\n")
    (OUT / "val.txt").write_text("\n".join(val) + "\n")
    (OUT / "rel.yaml").write_text(f"path: {OUT}\ntrain: {OUT / 'train.txt'}\nval: {OUT / 'val.txt'}\n"
                                  f"kpt_shape: [2, 3]\nflip_idx: [0, 1]\nnames:\n  0: rocket_with_exhaust\n")
    print(f"instances {n_inst} (x2 with erased body), negatives {n_neg}; train {len(train)} val {len(val)}")


if __name__ == "__main__":
    main()
