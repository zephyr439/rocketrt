"""Auto-label the EXHAUST (class 1 of the v3 model) on every training image, for review.

Why: the v2 model knows only the rocket body; the exhaust was found by colour rules, which fail on pale
exhaust in cloud, side-on / end-on flames and tiny far rockets. Frames where only the exhaust was visible
(e.g. Psyche in cloud) were even used as body negatives. The v3 model learns the exhaust as its own class
(the body stays the target; the exhaust is only the cue to locate it).

Per image (the source frames behind data/yolo2/{train,val}.txt; backlight-augmented copies reuse the label
of their source frame):
  1. Grounding DINO, prompt "rocket exhaust flame" -> candidate boxes (zero-shot, independent of our rules).
  2. Body-aware selection, using the reviewed body polygons of the image:
       - a box covering most of a body is a "whole rocket" box, not the exhaust: dropped;
       - with a body present, the exhaust must touch / adjoin that body (behind it);
       - nested boxes: the more specific inner box wins; at most one exhaust per body, +1 without a body.
  3. SAM 2 box prompt -> mask, minus the (dilated) body mask; largest part kept. If SAM returns almost
     nothing (faint glow in cloud), an ellipse inscribed in the box is used instead (flagged).
Output: data/exh_labels/<image name>.json  {"image", "w", "h", "polys" (normalised), "boxes", "score", "flags"}
usage: label_exhaust.py [--lists data/yolo2/train.txt,data/yolo2/val.txt] [--limit N] [--redo]
"""
import argparse
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))
from export_yolo import mask_to_polygon  # noqa: E402
from gdino import GDino  # noqa: E402

OUT = ROOT / "data" / "exh_labels"
PROMPT = "rocket exhaust flame"


def source_of(p: str):
    """Backlight-augmented copy -> its source frame (same geometry, same labels)."""
    p = Path(p)
    if "/aug/" in str(p):
        stem = re.sub(r"_bl\d+$", "", p.stem)
        root = p.parents[2]                            # data/yolo or data/yolo2
        for ext in (".jpg", ".png"):
            q = root / "images" / f"{stem}{ext}"
            if q.exists():
                return q
        return None
    return p


def label_path(img: Path):
    return Path(str(img).replace("/images/", "/labels/")).with_suffix(".txt")


def body_polys(img: Path, w, h):
    lp = label_path(img)
    out = []
    if lp.exists():
        for ln in lp.read_text().splitlines():
            v = ln.split()
            if len(v) >= 7 and v[0] == "0":
                out.append((np.array(v[1:], np.float32).reshape(-1, 2) * [w, h]).astype(np.float32))
    return out


def inter(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy


def iou(a, b):
    i = inter(a, b)
    return i / max(area(a) + area(b) - i, 1e-6)


def area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def gap(a, b):
    """Distance between two boxes (0 if they overlap)."""
    dx = max(0.0, max(a[0], b[0]) - min(a[2], b[2]))
    dy = max(0.0, max(a[1], b[1]) - min(a[3], b[3]))
    return float(np.hypot(dx, dy))


def behind(b, P):
    """The exhaust box lies behind the body's tail along its axis (not beside it, like a launch tower).
    Nose = upper end unless the body is near-horizontal (then either end may be the tail)."""
    c = P.mean(0)
    ev, evec = np.linalg.eigh(np.cov((P - c).T))
    u = evec[:, 1]                                   # long axis
    if u[1] > 0:
        u = -u                                       # pointing up (towards the nose)
    n = np.array([-u[1], u[0]])
    a = (P - c) @ u
    L = float(a.max() - a.min()) + 1.0
    ce = np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])
    rel = ce - c
    along, lat = float(rel @ u), abs(float(rel @ n))
    ext = 0.5 * float(np.hypot(b[2] - b[0], b[3] - b[1]))
    horizontal = abs(u[1]) < 0.5
    tail_side = along < -0.2 * L or (horizontal and along > 0.2 * L)
    return tail_side and lat <= 0.35 * L + 0.15 * ext


def box_contrast(im, b):
    """(brightness, warmth) contrast of a box against a ring around it: an exhaust emits light."""
    H, W = im.shape[:2]
    x0, y0, x1, y1 = [int(round(v)) for v in b]
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return -99.0, -99.0
    k = int(np.clip(0.5 * max(x1 - x0, y1 - y0), 6, 80))
    X0, Y0, X1, Y1 = max(0, x0 - k), max(0, y0 - k), min(W, x1 + k), min(H, y1 + k)
    crop = im[Y0:Y1, X0:X1].astype(np.int16)
    v = crop.max(2)
    warm = crop[:, :, 2] - crop[:, :, 0]
    inn = np.zeros(v.shape, bool)
    inn[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0] = True
    if (~inn).sum() < 4:
        return 99.0, 0.0
    return (float(np.percentile(v[inn], 90) - np.median(v[~inn])),
            float(np.percentile(warm[inn], 75) - np.median(warm[~inn])))


def luminous(cv_, cw):
    return cv_ >= 6 or (cw >= 4 and cv_ >= -3)


def tail_point(P):
    """(tail point, body length, unit nose direction); nose = upper end."""
    c = P.mean(0)
    ev, evec = np.linalg.eigh(np.cov((P - c).T))
    u = evec[:, 1]
    if u[1] > 0:
        u = -u
    a = (P - c) @ u
    return c + u * a.min(), float(a.max() - a.min()) + 1.0, u


def beyond_tail(b, P):
    """The part of a box that covers a body AND reaches beyond its tail: Grounding DINO often boxes a rocket
    together with its lift-off flame; the exhaust is the part behind the tail. None if the box ends near
    the tail (rocket standing on the pad) or the rocket lies near-horizontal (tail end ambiguous)."""
    t, L, u = tail_point(P)
    if abs(u[1]) < 0.5:
        return None
    t0 = t - 0.05 * L * u
    q = np.array([[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]], np.float32)
    f = (q - t0) @ u                                   # <= 0: beyond the tail
    out = []
    for i in range(4):                                 # Sutherland-Hodgman, one half-plane
        p0, p1, f0, f1 = q[i], q[(i + 1) % 4], f[i], f[(i + 1) % 4]
        if f0 <= 0:
            out.append(p0)
        if (f0 <= 0) != (f1 <= 0):
            out.append(p0 + (p1 - p0) * (f0 / (f0 - f1)))
    if len(out) < 3:
        return None
    o = np.array(out)
    depth = float(-((o - t) @ u).min())
    if depth < max(10.0, 0.3 * L):
        return None
    n = np.array([-u[1], u[0]])
    lat = (o - t) @ n                                  # keep it on the axis: at most ~0.8 L to each side
    lo_, hi_ = max(float(lat.min()), -0.8 * L), min(float(lat.max()), 0.8 * L)
    along = (o - t) @ u
    pts = np.array([t + n * x + u * y for x in (lo_, hi_) for y in (float(along.min()), float(along.max()))])
    return np.array([pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()], np.float32)


def rule_exhaust(im, P):
    """Fallback when Grounding DINO gives no separate exhaust box: the bright + warm blob right behind the
    body's tail (lift-off flames, landing burns), found by the colour rules."""
    from rocketrt.flame import find_flames
    H, W = im.shape[:2]
    t, L = tail_point(P)
    side = max(64.0, 3.0 * L)
    roi = (int(max(0, t[0] - side / 2)), int(max(0, t[1] - side / 2)), int(min(W, t[0] + side / 2)), int(min(H, t[1] + side / 2)))
    if roi[2] - roi[0] < 8 or roi[3] - roi[1] < 8:
        return None
    B = np.array([P[:, 0].min(), P[:, 1].min(), P[:, 0].max(), P[:, 1].max()], np.float32)
    best = None
    for d in find_flames(im, roi, max_side=480, max_frac=0.6, max_n=4, relaxed=True):
        b = d.box
        if gap(b, B) > max(8.0, 0.3 * L) or not behind(b, P) or d.warm < 0.2:
            continue
        if best is None or area(b) > area(best):
            best = b
    return best


def select(cands, bodies, W, H, im=None):
    """cands: [(box, score)], bodies: [polygon]. Returns [(box, score, flag)]."""
    bb = [np.array([p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()], np.float32) for p in bodies]
    keep = []
    for b, s in cands:
        if area(b) > 0.4 * W * H or area(b) < 4:
            continue
        cov = [i for i, B in enumerate(bb) if inter(b, B) > 0.5 * area(B)]
        if cov:                                  # covers a body: "whole rocket" box -- keep only its part
            for i in cov:                        # beyond the tail (the flame under a rocket), if luminous
                sub = beyond_tail(b, bodies[i])
                if sub is not None and (im is None or luminous(*box_contrast(im, sub))):
                    keep.append((sub, s - 0.05))
            continue
        keep.append((np.array(b, np.float32), s))
    # nested: drop a box that contains a more specific candidate (>= 80% of the smaller one inside it)
    nk = []
    for i, (b, s) in enumerate(keep):
        if any(j != i and area(c) < area(b) and inter(b, c) >= 0.8 * area(c) and sc >= 0.6 * s for j, (c, sc) in enumerate(keep)):
            continue
        nk.append((b, s))
    nk.sort(key=lambda t: -t[1])
    out, used = [], []
    for B, P in zip(bb, bodies):                     # one exhaust adjoining each body, BEHIND its tail
        L = float(max(B[2] - B[0], B[3] - B[1]))
        near = [(b, s) for b, s in nk if gap(b, B) <= max(8.0, 0.3 * L) and not any(b is u for u in used)
                and behind(b, P)]
        if near:
            b, s = near[0]
            out.append((b, s, "body"))
            used.append(b)
    if not bb and nk:                                # no body: the best exhaust, + a second clear one
        out.append((nk[0][0], nk[0][1], "alone"))
        for b, s in nk[1:]:
            if s >= 0.35 and inter(b, nk[0][0]) == 0:
                out.append((b, s, "alone2"))
                break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lists", default="data/yolo2/train.txt,data/yolo2/val.txt")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--only", default="", help="substring filter on image names")
    ap.add_argument("--sam", default="sam2.1_t.pt", help="SAM 2 weights for the masks (exhaust blobs: tiny is enough)")
    ap.add_argument("--reselect", action="store_true", help="re-run selection + SAM from the cached GDINO candidates")
    ap.add_argument("--shard", default="0/1", help="k/n: process every n-th image starting at k (parallel runs)")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    srcs = []
    seen = set()
    for lst in a.lists.split(","):
        for p in (ROOT / lst).read_text().split():
            q = source_of(p)
            if q is None or str(q) in seen or "/neg_" in str(q) or Path(q).name.startswith("neg_"):
                continue
            if a.only and not any(o in q.name for o in a.only.split(",")):
                continue
            seen.add(str(q))
            srcs.append(q)
    k_, n_ = (int(v) for v in a.shard.split("/"))
    srcs = srcs[k_::n_]
    if a.limit:
        srcs = srcs[:a.limit]
    print(len(srcs), "source images", flush=True)
    gd = None if a.reselect else GDino()
    from ultralytics import SAM
    sam = SAM(str(ROOT / "weights" / a.sam))
    stats = {"none": 0, "body": 0, "alone": 0, "ellipse": 0, "rule": 0}
    for k, img in enumerate(srcs):
        op = OUT / f"{img.stem}.json"
        if op.exists() and not a.redo and not a.reselect:
            continue
        im = cv2.imread(str(img))
        if im is None:
            continue
        H, W = im.shape[:2]
        bodies = body_polys(Path(img), W, H)
        d0 = json.loads(op.read_text()) if (a.reselect and op.exists()) else None
        if d0 is not None and "raw" in d0:          # cached Grounding DINO output: (box, score, label, cv, cw)
            raw = [(np.array(r[:4], np.float32), r[4], r[5], r[6], r[7]) for r in d0["raw"]]
        elif a.reselect:
            continue
        else:
            raw = [(np.array(b, np.float32), s, lbl) for b, s, lbl in
                   gd(Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)), [PROMPT, "tower"], box_thr=0.25)]
            raw = [(b, s, lbl, *box_contrast(im, b)) for b, s, lbl in raw]
        towers = [(b, s) for b, s, lbl, _, _ in raw if "tower" in lbl and "flame" not in lbl]
        # a box that Grounding DINO itself calls a tower with at least the same confidence is not an exhaust:
        # sunlit water towers / lightning masts are otherwise taken for a flame once the rocket has gone.
        # (strict >=: a rocket boxed together with its lift-off flame is sometimes ALSO called a tower,
        # with a lower score)
        allc = [(b, s) for b, s, lbl, _, _ in raw if "flame" in lbl
                and not any(iou(b, t) >= 0.5 and ts >= s for t, ts in towers)]
        lum = [(c1, c2) for b, s, lbl, c1, c2 in raw if "flame" in lbl
               and not any(iou(b, t) >= 0.5 and ts >= s for t, ts in towers)]
        # dark towers / masts out; among the rest a brighter candidate is preferred (an exhaust is usually the
        # most luminous thing around; a sunlit water tower is only slightly brighter than the sky).
        # (A colour-rule fallback for bodies without an exhaust box was tried and dropped: it labelled the sun
        # and bright horizon sky next to rockets standing on the pad.)
        cands = [(b, s + 0.002 * min(cv_, 150.0)) for (b, s), (cv_, cw) in zip(allc, lum) if luminous(cv_, cw)]
        sel = select(cands, bodies, W, H, im)
        bmask = np.zeros((H, W), np.uint8)
        for p in bodies:
            cv2.fillPoly(bmask, [p.astype(np.int32)], 1)
        bmask = cv2.dilate(bmask, np.ones((5, 5), np.uint8))
        polys, boxes, flags = [], [], []
        for b, s, why in sel:
            r = sam(im, bboxes=[b.tolist()], verbose=False)[0]
            m = None
            if r.masks is not None and len(r.masks.data):
                m = cv2.resize(r.masks.data[0].cpu().numpy().astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
                bx = np.zeros_like(m)
                x0, y0, x1, y1 = [int(round(v)) for v in b]
                bx[max(0, y0):y1 + 1, max(0, x0):x1 + 1] = 1
                m = m & bx & (1 - bmask)
                n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
                m = (lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))).astype(np.uint8) if n > 1 else None
            fl = why
            if m is None or m.sum() < 0.15 * area(b):    # faint glow: SAM finds no edge -> ellipse in the box
                m = np.zeros((H, W), np.uint8)
                c = (int((b[0] + b[2]) / 2), int((b[1] + b[3]) / 2))
                ax = (max(1, int((b[2] - b[0]) / 2)), max(1, int((b[3] - b[1]) / 2)))
                cv2.ellipse(m, c, ax, 0, 0, 360, 1, -1)
                m = m & (1 - bmask)
                fl += "+ellipse"
                stats["ellipse"] += 1
            poly = mask_to_polygon(m) if m.any() else None
            if poly is None:
                continue
            polys.append(poly.reshape(-1).round(5).tolist())
            boxes.append([round(float(v), 1) for v in b])
            flags.append(fl)
        stats["none" if not polys else ("body" if any(f.startswith("body") for f in flags) else
                                        ("rule" if any(f.startswith("rule") for f in flags) else "alone"))] += 1
        op.write_text(json.dumps({"image": str(img), "w": W, "h": H, "polys": polys, "boxes": boxes,
                                  "score": [round(float(s), 3) for _, s, _ in sel][:len(polys)], "flags": flags,
                                  "n_body": len(bodies),
                                  "raw": [[round(float(v), 1) for v in b] + [round(float(sc), 3), lbl, round(float(c1), 1), round(float(c2), 1)]
                                          for b, sc, lbl, c1, c2 in raw]}))
        if k % 200 == 0:
            print(k, img.name, stats, flush=True)
    print("done", stats, flush=True)


if __name__ == "__main__":
    main()
