"""Image-level backlight detection: is this picture backlit (light source behind / near the subject, glare, veiling
haze, silhouette, specular glint), or normally lit?

Why a separate module: rocketrt.exposure types every frame for the tracker and flags anything with a large clipped
area. On normally lit launch footage (Qianfan 01: green hills, white exhaust, white tower) it flagged 100 % of the
frames, because a bright exhaust plume or white concrete is not backlight. Here each cue measures backlight itself:
  sun      a compact clipped light source with a wide glow around it (exhaust and white surfaces have sharp edges
           and no halo)
  glare    a large smooth bright gradient (veiling glare / lens bloom), even when the source is just outside the frame
  haze     lifted black level + low contrast + low colour (washed-out picture)
  silh     dark silhouette against a much brighter sky (dark subject region bordering bright background)
  glint    dense small specular specks (sun on water)
The decision uses the per-type rules in RULES (glint / night / haze / sun / sky / glow, any one fires -> backlit); each
gives a score in [0, 1] with 0.5 on its threshold, the backlight score is the largest. Operating point chosen for
recall (a missed backlit image costs more than a normal image sent to the backlight path).
About 2-3 ms per image on a 480-px thumbnail (CPU).
"""
from dataclasses import dataclass, field

import cv2
import numpy as np

THUMB_W = 480
_TOPHAT_K = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))


@dataclass
class Backlight:
    score: float                 # 0..1, max over cues
    cue: str                     # strongest cue
    cues: dict = field(default_factory=dict)
    feats: dict = field(default_factory=dict)

    def is_backlit(self, thr=0.5):
        return self.score >= thr


def _ramp(x, lo, hi):
    return float(np.clip((x - lo) / (hi - lo), 0.0, 1.0))


def features(img_bgr):
    h, w = img_bgr.shape[:2]
    sc = THUMB_W / w
    small = cv2.resize(img_bgr, (THUMB_W, max(8, int(h * sc))), interpolation=cv2.INTER_AREA)
    g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
    H, W = g.shape
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    p = np.percentile(g, [1, 5, 25, 50, 75, 95, 99])
    f = {"p1": p[0], "p5": p[1], "p25": p[2], "p50": p[3], "p75": p[4], "p95": p[5], "p99": p[6],
         "mean": float(g.mean()), "std": float(g.std())}
    f["sat"] = float((g >= 235).mean())
    f["colour"] = float(hsv[..., 1].mean())                       # mean saturation (0..255)
    # local contrast: mean gradient magnitude relative to the brightness spread
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    f["contrast"] = float(mag.mean())
    # --- light source with a glow: compact clipped blob, and how bright its surrounding ring is
    sat = (g >= 245).astype(np.uint8)
    f["sun_r"] = f["halo"] = f["sun_round"] = 0.0
    n, _, st, cents = cv2.connectedComponentsWithStats(sat, connectivity=8)
    best = None
    for i in range(1, n):
        a = st[i, cv2.CC_STAT_AREA]
        if a < 6:
            continue
        bw, bh = st[i, cv2.CC_STAT_WIDTH], st[i, cv2.CC_STAT_HEIGHT]
        round_ = a / float(max(bw, bh) ** 2 * np.pi / 4 + 1e-6)          # 1 for a disc, small for a streak
        r = 0.5 * max(bw, bh)
        cx, cy = cents[i]
        # ring between 1.5 r and 4 r around the blob (clipped to the frame)
        yy, xx = np.ogrid[:H, :W]
        d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        ring = (d >= max(1.5 * r, r + 3)) & (d <= max(4.0 * r, r + 12))
        if ring.sum() < 20:
            continue
        rv = g[ring]
        halo = float((np.median(rv) - p[3]) / max(255.0 - p[3], 1.0))    # ring brightness above the picture median
        s = halo * min(1.0, round_ / 0.5)
        if best is None or s > best[0]:
            best = (s, r / W, halo, round_)
    if best is not None:
        f["sun_r"], f["halo"], f["sun_round"] = best[1], best[2], best[3]
    # --- veiling glare: a large, smooth, bright gradient (blur heavily, look at the brightest smooth region)
    bl = cv2.GaussianBlur(g, (0, 0), sigmaX=W / 12)
    f["glare_peak"] = float(bl.max())
    f["glare_span"] = float(bl.max() - np.percentile(bl, 20))
    f["glare_smooth"] = float(mag[bl >= np.percentile(bl, 90)].mean() / (f["contrast"] + 1e-6))  # <1: smooth bright area
    # --- silhouette: dark pixels next to bright sky
    dark = g < max(45.0, p[1] + 10)
    bright = g > max(180.0, p[4])
    dd = cv2.dilate(dark.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    f["dark"] = float(dark.mean())
    f["bright"] = float(bright.mean())
    f["silh_edge"] = float((dd & bright).mean())
    f["top_bottom"] = float(g[: H // 3].mean() - g[2 * H // 3:].mean())
    # --- specular glint (as rocketrt.exposure)
    th = cv2.morphologyEx(g.astype(np.uint8), cv2.MORPH_TOPHAT, _TOPHAT_K)
    spk = ((th > 40) & (g >= max(p[5], 160))).astype(np.uint8)
    n2, _, st2, _ = cv2.connectedComponentsWithStats(spk, connectivity=8)
    f["glint"] = float((st2[1:, cv2.CC_STAT_AREA] <= 12).sum() / g.size * 1e4) if n2 > 1 else 0.0
    return f


def subject_features(img_bgr, dets):
    """Features that use the detected rocket (rocketrt.detector Det list, full-frame coordinates).

    The bright things in a normally lit launch picture are usually the exhaust and the (white) rocket itself, so they
    are masked out before looking for light sources / clipped sky in the BACKGROUND; and a backlit rocket is darker
    than its surroundings (silhouette), a front-lit one is not."""
    h, w = img_bgr.shape[:2]
    sc = THUMB_W / w
    small = cv2.resize(img_bgr, (THUMB_W, max(8, int(h * sc))), interpolation=cv2.INTER_AREA)
    g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
    H, W = g.shape
    body = np.zeros((H, W), np.uint8)
    exh = np.zeros((H, W), np.uint8)
    bodies = [d for d in dets if d.kind != "plume"]
    for d in dets:
        pts = d.poly if d.poly is not None and not isinstance(d.poly, tuple) and len(d.poly) >= 3 else d.axis.obb
        cv2.fillPoly(exh if d.kind == "plume" else body, [np.round(np.asarray(pts) * sc).astype(np.int32)], 1)
    k = max(3, int(0.01 * W) | 1)
    obj = cv2.dilate(((body | exh) > 0).astype(np.uint8), np.ones((k, k), np.uint8)) > 0
    bg = ~obj
    f = {"has_body": float(bool(bodies)), "has_exh": float(exh.any())}
    gb = g[bg] if bg.any() else g.ravel()
    f["bg_sat"] = float((gb >= 235).mean())
    f["bg_p95"] = float(np.percentile(gb, 95))
    f["bg_p50"] = float(np.percentile(gb, 50))
    f["obj_frac"] = float(obj.mean())
    # largest clipped region of the background (sun / glare), as a fraction of the picture
    sat = ((g >= 245) & bg).astype(np.uint8)
    n, _, st, cents = cv2.connectedComponentsWithStats(sat, connectivity=8)
    f["bg_blob"] = float(st[1:, cv2.CC_STAT_AREA].max() / g.size) if n > 1 else 0.0
    f["silh"] = f["ring_sat"] = f["src_dist"] = np.nan
    if bodies:
        b = max(bodies, key=lambda d: d.score)
        bm = np.zeros((H, W), np.uint8)
        pts = b.poly if b.poly is not None and not isinstance(b.poly, tuple) and len(b.poly) >= 3 else b.axis.obb
        cv2.fillPoly(bm, [np.round(np.asarray(pts) * sc).astype(np.int32)], 1)
        L = max(4.0, b.axis.length * sc)
        kk = max(3, int(0.6 * L) | 1)
        ring = (cv2.dilate(bm, np.ones((kk, kk), np.uint8)) > 0) & bg
        if bm.any() and ring.sum() > 10:
            f["silh"] = float(np.median(g[ring]) - np.median(g[bm > 0]))     # >0: background brighter than the rocket
            f["ring_sat"] = float((g[ring] >= 235).mean())
        if n > 1:
            i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
            f["src_dist"] = float(np.linalg.norm(cents[i] - b.axis.center * sc) / L)   # light source to rocket, lengths
    return f


# Per-type rules, recall first (a missed backlit image costs more than a normal one sent down the backlight path).
# Each rule is an AND of feature thresholds; the image is backlit if ANY rule fires. Thresholds were chosen on the
# client set + test_web2 / test_web frames (outputs/backlight, coarse labels data/backlight_labels.json) so that each
# rule keeps >= 95 % of its own type while firing as rarely as possible on normal frames.
#   (feature, ">=" or "<=", threshold, ramp half-width)    score 0.5 exactly at the threshold
RULES = {
    "glint": [("glint", ">=", 60.0, 20.0)],                                   # sun glitter on water
    "night": [("mean", "<=", 105.0, 15.0), ("bg_blob", ">=", 0.003, 0.002)],  # dark frame, strong light in the background
    "haze":  [("p5", ">=", 130.0, 15.0), ("colour", "<=", 42.0, 8.0)],        # washed out: lifted blacks, little colour
    "sun":   [("contrast", "<=", 40.0, 10.0), ("bg_sat", ">=", 0.007, 0.004)],  # soft picture + clipped light source
    "sky":   [("bg_sat", ">=", 0.15, 0.05)],                                  # >= 15 % of the background clipped white
    "glow":  [("p1", "<=", 54.0, 10.0), ("bright", "<=", 0.137, 0.05),       # dark subject under a glowing sky:
              ("top_bottom", ">=", 20.0, 8.0), ("glare_smooth", ">=", 0.65, 0.08)],  # top brighter, smooth bright area
}
TYPES_ZH = {"glint": "水面反光", "night": "夜间强光", "haze": "雾化发白", "sun": "太阳/强光源", "sky": "大面积过曝", "glow": "辉光剪影"}


def cues(f):
    """Score of each rule in [0, 1] (0.5 = on the threshold); a rule is the minimum over its conditions."""
    c = {}
    for name, conds in RULES.items():
        sc = 1.0
        for k, op, thr, hw in conds:
            x = f.get(k, np.nan)
            if x is None or x != x:
                sc = 0.0
                break
            sc = min(sc, _ramp(x, thr - hw, thr + hw) if op == ">=" else _ramp(-x, -thr - hw, -thr + hw))
        c[name] = sc
    return c


def analyze(img_bgr, dets=None):
    """dets: rocketrt.detector detections on the same image (optional; without them the whole picture counts as
    background, so a bright white rocket or plume may look like clipped sky -> more false alarms, never fewer hits)."""
    f = features(img_bgr)
    f.update(subject_features(img_bgr, dets or []))
    c = cues(f)
    k = max(c, key=c.get)
    return Backlight(score=float(c[k]), cue=k, cues=c, feats=f)
