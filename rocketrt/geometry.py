"""Rocket axis geometry.

From a mask polygon: PCA gives the principal axis; the extents along and across it give an oriented
box and the two axis endpoints. The nose is told apart from the tail by looking for the bright plume
just beyond each end (the tail is the end that touches it); if that is ambiguous, the upper end
is the nose.

From a bounding box only (no mask): the client's hint is that the rocket lies near one of the box's
diagonals, or on its vertical centre line when upright. axis_from_box() scores those candidate lines
(and small rotations of them) by how dark and edge-rich a thin band along each one is, compared to
the box background.
"""
from dataclasses import dataclass

import cv2
import numpy as np


class LazyGray:
    """Grey view of a BGR frame that converts only the regions actually accessed.

    The geometry code needs grey levels only for small windows (the nose/tail plume test and the
    box-prior ROI), so converting the full 1080p frame every frame would be wasted work.
    """

    def __init__(self, bgr):
        self.bgr = bgr
        self.shape = bgr.shape[:2]

    def __getitem__(self, key):
        return cv2.cvtColor(np.ascontiguousarray(self.bgr[key]), cv2.COLOR_BGR2GRAY)


@dataclass
class Axis:
    nose: np.ndarray      # (x, y) float
    tail: np.ndarray      # (x, y)
    width: float          # body width across the axis (px)
    obb: np.ndarray       # 4x2 corners of the oriented box
    source: str = "mask"  # "mask" | "box-prior" | "track"

    @property
    def center(self):
        return (self.nose + self.tail) / 2

    @property
    def length(self):
        return float(np.linalg.norm(self.nose - self.tail))

    @property
    def angle_deg(self):
        """Tilt from vertical, degrees (0 = straight up; positive = leaning right)."""
        d = self.nose - self.tail
        return float(np.degrees(np.arctan2(d[0], -d[1])))


def _obb(c, u, half_len, half_w):
    v = np.array([-u[1], u[0]])
    return np.array([c + u * half_len + v * half_w, c + u * half_len - v * half_w,
                     c - u * half_len - v * half_w, c - u * half_len + v * half_w], np.float32)


def axis_from_polygon(poly, gray=None):
    """poly: (N,2) float polygon in image coords. gray: full-frame uint8 gray (for nose/tail test)."""
    if poly is None or len(poly) < 3:
        return None
    x0, y0 = np.floor(poly.min(0)).astype(int)
    x1, y1 = np.ceil(poly.max(0)).astype(int) + 1
    w, h = max(1, x1 - x0), max(1, y1 - y0)
    m = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m, [np.round(poly - [x0, y0]).astype(np.int32)], 1)
    ys, xs = np.nonzero(m)
    return axis_from_points(np.stack([xs + x0, ys + y0], 1).astype(np.float32), gray)


def axis_from_points(pts, gray=None):
    """pts: (N,2) mask pixel coordinates in image coords."""
    if pts is None or len(pts) < 5:
        return None
    c = pts.mean(0)
    cov = np.cov((pts - c).T)
    evals, evecs = np.linalg.eigh(cov)
    u = evecs[:, 1]                       # principal direction
    proj = (pts - c) @ u
    perp = (pts - c) @ np.array([-u[1], u[0]])
    a, b = proj.min(), proj.max()
    half_w = max(1.0, float(np.percentile(np.abs(perp), 95)))
    e1, e2 = c + u * a, c + u * b
    c_mid = (e1 + e2) / 2
    nose, tail = _orient(e1, e2, u, half_w, gray)
    obb = _obb(c_mid, (nose - tail) / (np.linalg.norm(nose - tail) + 1e-6), (b - a) / 2, half_w)
    return Axis(nose=nose, tail=tail, width=2 * half_w, obb=obb, source="mask")


def axis_from_obb(q, gray=None):
    """Rocket axis from a rotated box (4x2 corners, e.g. a YOLO-OBB detection): the long side is the
    body axis; which end is the nose follows the same rule as for masks (_orient)."""
    q = np.asarray(q, np.float32).reshape(4, 2)
    a, b = q[1] - q[0], q[2] - q[1]
    la, lb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    long_v, L, W = (a, la, lb) if la >= lb else (b, lb, la)
    if L < 2:
        return None
    u = long_v / L
    c = q.mean(0)
    e1, e2 = c - u * L / 2, c + u * L / 2
    nose, tail = _orient(e1, e2, u, max(1.0, W / 2), gray)
    obb = _obb(c, (nose - tail) / (np.linalg.norm(nose - tail) + 1e-6), L / 2, max(1.0, W / 2))
    return Axis(nose=nose, tail=tail, width=max(2.0, W), obb=obb, source="obb")


def _orient(e1, e2, u, half_w, gray):
    """Return (nose, tail).

    A rocket in flight (or on the pad, or a landed booster) points upwards, so for tilts under 60 deg
    the upper end is the nose. This is more reliable than image evidence, because the sun can sit
    right above the nose. Only for near-horizontal axes is the plume used: the tail is the end next to
    a bright exhaust.
    """
    up, down = (e1, e2) if e1[1] < e2[1] else (e2, e1)
    d = up - down
    tilt = np.degrees(np.arctan2(abs(d[0]), abs(d[1]) + 1e-6))
    if tilt < 60 or gray is None:
        return up, down
    L = max(6.0, 3 * half_w)
    s1 = _brightness_beyond(gray, e1, -u, L, half_w)
    s2 = _brightness_beyond(gray, e2, u, L, half_w)
    if abs(s1 - s2) > 25:
        return (e2, e1) if s1 > s2 else (e1, e2)
    return up, down


def _brightness_beyond(gray, p, d, L, hw):
    h, w = gray.shape
    vals = []
    for t in np.linspace(2, L, 6):
        q = p + d * t
        x, y = int(round(q[0])), int(round(q[1]))
        if 0 <= x < w and 0 <= y < h:
            vals.append(gray[max(0, y - 1):y + 2, max(0, x - 1):x + 2].mean())
    return float(np.mean(vals)) if vals else 0.0


def _gray_at(gray, pts):
    """Grey levels at integer pixel positions `pts` (N,2), converting only their bounding region."""
    xs, ys = pts[:, 0].astype(int), pts[:, 1].astype(int)
    h, w = gray.shape
    xs, ys = np.clip(xs, 0, w - 1), np.clip(ys, 0, h - 1)
    x0, y0 = xs.min(), ys.min()
    region = gray[y0:ys.max() + 1, x0:xs.max() + 1]
    return region[ys - y0, xs - x0].astype(np.float32)


def split_plume(pts, gray, axis, bins=24, min_step=40.0, min_clip=0.5):
    """Separate the exhaust plume from the rocket body inside one mask.

    Walking along the axis from the nose, a body+plume mask has a darker (or at least unclipped)
    nose-side part and a very bright, partly clipped tail-side part. Fit the split point that
    maximises the brightness step. If the tail side is clearly brighter (>= min_step grey levels) and
    clipped (>= min_clip of its pixels >= 240), drop it. Returns (body_pts, kind):
    kind = "body" (unchanged), "trimmed" (plume removed), or "plume" (the whole mask is plume-like).
    """
    if pts is None or len(pts) < 20:
        return pts, "body"
    v = _gray_at(gray, pts)
    clipped = v >= 240
    if clipped.mean() > 0.6 and v.mean() > 215:
        return pts, "plume"
    u = (axis.tail - axis.nose) / (axis.length + 1e-6)          # nose -> tail
    t = (pts - axis.nose) @ u
    L = max(axis.length, 1.0)
    k = np.clip((t / L * bins).astype(int), 0, bins - 1)
    n = np.bincount(k, minlength=bins).astype(np.float32)
    sv = np.bincount(k, weights=v, minlength=bins)
    sc = np.bincount(k, weights=clipped.astype(np.float32), minlength=bins)
    # colour warmth (R - B): exhaust is warmer than a sky-lit body; sun glare is neutral white
    warm = None
    bgr = getattr(gray, "bgr", None)
    if bgr is not None:
        xs = np.clip(pts[:, 0].astype(int), 0, bgr.shape[1] - 1)
        ys = np.clip(pts[:, 1].astype(int), 0, bgr.shape[0] - 1)
        c = bgr[ys, xs].astype(np.float32)
        warm = np.bincount(k, weights=c[:, 2] - c[:, 0], minlength=bins)
    best, best_s = 0.0, None
    for sidx in range(int(0.3 * bins), int(0.92 * bins)):
        nb, nt = n[:sidx].sum(), n[sidx:].sum()
        if nb < 10 or nt < 10:
            continue
        mb, mt = sv[:sidx].sum() / nb, sv[sidx:].sum() / nt
        step = mt - mb
        if sc[:sidx].sum() / nb >= 0.25 or step <= best:
            continue
        # tier 1: tail side is clearly brighter and clipped (plume against a normal sky)
        ok = step >= min_step and sc[sidx:].sum() / nt >= min_clip
        # tier 2: washed-out sky, plume not clipped: much brighter, near-white and warmer than the body
        if not ok and warm is not None:
            dwarm = warm[sidx:].sum() / nt - warm[:sidx].sum() / nb
            ok = step >= 50 and mt >= 220 and dwarm >= 15
        if ok:
            best, best_s = step, sidx
    if best_s is None:
        return pts, "body"
    keep = k < best_s
    return pts[keep], "trimmed"


def pts_to_poly(pts):
    """Outline (largest contour) of a point cloud of mask pixels, for drawing."""
    if pts is None or len(pts) < 3:
        return None
    x0, y0 = np.floor(pts.min(0)).astype(int) - 1
    x1, y1 = np.ceil(pts.max(0)).astype(int) + 2
    w, h = x1 - x0, y1 - y0
    step = max(1.0, max(w, h) / 384.0)                       # bound raster size
    m = np.zeros((int(h / step) + 2, int(w / step) + 2), np.uint8)
    q = ((pts - [x0, y0]) / step).astype(int)
    m[q[:, 1], q[:, 0]] = 1
    m = cv2.dilate(m, np.ones((3, 3), np.uint8))
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return None
    c = max(cs, key=cv2.contourArea).reshape(-1, 2).astype(np.float32)
    return c * step + [x0, y0]


def axis_from_box(gray, box):
    """Estimate the rocket axis inside an axis-aligned box using the diagonal / vertical prior.

    1. Foreground: pixels that differ strongly from the box border (the border is mostly background),
       using Otsu on |I - border median|. This works for dark silhouettes and bright bodies alike.
    2. Candidate directions: the two box diagonals and the vertical centre line (the client's prior),
       plus the foreground's principal direction. Each line passes through the foreground centroid.
    3. Directions leaning further from vertical than the box diagonal are rejected: a straight body
       that fills the box cannot lean more than that. This is the geometric content of the
       "near a diagonal, or vertical when upright" hint.
    4. Score = fraction of foreground pixels along the line. The prior lines get a small bonus, so they
       win ties. The chosen axis spans the foreground extent along that direction.
    """
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    h, w = gray.shape
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    roi = gray[y0:y1, x0:x1]
    H, W = roi.shape
    border = np.concatenate([roi[0], roi[-1], roi[:, 0], roi[:, -1]]).astype(np.float32)
    diff = cv2.absdiff(roi, np.full_like(roi, int(np.median(border))))
    _, fg = cv2.threshold(diff, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ys, xs = np.nonzero(fg)
    if len(xs) < 10:
        ys, xs = np.mgrid[0:H, 0:W].reshape(2, -1)
    pts = np.stack([xs, ys], 1).astype(np.float32)
    c = pts.mean(0)
    _, ev = np.linalg.eigh(np.cov((pts - c).T) + 1e-6 * np.eye(2))
    cands = {"diag\\": np.array([W, H], np.float32), "diag/": np.array([-W, H], np.float32),
             "vertical": np.array([0, 1], np.float32), "pca": ev[:, 1].astype(np.float32)}
    # a straight body inside the box cannot lean further from vertical than the box diagonal does
    max_tilt = np.degrees(np.arctan2(W, H)) + 8.0
    best = None
    for name, d in cands.items():
        u = d / (np.linalg.norm(d) + 1e-9)
        if np.degrees(np.arctan2(abs(u[0]), abs(u[1]) + 1e-9)) > max_tilt:
            continue
        ts = np.linspace(-max(H, W), max(H, W), 120)
        q = c + ts[:, None] * u
        ok = (q[:, 0] >= 0) & (q[:, 0] < W) & (q[:, 1] >= 0) & (q[:, 1] < H)
        if ok.sum() < 5:
            continue
        qi = q[ok].astype(int)
        score = fg[qi[:, 1], qi[:, 0]].mean() + (0.05 if name != "pca" else 0.0)
        if best is None or score > best[0]:
            best = (score, u)
    u = best[1]
    proj = (pts - c) @ u
    perp = (pts - c) @ np.array([-u[1], u[0]])
    e1, e2 = c + u * proj.min() + [x0, y0], c + u * proj.max() + [x0, y0]
    half_w = max(1.5, float(np.percentile(np.abs(perp), 90)))
    nose, tail = _orient(e1, e2, u, half_w, gray)
    L = float(np.linalg.norm(nose - tail))
    obb = _obb((nose + tail) / 2, (nose - tail) / (L + 1e-6), L / 2, half_w)
    return Axis(nose=nose, tail=tail, width=2 * half_w, obb=obb, source="box-prior")
