"""Rule-based exhaust-flame finder (bright AND warm blobs), ~1-2 ms on a 480-px thumbnail.

When a rocket is far away, in cloud or seen from behind, its body may be a few pixels while its
exhaust flame is the most visible thing in the frame. Flames are returned as Det(kind="plume") so the
tracker can (a) locate a hidden body from the flame, (b) keep following the rocket through its
flame, and (c) focus a zoomed search on the flame's surroundings.

Criteria: luminance >= 225 and warm (R - B >= 30), or fully clipped. In washed-out frames (too much
clipping) only the warm criterion is used. Very large regions (lit clouds, sky) and large round neutral
blobs (the sun) are rejected.
"""
import cv2
import numpy as np

from .geometry import Axis, axis_from_points
from .tracker import Det


def _orient_flame(ax, pts, val):
    """Point the flame axis at its BRIGHTEST end (the nozzle): the rocket lies beyond it. Returns the
    re-oriented axis and a confidence (ratio of mean brightness of the two end quarters).
    (Tried: also "the narrower end is the nozzle" -- it locked onto bright smoke trails, so not used.)"""
    u = ax.nose - ax.tail
    L = float(np.linalg.norm(u))
    if L < 4 or len(pts) < 8:
        return ax, 1.0
    u /= L
    t = (pts - ax.tail) @ u / L                    # 0 at tail, 1 at nose
    hi, lo = val[t >= 0.75], val[t <= 0.25]
    if len(hi) < 2 or len(lo) < 2:
        return ax, 1.0
    bh, bl = float(hi.mean()) + 1.0, float(lo.mean()) + 1.0
    if bl > bh:                                    # the "tail" end is the brighter one: swap
        return Axis(nose=ax.tail, tail=ax.nose, width=ax.width, obb=ax.obb, source=ax.source), bl / bh
    return ax, bh / bl


def find_flames(frame_bgr, roi=None, max_side=320, max_frac=0.25, min_area=4, max_n=3, warm_only=False,
                relaxed=False):
    """Flames inside `roi` (x0, y0, x1, y1), or the whole frame. Only used as a local cue around a track.

    Flames must be elongated (exhaust); round blobs such as the sun (white or orange at sunset) are rejected.
    relaxed=True is used only to FOLLOW a flame that is already being tracked, inside a small window around
    it: lower brightness / colour thresholds and round blobs allowed, because the same exhaust seen side-on,
    end-on or through haze changes shape and turns whiter or dimmer (hysteresis instead of dropping it).
    """
    h0, w0 = frame_bgr.shape[:2]
    x0, y0, x1, y1 = roi if roi is not None else (0, 0, w0, h0)
    crop = frame_bgr[y0:y1, x0:x1]
    if crop.size == 0:
        return []
    s = min(1.0, max_side / max(crop.shape[:2]))
    small = cv2.resize(crop, (max(8, int(crop.shape[1] * s)), max(8, int(crop.shape[0] * s))),
                       interpolation=cv2.INTER_AREA) if s < 1 else crop
    b, g, r = [c.astype(np.int16) for c in cv2.split(small)]
    v = np.maximum(np.maximum(r, g), b)
    warm = r - b
    hot_warm = (v >= (200 if relaxed else 225)) & (warm >= (15 if relaxed else 30))
    m = hot_warm if warm_only else (hot_warm | (v >= (240 if relaxed else 252)))
    if m.mean() > 0.15:                           # washed-out region: clipping is everywhere, use colour only
        m = hot_warm
    m = m.astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    out = []
    for k in range(1, n):
        area = st[k, cv2.CC_STAT_AREA]
        if area < min_area or area > max_frac * m.size:
            continue
        ys, xs = np.nonzero(lab[st[k, 1]:st[k, 1] + st[k, 3], st[k, 0]:st[k, 0] + st[k, 2]] == k)
        xs, ys = xs + st[k, 0], ys + st[k, 1]
        pts = np.stack([(xs + 0.5) / s + x0, (ys + 0.5) / s + y0], 1).astype(np.float32)
        if len(pts) < 5:
            continue
        cov = np.cov((pts - pts.mean(0)).T)
        ev = np.linalg.eigvalsh(cov)
        elong = float(np.sqrt(max(ev[1], 1e-6) / max(ev[0], 1e-6)))
        if elong < 1.5 and area >= 30 and not relaxed:   # round and not tiny: sun / lamp, not an exhaust
            continue
        ax = axis_from_points(pts)
        if ax is None:
            continue
        ax, hconf = _orient_flame(ax, pts, v[ys, xs].astype(np.float32))
        wmean = float(warm[ys, xs].mean())
        wfrac = float((warm[ys, xs] >= 30).mean())     # share of exhaust-coloured pixels (a white core is fine)
        box = np.array([pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()], np.float32)
        out.append((area, Det(axis=ax, score=float(min(0.6, 0.2 + max(0.0, wmean) / 200)), box=box, poly=None,
                              kind="plume", warm=wfrac, elong=elong, hconf=hconf)))
    out.sort(key=lambda t: -t[0])
    return [d for _, d in out[:max_n]]


def find_glow(frame_bgr, roi, max_side=200, max_frac=0.15, max_n=2):
    """Faint exhaust glow seen through cloud / fog: a blob clearly BRIGHTER and WARMER than its local
    surroundings, without any absolute threshold (the glow can be far below clipping). Only meaningful
    inside the trajectory corridor, where the rocket is expected; the tracker enforces that."""
    h0, w0 = frame_bgr.shape[:2]
    x0, y0, x1, y1 = roi
    crop = frame_bgr[y0:y1, x0:x1]
    if crop.size == 0 or min(crop.shape[:2]) < 8:
        return []
    s = min(1.0, max_side / max(crop.shape[:2]))
    small = cv2.resize(crop, (max(8, int(crop.shape[1] * s)), max(8, int(crop.shape[0] * s))),
                       interpolation=cv2.INTER_AREA) if s < 1 else crop
    small = cv2.GaussianBlur(small, (3, 3), 0)
    b, g, r = [c.astype(np.int16) for c in cv2.split(small)]
    v = np.maximum(np.maximum(r, g), b)
    warm = r - b
    bv, bw = float(np.median(v)), float(np.median(warm))
    mad = float(np.median(np.abs(v - bv))) + 1.0
    madw = float(np.median(np.abs(warm - bw))) + 1.0
    # through bright cloud the glow cannot be much brighter than the (already bright) cloud, but it is clearly
    # more orange: colour contrast is the main cue, brightness contrast the alternative (dark cloud / night)
    warmer = warm > bw + max(12.0, 4.0 * madw)
    brighter = (v > bv + max(12.0, 4.0 * mad)) & (warm > bw + 6)
    m = ((warmer & (v >= bv - 10)) | brighter).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    if m.mean() > max_frac:                       # a whole lit cloud, not a point source
        return []
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    out = []
    for k in range(1, n):
        area = st[k, cv2.CC_STAT_AREA]
        if area < 3:
            continue
        ys, xs = np.nonzero(lab == k)
        pts = np.stack([(xs + 0.5) / s + x0, (ys + 0.5) / s + y0], 1).astype(np.float32)
        if len(pts) < 3:
            pts = np.concatenate([pts, pts + 0.5, pts - 0.5])
        ax = axis_from_points(pts)
        if ax is None:
            continue
        if len(pts) == len(ys):
            ax, hconf = _orient_flame(ax, pts, (v[ys, xs] + warm[ys, xs]).astype(np.float32))
        else:
            hconf = 1.0
        cov = np.cov((pts - pts.mean(0)).T)
        ev = np.linalg.eigvalsh(cov)
        elong = float(np.sqrt(max(ev[1], 1e-6) / max(ev[0], 1e-6)))
        contrast = float(max(v[ys, xs].mean() - bv, 0.0) + (warm[ys, xs].mean() - bw))
        wfrac = float((warm[ys, xs] > bw + 6).mean())
        box = np.array([pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()], np.float32)
        out.append((area * contrast, Det(axis=ax, score=float(min(0.4, 0.1 + contrast / 300)), box=box, poly=None,
                                         kind="plume", warm=wfrac, elong=elong, hconf=hconf)))
    out.sort(key=lambda t: -t[0])
    return [d for _, d in out[:max_n]]
