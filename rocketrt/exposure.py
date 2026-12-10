"""Cheap per-frame exposure analysis (one 640-px thumbnail, about 1 ms).

Classifies a frame into the three backlight types from the brief. The decision uses statistics
relative to the frame's own brightness distribution, not just absolute clipping, so it still works
on tone-mapped or screen-captured footage where nothing reaches 255:
  3 GLINT  - dense small bright specks (top-hat highlights), e.g. sun glint on water
  2 LOWKEY - dark frame (median <= 90) whose brightest 1% is >= 2.5x the median (bright plume, sun)
  1 HOT    - a large clipped region (>= 1% of pixels >= 235), or a washed-out frame
             (black level lifted: p5 >= 110 and median >= 150; haze or veiling glare)
  0 NORMAL
It also returns the largest compact clipped blob (sun / plume core). The renderer marks it, and the
tracker overlay uses it to explain detection dropouts ("in glare").
"""
from dataclasses import dataclass

import cv2
import numpy as np

TYPE_NAMES = {0: "NORMAL", 1: "BACKLIT-HOT", 2: "LOW-KEY+HIGHLIGHTS", 3: "SPECULAR-GLINT"}
_TOPHAT_K = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))


@dataclass
class Exposure:
    kind: int
    mean: float
    sat_frac: float          # fraction of pixels >= 235
    glint: float             # bright specks per 10k pixels
    hot_center: tuple | None # full-res (x, y) of the largest compact clipped blob
    hot_radius: float
    small: np.ndarray | None = None  # thumbnail, reused by SceneCut

    @property
    def name(self):
        return TYPE_NAMES[self.kind]


def _pct(hist_cum, q):
    return int(np.searchsorted(hist_cum, q * hist_cum[-1]))


def analyze(frame_bgr, thumb_w=640):
    h, w = frame_bgr.shape[:2]
    sc = thumb_w / w
    small = cv2.resize(frame_bgr, (thumb_w, max(1, int(h * sc))), interpolation=cv2.INTER_AREA)
    g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    cum = np.cumsum(cv2.calcHist([g], [0], None, [256], [0, 256]).ravel())
    p5, p50, p95, p99 = _pct(cum, .05), _pct(cum, .5), _pct(cum, .95), _pct(cum, .99)
    mean = float(g.mean())
    sat_frac = float(1 - cum[234] / cum[-1])
    # glint: small, bright, locally-peaked specks
    th = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, _TOPHAT_K)
    spk = ((th > 40) & (g >= max(p95, 160))).astype(np.uint8)
    n, _, st, _ = cv2.connectedComponentsWithStats(spk, connectivity=8)
    glint = float((st[1:, cv2.CC_STAT_AREA] <= 12).sum() / g.size * 1e4) if n > 1 else 0.0
    # largest compact clipped blob = sun / plume core
    hot_c, hot_r = None, 0.0
    sat = (g >= 245).astype(np.uint8)
    n, _, st, cents = cv2.connectedComponentsWithStats(sat, connectivity=8)
    if n > 1:
        k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        a, bw, bh = st[k, cv2.CC_STAT_AREA], st[k, cv2.CC_STAT_WIDTH], st[k, cv2.CC_STAT_HEIGHT]
        if 0.001 * g.size <= a <= 0.08 * g.size and a / max(1, bw * bh) > 0.45:
            hot_c = (float(cents[k][0] / sc), float(cents[k][1] / sc))
            hot_r = float(np.sqrt(a / np.pi) / sc)
    if glint >= 25:
        kind = 3
    elif p50 <= 90 and p99 >= 2.5 * max(p50, 1):
        kind = 2
    elif sat_frac >= 0.01 or (p5 >= 110 and p50 >= 150):
        kind = 1
    else:
        kind = 0
    return Exposure(kind, mean, sat_frac, glint, hot_c, hot_r, small)


class SceneCut:
    """Detect hard cuts via thumbnail histogram correlation, so the tracker can be reset."""

    def __init__(self, thr=0.55, mad_thr=22.0):
        self.prev = None
        self.prev_g = None
        self.thr, self.mad_thr = thr, mad_thr

    def __call__(self, thumb_bgr):
        t = thumb_bgr if thumb_bgr.shape[:2] == (36, 64) else cv2.resize(thumb_bgr, (64, 36), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(t, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
        cv2.normalize(hist, hist)
        g = cv2.cvtColor(t, cv2.COLOR_BGR2GRAY).astype(np.float32)
        cut = self.prev is not None and cv2.compareHist(self.prev, hist, cv2.HISTCMP_CORREL) < self.thr
        # cuts between similar-looking shots (grey sky to grey sky) keep the colour histogram but change the
        # picture abruptly: large mean absolute difference between consecutive thumbnails
        if not cut and self.prev_g is not None and float(np.abs(g - self.prev_g).mean()) > self.mad_thr:
            cut = True
        self.prev, self.prev_g = hist, g
        return cut
