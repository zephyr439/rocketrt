"""Overlay renderer: mask, oriented box, axis + nose, trail, HUD and a contrast-enhanced lock-on inset."""
import cv2
import numpy as np

from .exposure import Exposure
from .tracker import TrackState

GREEN, ORANGE, RED, CYAN, WHITE, GREY = (80, 255, 80), (0, 170, 255), (60, 60, 255), (255, 220, 0), (255, 255, 255), (160, 160, 160)
YELLOW = (0, 230, 255)
_clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4))


def _txt(img, s, org, scale, color, thick=1):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


class InsetViewV1:
    """Virtual camera operator for the lock-on inset: frame generously, change the zoom rarely.

    - Framing: the whole visible rocket. Following an exhaust, the box covers the flame AND room for the body
      at BOTH ends (the inferred body mirrored through the flame centre), so a wrong flame direction still
      keeps the rocket in view. Crop side ~1.6x the target extent.
    - Zoom does not follow the measured size frame by frame (a nose that is hard to see in glare makes the
      length jump). It holds, and changes only when needed: zoom OUT when the target fills > 92% of the view
      for a few frames; zoom IN only when, over the last 2 s, the target (90th percentile of its size) stayed
      below 38% of the view (nominal 62%). Each change eases over ~0.6 s, rate-limited.
    - Centre: a soft dead zone (10% of the view) then a critically damped spring (~0.15 s); and a hard rule:
      the target never leaves the view (the nose is not cut off when the rocket moves fast).
    - Lost: keeps moving along the predicted flight path, widening slowly; no prediction -> holds still.
      Re-acquired: moves there only after the track is confirmed for 4 frames (12 if far from the view).
    """
    CONFIRM, CONFIRM_FAR = 4, 12
    OUT_AT, IN_AT = 0.92, 0.38          # occupancy (target half-extent / view half) that triggers a zoom
    MARGIN = 0.62                       # nominal occupancy: view side = 1.6x the target extent
    MIN_HALF = 80.0                     # never magnify more than ~2x (a few-pixel rocket is only blur + shake)

    def __init__(self, fps=30.0):
        self.fps = float(fps)
        w = 1.0 / (0.15 * self.fps)     # ~0.15 s: keeps up with a fast-moving / zooming broadcast shot
        self.k, self.d = w * w, 2.0 * w
        self._win = cv2.createHanningWindow((128, 128), cv2.CV_32F)
        self.reset()

    def reset(self):
        self._prev = None               # previous view content (for stabilisation)
        self.c = self.v = None
        self.half = self.goal = None
        self.mode, self.lost, self.pending = None, 0, 0
        self.hist = []                  # recent target half-extents (unmargined)
        self.over = 0
        self.last_half = None

    @staticmethod
    def _target(st):
        """(centre, half-extent) of what must be visible."""
        pts = [st.axis.obb]
        if st.status in ("PLUME", "COAST") and st.axis.source.startswith("plume"):
            if st.det is not None and st.det.kind == "plume":
                fl = st.det.axis
                pts.append(fl.obb)
                pts.append(2.0 * fl.center - st.axis.obb)     # the body could be at the other end of the flame
        P = np.concatenate(pts)
        lo, hi = P.min(0), P.max(0)
        ext = max(float(max(hi - lo)) / 2.0, 1.25 * st.axis.width)
        return (lo + hi) / 2.0, ext, lo, hi

    def _zoom(self, ext):
        self.hist.append(ext)
        self.hist = self.hist[-int(2 * self.fps):]
        occ = ext / self.half
        self.over = self.over + 1 if occ > self.OUT_AT else 0
        if self.over >= 3:                                    # about to leave the view: zoom out
            recent = np.percentile(self.hist[-int(0.5 * self.fps):], 90)
            self.goal = max(self.goal, recent / self.MARGIN * 1.15)
            self.over = 0
        elif len(self.hist) >= int(2 * self.fps) and np.percentile(self.hist, 90) < self.IN_AT * self.half \
                and self.goal >= self.half * 0.999:
            self.goal = max(self.MIN_HALF, np.percentile(self.hist, 90) / self.MARGIN)   # it really got smaller
        # ease towards the goal (~0.6 s), at most 2% per frame
        r = float(np.log(self.goal / self.half))
        step = float(np.clip(r / (0.6 * self.fps / 3.0), -0.02, 0.02))
        if abs(r) < 0.01:
            self.half = self.goal
        else:
            self.half *= float(np.exp(step))

    def stabilise(self, gray_frame):
        """Digital stabilisation (lock-on): align this view's content with the previous view's (phase
        correlation on a 128 px thumbnail) and shift the view by the measured motion, so a target that
        jitters in the source (long lens, air, detection noise at high magnification) stays still in the
        inset. Small shifts only; the spring / containment keep the view on the target, so it cannot drift."""
        if self.c is None or self.mode != "track":
            self._prev = None
            return
        h, w = gray_frame.shape[:2]
        side = int(min(2 * self.half, h, w))
        if side < 16:
            self._prev = None
            return
        x0 = int(np.clip(self.c[0] - side / 2, 0, w - side))
        y0 = int(np.clip(self.c[1] - side / 2, 0, h - side))
        cur = cv2.resize(gray_frame[y0:y0 + side, x0:x0 + side], (128, 128), interpolation=cv2.INTER_AREA).astype(np.float32)
        if self._prev is not None and abs(self._prev[1] - side) <= 1:
            (dx, dy), resp = cv2.phaseCorrelate(self._prev[0], cur, self._win)
            k = side / 128.0
            d = np.array([dx, dy]) * k
            if resp > 0.15 and np.linalg.norm(d) <= 0.15 * self.half:
                self.c = self.c + d
                x0 = int(np.clip(self.c[0] - side / 2, 0, w - side))
                y0 = int(np.clip(self.c[1] - side / 2, 0, h - side))
                cur = cv2.resize(gray_frame[y0:y0 + side, x0:x0 + side], (128, 128), interpolation=cv2.INTER_AREA).astype(np.float32)
        self._prev = (cur, side)

    def _contain(self, lo, hi):
        """Hard rule: the target stays inside the view (95%); shift the view at once if it would not."""
        m = 0.95 * self.half
        for k in range(2):
            if hi[k] - lo[k] >= 2 * m:
                self.c[k] = (lo[k] + hi[k]) / 2.0
            elif hi[k] > self.c[k] + m:
                self.c[k] = hi[k] - m
            elif lo[k] < self.c[k] - m:
                self.c[k] = lo[k] + m

    def _move(self, target_c, max_speed_frac=0.35, dead=0.10):
        off = target_c - self.c
        dist = float(np.linalg.norm(off))
        dz = dead * self.half
        aim = self.c if dist <= dz else self.c + off * (1.0 - dz / dist)   # soft dead zone
        a = self.k * (aim - self.c) - self.d * self.v
        self.v = self.v + a
        sp = float(np.linalg.norm(self.v))
        vmax = max_speed_frac * self.half + 2.0
        if sp > vmax:
            self.v *= vmax / sp
        self.c = self.c + self.v

    def update(self, st: TrackState):
        tracked = st.axis is not None
        if tracked:
            tc, ext, lo, hi = self._target(st)
        if self.c is None:
            if not tracked:
                return None
            self.c, self.v = tc.astype(np.float64), np.zeros(2)
            self.half = self.goal = max(self.MIN_HALF, ext / self.MARGIN)
            self.mode, self.hist = "track", [ext]
            return self.c, self.half
        if tracked and self.mode == "lost":
            # re-found: wait for a confirmed track before moving there (longer if it is not where we expected)
            self.pending += 1
            far = float(np.linalg.norm(tc - self.c)) > 1.5 * self.half
            if self.pending < (self.CONFIRM_FAR if far else self.CONFIRM):
                tracked = False
            else:
                self.mode, self.pending, self.lost = "track", 0, 0
                self.hist = [ext]
                self.goal = max(self.goal, ext / self.MARGIN)
        if tracked:
            self.mode, self.lost = "track", 0
            self.last_half = self.half
            self._move(tc)
            self._zoom(ext)
            self._contain(lo, hi)
            return self.c, self.half
        # lost (or not yet confirmed): move along the predicted path, widen slowly; else hold still
        if self.mode != "lost":
            self.mode, self.pending = "lost", 0
        self.lost += 1
        if self.lost > 8 * self.fps:            # the prediction is no longer meaningful
            self.reset()
            return None
        base = self.last_half or self.half
        self.goal = base * (1.0 + 0.6 * min(1.0, self.lost / (1.5 * self.fps)))
        if st.status == "SEARCH" and st.pred is not None:
            self._move(np.asarray(st.pred[0], np.float64), max_speed_frac=0.1, dead=0.0)
        else:
            self.v *= 0.85                      # no prediction: glide to a stop, do not jitter
            self.c = self.c + self.v
        r = float(np.log(self.goal / self.half))
        self.half *= float(np.exp(np.clip(r / (0.6 * self.fps / 3.0), -0.02, 0.02)))
        return self.c, self.half


class InsetView:
    """Virtual camera operator for the lock-on inset: TARGET-LOCKED stabilisation.

    The view follows the rocket's PIXELS, not the (noisy) detection box:
    - relative motion: each frame, the patch around the target (~1.25x its size, where the rocket dominates) is
      phase-correlated with the same place in the previous frame -> the target's exact frame-to-frame motion
      (camera shake + its own flight); the view moves by exactly that, so the rocket stays still in the inset;
    - absolute position: the detection box centre corrects slow drift with a small gain (box jitter of tens of
      pixels -- nose lost in glare, flame merged into the mask -- does not reach the view); when the patch
      correlation is unreliable, the box gets more weight;
    - framing: target centred, view side = 2x its extent; zoom holds and changes only when needed (out when it
      fills > 80% of the view, in when it stayed < 30% for 2 s), eased and rate-limited;
    - the target box never leaves the inner 88% of the view; a push moves the filter state with it (no bounce);
    - lost: glides along the predicted path / to a stop, widening slowly; re-acquired: moves there only after the
      track is confirmed for 4 frames (12 if far from the view), with a short ease.
    """
    CONFIRM, CONFIRM_FAR = 4, 12
    OUT_AT, IN_AT = 0.80, 0.30          # occupancy (target half-extent / view half) that triggers a zoom
    MARGIN = 0.50                       # nominal occupancy: view side = 2x the target extent
    MIN_HALF = 80.0                     # never magnify more than ~2x
    EDGE = 0.88                         # containment: target box inside this share of the half view
    PATCH = 96                          # correlation patch resolution

    def __init__(self, fps=30.0):
        self.fps = float(fps)
        f = 30.0 / self.fps
        self.kappa_ok = 1.0 - (1.0 - 0.08) ** f          # drift correction towards the box (correlation ok)
        self.kappa_bad = 1.0 - (1.0 - 0.35) ** f         # correlation unreliable: follow the box more
        self.kappa_fast = 1.0 - (1.0 - 0.30) ** f        # target far off the centre: re-centre quickly
        self.ease_k = float(np.exp(-1.0 / (0.12 * self.fps)))
        w = 1.0 / (0.15 * self.fps)
        self.k, self.d = w * w, 2.0 * w                  # spring, only for the lost-mode glide
        self._win = cv2.createHanningWindow((self.PATCH, self.PATCH), cv2.CV_32F)
        self.reset()

    def reset(self):
        self.c = self.v = None
        self.p = self.pv = None         # target position estimate (screen) and its per-frame motion
        self.ease = np.zeros(2)
        self.half = self.goal = None
        self.mode, self.lost, self.pending = None, 0, 0
        self.hist = []
        self.over = 0
        self.last_half = None
        self._patch = None              # (image, centre, side) of the previous frame's target patch

    def camera(self, shift):            # global camera motion is not used: the target patch is what counts
        return

    def stabilise(self, gray_frame):     # superseded (done inside update)
        return

    _target = staticmethod(InsetViewV1._target)

    def _cut(self, gray, c, side):
        h, w = gray.shape[:2]
        side = int(max(16, min(side, h, w)))
        x0 = int(np.clip(c[0] - side / 2, 0, w - side))
        y0 = int(np.clip(c[1] - side / 2, 0, h - side))
        g = gray[y0:y0 + side, x0:x0 + side]
        return cv2.resize(g, (self.PATCH, self.PATCH), interpolation=cv2.INTER_AREA).astype(np.float32), \
            np.array([x0 + side / 2.0, y0 + side / 2.0]), side

    def _zoom(self, ext):
        """Keep the target at a steady size in the view (nominal: extent = MARGIN x view half).

        Growing (the camera zooms in / the rocket comes closer) is followed quickly: a robust recent size (75th
        percentile of the last 0.3 s, so one-frame length outliers do not count) beyond 1.2x the held size sets a
        new goal, and when the box is about to fill the view the goal jumps at once; the ease is fast (~0.15 s,
        up to 15 %/frame). Shrinking is followed slowly and only when it lasts (90th percentile of the last 1 s
        below 70 % of the held size; ~0.6 s ease, at most 3 %/frame), so the zoom does not pump on noisy sizes."""
        self.hist.append(ext)
        self.hist = self.hist[-int(2 * self.fps):]
        f = 30.0 / self.fps
        held = self.goal * self.MARGIN                        # target extent the current goal is framed for
        short = self.hist[-max(3, int(0.3 * self.fps)):]
        s_now = float(np.percentile(short, 75))
        grow = False
        if s_now > 1.2 * held:
            self.goal, grow = s_now / self.MARGIN, True
        if ext > 0.9 * self.half:                             # about to overflow the view: make room now
            self.goal, grow = max(self.goal, ext / self.MARGIN), True
        long = self.hist[-max(3, int(1.0 * self.fps)):]
        if not grow and len(long) >= int(1.0 * self.fps) and float(np.percentile(long, 90)) < 0.7 * held:
            self.goal = max(self.MIN_HALF, float(np.percentile(long, 90)) / self.MARGIN)
        r = float(np.log(self.goal / self.half))
        if abs(r) < 0.01:
            self.half = self.goal
            return
        if r > 0:
            step = min(r * (1.0 - np.exp(-1.0 / (0.15 * self.fps))), 0.15 * f)
        else:
            step = max(r * (1.0 - np.exp(-1.0 / (0.6 * self.fps))), -0.03 * f)
        self.half *= float(np.exp(step))

    def _contain(self, lo, hi):
        m = self.EDGE * self.half
        d = np.zeros(2)
        for k in range(2):
            if hi[k] - lo[k] >= 2 * m:
                d[k] = (lo[k] + hi[k]) / 2.0 - self.c[k]
            elif hi[k] > self.c[k] + m:
                d[k] = hi[k] - m - self.c[k]
            elif lo[k] < self.c[k] - m:
                d[k] = lo[k] + m - self.c[k]
        if np.any(d):
            self.c = self.c + d
            self.p = self.p + d                               # the estimate moves with the view: no bounce back

    def _start(self, tc, ext):
        self.p, self.pv = tc.copy(), np.zeros(2)
        self.c, self.v = tc.copy(), np.zeros(2)
        self.half = self.goal = max(self.MIN_HALF, ext / self.MARGIN)
        self.mode, self.hist, self.ease = "track", [ext], np.zeros(2)
        self._patch = None

    def update(self, st: TrackState, gray=None):
        tracked = st.axis is not None
        if tracked:
            tc, ext, lo, hi = self._target(st)
            tc = np.asarray(tc, np.float64)
        if self.c is None:
            if not tracked:
                return None
            self._start(tc, ext)
            if gray is not None:
                self._patch = self._cut(gray, self.p, 2.5 * ext)
            return self.c, self.half
        if tracked and self.mode == "lost":
            self.pending += 1
            far = float(np.linalg.norm(tc - self.c)) > 1.5 * self.half
            if self.pending < (self.CONFIRM_FAR if far else self.CONFIRM):
                tracked = False
            else:                                             # re-found: glide over from where the view is
                old = self.c.copy()
                self.mode, self.pending, self.lost = "track", 0, 0
                self.p, self.pv = tc.copy(), np.zeros(2)
                self.ease = old - tc
                self.hist = [ext]
                self.goal = max(self.goal, ext / self.MARGIN)
                self._patch = None
        if tracked:
            self.mode, self.lost = "track", 0
            self.last_half = self.half
            # relative motion of the target's pixels since the previous frame
            ok, dmov = False, self.pv
            if gray is not None and self._patch is not None:
                prev, pc, side = self._patch
                cur = self._cut(gray, pc, side)[0]
                (dx, dy), resp = cv2.phaseCorrelate(prev, cur, self._win)
                dm = np.array([dx, dy]) * (side / float(self.PATCH))
                if resp > 0.1 and float(np.linalg.norm(dm)) < 0.3 * side:
                    ok, dmov = True, dm
            pp = self.p + dmov
            r = tc - pp
            if float(np.linalg.norm(r)) > 0.6 * self.half:    # the box jumped (re-sized / other end): re-centre
                self.ease = self.ease + (pp - tc)
                pn = tc.copy()
            else:
                # small offsets (box jitter) are corrected slowly; a persistent offset (the patch drifted with a
                # textured background, a fast camera move) is pulled back to the centre quickly
                k0 = self.kappa_ok if ok else self.kappa_bad
                e = float(np.linalg.norm(r)) / self.half
                k = k0 + (self.kappa_fast - k0) * float(np.clip((e - 0.10) / 0.20, 0.0, 1.0))
                pn = pp + max(k0, k) * r
            self.pv = 0.7 * self.pv + 0.3 * (pn - self.p)
            self.p = pn
            self.ease = self.ease * self.ease_k
            c_new = self.p + self.ease
            self.v = c_new - self.c
            self.c = c_new
            self._zoom(ext)
            self._contain(lo, hi)
            if gray is not None:
                self._patch = self._cut(gray, self.p, max(2.5 * ext, 40.0))
            return self.c, self.half
        # lost (or not yet confirmed): glide on screen along the prediction, widen slowly; else to a stop
        self._patch = None
        if self.mode != "lost":
            self.mode, self.pending = "lost", 0
        self.lost += 1
        if self.lost > 8 * self.fps:
            self.reset()
            return None
        base = self.last_half or self.half
        self.goal = base * (1.0 + 0.6 * min(1.0, self.lost / (1.5 * self.fps)))
        if st.status == "SEARCH" and st.pred is not None:
            aim = np.asarray(st.pred[0], np.float64)
            a = self.k * (aim - self.c) - self.d * self.v
            self.v = self.v + a
            sp = float(np.linalg.norm(self.v))
            vmax = 0.1 * self.half + 2.0
            if sp > vmax:
                self.v *= vmax / sp
        else:
            self.v = self.v * 0.85
        self.c = self.c + self.v
        self.p, self.pv = self.c.copy(), np.zeros(2)
        r = float(np.log(self.goal / self.half))
        self.half *= float(np.exp(np.clip(r / (0.6 * self.fps / 3.0), -0.02, 0.02)))
        return self.c, self.half

def _inset(frame, st: TrackState, size, view=None, gray=None):
    """Crop around the target, apply CLAHE on luminance, upscale; returns None if no target."""
    if st.axis is None and (view is None or view.c is None):
        return None
    if view is not None:
        cv = view.update(st, gray) if isinstance(view, InsetView) else view.update(st)
        if cv is None:
            return None
        if gray is not None:
            view.stabilise(gray)
        c, half = view.c, view.half
    else:
        c = st.axis.center
        half = max(24.0, 0.75 * st.axis.length, 2.5 * st.axis.width)
    h, w = frame.shape[:2]
    if isinstance(view, InsetView):
        # the virtual camera may look past the frame border (filled dark): a rocket at the edge of the picture
        # stays centred in the inset instead of bumping against the inset's edge as the shot shakes
        side = int(min(2 * half, max(h, w)))
        if side < 8:
            return None
        x0, y0 = int(round(c[0] - side / 2)), int(round(c[1] - side / 2))
        x1, y1 = x0 + side, y0 + side
        sx0, sy0, sx1, sy1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
        enh = np.full((side, side, 3), 24, np.uint8)
        if sx1 - sx0 >= 2 and sy1 - sy0 >= 2:
            lab = cv2.cvtColor(frame[sy0:sy1, sx0:sx1], cv2.COLOR_BGR2LAB)
            lab[..., 0] = _clahe.apply(lab[..., 0])
            enh[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    else:
        side = int(min(2 * half, h, w))
        # a fixed-size window slid inside the frame (clipping it at the border would change the zoom)
        x0 = int(np.clip(c[0] - side / 2, 0, w - side))
        y0 = int(np.clip(c[1] - side / 2, 0, h - side))
        x1, y1 = x0 + side, y0 + side
        if side < 8:
            return None
        crop = frame[y0:y1, x0:x1]
        lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
        lab[..., 0] = _clahe.apply(lab[..., 0])
        enh = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    s = size / max(enh.shape[:2])
    enh = cv2.resize(enh, (max(1, int(enh.shape[1] * s)), max(1, int(enh.shape[0] * s))), interpolation=cv2.INTER_LINEAR)
    if st.axis is not None and (view is None or view.mode == "track"):
        col = GREEN if st.status == "LOCKED" else (YELLOW if st.status == "PLUME" else ORANGE)
        n = ((st.axis.nose - [x0, y0]) * s).astype(int)
        t = ((st.axis.tail - [x0, y0]) * s).astype(int)
        cv2.line(enh, tuple(t), tuple(n), col, 1, cv2.LINE_AA)
        cv2.circle(enh, tuple(n), 3, RED, -1, cv2.LINE_AA)
    return enh


DEBUG_OVERLAYS = False   # trail of past centres + glare circle: useful when debugging, visual noise in a demo


def draw(frame, st: TrackState, ex: Exposure, timings: dict, fps: float, frame_idx: int, show_inset=True, view=None):
    out = frame
    h, w = out.shape[:2]
    # the lock-on inset is cut from the clean frame, before any overlay is drawn on it
    ins = None
    if show_inset:
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if view is not None else None
        ins = _inset(frame, st, int(min(h, w) * 0.32), view, g)
    lw = max(1, round(w / 900))
    fs = max(0.33, w / 2400)

    if DEBUG_OVERLAYS and ex.hot_center is not None and ex.hot_radius > 0:
        cv2.circle(out, tuple(int(v) for v in ex.hot_center), int(ex.hot_radius * 1.3), GREY, 1, cv2.LINE_AA)

    if DEBUG_OVERLAYS and len(st.trail) > 1:
        pts = np.array(st.trail, np.int32)
        cv2.polylines(out, [pts], False, CYAN, lw, cv2.LINE_AA)

    if st.status == "SEARCH" and st.pred is not None:
        # lost, but the trajectory prior says where it should be: show the search corridor (2 sigma)
        c, cov = st.pred
        ev, evec = np.linalg.eigh(cov)
        ax_len = (int(2 * np.sqrt(max(ev[1], 1))), int(2 * np.sqrt(max(ev[0], 1))))
        ang = float(np.degrees(np.arctan2(evec[1, 1], evec[0, 1])))
        if max(ax_len) < 0.6 * max(h, w):
            for a0 in range(0, 360, 30):
                cv2.ellipse(out, (int(c[0]), int(c[1])), ax_len, ang, a0, a0 + 15, ORANGE, lw, cv2.LINE_AA)
            _txt(out, "searching predicted path", (int(c[0] - ax_len[0]), int(max(18, c[1] - ax_len[0] - 6))), fs, ORANGE, 1)

    if st.axis is not None:
        col = GREEN if st.status == "LOCKED" else (YELLOW if st.status == "PLUME" else ORANGE)
        if st.det is not None and st.det.poly is not None and len(st.det.poly) >= 3:
            cv2.polylines(out, [st.det.poly.astype(np.int32)], True, CYAN, lw, cv2.LINE_AA)
        obb = st.axis.obb.astype(np.int32)
        if st.status == "COAST":   # dashed look for predicted boxes
            for k in range(4):
                p, q = obb[k], obb[(k + 1) % 4]
                for a in np.linspace(0, 1, 9)[::2]:
                    b = min(1, a + 1 / 8)
                    cv2.line(out, tuple((p + (q - p) * a).astype(int)), tuple((p + (q - p) * b).astype(int)), col, lw + 1, cv2.LINE_AA)
        else:
            cv2.polylines(out, [obb], True, col, lw + 1, cv2.LINE_AA)
        n, t = st.axis.nose.astype(int), st.axis.tail.astype(int)
        ext = (st.axis.nose - st.axis.tail) / (st.axis.length + 1e-6)
        cv2.line(out, tuple((st.axis.tail - ext * 0.15 * st.axis.length).astype(int)),
                 tuple((st.axis.nose + ext * 0.15 * st.axis.length).astype(int)), col, lw, cv2.LINE_AA)
        cv2.circle(out, tuple(n), max(3, 2 * lw), RED, -1, cv2.LINE_AA)
        if st.status == "PLUME" and st.det is not None:     # the flame used as evidence
            fn, ft = st.det.axis.nose.astype(int), st.det.axis.tail.astype(int)
            cv2.line(out, tuple(ft), tuple(fn), YELLOW, 1, cv2.LINE_AA)
        label = (("ROCKET inferred from exhaust (learned)" if st.axis.source == "relation" else
                  "ROCKET (estimated from exhaust)" if st.axis.source == "plume-inferred"
                  else "ROCKET ahead of exhaust (body not visible)") + f"  tilt {st.axis.angle_deg:+.0f}deg" if st.status == "PLUME"
                 else f"ROCKET {st.status} {st.score:.2f}  tilt {st.axis.angle_deg:+.0f}deg")
        if st.axis.source == "lockon":
            label += "  (lock-on)"
        if st.status == "COAST":
            in_glare = ex.hot_center is not None and \
                np.linalg.norm(st.axis.center - np.array(ex.hot_center)) < 2.0 * ex.hot_radius + 0.5 * st.axis.length
            how = "plume-guided" if st.axis.source.startswith("plume") else \
                ("predicted path" if st.axis.source == "prior" else "predicted")
            label += f"  ({how}{', in glare' if in_glare else ''}, {st.miss} fr)"
        x0, y0 = obb[:, 0].min(), obb[:, 1].min()
        _txt(out, label, (int(max(5, x0)), int(max(18, y0 - 8))), fs, col, 1)

    # HUD
    det_ms = timings.get("detect", 0)
    lines = [f"FPS {fps:5.1f}   frame {frame_idx}",
             f"detect {det_ms:4.1f} ms   post {timings.get('post', 0):4.1f} ms   total {timings.get('total', 0):4.1f} ms",
             f"scene {ex.name}   mean {ex.mean:3.0f}   clipped {100 * ex.sat_frac:4.1f}%   glint {ex.glint:4.0f}",
             f"track {st.status}" + (f"   len {st.axis.length:4.0f}px" if st.axis is not None else "")]
    y = int(22 * fs / 0.45)
    ph = int(20 * fs / 0.45) * len(lines) + int(10 * fs / 0.45)
    pw = min(w, 20 + max(cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)[0][0] for s in lines))
    panel = out[0:ph, 0:pw]
    np.right_shift(panel, 1, out=panel)          # darken HUD background (integer op, ~0.1 ms)
    for s in lines:
        _txt(out, s, (10, y), fs, WHITE, 1)
        y += int(20 * fs / 0.45)

    if show_inset:
        if ins is not None:
            ih, iw = ins.shape[:2]
            x0, y0 = w - iw - 10, 10
            out[y0:y0 + ih, x0:x0 + iw] = ins
            searching = view is not None and view.mode == "lost"
            cv2.rectangle(out, (x0 - 1, y0 - 1), (x0 + iw, y0 + ih),
                          ORANGE if searching or st.status != "LOCKED" else GREEN, 1)
            _txt(out, "SEARCHING ALONG PREDICTED PATH" if searching else "LOCK-ON (local contrast)",
                 (x0, y0 + ih + int(16 * fs / 0.45)), fs * 0.85, ORANGE if searching else WHITE, 1)
    return out
