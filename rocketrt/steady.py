"""Two questions about the camera, from the picture alone (client 2026-12-24): how much does the rocket shake in the picture
(ShakeMeter), and is a shot with the rocket back in view after the camera turned over the top (TargetGate)?

    m = ShakeMeter()
    m.update(img, box, t)           # every frame; box None when there is none -> shake in % of the picture height, or None

rocketrt.shot.ChannelShot runs both. No trajectory, no camera angles, no time windows needed."""
from collections import deque

import cv2
import numpy as np


def _grey(img, ky, kx):
    """every ky-th row and kx-th column of the green channel (the same in RGB and BGR): far cheaper than shrinking the colour picture"""
    return np.ascontiguousarray(img[::ky, ::kx, 1] if img.ndim == 3 else img[::ky, ::kx])


def _mid(b):
    """centre and long side of a box"""
    return np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]), float(max(b[2] - b[0], b[3] - b[1]))


class ShakeMeter:
    """How far the rocket jumps to and fro in the picture: root mean square distance from its own smooth path over the last
    WIN_S seconds, in % of the picture height (0.1 = about one pixel at 1080 lines). Climbing through the picture, a steady
    pan and a slow drift are smooth and do not count. The body's pixels are aligned from frame to frame, the box only says
    where to look: a detector's box jumps by itself. Best with every frame; 6 a second still give the same figure within 15 % for
    four clips out of five. Repeated frames are left out. One object per camera."""
    WIN_S, MIN_S, GAP_S, DEG = 2.0, 1.0, 0.25, 3
    STEP_S = 0.028                              # 25-30 looks a second are enough; of a 50 or 60 per second camera every second frame is measured
    EASE_S = 0.7                                # the figure follows with this delay (large swings make it jump otherwise)
    JUMP = 0.25                                 # a step of more than this part of the picture height is another shot, not a shake
    SIDE = 96                                   # the piece around the body is measured at SIDE x SIDE

    def __init__(self):
        self.win = cv2.createHanningWindow((self.SIDE, self.SIDE), cv2.CV_32F)
        self.reset()

    def reset(self):
        self.path, self.piece, self.pos, self.value, self.t_box, self.mid = deque(), None, np.zeros(2), None, None, None

    def _cut(self, img, rect):
        x0, y0, x1, y1 = rect
        ky, kx = max(1, (y1 - y0) // (2 * self.SIDE)), max(1, (x1 - x0) // (2 * self.SIDE))
        return cv2.resize(_grey(img[y0:y1, x0:x1], ky, kx), (self.SIDE, self.SIDE), interpolation=cv2.INTER_AREA).astype(np.float32)

    @staticmethod
    def _rect(shape, box):
        """the body with some sky around it, inside the picture"""
        h, w = shape[:2]
        x0, y0, x1, y1 = box
        long = max(x1 - x0, y1 - y0)
        hw, hh = max(0.7 * (x1 - x0), 0.25 * long) + 4, max(0.6 * (y1 - y0), 0.25 * long) + 4
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        r = int(max(0, cx - hw)), int(max(0, cy - hh)), int(min(w, cx + hw)), int(min(h, cy + hh))
        return r if r[2] - r[0] >= 16 and r[3] - r[1] >= 16 else None

    def _align(self, a, b):
        """shift of b against a in piece pixels: coarse by phase correlation, then least squares on the brightness edges (the
        body's outline decides, not the noise of the sky); None when they do not fit"""
        n = self.SIDE
        (dx, dy), r = cv2.phaseCorrelate(a, b, self.win)
        d0 = np.array([dx, dy]) if r > 0.05 and max(abs(dx), abs(dy)) < 0.35 * n else np.zeros(2)
        gx, gy = cv2.Sobel(a, cv2.CV_32F, 1, 0, scale=0.125), cv2.Sobel(a, cv2.CV_32F, 0, 1, scale=0.125)
        w = self.win
        A = np.array([[float((w * gx * gx).sum()), float((w * gx * gy).sum())], [0, float((w * gy * gy).sum())]])
        A[1, 0] = A[0, 1]
        A += np.eye(2) * 1e-3 * (np.trace(A) + 1e-3)
        best = None
        for d in ((d0, np.zeros(2)) if np.abs(d0).max() > 2 else (d0,)):
            d = d.copy()
            for _ in range(6):
                c = cv2.warpAffine(b, np.float32([[1, 0, d[0]], [0, 1, d[1]]]), (n, n), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
                e = c - a
                e -= float((w * e).sum() / w.sum())                             # the exposure may change
                s = -np.linalg.solve(A, [float((w * gx * e).sum()), float((w * gy * e).sum())])
                d += np.clip(s, -3, 3)
                if np.abs(s).max() < 0.01:
                    break
            q = float((w * e * e).sum())
            if best is None or q < best[0]:
                best = q, d
        q, d = best
        z = a - float((w * a).sum() / w.sum())
        return d if np.abs(d).max() < 0.4 * n and q < 0.5 * float((w * z * z).sum()) + 1e-3 else None

    def update(self, img, box, t):
        """shake in % of the picture height, or None (no box, or less than MIN_S of path)"""
        if self.path and 0 <= t - self.path[-1][0] < self.STEP_S:
            return self.value
        rect = self._rect(img.shape, box) if box is not None else None
        if self.path and (t - self.path[-1][0] > self.GAP_S or t - self.t_box > self.GAP_S):
            self.reset()
        if rect is not None:
            self.t_box = t
        if self.piece is None:
            if rect is not None:
                self._start(img, rect, t)
                self.mid = _mid(box)
            return self.value
        r, a = self.piece
        b = self._cut(img, r)
        if float(np.abs(b - a).max()) < 1.0:                                    # the same frame again (25 shown as 50 per second)
            return self.value
        d = self._align(a, b)
        if d is not None:
            step = d * [(r[2] - r[0]) / self.SIDE, (r[3] - r[1]) / self.SIDE]
        else:                                                                   # smeared or thrown out of the piece by a violent shake: the box is
            step = self._box_step(box, img.shape[0])                            # good enough then (its own jitter is far smaller)
            if step is None:                                                    # leave this frame out; after GAP_S of them it is another shot, or
                return self.value                                               # the body is hidden, and the path starts again
        if box is not None:
            self.mid = _mid(box)
        self.pos = self.pos + step
        self.path.append((t, *self.pos))
        while t - self.path[0][0] > self.WIN_S:
            self.path.popleft()
        self.piece = (r, b) if rect is None or self._near(r, rect) else (rect, self._cut(img, rect))
        p = np.array(self.path)
        if t - p[0, 0] >= self.MIN_S and len(p) >= 10:
            V = np.vander((p[:, 0] - p[0, 0]) / (t - p[0, 0]) * 2 - 1, self.DEG + 1)
            q = p[:, 1:] - V @ np.linalg.lstsq(V, p[:, 1:], rcond=None)[0]
            v = float(np.sqrt((q ** 2).sum(axis=1).mean()) / img.shape[0] * 100)
            self.value = v if self.value is None else self.value + (v - self.value) * (1 - np.exp(-(t - self.t_val) / self.EASE_S))
            self.value, self.t_val = float(self.value), t
        return self.value

    def _box_step(self, box, h):
        """how far the box has moved since the picture before, or None when it cannot be the same body"""
        if box is None or self.mid is None:
            return None
        c, b = _mid(box), self.mid
        return c[0] - b[0] if np.hypot(*(c[0] - b[0])) < self.JUMP * h and 0.7 < c[1] / b[1] < 1.4 else None

    def _start(self, img, rect, t):
        self.piece, self.t_box = (rect, self._cut(img, rect)), t
        self.path.append((t, *self.pos))

    @staticmethod
    def _near(r, q):
        """does the old piece still hold the body? (then it need not be cut out twice)"""
        w, h = r[2] - r[0], r[3] - r[1]
        return max(abs(r[0] - q[0]), abs(r[2] - q[2])) < 0.12 * w and max(abs(r[1] - q[1]), abs(r[3] - q[3])) < 0.12 * h


WHY_ZH = {"ok": "", "no_target": "没有目标", "turning": "镜头转动中", "cloud": "目标进云", "confirming": "目标刚出现，确认中", "small": "目标太小"}


class TargetGate:
    """May this camera be picked right now, as far as the target goes? A PTZ camera that follows a rocket over the top has to
    turn round and films empty sky for some seconds (过顶): not ready from the moment the target is gone, ready again once
    it is back and stays. So the pause is as long as the turn, no fixed window is needed, and it works when nobody
    announced the turn.
    - gone: no usable box for LOST_S (a detector drops single frames)
    - back: usable boxes for CONFIRM_S in at least SHARE of the frames, on one thing that moves smoothly and slower than MAX_SPEED
      picture heights per second. A cloud edge or the sun taken for a rocket while the camera turns sweeps through the picture.
      After a gap shorter than SHORT_S, at about the same place, BRIEF_S is enough.
    One object per camera; call it for every frame."""
    LOST_S, CONFIRM_S, SHORT_S, BRIEF_S, SHARE, MAX_SPEED = 0.25, 0.6, 1.0, 0.12, 0.7, 1.0
    PAN, W, H = 60.0, 128, 72                   # % of the picture width per second that counts as turning; size of the motion picture

    def __init__(self):
        self.win = cv2.createHanningWindow((self.W, self.H), cv2.CV_32F)
        self.reset()

    def reset(self):
        self.ready, self.why, self.since = False, "no_target", None         # since: when the present pause began (s)
        self.t_seen = self.last = None                                       # last usable box while ready
        self.run = deque()                                                   # (t, centre, long side, has a box) since the box came back
        self.prev, self.t_prev, self.moves = None, None, deque(maxlen=8)

    def update(self, img, box, t, usable=None, cloud=False):
        """ready (bool). usable: False = box there but too small to be judged; cloud: a cloud warning is on"""
        h = img.shape[0]
        here = box is not None and usable is not False
        if self.since is None:
            self.since = t
        if self.ready:
            if here and self._same(_mid(box), self.last, t - self.t_seen, h):
                self.t_seen, self.last = t, _mid(box)
                self.prev = None
                return True
            if t - self.t_seen <= self.LOST_S:
                return True
            self.ready, self.since = False, self.t_seen
            self.run.clear()
            self.moves.clear()
        turning = self._turning(img, t)
        if here:
            c = _mid(box)
            if self.run:
                a = next(r for r in reversed(self.run) if r[2])
                if t - a[0] > self.LOST_S or not self._same(c, a[1:3], t - a[0], h):
                    self.run.clear()                                          # another thing
            self.run.append((t, c[0], c[1]))
        elif self.run:
            self.run.append((t, None, 0))
        if self.run and self._back(t, h):
            self.ready, self.why, self.since, self.t_seen, self.last, self.prev = True, "ok", t, t, _mid(box), None
            return True
        self.why = "confirming" if self.run and here else "cloud" if cloud else "turning" if turning else "small" if box is not None else "no_target"
        return False

    def _same(self, a, b, dt, h):
        """can the box have moved from b to a in dt seconds?"""
        return np.hypot(*(a[0] - b[0])) <= 0.15 * h + self.MAX_SPEED * h * dt and 0.4 < a[1] / b[1] < 2.5

    def _back(self, t, h):
        R = [r for r in self.run if r[2]]
        if len(R) < 3 or not self.run[-1][2] or len(R) < self.SHARE * len(self.run):
            return False
        T = t - self.run[0][0]
        if T >= self.BRIEF_S and self.last is not None and t - self.t_seen < self.SHORT_S + self.BRIEF_S and \
                np.hypot(*(R[-1][1] - self.last[0])) < 0.6 * self.last[1] and 0.6 < R[-1][2] / self.last[1] < 1.6:
            return True
        n = max(1, len(R) // 4)                                               # the way from the first to the last quarter
        way = np.hypot(*(np.mean([r[1] for r in R[-n:]], axis=0) - np.mean([r[1] for r in R[:n]], axis=0)))
        return T >= self.CONFIRM_S and way < self.MAX_SPEED * h * T

    def _turning(self, img, t):
        """does the whole picture race by? (a clear sky shows nothing: then the reason is just "no target")"""
        k = max(1, img.shape[1] // (3 * self.W))
        g = cv2.resize(_grey(img, k, k), (self.W, self.H), interpolation=cv2.INTER_AREA).astype(np.float32)
        if self.prev is not None and t > self.t_prev:
            (dx, dy), r = cv2.phaseCorrelate(self.prev, g, self.win)
            ch = float(np.abs(g - self.prev).mean())
            if ch > 0.05:                                                     # not the same frame again
                v = np.hypot(dx, dy) / self.W * 100 / (t - self.t_prev)
                self.moves.append((r >= 0.08 and v > self.PAN) or (r < 0.05 and ch > 4.0))
        self.prev, self.t_prev = g, t
        return len(self.moves) >= 4 and sum(self.moves) >= 0.6 * len(self.moves)
