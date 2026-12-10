"""Trajectory prior: where the rocket should be in the next seconds, with or without image evidence.

The tracker feeds real observations (locked body centres, and with lower weight positions inferred from the
flame). A weighted constant-acceleration fit over the last ~3 s gives position, velocity and acceleration on
screen; an exponential fit of the apparent length gives the size trend ("far = smaller and slower": a rocket
flying away shrinks on screen and its screen speed drops, which the acceleration term of the fit captures).

predict(dt) returns the expected centre, length and a 2x2 covariance that grows with dt, elongated along the
direction of motion (uncertainty is mostly along the path, little across it). The corridor is used to:
  - keep a predicted position while the rocket is hidden in cloud / fog / glare,
  - accept a faint flame or glow only if it lies where the rocket is expected,
  - re-acquire the body there quickly and reject look-alikes elsewhere (towers, lamps, glints).
"""
from collections import deque

import numpy as np


class TrajectoryPrior:
    def __init__(self, fps, history_s=3.0, tau_s=1.0):
        self.fps = float(fps)
        self.tau = tau_s
        self.hist = deque(maxlen=max(8, int(history_s * fps)))
        self._cache = None

    def reset(self):
        self.hist.clear()
        self._cache = None

    def add(self, frame, center, length, weight=1.0):
        self.hist.append((float(frame), float(center[0]), float(center[1]), max(float(length), 4.0), float(weight)))
        self._cache = None

    @property
    def last_frame(self):
        return self.hist[-1][0] if self.hist else None

    def ready(self, min_span_s=0.4):
        if len(self.hist) < 6:
            return False
        return (self.hist[-1][0] - self.hist[0][0]) / self.fps >= min_span_s

    def _fit(self):
        if self._cache is not None:
            return self._cache
        H = np.array(self.hist, np.float64)
        t0 = H[-1, 0]
        t = (H[:, 0] - t0) / self.fps                       # seconds, <= 0
        w = H[:, 4] * np.exp(t / self.tau)                  # recent observations count more
        L0 = float(np.exp(np.sum(w * np.log(H[:, 3])) / np.sum(w)))  # weighted geometric mean length
        A = np.stack([np.ones_like(t), t, 0.5 * t * t], 1)
        span = max(1e-3, -t.min())
        # ridge on the acceleration: needs a long, consistent history to bend the path
        lam = np.diag([0.0, 1e-6, 0.3 * np.sum(w) / max(span, 0.3) ** 2])
        AtW = A.T * w
        M = AtW @ A + lam
        px = np.linalg.solve(M, AtW @ H[:, 1])
        py = np.linalg.solve(M, AtW @ H[:, 2])
        res = np.sqrt(np.sum(w * ((A @ px - H[:, 1]) ** 2 + (A @ py - H[:, 2]) ** 2)) / np.sum(w))
        # size trend: log L linear in t
        B = np.stack([np.ones_like(t), t], 1)
        BtW = B.T * w
        pl = np.linalg.solve(BtW @ B + np.diag([0.0, 0.05 * np.sum(w)]), BtW @ np.log(H[:, 3]))
        k = float(np.clip(pl[1], -1.0, 1.0))                # relative size change per second
        p0 = np.array([px[0], py[0]])
        v = np.array([px[1], py[1]])                        # px / s
        a = np.array([px[2], py[2]])                        # px / s^2
        # physical sanity: on screen the path cannot bend faster than a few lengths per second squared
        amax = 3.0 * L0 + 0.5 * np.linalg.norm(v)
        na = np.linalg.norm(a)
        if na > amax:
            a *= amax / na
        self._cache = dict(t0=t0, p0=p0, v=v, a=a, L0=float(np.exp(pl[0])), k=k, res=float(res), Lm=L0)
        return self._cache

    def predict(self, frame, damped=False):
        """(centre, length, cov 2x2, velocity px/s) expected at `frame`; None if not enough history.

        damped=True for a TRACKING camera (the operator keeps the rocket in the picture): its screen velocity
        does not persist -- it decays (~0.6 s) and the rocket stays near where it was last seen, instead of
        being extrapolated off the screen. A static camera (pad shots) uses the physical constant-acceleration
        extrapolation."""
        if not self.ready():
            return None
        f = self._fit()
        dt = max(0.0, (frame - f["t0"]) / self.fps)
        dt_eff = min(dt, 4.0)
        v, a = f["v"], f["a"]
        if damped:
            tau = 0.6
            a = np.zeros(2)
            v_now = v * np.exp(-dt_eff / tau)
            c = f["p0"] + v * tau * (1.0 - np.exp(-dt_eff / tau))
            return self._finish(f, c, v_now, dt, dt_eff)
        # do not let the acceleration reverse the motion: a rocket that decelerates on screen (flying away,
        # camera catching up) stops there, it does not come back down; beyond the stopping time keep the position
        sp0 = float(np.linalg.norm(v))
        dt_a = dt_eff
        if sp0 > 1e-6:
            a_par = float(np.dot(a, v)) / sp0
            if a_par < 0:
                dt_a = min(dt_eff, sp0 / -a_par)
        disp = v * dt_a + 0.5 * a * dt_a ** 2
        c = f["p0"] + disp
        return self._finish(f, c, v + a * dt_a, dt, dt_eff)

    def _finish(self, f, c, vel, dt, dt_eff):
        L = float(np.clip(f["L0"] * np.exp(f["k"] * dt_eff), 0.3 * f["Lm"], 3.0 * f["Lm"]))
        sp = float(np.linalg.norm(vel))
        Ls = max(L, 10.0)
        # uncertainty grows linearly with the time since the last observation (camera operators re-frame,
        # the rocket accelerates): mostly along the path, less across it
        s_along = max(15.0, 0.3 * Ls, 2.0 * f["res"]) + 0.3 * sp * dt + 0.25 * Ls * dt
        s_cross = max(15.0, 0.3 * Ls, 2.0 * f["res"]) + 0.1 * sp * dt + 0.15 * Ls * dt
        if sp > 0.2 * Ls:                                   # moving on screen: corridor along the motion
            e = vel / sp
        else:                                               # (nearly) still on screen, e.g. a tracking camera
            e = np.array([0.0, -1.0])
            s_cross = s_along
        n = np.array([-e[1], e[0]])
        R = np.stack([e, n], 1)
        cov = R @ np.diag([s_along ** 2, s_cross ** 2]) @ R.T
        return c, L, cov, vel

    @staticmethod
    def mahal2(p, c, cov):
        d = np.asarray(p, np.float64) - c
        return float(d @ np.linalg.solve(cov, d))

    def corridor_box(self, frame, shape, k=3.0, min_side=160.0, max_side=1000.0, damped=False):
        """Axis-aligned box covering the k-sigma corridor at `frame` (x0, y0, x1, y1), or None."""
        pr = self.predict(frame, damped=damped)
        if pr is None:
            return None
        c, L, cov, _ = pr
        hx = float(np.clip(k * np.sqrt(cov[0, 0]) + L, min_side / 2, max_side / 2))
        hy = float(np.clip(k * np.sqrt(cov[1, 1]) + L, min_side / 2, max_side / 2))
        h, w = shape[:2]
        x0, x1 = int(max(0, c[0] - hx)), int(min(w, c[0] + hx))
        y0, y1 = int(max(0, c[1] - hy)), int(min(h, c[1] + hy))
        if x1 - x0 < 16 or y1 - y0 < 16:
            return None
        return x0, y0, x1, y1
