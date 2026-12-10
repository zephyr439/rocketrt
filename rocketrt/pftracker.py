"""Probabilistic rocket tracker: a particle filter over (centre, velocity, length, direction).

Replaces the rule-based state machine of rocketrt.tracker (same interface, so the pipeline, renderer and
evaluation do not change). Every cue says, with its own uncertainty, where the rocket could be:
  body detection      the body centre / length / direction
  exhaust detection   the rocket's TAIL sits at one end of the exhaust (which end: brightness + learned relation)
  learned relation    nozzle and nose positions inferred from the exhaust (rocketrt.relation)
  lock-on             the appearance tracker's position (body or exhaust template)
  colour-rule flame / faint glow: weak exhaust evidence
Each cue enters as a probabilistic data association term, L(p) = (1 - Pd) + Pd * sum_j g_j(p) / clutter_density,
so a missed detection and a clutter detection are both explained instead of being hard-accepted / rejected.
Several hypotheses live at once (two candidate glints, both possible flame directions); the next frames'
evidence removes the wrong ones. Motion model: a tracking camera keeps the rocket still on screen (velocity
decays ~0.6 s), a static camera sees it move (constant velocity). The reported state is the dominant mode.
"""
from collections import deque

import numpy as np

from .geometry import Axis, _obb
from .tracker import Det, TrackState  # noqa: F401  (shared with the rule-based tracker)

TWO_PI = 2.0 * np.pi


def _wrap(a):
    return (a + np.pi) % TWO_PI - np.pi


class _PriorShim:
    """What the pipeline asks the 'trajectory prior' for: the search corridor, here from the particle cloud."""

    def __init__(self, trk):
        self.trk = trk

    def corridor_box(self, frame, shape, k=3.0, min_side=160.0, max_side=1000.0, damped=False):
        t = self.trk
        if t.P is None:
            return None
        c, cov = t._mode_stats()[:2]
        L = float(np.exp(np.average(t.P[:, 4], weights=t.w)))
        hx = float(np.clip(k * np.sqrt(cov[0, 0]) + L, min_side / 2, max_side / 2))
        hy = float(np.clip(k * np.sqrt(cov[1, 1]) + L, min_side / 2, max_side / 2))
        h, w = shape[:2]
        x0, x1 = int(max(0, c[0] - hx)), int(min(w, c[0] + hx))
        y0, y1 = int(max(0, c[1] - hy)), int(min(h, c[1] + hy))
        if x1 - x0 < 16 or y1 - y0 < 16:
            return None
        return x0, y0, x1, y1


class ParticleTracker:
    def __init__(self, fps=30.0, frame_size=None, n=400, use_prior=True, **_):
        self.fps = float(fps)
        self.frame_size = frame_size
        self.n = n
        self.rng = np.random.default_rng(0)
        self.prior = _PriorShim(self)
        self.max_coast = int(1.5 * fps)
        self.sun = None
        self._lk = False
        self.reset_scene()

    # ----------------------------------------------------------------------------------------- state
    def reset_scene(self):
        self.frame = 0
        self.cam_act = 0.0
        self._tracking_n, self._tracking_latched = 0, False
        self.distractors = []
        self.lost = None
        self.cand, self.cand_n = None, 0
        self.flame_cands = []
        self.reset()

    def reset(self):
        self.P = None            # particles: cx, cy, vx, vy, log L, phi (direction of the nose), [N, 6]
        self.w = None
        self.conf = 0.0          # running evidence for the track (log-likelihood ratio, EMA)
        self.miss = 0            # frames since the last associated measurement
        self.mode = "body"       # "body" | "plume": what was associated last
        self.width = 6.0
        self.hits = 0
        self.score = 0.0
        self._last_det = None
        self._anchor = None
        self._body_frame = -10 ** 9   # frame of the last body association (exit-from-frame rule)
        self._len_hist = deque(maxlen=7)     # recent measured body lengths (outlier gate, as in the rule tracker)
        self._est = None         # cached (c, v, L, u)
        self._rel_q = None       # (centre, extent) of the exhaust to ask the relation model about
        self.trail = deque(maxlen=20)

    # -------------------------------------------------------------------- pipeline-facing properties
    @property
    def x(self):
        if self.P is None:
            return None
        c, v, L, u = self._estimate()
        return np.array([c[0], c[1], v[0], v[1]])

    @property
    def length(self):
        return 0.0 if self.P is None else self._estimate()[2]

    @property
    def u(self):
        return None if self.P is None else self._estimate()[3]

    def rel_query(self):
        return self._rel_q

    def _axis(self, source):
        c, v, L, u = self._estimate()
        W = max(3.0, self.width)
        return Axis(nose=c + u * L / 2, tail=c - u * L / 2, width=W, obb=_obb(c, u, L / 2, W / 2), source=source)

    def corridor(self):
        if self.P is None or (self.miss == 0 and self.mode == "body"):
            return None
        c, cov = self._mode_stats()[:2]
        return c, cov

    def apply_shift(self, shift):
        sh = 0.0 if shift is None else float(np.linalg.norm(shift))
        self.cam_act = 0.95 * self.cam_act + 0.05 * sh
        if shift is None or not np.any(shift):
            return
        for m in self.distractors:
            m["c"] = m["c"] + shift
        if self.lost is not None:
            self.lost["cam"] += sh

    def _tracking_now(self):
        if self.P is None:
            return False
        v = float(np.linalg.norm(self._estimate()[1]))
        return self.cam_act > 1.5 and v < 0.5 * self.cam_act + 1.0

    def tracking_shot(self):
        return self._tracking_latched or self._tracking_now()

    # ------------------------------------------------------------------------------- estimation
    def _mode_stats(self):
        """Weighted mean / covariance of the dominant mode (particles near the best-weighted region)."""
        P, w = self.P, self.w
        i = int(np.argmax(w))
        L = np.exp(P[:, 4])
        Lm = float(np.exp(np.average(P[:, 4], weights=w)))
        c0 = P[i, :2]
        for _ in range(3):                                  # mean shift towards the densest mode
            d = np.linalg.norm(P[:, :2] - c0, axis=1)
            sel = d < max(30.0, 1.5 * Lm)
            if w[sel].sum() <= 0:
                break
            c0 = np.average(P[sel, :2], axis=0, weights=w[sel])
        d = np.linalg.norm(P[:, :2] - c0, axis=1)
        sel = d < max(30.0, 1.5 * Lm)
        ws = w * sel
        if ws.sum() <= 0:
            ws = w
        c = np.average(P[:, :2], axis=0, weights=ws)
        dd = P[:, :2] - c
        cov = (dd * ws[:, None]).T @ dd / ws.sum() + np.eye(2) * 4.0
        return c, cov, ws / ws.sum(), float(ws.sum() / max(w.sum(), 1e-12))

    def _estimate(self):
        if self._est is not None:
            return self._est
        c, cov, ws, frac = self._mode_stats()
        P = self.P
        v = np.average(P[:, 2:4], axis=0, weights=ws)
        L = float(np.exp(np.average(P[:, 4], weights=ws)))
        cs, sn = np.average(np.cos(P[:, 5]), weights=ws), np.average(np.sin(P[:, 5]), weights=ws)
        nrm = np.hypot(cs, sn)
        u = np.array([cs, sn]) / nrm if nrm > 1e-6 else np.array([0.0, -1.0])
        self._est = (c, v, L, u)
        return self._est

    # --------------------------------------------------------------------------------- init / motion
    def _init_from(self, c, L, phi, both=False, v=None):
        n = self.n
        P = np.zeros((n, 6))
        P[:, 0:2] = c + self.rng.normal(0, 0.08 * L + 1.0, (n, 2))
        P[:, 2:4] = (0 if v is None else v) + self.rng.normal(0, 0.02 * L + 0.2, (n, 2))
        P[:, 4] = np.log(max(L, 6.0)) + self.rng.normal(0, 0.1, n)
        P[:, 5] = phi + self.rng.normal(0, 0.15, n)
        if both:                                            # direction unknown (exhaust only): both ways
            P[n // 2:, 5] += np.pi
        self.P, self.w = P, np.full(n, 1.0 / n)
        self.conf, self.miss, self.hits = 1.0, 0, 1
        self.lost = None
        self._est = None

    def _predict(self):
        P = self.P
        L = np.exp(P[:, 4])
        if self.tracking_shot():                            # the operator keeps it still on screen
            P[:, 2:4] *= np.exp(-1.0 / (0.6 * self.fps))
        P[:, 0:2] += P[:, 2:4]
        s = 0.03 * L + 0.7 + 0.01 * L * min(self.miss, 60)  # uncertainty grows while unobserved
        P[:, 0] += self.rng.normal(0, 1, len(P)) * s
        P[:, 1] += self.rng.normal(0, 1, len(P)) * s
        P[:, 2:4] += self.rng.normal(0, 1, (len(P), 2)) * (0.01 * L[:, None] + 0.1)
        P[:, 4] += self.rng.normal(0, 0.03, len(P))
        P[:, 5] = _wrap(P[:, 5] + self.rng.normal(0, 0.04, len(P)))
        self._est = None

    # -------------------------------------------------------------------------------- likelihoods
    @staticmethod
    def _gauss2(d2, s):
        return np.exp(-0.5 * d2 / (s * s)) / (TWO_PI * s * s)

    def _lik_body(self, d):
        P = self.P
        L = np.exp(P[:, 4])
        c = d.axis.center
        s = 0.15 * L + 3.0
        g = self._gauss2(np.sum((P[:, :2] - c) ** 2, 1), s)
        g *= np.exp(-0.5 * ((P[:, 4] - np.log(max(d.axis.length, 4.0))) / 0.3) ** 2)
        ud = (d.axis.nose - d.axis.tail) / (d.axis.length + 1e-6)
        dphi = _wrap(P[:, 5] - np.arctan2(ud[1], ud[0]))
        g *= np.exp(4.0 * (np.cos(2 * dphi) - 1.0)) * np.where(np.cos(dphi) > 0, 1.0, 0.35)
        return g

    def _lik_exhaust(self, e, rel=None, sigma_extra=0.0):
        """The particle's tail sits at the exhaust's nozzle end (either end, weighted by brightness), the
        particle points away from the exhaust and along its axis."""
        P = self.P
        L = np.exp(P[:, 4])
        u = np.stack([np.cos(P[:, 5]), np.sin(P[:, 5])], 1)
        tail = P[:, :2] - u * (L / 2)[:, None]
        Le = max(e.axis.length, 4.0)
        s = 0.3 * L + 0.1 * Le + 3.0 + sigma_extra
        pa = e.hconf / (e.hconf + 1.0)                      # axis.nose = the brighter end
        ec = e.axis.center
        ue = (e.axis.nose - e.axis.tail) / (Le + 1e-6)
        g = np.zeros(len(P))
        for h, ph in ((e.axis.nose, pa), (e.axis.tail, 1.0 - pa)):
            gh = self._gauss2(np.sum((tail - h) ** 2, 1), s)
            away = np.sum((ec - h)[None, :] * u, 1) < 0      # the exhaust body extends behind the tail
            gh *= np.where(away, 1.0, 0.15)
            g += ph * gh
        if e.elong >= 1.5:                                  # an elongated exhaust: the rocket is on its axis
            g *= 0.3 + 0.7 * np.abs(u @ ue) ** 4
        if rel is not None:
            nz, ns, sc = rel
            sr = 0.3 * L + 4.0
            gr = self._gauss2(np.sum((tail - nz) ** 2, 1), sr) * np.exp(
                -0.5 * np.sum((P[:, :2] + u * (L / 2)[:, None] - ns) ** 2, 1) / (0.5 * L + 6.0) ** 2)
            g = (1 - sc) * g + sc * gr * TWO_PI * (0.5 * L + 6.0) ** 2
        return g

    def _lik_point(self, c, kind, Le):
        P = self.P
        L = np.exp(P[:, 4])
        if kind == "body":
            return self._gauss2(np.sum((P[:, :2] - c) ** 2, 1), 0.2 * L + 3.0)
        u = np.stack([np.cos(P[:, 5]), np.sin(P[:, 5])], 1)
        tail = P[:, :2] - u * (L / 2)[:, None]
        return self._gauss2(np.sum((tail - c) ** 2, 1), 0.5 * Le + 0.2 * L + 4.0)

    # ---------------------------------------------------------------------------------- distractors
    def _note_distractors(self, bodies, matched):
        c0 = self._estimate()[0]
        L = max(self.length, 10.0)
        for d in bodies:
            if d is matched or d.score < 0.3:
                continue
            c = d.axis.center
            if np.linalg.norm(c - c0) < max(0.8 * L, 40.0):
                continue
            for m in self.distractors:
                if np.linalg.norm(c - m["c"]) < 0.5 * max(m["L"], d.axis.length, 30.0):
                    m["c"] = 0.8 * m["c"] + 0.2 * c
                    m["n"] += 1
                    m["last"] = self.frame
                    break
            else:
                self.distractors.append(dict(c=c.astype(np.float64).copy(), L=float(d.axis.length), n=1, last=self.frame))
        self.distractors = [m for m in self.distractors if self.frame - m["last"] < 20 * self.fps][-30:]

    def _is_distractor(self, d):
        c = d.axis.center
        return any(m["n"] >= 3 and np.linalg.norm(c - m["c"]) < 0.5 * max(m["L"], d.axis.length, 30.0)
                   for m in self.distractors)

    def _plausible_new(self, d):
        if self._is_distractor(d):
            return False
        lo = self.lost
        if lo is None:
            return True
        dist = float(np.linalg.norm(d.axis.center - lo["c"]))
        side = min(self.frame_size) if self.frame_size is not None else 1000.0
        if lo.get("tracking"):
            return dist <= max(0.2 * side, 2.0 * lo["L"]) + 0.015 * side * lo["t"] / self.fps
        if lo["cam"] > 0.5 * max(lo["L"], 40.0):
            return True
        return dist <= max(60.0, 1.5 * lo["L"]) + 0.25 * lo["L"] * lo["t"]

    # ------------------------------------------------------------------------------------- the step
    def step(self, dets, flames=None, lock=None, rel=None):
        self.frame += 1
        self._est = None
        plumes = [d for d in dets if d.kind == "plume"] + list(flames or [])
        bodies = [d for d in dets if d.kind != "plume"]
        if self.lost is not None:
            self.lost["t"] += 1
            if self.lost["t"] > (10 if self.lost.get("tracking") else 3) * self.fps:
                self.lost = None
        if self.P is None:
            return self._search(bodies, plumes)

        self._predict()
        self._inject(bodies, rel)
        W, H = self.frame_size if self.frame_size is not None else (1920, 1080)
        lam = 1.0 / (W * H)                                 # clutter density
        Lp = np.ones(len(self.P))
        resp = []                                           # (kind, det, expected responsibility)
        c_est = self._estimate()[0]
        Lm = max(self.length, 10.0)
        gate = 6.0 * Lm + 120.0

        groups = {}                                         # group -> (constant miss/clutter term, [r_j])

        def assoc(kind, det, g, pd):
            r = pd * g / lam
            resp.append((kind, det, r))
            return r

        # bodies (a rocket gives at most one: PDA over the candidates)
        terms = []
        for d in bodies:
            if np.linalg.norm(d.axis.center - c_est) > gate or self._is_distractor(d):
                continue
            pd = float(np.clip(d.score, 0.05, 0.95)) * 0.9
            terms.append(assoc("body", d, self._lik_body(d), pd))
        if terms:
            groups["body"] = (0.1, terms)
            Lp *= 0.1 + np.sum(terms, 0)
        # exhausts: learned (strong), colour rules / glows (weak)
        terms = []
        rel_used = rel if rel is not None and rel[2] >= 0.3 else None
        best_e, best_s = None, -1.0
        for e in plumes:
            if np.linalg.norm(e.axis.center - c_est) > gate + 2 * max(e.axis.length, 10.0):
                continue
            model = e.src == "model"
            pd = (0.8 if model else 0.3) * float(np.clip(e.score / (0.6 if model else 0.4), 0.1, 1.0))
            near_rel = rel_used is not None and np.linalg.norm(rel_used[0] - e.axis.center) < 1.2 * max(e.axis.length, 20.0)
            g = self._lik_exhaust(e, rel_used if near_rel else None, sigma_extra=0.0 if model else 0.2 * Lm)
            terms.append(assoc("exhaust", e, g, pd))
            if model and e.score > best_s:
                best_e, best_s = e, e.score
        if terms:
            groups["exhaust"] = (0.3, terms)
            Lp *= 0.3 + np.sum(terms, 0)
        # lock-on
        self._lk = False
        if lock is not None:
            c, sc, kind, alone = lock
            if alone <= (3 if kind == "body" else 10) * self.fps and np.linalg.norm(np.asarray(c) - c_est) < gate:
                g = self._lik_point(np.asarray(c, float), kind, max(Lm, 10.0))
                r = assoc("lock", None, g, 0.5 * sc)
                groups["lock"] = (0.5, [r])
                Lp *= 0.5 + r
                self._lk = True

        # weights, evidence, resampling
        mlik = float(np.sum(self.w * Lp))
        self.w = self.w * Lp
        tot = self.w.sum()
        if not np.isfinite(tot) or tot <= 0:
            self.w = np.full(len(self.P), 1.0 / len(self.P))
            self.w_post = self.w
        else:
            self.w /= tot
        self.w_post = self.w.copy()                         # posterior weights before resampling
        ess = 1.0 / np.sum(self.w ** 2)
        if ess < 0.5 * len(self.P):
            idx = self._systematic(self.w)
            self.P, self.w = self.P[idx].copy(), np.full(len(self.P), 1.0 / len(self.P))
        self._est = None

        # which cue explains the frame (posterior responsibility, over the whole cloud)
        best = None
        den = {k: c0 + np.sum(t, 0) for k, (c0, t) in groups.items()}
        wpost = self.w_post
        for kind, det, r in resp:
            post = float(np.sum(wpost * r / np.maximum(den[kind], 1e-300)))
            if best is None or post > best[2] or (kind == "body" and post > 0.5):
                if best is not None and best[0] == "body" and best[2] > 0.5 and kind != "body":
                    continue                                # a well-associated body always wins
                best = (kind, det, post)
        self.conf = 0.9 * self.conf + 0.1 * np.log(max(mlik, 1e-300) + 1e-12) if mlik > 0 else self.conf - 0.1
        assoc_kind = best[0] if best is not None and best[2] > 0.5 else None
        det = best[1] if assoc_kind else None
        c, v, L, u = self._estimate()
        if assoc_kind == "body" and det is not None:
            self.miss, self.mode = 0, "body"
            self.width = 0.7 * self.width + 0.3 * det.axis.width
            self.hits += 1
            self.score = 0.5 * self.score + 0.5 * det.score
            self._note_distractors(bodies, det)
            self._anchor = c.copy()
            status, source = "LOCKED", det.axis.source
        elif assoc_kind in ("exhaust", "lock"):
            self.miss, self.mode = 0, "plume" if (assoc_kind == "exhaust" or (lock and lock[2] == "plume")) else "body"
            self.score = 0.8 * self.score + 0.2 * (det.score if det is not None else lock[1])
            if self.mode == "body":
                status, source = "LOCKED", "lockon"
            else:
                status, source = "PLUME", "relation" if rel_used is not None else "plume-at"
            self._anchor = c.copy()
        else:
            self.miss += 1
            self.score *= 0.95
            status, source = "COAST", "prior"
        self._rel_q = (best_e.axis.center, best_e.axis.length) if best_e is not None else None
        if self.mode == "plume" and self._rel_q is None and det is not None:
            self._rel_q = (det.axis.center, det.axis.length)

        # tracking-shot latch
        if not self._tracking_latched and status == "LOCKED":
            self._tracking_n = self._tracking_n + 1 if self._tracking_now() else max(0, self._tracking_n - 1)
            self._tracking_latched = self._tracking_n >= int(self.fps)

        # end of the track: spread out / unobserved too long / gone out of the frame
        cov = self._mode_stats()[1]
        spread = float(np.sqrt(np.trace(cov)))
        limit = (6 if self.tracking_shot() else 2) * self.fps
        out = not (-0.25 * L <= c[0] <= W + 0.25 * L and -0.25 * L <= c[1] <= H + 0.25 * L)
        if status == "PLUME" and det is not None and not (0 <= c[0] <= W and 0 <= c[1] <= H):
            ends = (det.axis.nose, det.axis.tail)
            if any(e[0] < 0.03 * W or e[0] > 0.97 * W or e[1] < 0.03 * H or e[1] > 0.97 * H for e in ends):
                out = True                              # what remains in the picture is its smoke column
        if assoc_kind == "body":
            self._body_frame = self.frame
        seen_leaving = self.frame - self._body_frame <= 0.5 * self.fps
        if status != "LOCKED" and not out and seen_leaving:
            # the body was just seen, is no longer detected, and the estimate is at the frame edge moving out:
            # the rocket has left the picture (what stays behind is its exhaust trail; following it, the filter
            # would drift back into the frame). Not after a long exhaust-only phase: there the estimate itself
            # can wander to the edge.
            m, vm = max(0.5 * L, 8.0), 0.3
            out = (c[0] < m and v[0] < -vm) or (c[0] > W - m and v[0] > vm) or \
                  (c[1] < m and v[1] < -vm) or (c[1] > H - m and v[1] > vm)
        if self.miss > limit or out or spread > max(0.35 * min(W, H), 4.0 * L):
            self._lose(c, v, L, u, exited=out and seen_leaving)
            return TrackState("SEARCH", pred=None)
        ax = self._axis(source)
        if status == "LOCKED" and det is not None and det.kind != "plume":
            # the body is seen: report its measured outline (tight); the filter decided WHICH detection it is
            # and carries the track through the frames without one
            a = det.axis
            if np.linalg.norm(a.center - c) < max(0.5 * L, 15.0):
                ud = (a.nose - a.tail) / (a.length + 1e-6)
                if float(np.dot(ud, u)) < 0 and abs(ud[1]) < 0.5:   # near-horizontal: keep the filter's direction
                    a = Axis(nose=a.tail, tail=a.nose, width=a.width, obb=a.obb, source=a.source)
                # one-frame length outliers (tail merged with the flame, nose lost in glare): a length far from
                # the recent median is believed only if the last frames agree on it (a real zoom); otherwise the
                # box keeps the recent length, anchored at the nose -- no 100 <-> 150 px flicker
                self._len_hist.append(float(a.length))
                if len(self._len_hist) >= 5:
                    med = float(np.median(self._len_hist))
                    last = list(self._len_hist)[-3:]
                    steps = np.diff(list(self._len_hist)[-4:])
                    trend = len(steps) == 3 and (np.all(steps > 0) or np.all(steps < 0))   # a real zoom: monotonic
                    if abs(a.length - med) > 0.25 * med and not trend and \
                            not all(abs(x - a.length) <= 0.15 * a.length for x in last):
                        ua = (a.nose - a.tail) / (a.length + 1e-6)
                        tail = a.nose - ua * med
                        a = Axis(nose=a.nose, tail=tail, width=a.width,
                                 obb=_obb((a.nose + tail) / 2, ua, med / 2, a.width / 2), source=a.source)
                ax = Axis(nose=a.nose, tail=a.tail, width=a.width, obb=a.obb, source=a.source)
        if status == "PLUME" and det is not None:
            # body not visible: the box covers the exhaust's leading part (where the nozzle is) and leaves room
            # for the rocket ahead of it -- the estimate itself is uncertain along the axis
            Le = max(det.axis.length, 8.0)
            ext_back = 0.4 * min(Le, 2.0 * L)
            tail2, nose2 = ax.tail - u * ext_back, ax.nose + u * 0.15 * L
            Lb = float(np.linalg.norm(nose2 - tail2))
            cb = (nose2 + tail2) / 2
            W2 = max(ax.width, 0.25 * min(Le, 2 * L), 6.0)
            ax = Axis(nose=nose2, tail=tail2, width=W2, obb=_obb(cb, u, Lb / 2, W2 / 2), source=source)
        self.trail.append(tuple(ax.center))
        return TrackState(status, ax, self.score, self.miss, self.hits, det if status != "COAST" else None, list(self.trail))

    def _inject(self, bodies, rel):
        """Re-seed the weakest particles around strong evidence near the track (a body detection, the learned
        relation's rocket), so the filter can move there if the evidence is real -- without this, a cloud that
        settled on clutter cannot reach a correct detection a few lengths away (no particle near it)."""
        c_est = self._estimate()[0]
        Lm = max(self.length, 10.0)
        gate = 6.0 * Lm + 120.0
        seeds = []
        for d in bodies:
            if d.score >= 0.5 and not self._is_distractor(d) and np.linalg.norm(d.axis.center - c_est) <= gate:
                ud = (d.axis.nose - d.axis.tail) / (d.axis.length + 1e-6)
                seeds.append((d.axis.center, d.axis.length, float(np.arctan2(ud[1], ud[0])), 0.1))
        if rel is not None and rel[2] >= 0.5:
            nz, ns = np.asarray(rel[0], float), np.asarray(rel[1], float)
            Lr = float(np.linalg.norm(ns - nz))
            if Lr >= 6 and np.linalg.norm((nz + ns) / 2 - c_est) <= gate:
                u = (ns - nz) / Lr
                seeds.append(((nz + ns) / 2, Lr, float(np.arctan2(u[1], u[0])), 0.06))
        if not seeds:
            return
        order = np.argsort(self.w)                          # weakest first
        k0 = 0
        v = self._estimate()[1]
        for c, L, phi, frac in seeds:
            m = int(frac * len(self.P))
            idx = order[k0:k0 + m]
            k0 += m
            self.P[idx, 0:2] = c + self.rng.normal(0, 0.08 * L + 1.0, (m, 2))
            self.P[idx, 2:4] = v + self.rng.normal(0, 0.02 * L + 0.2, (m, 2))
            self.P[idx, 4] = np.log(max(L, 6.0)) + self.rng.normal(0, 0.1, m)
            self.P[idx, 5] = phi + self.rng.normal(0, 0.1, m)
            self.w[idx] = np.median(self.w)
        self.w /= self.w.sum()
        self._est = None

    def _systematic(self, w):
        n = len(w)
        pos = (self.rng.random() + np.arange(n)) / n
        return np.minimum(np.searchsorted(np.cumsum(w), pos), n - 1)

    def adopt(self, d):
        """Switch to a new, clearly stronger target (pipeline challenger rule)."""
        self.reset()
        self.cand, self.cand_n = None, 0
        self.flame_cands = []
        ud = (d.axis.nose - d.axis.tail) / (d.axis.length + 1e-6)
        self._init_from(d.axis.center, d.axis.length, float(np.arctan2(ud[1], ud[0])))
        self.width, self.score, self.mode = d.axis.width, d.score, "body"
        self._body_frame = self.frame

    def _lose(self, c, v, L, u, exited=False):
        self.lost = dict(c=c.copy(), v=v.copy(), L=max(L, 10.0), t=0, cam=0.0, u=u.copy(), tracking=self.tracking_shot(),
                         exit=bool(exited))
        self.reset()

    # ---------------------------------------------------------------------------------------- search
    def _search(self, bodies, plumes):
        cand = [d for d in bodies if d.score >= 0.5 and self._plausible_new(d)]
        if cand:
            d = max(cand, key=lambda d: d.score * (1 + 0.002 * d.axis.length))
            if self.cand is not None and np.linalg.norm(d.axis.center - self.cand.axis.center) < 0.5 * max(self.cand.axis.length, 10.0):
                self.cand_n += 1
            else:
                self.cand_n = 1
            self.cand = d
            need = 2
            lo = self.lost
            if lo is not None and np.linalg.norm(d.axis.center - lo["c"]) > max(60.0, 1.5 * lo["L"]):
                need = 6
            if self.cand_n >= need:
                ud = (d.axis.nose - d.axis.tail) / (d.axis.length + 1e-6)
                self._init_from(d.axis.center, d.axis.length, float(np.arctan2(ud[1], ud[0])))
                self.width = d.axis.width
                self._body_frame = self.frame
                self.cand, self.cand_n = None, 0
                self.score = d.score
                ax = self._axis(d.axis.source)
                return TrackState("LOCKED", ax, self.score, 0, 1, d, [])
            return TrackState("SEARCH")
        self.cand, self.cand_n = None, 0
        # exhaust-only start: a learned exhaust seen consistently for 3 frames, where the rocket could be
        # (not while the rocket is known to have just left the frame: an exhaust still in the picture is its trail)
        exited = self.lost is not None and self.lost.get("exit") and self.lost["t"] < 3 * self.fps
        ex = [] if exited else [p for p in plumes if p.src == "model" and p.score >= 0.5 and self._plausible_new(p)]
        if ex:
            e = max(ex, key=lambda p: p.score)
            fc = self.flame_cands[0] if self.flame_cands else None
            if fc is not None and np.linalg.norm(e.axis.center - fc["c"]) < max(30.0, 0.5 * e.axis.length):
                fc.update(c=e.axis.center.copy(), n=fc["n"] + 1, det=e)
            else:
                self.flame_cands = [dict(c=e.axis.center.copy(), n=1, det=e)]
            fc = self.flame_cands[0]
            if fc["n"] >= 3:
                # the rocket sits at one end of the exhaust, direction unknown: both hypotheses
                Le = max(e.axis.length, 8.0)
                ue = (e.axis.nose - e.axis.tail) / (Le + 1e-6)
                Lb = max(0.6 * Le, 10.0)
                c0 = e.axis.nose + ue * Lb / 2                 # brighter end first
                self._init_from(c0, Lb, float(np.arctan2(ue[1], ue[0])))
                P2 = self.P.copy()
                c1 = e.axis.tail - ue * Lb / 2
                P2[:, :2] += c1 - c0
                P2[:, 5] = _wrap(P2[:, 5] + np.pi)
                half = len(P2) // 2
                self.P = np.concatenate([self.P[:half + half // 3], P2[:half - half // 3]])[: self.n]
                self.w = np.full(len(self.P), 1.0 / len(self.P))
                self.mode = "plume"
                self.flame_cands = []
                self._est = None
                return TrackState("PLUME", self._axis("plume-at"), e.score, 0, 1, e, [])
        else:
            self.flame_cands = []
        return TrackState("SEARCH")
