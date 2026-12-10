"""Single-target rocket tracker with scene-level common sense.

Core: a constant-velocity Kalman filter on the axis centre. Length, width and direction are smoothed
with an EMA, and nose/tail never swap within a track.

On top of that:
- Camera compensation: apply_shift() keeps remembered scene objects (distractors) anchored to the scene
  while the camera pans, and tells the lost-track rule whether the camera has moved.
- Coasting: when the body is not detected (in the sun, under a flare, in cloud), the track keeps a
  damped prediction (COAST) for up to max_coast frames.
- Plume guidance: if the exhaust flame is visible where the tail should be, it fixes the position. If
  only the flame is visible for several frames, the track follows the flame itself (status PLUME),
  e.g. a distant rocket seen from behind, or a booster during its landing burn. It returns to the body
  as soon as the body is detected at the flame's leading end.
- Distractor memory: other rocket-like detections seen WHILE the real rocket is locked elsewhere
  (towers, masts, water towers, overlays) are remembered. There is one rocket, so they are not it. They
  are never accepted as a new target later.
- Anti-teleport: for a few seconds after a track is lost, a new target must appear near where the lost
  rocket could plausibly be, unless the camera has moved.
- Confirmation: a new target must be detected consistently in `confirm` consecutive frames.
"""
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .geometry import Axis, _obb
from .trajectory import TrajectoryPrior


@dataclass
class Det:
    axis: Axis
    score: float
    box: np.ndarray          # xyxy
    poly: np.ndarray | None = None
    kind: str = "body"       # "body" | "trimmed" (plume removed) | "plume" (exhaust only, used as a cue)
    warm: float = 0.0        # share of exhaust-coloured pixels; only warm flames are trusted to LOCATE a hidden body
    elong: float = 9.0       # flames: sqrt eigenvalue ratio; < 1.5 = seen end-on, axis direction unreliable
    hconf: float = 1.0       # flames: axis.nose is the brighter end (nozzle); ratio of end brightness (1 = unsure)
    src: str = "rule"        # flames: "rule" (colour rules) | "model" (learned exhaust class, v3 models)


@dataclass
class TrackState:
    status: str              # "LOCKED" | "COAST" | "PLUME" | "SEARCH"
    axis: Axis | None = None
    score: float = 0.0
    miss: int = 0
    hits: int = 0
    det: Det | None = None
    trail: list = field(default_factory=list)
    pred: tuple | None = None    # (centre, cov) of the trajectory corridor while searching for a lost rocket


def _remeasure(d: Det, u):
    """Re-express a detection along direction u (extents of its outline). Used when the detection is too
    stubby for its own PCA axis to be meaningful, e.g. only the booster section visible at a frame edge."""
    pts = d.poly if d.poly is not None and len(d.poly) >= 3 else d.axis.obb
    c = pts.mean(0)
    v = np.array([-u[1], u[0]])
    a, b = (pts - c) @ u, (pts - c) @ v
    cc = c + u * (a.max() + a.min()) / 2 + v * (b.max() + b.min()) / 2
    L, Wd = float(a.max() - a.min()), float(b.max() - b.min())
    return Axis(nose=cc + u * L / 2, tail=cc - u * L / 2, width=Wd, obb=_obb(cc, u, L / 2, Wd / 2), source=d.axis.source)


def _dir(d: Det):
    return (d.axis.nose - d.axis.tail) / (d.axis.length + 1e-6)


class RocketTracker:
    NEAR_GUIDE = True        # place the body from a moved-but-aligned flame (shaky camera)
    CORRIDOR_GUIDE = False   # place the body from a corridor flame: off, ablation showed more wrong boxes (Delta II)

    def __init__(self, fps=30.0, max_coast_s=1.5, init_score=0.5, alpha=0.6, frame_size=None,
                 coast_damping=0.85, max_speed=0.25, reacquire_after=8, reacquire_score=0.6, confirm=2,
                 alpha_len=0.6, nose_anchor=False, lost_memory_s=3.0, plume_switch=4, use_prior=True,
                 hidden_s=3.0, prior_lost_s=8.0):
        self.fps = fps
        self.frame_size = frame_size          # (w, h): a coasting track that leaves the frame is ended
        self.coast_damping = coast_damping    # velocity decay per coasted frame
        self.max_speed = max_speed            # max centre speed, in rocket lengths per frame
        self.reacquire_after = reacquire_after
        self.reacquire_score = reacquire_score
        self.confirm = confirm
        self.alpha_len = alpha_len
        self.nose_anchor = nose_anchor
        self.max_coast = int(max_coast_s * fps)
        self.lost_window = int(lost_memory_s * fps)
        self.plume_switch = plume_switch      # consecutive flame-guided frames before following the flame itself
        self.init_score = init_score
        self.alpha = alpha
        # trajectory prior: predicted path for the next seconds (keeps the rocket through cloud / fog and
        # makes faint flames trustworthy only where the rocket is expected)
        self.use_prior = use_prior
        self.max_hidden = int(hidden_s * fps)          # coast this long on the prior (vs max_coast without it)
        self.prior_lost = int(prior_lost_s * fps)      # keep searching along the predicted path this long
        self.prior = TrajectoryPrior(fps)
        # appearance lock-on (rocketrt.lockon) may follow the target alone, without a detection / flame match,
        # for at most this long: a body is rarely hidden long, an exhaust in cloud can be pale for many seconds
        self.lock_alone = {"body": int(3.0 * fps), "plume": int(10.0 * fps)}
        self._lk = False
        self.reset_scene()

    # --- state management -------------------------------------------------------------------------
    def reset_scene(self):
        """New shot / new video: forget everything, including distractors and lost-track memory."""
        self.frame = 0
        self.distractors = []
        self.lost = None
        self.cam_total = np.zeros(2)          # accumulated scene shift: world = screen - cam_total
        self.cam_act = 0.0                    # EMA of the camera's pan speed (px / frame)
        self._tracking_n, self._tracking_latched = 0, False
        self.scr_act = 0.0                    # EMA of the locked rocket's speed ON SCREEN (px / frame)
        self.flame_cands = []                 # flames seen while searching (flame-only start)
        self.sun = None                       # (centre, radius) of the sun / hot blob from exposure analysis
        # learned geometry between the rocket body and its exhaust, used to place the body when only the
        # flame is visible: body length = r * flame length; gap between flame head and tail = gap * body length
        self.rel = dict(r=0.35, gap=0.0, wr=0.12, n=0, last=-10 ** 9)
        self.body_L = None                    # last locked body length in this shot (sizes the box ahead of a flame)
        self.body_seen = -10 ** 9             # frame of that measurement (a far rocket shrinks: it goes stale)
        self.prior.reset()
        self._glow_prev, self._glow_n = None, 0
        self._poff = np.zeros(2)              # reported rocket centre minus tracked flame centre (plume mode)
        self.reset()

    def reset(self):
        """Drop the current track (scene memory is kept)."""
        self.x = None            # [cx, cy, vx, vy]
        self.P = None
        self.u = None            # unit direction tail->nose (direction of travel)
        self.length = self.width = 0.0
        self.score = 0.0
        self.miss = 0
        self.hits = 0
        self.mode = "body"       # "body" | "plume"
        self.plume_n = 0
        self._flip_n = 0
        self._fhead = None       # observed leading end (nozzle) of the tracked flame
        self._rel = None         # learned relation (rocketrt.relation): smoothed nozzle / nose offsets from the flame
        self._rel_flip = 0
        self._rel_in = None
        self.trail = deque(maxlen=20)
        self._len_hist = deque(maxlen=7)     # recent measured body lengths (outlier gate)
        self._anchor = None                  # where the rocket / its flame was last really seen
        self.cand, self.cand_n = None, 0   # tentative new target awaiting confirmation

    def adopt(self, d: Det):
        """Switch to a new, clearly stronger target (pipeline challenger rule): drop the current track and its path."""
        self.reset()
        self.lost = None
        self.cand, self.cand_n = None, 0
        self.flame_cands = []
        self.prior.reset()
        self._init(d)
        self.prior.add(self.frame, self.x[:2], self.length, 1.0)

    def _lose(self):
        """End the track but remember where it was going (anti-teleport)."""
        self.lost = dict(c=self.x[:2].copy(), v=self.x[2:].copy(), L=max(self.length, 10.0), t=0, cam=0.0,
                         u=None if self.u is None else self.u.copy(), tracking=self.tracking_shot())
        self.reset()

    # --- trajectory prior -----------------------------------------------------------------------------
    def _tracking_now(self):
        v = self.scr_act
        if self.prior.ready():
            v = float(np.linalg.norm(self.prior._fit()["v"])) / self.fps
        return self.cam_act > 1.5 and v < 0.5 * self.cam_act + 1.0

    def tracking_shot(self):
        """A camera that follows the rocket: the background pans, the rocket stays (nearly) still on screen.
        Latched for the rest of the shot once seen for ~1 s (in white-out the camera motion cannot be
        measured -- featureless sky -- but the operator is still following the rocket)."""
        return self._tracking_latched or self._tracking_now()

    def _hold_near_anchor(self):
        """Tracking shot, nothing observed this frame: the operator keeps the rocket in the picture, so the
        coasted position stays within ~15% of the frame of where it was last really seen."""
        a = getattr(self, "_anchor", None)
        if a is None or self.x is None or not self.tracking_shot():
            return
        side = min(self.frame_size) if self.frame_size is not None else 1000.0
        R = max(0.15 * side, 1.5 * max(self.length, 10.0))
        d = self.x[:2] - a
        n = float(np.linalg.norm(d))
        if n > R:
            self.x[:2] = a + d * (R / n)
            self.x[2:] *= 0.5

    def _near_expected(self, c):
        """In a tracking shot the rocket stays near where it is expected: a detection elsewhere (flagpole,
        lamp, countdown clock after the camera re-framed) is not taken while coasting."""
        if not self.tracking_shot() or self.x is None:
            return True
        side = min(self.frame_size) if self.frame_size is not None else 1000.0
        L = max(self.length, 10.0)
        return float(np.linalg.norm(np.asarray(c) - self.x[:2])) <= max(0.2 * side, 2.0 * L) + 0.015 * side * self.miss / self.fps

    def _prior_pred(self):
        """(centre, length, cov, velocity px/s) where the rocket is expected now, or None."""
        if not self.use_prior or not self.prior.ready():
            return None
        if self.frame - self.prior.last_frame > self.prior_lost:
            return None
        return self.prior.predict(self.frame, damped=self.tracking_shot())

    def _corridor_flames(self, plumes, pr, u):
        """Flames / glows consistent with the predicted rocket: the exhaust's head must be BEHIND the predicted
        body centre and close to its axis (an exhaust is never beside or ahead of the rocket), inside the
        corridor, and not the sun (a round glow at the sun, or anything at the sun right after the body was
        seen: the real flame would then sit next to the body's tail)."""
        c, Lp, cov = pr[0], max(pr[1], 10.0), pr[2]
        n = np.array([-u[1], u[0]])
        s_cross = float(np.sqrt(max(n @ cov @ n, 1.0)))
        tail = c - u * 0.5 * Lp
        out = []
        for q in self._warm(plumes, min_warm=0.1):
            if self._near_sun(q) and (q.elong < 1.5 or (self.x is not None and self.miss < self.fps)):
                continue
            head = max((q.axis.nose, q.axis.tail), key=lambda e: float(np.dot(e, u)))
            rel = head - c
            if float(np.dot(rel, u)) > 0.25 * Lp:                       # ahead of the rocket: not its exhaust
                continue
            # an exhaust starts at the tail: its head cannot be far behind the predicted rocket, however wide the
            # corridor has become (a wide corridor would otherwise hand the track to lit smoke / lamps below)
            if float(np.linalg.norm(rel)) > 0.5 * Lp + max(60.0, 1.5 * Lp):
                continue
            if abs(float(np.dot(rel, n))) > max(0.6 * Lp, 1.5 * s_cross):
                continue
            m2 = min(TrajectoryPrior.mahal2(head, c, cov), TrajectoryPrior.mahal2(head, tail, cov))
            if m2 <= 9.0:
                out.append((q, m2))
        return out

    def _prior_add_inferred(self, c, L, w):
        """Add a position INFERRED from the exhaust (not seen) to the trajectory prior, unless it jumps away
        from the predicted path: one bad inference (a direction flip, a box far beyond the flame) would bend
        the fitted path, e.g. make a rocket that left the frame upwards 'fall back' into it. Many consecutive
        inconsistent points mean the path really changed: start a new one from them."""
        pr = self.prior.predict(self.frame) if self.prior.ready() else None
        if pr is not None and TrajectoryPrior.mahal2(c, pr[0], pr[2]) > 16.0:
            self._prior_out = getattr(self, "_prior_out", 0) + 1
            if self._prior_out < int(0.5 * self.fps):
                return
            self.prior.reset()
        self._prior_out = 0
        self.prior.add(self.frame, c, L, w)

    def _in_corridor(self, p, k2=9.0):
        pr = self._prior_pred()
        return pr is not None and TrajectoryPrior.mahal2(p, pr[0], pr[2]) <= k2

    def corridor(self):
        """(centre, cov) of the corridor while the rocket is hidden or lost, for the search ROI / overlay."""
        if self.x is not None and self.miss == 0 and self.mode == "body":
            return None
        pr = self._prior_pred()
        return None if pr is None else (pr[0], pr[2])

    def apply_shift(self, shift):
        """The camera moved by `shift` (scene displacement on screen).

        Only things fixed in the scene follow it: remembered distractors (towers, masts...). The rocket's
        own prediction is NOT shifted, because a tracking camera keeps the rocket roughly still on screen
        while the background slides. Camera motion is also accumulated for the lost-track rule (if the
        camera has moved, the rocket may reappear anywhere).
        """
        sh = 0.0 if shift is None else float(np.linalg.norm(shift))
        self.cam_act = 0.95 * self.cam_act + 0.05 * sh      # how much the camera pans (px / frame)
        if shift is None or not np.any(shift):
            return
        self.cam_total += shift
        for m in self.distractors:
            m["c"] += shift
            m["p0"] += shift
        if self.lost is not None:
            self.lost["cam"] += float(np.linalg.norm(shift))

    # --- Kalman helpers -------------------------------------------------------------------------
    def _predict(self):
        F = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], np.float64)
        s = max(10.0, self.length)
        # process noise: position 3% L, velocity 2% L per frame (camera-tracked rockets move smoothly)
        Q = np.diag([(0.03 * s) ** 2, (0.03 * s) ** 2, (0.02 * s) ** 2, (0.02 * s) ** 2])
        v = self.x[2:]
        sp = np.linalg.norm(v)
        vmax = self.max_speed * s
        if sp > vmax:
            self.x[2:] = v * (vmax / sp)
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q

    def _outside(self):
        """True if the predicted centre has left the frame by more than a quarter rocket length."""
        if self.frame_size is None:
            return False
        w, h = self.frame_size
        m = 0.25 * max(self.length, 10.0)
        x, y = self.x[:2]
        return x < -m or y < -m or x > w - 1 + m or y > h - 1 + m

    def _update(self, z, r):
        H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], np.float64)
        R = np.eye(2) * r * r
        y = z - H @ self.x
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(4) - K @ H) @ self.P

    def _init(self, d: Det, keep_velocity=False):
        if d.axis.length < 2.0 * d.axis.width:      # stubby / truncated view: assume upright
            d = Det(axis=_remeasure(d, np.array([0.0, -1.0])), score=d.score, box=d.box, poly=d.poly, kind=d.kind)
        v = self.x[2:].copy() if (keep_velocity and self.x is not None) else np.zeros(2)
        c = d.axis.center
        self.x = np.array([c[0], c[1], v[0], v[1]], np.float64)
        s = max(10.0, d.axis.length)
        self.P = np.diag([(0.1 * s) ** 2, (0.1 * s) ** 2, (0.05 * s) ** 2, (0.05 * s) ** 2])
        self.u = _dir(d)
        self.length, self.width = d.axis.length, d.axis.width
        self.score, self.miss, self.hits = d.score, 0, 1
        self.mode, self.plume_n = "body", 0
        self.lost = None
        self._len_hist = deque([float(d.axis.length)], maxlen=7)
        if not keep_velocity:
            self.trail.clear()

    def _axis(self, source):
        if self.mode == "plume":
            return self._body_from_flame(source)
        c = self.x[:2]
        nose, tail = c + self.u * self.length / 2, c - self.u * self.length / 2
        return Axis(nose=nose, tail=tail, width=self.width, obb=_obb(c, self.u, self.length / 2, self.width / 2), source=source)

    def _body_from_flame(self, source="plume"):
        """Rocket body placed ahead of the tracked flame along the direction of travel, sized from the flame
        with the body/flame relation learned while both were visible (same angle, same length ratio).
        If the learned relation model has a recent estimate, the body comes from it instead."""
        if self._rel is not None and self._rel["age"] <= 0.5 * self.fps:
            tail, nose = self.x[:2] + self._rel["t"], self.x[:2] + self._rel["n"]
            Lb = float(np.linalg.norm(nose - tail))
            if Lb >= 4.0:
                ub = (nose - tail) / Lb
                W = float(np.clip(self.rel["wr"] * Lb, 3.0, 0.35 * Lb + 3.0))
                c = (nose + tail) / 2
                return Axis(nose=nose, tail=tail, width=W, obb=_obb(c, ub, Lb / 2, W / 2), source="relation")
        u, flen = self.u, max(self.length, 4.0)
        fresh = self.rel["n"] >= 3 and self.frame - self.rel["last"] <= 1.5 * self.fps
        if not fresh:
            # body and flame never seen together in this shot (e.g. rocket flying away, seen end-on through
            # its exhaust): no evidence for an exact offset. The rocket is at the leading end of the flame, so
            # the box covers the front half of the flame plus room ahead of it along the direction of travel
            # (where the body has to be), instead of boxing the flame itself.
            head = self._fhead if (self._fhead is not None and self.miss == 0) else self.x[:2] + u * flen / 2
            # room for the body: its length if it was seen in the last ~2 s, else about half a flame length (a
            # rocket flying away shrinks on screen and is seen end-on, i.e. right at the flame's tip; its length
            # at lift-off would push the box far away from anything visible).
            # Never sized from the flame's width: a glare halo / starburst around the nozzle is much wider than
            # the exhaust and would blow the box up.
            recent = self.body_L and self.frame - self.body_seen <= 2.0 * self.fps
            ahead = float(np.clip(self.body_L if recent else 0.6 * flen, 12.0, 1.2 * flen + 20.0))
            W = float(np.clip(1.5 * self.width, 6.0, 0.35 * ahead + 6.0))
            nose, tail = head + u * ahead, head - u * 0.5 * min(flen, ahead)
            c = (nose + tail) / 2
            Lh = float(np.linalg.norm(nose - tail)) / 2
            return Axis(nose=nose, tail=tail, width=W, obb=_obb(c, u, Lh, W / 2), source="plume-at")
        head = self.x[:2] + u * flen / 2                       # leading end of the flame = nozzle
        Lb = float(np.clip(min(self.rel["r"], 1.5) * flen, 6.0, 4000.0))   # never extrapolate far beyond the evidence
        c = head + u * (self.rel["gap"] * Lb + Lb / 2)
        W = max(3.0, self.rel["wr"] * Lb)
        return Axis(nose=c + u * Lb / 2, tail=c - u * Lb / 2, width=W, obb=_obb(c, u, Lb / 2, W / 2), source="plume-inferred")

    def _state(self, status, source, det=None):
        if status == "LOCKED" and self.mode == "body" and source != "lockon":
            self.body_L = float(self.length)
            self.body_seen = self.frame
        ax = self._axis(source)
        self.trail.append(tuple(ax.center))
        return TrackState(status, ax, self.score, self.miss, self.hits, det, list(self.trail))

    # --- body/flame relation --------------------------------------------------------------------------
    @staticmethod
    def _flame_behind(axis, u, p):
        """The flame's head if `p` lies behind the body `axis` on the same line (parallel, at the tail)."""
        if abs(float(np.dot(_dir(p), u))) < 0.85:
            return None
        head = max((p.axis.nose, p.axis.tail), key=lambda e: float(np.dot(e, u)))
        L = max(axis.length, 10.0)
        if np.linalg.norm(head - axis.tail) > 0.6 * L or float(np.dot(head - axis.center, u)) >= 0:
            return None
        return head

    def _support(self, d, plumes):
        """Low-weight verification: 1 if an aligned exhaust flame sits right behind this candidate."""
        u = _dir(d)
        return 1.0 if any(self._flame_behind(d.axis, u, p) is not None for p in plumes) else 0.0

    def _learn_relation(self, d, plumes):
        u = self.u
        for p in plumes:
            head = self._flame_behind(d.axis, u, p)
            if head is None:
                continue
            Lb, Lp = max(d.axis.length, 4.0), max(p.axis.length, 4.0)
            a = 0.2 if self.rel["n"] else 1.0
            self.rel["r"] = float(np.clip((1 - a) * self.rel["r"] + a * Lb / Lp, 0.1, 3.0))
            self.rel["gap"] = float(np.clip((1 - a) * self.rel["gap"] + a * float(np.dot(d.axis.tail - head, u)) / Lb, -0.2, 0.5))
            self.rel["wr"] = float(np.clip((1 - a) * self.rel["wr"] + a * d.axis.width / Lb, 0.04, 0.5))
            self.rel["n"] += 1
            self.rel["last"] = self.frame
            return

    # --- scene memory -------------------------------------------------------------------------------
    def _note_distractors(self, bodies, matched):
        """While the rocket is locked, other rocket-like detections elsewhere are not the rocket."""
        L = max(self.length, 10.0)
        for d in bodies:
            if d is matched or d.score < 0.3:
                continue
            c = d.axis.center
            if np.linalg.norm(c - self.x[:2]) < max(0.8 * L, 40.0):
                continue
            for m in self.distractors:
                if np.linalg.norm(c - m["c"]) < 0.5 * max(m["L"], d.axis.length, 30.0):
                    m["c"] = 0.8 * m["c"] + 0.2 * c
                    m["L"] = 0.8 * m["L"] + 0.2 * d.axis.length
                    m["n"] += 1
                    m["last"] = self.frame
                    m["moving"] = bool(np.linalg.norm(m["c"] - m["p0"]) > 0.75 * max(m["L"], 30.0))
                    break
            else:
                self.distractors.append(dict(c=c.astype(np.float64).copy(), p0=c.astype(np.float64).copy(),
                                             L=float(d.axis.length), n=1, last=self.frame, moving=False))
        horizon = 20 * self.fps
        self.distractors = [m for m in self.distractors if self.frame - m["last"] < horizon][-30:]

    def _is_distractor(self, d):
        c, Ld = d.axis.center, d.axis.length
        for m in self.distractors:
            if m["n"] >= 3 and not m["moving"] and np.linalg.norm(c - m["c"]) < 0.5 * max(m["L"], Ld, 30.0) \
                    and 0.4 < Ld / max(m["L"], 1.0) < 2.5:
                return True
        return False

    def _plausible_new(self, d):
        """Anti-teleport: shortly after losing the rocket, a new target must be where it could be."""
        if self._is_distractor(d):
            return False
        lo = self.lost
        if lo is None:
            return True
        if self._in_corridor(d.axis.center):    # where the predicted path says it should be
            return True
        dist = float(np.linalg.norm(d.axis.center - lo["c"]))
        if lo.get("tracking"):
            # a tracking camera keeps the rocket in the picture: it reappears near where it was last seen,
            # not on the other side of the frame (the radius grows slowly with the time lost)
            side = min(self.frame_size) if self.frame_size is not None else 1000.0
            return dist <= max(0.2 * side, 2.0 * lo["L"]) + 0.015 * side * lo["t"] / self.fps
        if lo["cam"] > 0.5 * max(lo["L"], 40.0):     # a static shot whose camera moved: it may be anywhere
            return True
        allowed = max(60.0, 1.5 * lo["L"]) + 0.25 * lo["L"] * lo["t"]
        return dist <= allowed

    def _tick_lost(self):
        lo = self.lost
        if lo is None:
            return
        lo["t"] += 1
        pr = self._prior_pred()
        if pr is not None:                       # follow the predicted path instead of a decaying velocity
            lo["c"] = pr[0].copy()
            lo["L"] = max(pr[1], 10.0)
        elif not lo.get("tracking"):
            lo["v"] *= self.coast_damping
            lo["c"] += lo["v"]
        limit = int(10 * self.fps) if lo.get("tracking") else (self.prior_lost if pr is not None else self.lost_window)
        if lo["t"] > limit:
            self.lost = None

    def _update_flame_cands(self, plumes, need=5, max_gap=10):
        """Associate flames over (sampled) frames; return a candidate once it is persistent and moves
        CONSISTENTLY relative to the scene (net displacement / path length >= 0.6, so a candidate hopping
        between two static glints does not count as motion)."""
        for fc in self.flame_cands:
            fc["seen"] = False
        for p in plumes:
            if self._is_distractor(p) or self._near_sun(p):
                continue
            c, L = p.axis.center, max(p.axis.length, 8.0)
            best, bd = None, 1e9
            for fc in self.flame_cands:
                if fc["seen"]:
                    continue
                # a flame followed by the camera stays put on screen; a static one moves with the scene
                d = min(np.linalg.norm(c - fc["c"]), np.linalg.norm(c - (fc["w"] + self.cam_total)))
                if d < max(30.0, 0.5 * L) and d < bd:
                    best, bd = fc, d
            w = _flame_world(p, self.cam_total)
            mdl = p.src == "model" and p.score >= 0.5
            if best is None:
                self.flame_cands.append(dict(c=c.copy(), w0=w.copy(), w=w.copy(), path=0.0, n=1, last=self.frame,
                                             first=self.frame, det=p, seen=True, nm=int(mdl)))
            else:
                best["path"] += float(np.linalg.norm(w - best["w"]))
                best.update(c=c.copy(), w=w, n=best["n"] + 1, last=self.frame, det=p, seen=True,
                            nm=best.get("nm", 0) + 1 if mdl else 0)
        self.flame_cands = [fc for fc in self.flame_cands if self.frame - fc["last"] <= max_gap * 3][-8:]
        for fc in self.flame_cands:
            if fc["seen"] and fc.get("nm", 0) >= 3 and self._plausible_new(fc["det"]):
                # the learned exhaust class, confident in 3 consecutive frames: no motion test -- but, like a new
                # body, it must be where the rocket could be (just after a loss: on the predicted path / near
                # where it was), not lit smoke by the pad after the rocket has left the frame
                return fc
            L = max(fc["det"].axis.length, 8.0)
            moved = float(np.linalg.norm(fc["w"] - fc["w0"]))
            if (fc["seen"] and fc["n"] >= need and moved >= max(40.0, 1.5 * L) and moved >= 0.6 * fc["path"]
                    and self.frame - fc["first"] <= 4 * self.fps):
                return fc
        return None

    def _near_sun(self, p):
        if self.sun is None:
            return False
        c, r = self.sun
        return float(np.linalg.norm(p.axis.center - np.asarray(c))) < 1.5 * r + 0.5 * p.axis.length

    # --- plume helpers --------------------------------------------------------------------------------
    def _plume_guide(self, plumes):
        """Flame whose leading end sits where the tail should be and that points along the rocket axis.
        Returns (centre estimate, plume det) or (None, None)."""
        if not plumes or self.u is None:
            return None, None
        pred_tail = self.x[:2] - self.u * self.length / 2
        L = max(self.length, 10.0)
        best, best_d, best_p = None, 1e9, None
        for p in plumes:
            if abs(float(np.dot(_dir(p), self.u))) < 0.8:           # must be roughly parallel to the rocket
                continue
            head = max((p.axis.nose, p.axis.tail), key=lambda e: float(np.dot(e, self.u)))
            dist = float(np.linalg.norm(head - pred_tail))
            if dist < max(25.0, 0.6 * L) and dist < best_d:
                best, best_d, best_p = head, dist, p
        if best is None:
            # no flame aligned with the (possibly stale) track, but a flame close by: real evidence beats an
            # old prediction, so report it (it will take over after a few frames)
            n = np.array([-self.u[1], self.u[0]])
            near = []
            for p in plumes:
                rel = p.axis.center - self.x[:2]
                if np.linalg.norm(rel) >= max(40.0, 1.0 * L):
                    continue
                # an exhaust is behind the rocket and on its axis, never beside / ahead of it; and right after the
                # body was seen, a hot blob at the sun is the sun
                if float(np.dot(rel, self.u)) > 0.25 * L or abs(float(np.dot(rel, n))) > 0.6 * L:
                    continue
                if self._near_sun(p) and (p.elong < 1.5 or self.miss < self.fps):
                    continue
                near.append(p)
            if not near:
                return None, None
            q = min(near, key=lambda p: np.linalg.norm(p.axis.center - self.x[:2]))
            g = self._guide_from_flame(q) if self.NEAR_GUIDE else None
            return g, q
        if self.rel["n"] < 3 or self.frame - self.rel["last"] > 1.5 * self.fps:
            return None, best_p          # flame present, but no recent geometry to place the body from it
        gap = self.rel["gap"] * self.length
        return best + self.u * (gap + self.length / 2), best_p

    def _guide_from_flame(self, q):
        """Body centre just ahead of an aligned, elongated flame's leading end (nozzle), using the track's own
        body length (and the learned gap if recent). No extrapolation of a stale length ratio, so it is safe
        even when the body/flame relation is old: it only says "the rocket is right in front of its exhaust"."""
        if q.elong < 1.5 or abs(float(np.dot(_dir(q), self.u))) < 0.8:
            return None
        fresh = self.rel["n"] >= 3 and self.frame - self.rel["last"] <= 1.5 * self.fps
        head = max((q.axis.nose, q.axis.tail), key=lambda e: float(np.dot(e, self.u)))
        gap = self.rel["gap"] * self.length if fresh else 0.0
        return head + self.u * (gap + self.length / 2)

    def _apply_relation(self):
        """Take the learned relation's nozzle / nose (this frame) into the plume-mode body estimate: smoothed
        offsets from the tracked flame centre; a direction opposite to the track's is believed only after 3
        consistent confident frames (one wrong inference must not make the box jump to the other end)."""
        r = self._rel_in
        if r is None or self.x is None:
            return
        nozzle, nose, sc = np.asarray(r[0], np.float64), np.asarray(r[1], np.float64), float(r[2])
        L = float(np.linalg.norm(nose - nozzle))
        flen = max(self.length, 8.0)
        if sc < 0.35 or L < 4.0 or np.linalg.norm(nozzle - self.x[:2]) > max(30.0, 0.9 * flen) or L > 4.0 * flen + 60:
            return
        u = (nose - nozzle) / L
        if self.u is not None and float(np.dot(u, self.u)) < 0:
            self._rel_flip = self._rel_flip + 1 if sc >= 0.5 else 0
            if self._rel_flip < 3:
                return
            self._rel, self._rel_flip = None, 0           # the model insists: the rocket is the other way
            self.u = u.copy()
        else:
            self._rel_flip = 0
            if self.u is not None:
                uu = 0.6 * self.u + 0.4 * u
                self.u = uu / (np.linalg.norm(uu) + 1e-9)
        t_off, n_off = nozzle - self.x[:2], nose - self.x[:2]
        if self._rel is not None and self._rel["age"] <= 0.5 * self.fps:
            a = 0.35
            t_off = (1 - a) * self._rel["t"] + a * t_off
            n_off = (1 - a) * self._rel["n"] + a * n_off
        self._rel = dict(t=t_off, n=n_off, age=0, s=sc)

    def _to_plume_mode(self, p):
        """Track the flame (the visible evidence) and report the body inferred from it."""
        u = _dir(p)
        if np.dot(u, self.u) < 0:
            u = -u
        if p.elong >= 1.5:                  # a round glow (end-on / through cloud) gives no direction
            self.u = u
        self.x[:2] = p.axis.center
        self.length, self.width = max(8.0, p.axis.length), max(3.0, p.axis.width)
        self.mode = "plume"
        self._fhead = max((p.axis.nose, p.axis.tail), key=lambda e: float(np.dot(e, self.u))).copy()

    @staticmethod
    def _warm(plumes, min_warm=0.3):
        """Flames trusted as position evidence: warm exhaust colour. White glare (sun core, clipped sky,
        vapour) is not distinguishable from a plume and is used only for low-weight verification."""
        return [p for p in plumes if p.warm >= min_warm]

    def _step_plume(self, bodies, plumes):
        # hysteresis: the flame identity is already established, so keep following it when it turns whiter
        # (white core, haze) or changes shape with the viewing angle; only plain glare far away is ignored
        plumes = self._warm(plumes, min_warm=0.1)
        head = self.x[:2] + self.u * self.length / 2           # leading end of the flame = where the rocket is
        body = self._body_from_flame()
        for d in sorted(bodies, key=lambda d: -d.score):
            near = min(np.linalg.norm(d.axis.center - head), np.linalg.norm(d.axis.center - body.center)) \
                < max(1.5 * body.length, 40.0)
            # the body is always preferred: weakly at the flame's tip, or confidently anywhere plausible
            if (d.score >= 0.3 and near) or (d.score >= 0.5 and not self._is_distractor(d)):
                self._init(d, keep_velocity=near)
                self.prior.add(self.frame, self.x[:2], self.length, 1.0)
                return self._state("LOCKED", d.axis.source, d)
        gate = max(30.0, self.length) * min(1 + 0.3 * self.miss, 2.5)   # capped: no jumping to another flame
        pr = self._prior_pred()
        fpred = None if pr is None else pr[0] - self._poff        # where the flame should be now
        best, best_d, held, best_key = None, 1e9, False, None
        for p in plumes:
            dist = float(np.linalg.norm(p.axis.center - self.x[:2]))
            r = p.axis.length / max(self.length, 1.0)
            in_corr = fpred is not None and self.miss >= 2 and TrajectoryPrior.mahal2(p.axis.center, fpred, pr[2]) <= 9.0 \
                and dist < max(60.0, 3.0 * self.length)     # a wide corridor must not hand over a distant flame
            # the blob under the lock-on position IS the tracked exhaust, whatever its size now (otherwise a
            # length that once shrank to a fragment would reject the whole flame forever)
            holds = self._lk and _contains(p.box, self.x[:2], 0.1 * max(self.length, 10.0))
            if not (holds or ((dist < gate or in_corr) and 0.25 < r < 4.0)):
                continue
            # priority: the blob under the lock-on, then a learned exhaust over a colour-rule blob, then distance
            key = (holds, p.src == "model", -dist)
            if best is None or key > best_key:
                best, best_d, held, best_key = p, dist, holds, key
        if best is None and self._lk:
            # the colour rules lost the exhaust (pale in cloud / haze), its appearance is still followed
            self.miss = 0
            self.score *= 0.98
            self._fhead = self.x[:2] + self.u * self.length / 2
            self._apply_relation()
            ax = self._body_from_flame()
            self._poff = ax.center - self.x[:2]
            self._prior_add_inferred(ax.center, ax.length, 0.4)
            return self._state("PLUME", "plume")
        if best is None:
            self.miss += 1
            self.score *= 0.93
            if fpred is not None and self.miss >= 2:     # hidden flame: follow the predicted path
                self.x[:2] = fpred
                self.x[2:] = pr[3] / self.fps
            else:
                self.x[2:] *= self.coast_damping
            self._hold_near_anchor()
            bc = self._body_from_flame().center
            out_body = self.frame_size is not None and not (
                -0.25 * self.length <= bc[0] <= self.frame_size[0] + 0.25 * self.length and
                -0.25 * self.length <= bc[1] <= self.frame_size[1] + 0.25 * self.length)
            if self.miss > (self.max_hidden if pr is not None else self.max_coast) or self._outside() or out_body:
                self._lose()             # gone, or flew out of the frame (do not coast back in on a prediction)
                return TrackState("SEARCH", pred=self.corridor())
            return self._state("COAST", "plume")
        self._update(best.axis.center, r=max(2.0, 0.1 * best.axis.length))
        if best.elong >= 1.5:       # an end-on (round) flame says nothing about the direction
            u = _dir(best)              # points at the flame's brightest end = nozzle = towards the rocket
            if np.dot(u, self.u) < 0:
                # the flame's own brightness says the rocket is the other way: flip only after a few
                # consistent, confident frames (otherwise keep continuity with the track)
                self._flip_n = self._flip_n + 1 if best.hconf >= 1.25 else 0
                if self._flip_n >= 10:          # ~0.3 s of clear evidence: a flip makes the box jump
                    self.u, self._flip_n = -self.u, 0
                else:
                    u = -u
            else:
                self._flip_n = 0
            self.u = 0.7 * self.u + 0.3 * u
            self.u /= np.linalg.norm(self.u) + 1e-9
        if held:                    # identity confirmed by the lock-on: take the blob's size as it is
            self.length = 0.5 * self.length + 0.5 * best.axis.length
            self.width = 0.5 * self.width + 0.5 * best.axis.width
        else:
            self.length = 0.7 * self.length + 0.3 * min(best.axis.length, 1.5 * self.length)   # glare halos grow fast
            self.width = 0.7 * self.width + 0.3 * min(best.axis.width, 1.5 * self.width)
        self.score = 0.8 * self.score + 0.2 * best.score
        self.miss = 0
        self._anchor = self.x[:2].copy()
        self._fhead = max((best.axis.nose, best.axis.tail), key=lambda e: float(np.dot(e, self.u))).copy()
        self._apply_relation()
        ax = self._body_from_flame()
        if self.frame_size is not None:
            # the exhaust reaches the frame edge at its nozzle end and the rocket would be beyond it: the rocket has
            # left the picture (what remains is its smoke column), so there is nothing to box
            Wf, Hf = self.frame_size
            hd = self._fhead
            at_edge = hd is not None and (hd[0] < 0.03 * Wf or hd[0] > 0.97 * Wf or hd[1] < 0.03 * Hf or hd[1] > 0.97 * Hf)
            c = ax.center
            outside = not (0 <= c[0] <= Wf and 0 <= c[1] <= Hf)
            if at_edge and outside:
                self._lose()
                return TrackState("SEARCH", pred=None)
        self._poff = ax.center - self.x[:2]
        self._prior_add_inferred(ax.center, ax.length, 0.5)     # inferred position: half weight
        return self._state("PLUME", "plume", best)

    # --- appearance lock-on ----------------------------------------------------------------------------
    def _lock_measure(self, lock):
        """Use the lock-on tracker's position as a (weaker) measurement if it follows what this track follows
        (body template in body mode, flame template in plume mode), stays near the prediction and has had
        confirmed evidence recently enough. Returns True if applied."""
        if lock is None or self.x is None:
            return False
        c, score, kind, alone = lock
        if kind != self.mode or alone > self.lock_alone[kind]:
            return False
        L = max(self.length, 10.0)
        if float(np.linalg.norm(c - self.x[:2])) > max(30.0, 1.0 * L) + 0.3 * L * self.miss:
            return False
        pr = self._prior_pred()
        if pr is not None:
            # the trajectory has the last word: a template drifting onto glare / cloud leaves the predicted path
            exp_c = pr[0] if kind == "body" else pr[0] - self._poff
            if TrajectoryPrior.mahal2(c, exp_c, pr[2]) > 9.0:
                return False
        self._update(np.asarray(c, np.float64), r=max(3.0, 0.12 * L))
        return True

    # --- main step ------------------------------------------------------------------------------
    def step(self, dets: list[Det], flames=None, lock=None, rel=None) -> TrackState:
        """lock: (centre, score, kind, frames since confirmed) from the appearance lock-on, or None.
        rel: (nozzle, nose, score) inferred by the learned exhaust->rocket relation model, or None."""
        self.frame += 1
        self._rel_in = rel
        if not self._tracking_latched and self.x is not None and self.mode == "body" and self.miss == 0:
            self._tracking_n = self._tracking_n + 1 if self._tracking_now() else max(0, self._tracking_n - 1)
            self._tracking_latched = self._tracking_n >= int(self.fps)
        if self._rel is not None:
            self._rel["age"] += 1
        self._tick_lost()
        plumes = [d for d in dets if d.kind == "plume"] + list(flames or [])
        bodies = [d for d in dets if d.kind != "plume"]

        if self.x is None:
            self._lk = False
            return self._search(bodies, plumes)

        self._predict()
        self._lk = self._lock_measure(lock)
        if self.mode == "plume":
            return self._step_plume(bodies, plumes)

        # gate grows only as fast as the rocket could plausibly have moved, capped at 1.5 lengths
        L = max(self.length, 10.0)
        gate = max(25.0, min(1.5 * L, 0.6 * L + self.max_speed * L * self.miss))
        lo, hi = (0.5, 2.0) if self.miss else (0.35, 3.0)    # size consistency
        best, best_cost = None, 1e9
        for d in bodies:
            dist = np.linalg.norm(d.axis.center - self.x[:2])
            size_ratio = max(d.axis.length, 1) / L
            if dist > gate or not (lo < size_ratio < hi):
                continue
            cost = dist / gate - 0.5 * d.score - 0.1 * self._support(d, plumes)   # low-weight verification
            if cost < best_cost:
                best, best_cost = d, cost

        if best is None:
            pr = self._prior_pred()
            # a strong, plausible detection elsewhere while coasting -> re-acquire there
            strong = [d for d in bodies if ((d.score >= self.reacquire_score and self.miss >= self.reacquire_after)
                                            or (d.score >= 0.8 and self.miss >= 3)) and not self._is_distractor(d)
                      and self._near_expected(d.axis.center)]
            if strong:
                d = max(strong, key=lambda d: d.score)
                if pr is not None and TrajectoryPrior.mahal2(d.axis.center, pr[0], pr[2]) > 9.0:
                    self.prior.reset()             # somewhere else entirely: the old path no longer applies
                self._init(d)
                self.prior.add(self.frame, self.x[:2], self.length, 1.0)
                return self._state("LOCKED", "mask", d)
            # a weaker body exactly where the predicted path says it should be (after a gap the local gate
            # is too small): re-acquire it
            if pr is not None and self.miss >= 2:
                inc = [d for d in bodies if d.score >= 0.35 and not self._is_distractor(d)
                       and TrajectoryPrior.mahal2(d.axis.center, pr[0], pr[2]) <= 9.0
                       and 0.4 < max(d.axis.length, 1.0) / max(pr[1], 10.0) < 2.5]
                if inc:
                    d = max(inc, key=lambda d: d.score)
                    self._init(d, keep_velocity=False)
                    self.prior.add(self.frame, self.x[:2], self.length, 1.0)
                    return self._state("LOCKED", "mask", d)
            if self._lk:
                # the detector missed it, but the body's appearance is still followed in the image (haze, glare
                # edge, very small): keep the lock on the real thing instead of coasting on a prediction
                self.miss, self.plume_n = 0, 0
                self.hits += 1
                self.score *= 0.97
                self.prior.add(self.frame, self.x[:2], self.length, 0.7)
                return self._state("LOCKED", "lockon")
            self.miss += 1
            self.score *= 0.93
            self.x[2:] *= self.coast_damping       # do not extrapolate a short velocity estimate for long
            guide, p = self._plume_guide(self._warm(plumes))
            if p is None and pr is not None:
                # a faint flame / glow (cloud, fog) is trusted when it sits where the rocket's tail is expected
                cf = [(m2, q) for q, m2 in self._corridor_flames(plumes, pr, self.u)]
                if cf:
                    p = min(cf, key=lambda t: t[0])[1]
                    guide = self._guide_from_flame(p) if self.CORRIDOR_GUIDE else None
            if guide is None and pr is not None and self.miss >= 2:
                # hidden and no flame to place it from: follow the predicted path (real evidence wins when present)
                self.x[:2] = pr[0]
                self.x[2:] = pr[3] / self.fps
            if guide is None:
                self._hold_near_anchor()
            if p is not None:                      # body hidden, exhaust visible where the tail should be
                if guide is not None:
                    self._update(guide, r=max(2.0, 0.15 * L))
                self.plume_n += 1
                if self.plume_n >= self.plume_switch:
                    self._to_plume_mode(p)         # only the flame is visible: follow it
                    self.miss = 0
                    return self._state("PLUME", "plume", p)
                return self._state("COAST", "plume")
            self.plume_n = 0
            limit = self.max_hidden if pr is not None else self.max_coast
            if self.miss > limit or self._outside():   # lost, or flew out of the frame
                self._lose()
                return TrackState("SEARCH", pred=self.corridor())
            return self._state("COAST", "prior" if pr is not None and self.miss >= 2 else "track")

        d = best
        self._note_distractors(bodies, d)
        self._learn_relation(d, plumes)
        if d.axis.length < 2.0 * d.axis.width:      # stubby / truncated view: keep the track's direction
            d = Det(axis=_remeasure(d, self.u), score=d.score, box=d.box, poly=d.poly, kind=d.kind)
        consistent = (not self.nose_anchor) or abs(d.axis.length - self.length) <= 0.3 * self.length
        # one-frame outliers in the measured length (nose lost in glare / haze, tail merged with the flame):
        # a length far from the recent median is believed only if the last frames agree on it (a real zoom)
        self._len_hist.append(float(d.axis.length))
        outlier = False
        if len(self._len_hist) >= 5:
            med = float(np.median(self._len_hist))
            if abs(d.axis.length - med) > 0.25 * med:
                last = list(self._len_hist)[-3:]
                outlier = not all(abs(x - d.axis.length) <= 0.15 * d.axis.length for x in last)
        if consistent:
            self._update(d.axis.center, r=max(1.0, (0.2 if outlier else 0.05) * d.axis.length))
        else:
            self._update(d.axis.nose - self.u * self.length / 2, r=max(1.5, 0.08 * self.length))
        u_new = _dir(d)
        tilt = np.degrees(np.arctan2(abs(u_new[0]), abs(u_new[1]) + 1e-9))
        a = self.alpha
        if np.dot(u_new, self.u) < 0:
            if tilt < 60:
                self.u = u_new      # the detection's own orientation is reliable (nose = upper end): trust it
            else:
                u_new = -u_new      # near-horizontal: ambiguous, keep the track's orientation
        u = (1 - a) * self.u + a * u_new
        self.u = u / (np.linalg.norm(u) + 1e-9)
        al = (0.15 if outlier else self.alpha_len) if consistent else 0.08
        self.length = (1 - al) * self.length + al * d.axis.length
        self.width = (1 - al) * self.width + al * d.axis.width
        self.score = 0.5 * self.score + 0.5 * d.score
        self.miss, self.hits, self.plume_n = 0, self.hits + 1, 0
        self.scr_act = 0.95 * self.scr_act + 0.05 * float(np.linalg.norm(self.x[2:]))
        self._anchor = self.x[:2].copy()
        self.prior.add(self.frame, self.x[:2], self.length, 1.0)
        return self._state("LOCKED", d.axis.source, d)

    def _search(self, bodies, plumes):
        cand = [d for d in bodies if d.score >= self.init_score and self._plausible_new(d)]
        if not cand:
            self.cand, self.cand_n = None, 0
            # hand-off: right after losing the body, a flame where the rocket must be keeps the track alive
            lo = self.lost
            pr = self._prior_pred() if lo is not None else None
            if pr is not None:
                # searching along the predicted path: a flame or faint glow where the rocket's tail is expected,
                # seen in 2 consecutive frames at a consistent place, takes the track over again
                u0 = lo["u"] if lo.get("u") is not None else np.array([0.0, -1.0])
                tail = pr[0] - u0 * 0.5 * max(pr[1], 10.0)
                cf = [q for q, _ in self._corridor_flames(plumes, pr, u0)]
                if cf:
                    q = min(cf, key=lambda q: np.linalg.norm(q.axis.center - tail))
                    prev = getattr(self, "_glow_prev", None)
                    near_prev = prev is not None and np.linalg.norm(q.axis.center - prev) < max(30.0, 0.5 * pr[1])
                    self._glow_n = self._glow_n + 1 if near_prev else 1
                    if self._glow_n >= 3:
                        self._glow_prev, self._glow_n = None, 0
                        self.x = np.array([*q.axis.center, *(pr[3] / self.fps)], np.float64)
                        s = max(10.0, q.axis.length)
                        self.P = np.diag([(0.1 * s) ** 2, (0.1 * s) ** 2, (0.05 * s) ** 2, (0.05 * s) ** 2])
                        uq = _dir(q)
                        self.u = (uq if np.dot(uq, u0) >= 0 else -uq) if q.elong >= 1.5 else u0.copy()
                        self.length, self.width = max(8.0, q.axis.length), max(3.0, q.axis.width)
                        self.score, self.miss, self.hits = q.score, 0, 1
                        self.mode = "plume"
                        self.lost = None
                        return self._state("PLUME", "plume", q)
                    self._glow_prev = q.axis.center.copy()
                else:
                    self._glow_prev, self._glow_n = None, 0
            if lo is not None and lo["t"] <= self.max_coast:
                for p in self._warm(plumes):
                    if np.linalg.norm(p.axis.center - lo["c"]) < max(60.0, 1.5 * lo["L"]):
                        self.x = np.array([*p.axis.center, *lo["v"]], np.float64)
                        s = max(10.0, p.axis.length)
                        self.P = np.diag([(0.1 * s) ** 2, (0.1 * s) ** 2, (0.05 * s) ** 2, (0.05 * s) ** 2])
                        self.u = _dir(p) if _dir(p)[1] <= 0 else -_dir(p)     # a flame trails the rocket: point up
                        self.length, self.width = max(8.0, p.axis.length), max(3.0, p.axis.width)
                        self.score, self.miss, self.hits = p.score, 0, 1
                        self.mode = "plume"
                        self.lost = None
                        return self._state("PLUME", "plume", p)
            # flame-only start (e.g. a new shot where the rocket is already just a flame in cloud): a warm,
            # elongated flame present for >= ~0.5 s that MOVES RELATIVE TO THE SCENE (a camera following the
            # rocket, or a rocket crossing a static view). Static warm things (lit buildings, lamps) do not.
            fc = self._update_flame_cands(self._warm(plumes))
            if fc is not None:
                p = fc["det"]
                self.x = np.array([*p.axis.center, 0.0, 0.0], np.float64)
                s = max(10.0, p.axis.length)
                self.P = np.diag([(0.1 * s) ** 2, (0.1 * s) ** 2, (0.05 * s) ** 2, (0.05 * s) ** 2])
                u = _dir(p)
                mv = fc["w"] - fc["w0"]                  # direction of travel relative to the scene
                self.u = u if float(np.dot(u, mv)) >= 0 else -u
                self.length, self.width = max(8.0, p.axis.length), max(3.0, p.axis.width)
                self.score, self.miss, self.hits = p.score, 0, 1
                self.mode = "plume"
                self.flame_cands = []
                return self._state("PLUME", "plume", p)
            return TrackState("SEARCH", pred=self.corridor())
        d = max(cand, key=lambda d: d.score * (1 + 0.002 * d.axis.length) + 0.1 * self._support(d, plumes))
        # confirm before locking: the same object (position and size consistent) in `confirm` consecutive frames
        if self.cand is not None:
            Lc = max(self.cand.axis.length, 10.0)
            same = (np.linalg.norm(d.axis.center - self.cand.axis.center) < 0.5 * Lc
                    and 0.67 < max(d.axis.length, 1) / Lc < 1.5)
            self.cand_n = self.cand_n + 1 if same else 1
        else:
            self.cand_n = 1
        self.cand = d
        need = self.confirm
        lo = self.lost
        if lo is not None and not self._in_corridor(d.axis.center) and \
                float(np.linalg.norm(d.axis.center - lo["c"])) > max(60.0, 1.5 * lo["L"]):
            # just lost, and this is neither on the predicted path nor where the rocket was: it must be seen
            # consistently for longer before the track (and the view) moves there
            need = max(self.confirm, 6)
        if self.cand_n < need:
            return TrackState("SEARCH", pred=self.corridor())
        self.cand, self.cand_n = None, 0
        if not self._in_corridor(d.axis.center):
            self.prior.reset()                 # a new target, not the continuation of the old path
        self._init(d)
        self.prior.add(self.frame, self.x[:2], self.length, 1.0)
        return self._state("LOCKED", "mask", d)


def _contains(box, p, pad=0.0):
    return box[0] - pad <= p[0] <= box[2] + pad and box[1] - pad <= p[1] <= box[3] + pad


def _flame_world(p, cam_total):
    return p.axis.center - cam_total


def _shift_axis(a: Axis, s):
    return Axis(nose=a.nose + s, tail=a.tail + s, width=a.width, obb=a.obb + s, source=a.source)
