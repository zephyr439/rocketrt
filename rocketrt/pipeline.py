"""Per-frame processing, shared by the CLI (rocketrt.run) and the web demo (rocketrt.app).

    det = RocketDetector(...)              # load once
    pipe = Pipeline(det)
    pipe.reset((W, H), fps)                # per new source
    vis, rec = pipe.step(idx, frame)       # per frame; `frame` is annotated in place and returned
"""
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from .detector import roi_around
from .exposure import SceneCut, analyze
from .flame import find_flames, find_glow
from .lockon import LockOn
from .motion import CameraMotion
from .geometry import Axis, LazyGray
from . import render
from .render import InsetView, draw
from .tracker import RocketTracker, TrackState


def _truncated(dets, roi, shape, margin=3):
    """True if a rocket BODY (plume already removed) touches an ROI edge that is not also the frame edge.

    A plume sticking out of the crop is harmless; a cut-off nose or tail would corrupt the length."""
    x0, y0, x1, y1 = roi
    h, w = shape[:2]
    for d in dets:
        if d.kind == "plume":
            continue
        ob = d.axis.obb
        bx0, by0 = ob.min(0)
        bx1, by1 = ob.max(0)
        if (bx0 <= x0 + margin and x0 > 0) or (by0 <= y0 + margin and y0 > 0) or \
           (bx1 >= x1 - margin and x1 < w) or (by1 >= y1 - margin and y1 < h):
            return True
    return False


def _tiles(hw, side=640):
    """Native-resolution tiles covering the frame (3 x 2 for 1080p), for the small-target sweep."""
    h, w = hw
    nx, ny = int(np.ceil(w / side)), int(np.ceil(h / side))
    xs = np.linspace(0, max(0, w - side), nx).astype(int)
    ys = np.linspace(0, max(0, h - side), ny).astype(int)
    return [(int(x), int(y), int(min(w, x + side)), int(min(h, y + side))) for y in ys for x in xs]


def _iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / max(1e-6, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def _inside(c, box, pad=0.0):
    return box[0] + pad <= c[0] <= box[2] - pad and box[1] + pad <= c[1] <= box[3] - pad


def _square(c, side, shape):
    h, w = shape[:2]
    side = int(min(side, h, w))
    x0 = int(np.clip(c[0] - side / 2, 0, w - side))
    y0 = int(np.clip(c[1] - side / 2, 0, h - side))
    return x0, y0, x0 + side, y0 + side


class Pipeline:
    def __init__(self, det, use_roi=True, full_every=15, exposure_every=3, show_inset=True, use_prior=True,
                 fallback=None, lockon=None, sweep=True, relation=None, tracker="hybrid"):
        self.use_prior = use_prior
        self.tracker_kind = tracker   # "hybrid" (both, default) | "rules" (rocketrt.tracker) | "pf" (rocketrt.pftracker)
        self.relation = relation      # learned exhaust -> rocket relation model (rocketrt.relation), or None
        self.sweep = sweep
        self.lockon_w = lockon        # VitTrack ONNX for the appearance lock-on (None = off)
        self.fallback = fallback      # second detector (rotated-box model) run only when the main one finds no body
        self.det = det
        self.use_roi, self.full_every, self.exposure_every, self.show_inset = use_roi, full_every, exposure_every, show_inset
        self._warm_shapes = set()

    def reset(self, size, fps):
        W, H = size
        if (H, W) not in self._warm_shapes:                 # warm kernels / renderer for this frame size
            self.det.warmup((H, W, 3))
            if self.fallback is not None:
                self.fallback.warmup((H, W, 3))
            if self.relation is not None:
                self.relation.warmup()
            z = np.zeros((H, W, 3), np.uint8)
            ax = Axis(nose=np.array([W / 2, H / 3]), tail=np.array([W / 2, H / 2]), width=10.0,
                      obb=np.array([[W / 2 - 5, H / 3], [W / 2 + 5, H / 3], [W / 2 + 5, H / 2], [W / 2 - 5, H / 2]], np.float32))
            for st in (TrackState("SEARCH"), TrackState("LOCKED", ax, 0.9), TrackState("COAST", ax, 0.5, miss=3)):
                draw(z.copy(), st, analyze(z), {}, 0.0, 0)
            self._warm_shapes.add((H, W))
        # "hybrid": both trackers see the same detections; per frame the output of the one that is strong in the
        # current situation is shown (see _choose). The shown one also drives next frame's detection ROI.
        self.trks = []
        for k in (["rules", "pf"] if self.tracker_kind == "hybrid" else [self.tracker_kind]):
            if k == "pf":
                from .pftracker import ParticleTracker
                self.trks.append(ParticleTracker(fps=fps, frame_size=(W, H)))
            else:
                self.trks.append(RocketTracker(fps=fps, frame_size=(W, H), use_prior=self.use_prior))
        self.trk = self.trks[0]
        # one appearance lock-on per tracker: a template taken from one tracker's (possibly wrong) evidence must
        # not become "independent" evidence for the other (hybrid: the rules tracker's smoke-column template kept
        # the particle filter alive after the rocket had left)
        self.locks = [LockOn(self.lockon_w, fps=fps) if self.lockon_w else None for _ in self.trks]
        if not hasattr(self, "_pool"):
            self._pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="lockon")
        # small-target sweep while searching: one native-resolution tile per frame (a far rocket a few pixels
        # long vanishes when the whole frame is shrunk to the network input)
        self._tiles = _tiles((H, W)) if self.sweep and max(W, H) >= 1000 else []
        self._sweep_k, self._sweep_focus = 0, None
        self._chal = None                     # pending "clearly stronger target elsewhere" (see _challenger)
        self.cut = SceneCut()
        self.cam = CameraMotion()
        self.ex = None
        self.view = InsetView(fps)
        self.fps_ema, self.t_prev, self.render_ms = 0.0, time.perf_counter(), 0.0

    @property
    def tracker_names(self):
        return ["rules", "pf"] if self.tracker_kind == "hybrid" else [self.tracker_kind]

    # ------------------------------------------------------------------ challenger: switch to a clearly better target
    CHAL_SMALL = 80.0      # only while the followed target is a small dot (px)
    CHAL_RATIO = 2.5       # challenger at least this many times longer ...
    CHAL_MIN_L = 100.0     # ... and at least this long
    CHAL_SCORE = 0.7       # detector score, and >= followed score + CHAL_MARGIN
    CHAL_MARGIN = 0.2
    CHAL_FRAMES = 3        # consecutive full-frame confirmations
    CHAL_EVERY = 6         # full-frame look every N frames while a small target is followed (~+2.5 ms / frame)

    def _challenger_dets(self, idx, frame, gray, trks, dcache, run):
        """Full-frame detections for the challenger check, or None. While a small / weak target is followed, a
        full-frame look every CHAL_EVERY frames (every frame while a challenger is pending); these detections are NOT
        fed to the trackers (their behaviour is unchanged unless a switch happens)."""
        t = self.trk if self.trk.x is not None else next((x for x in trks if x.x is not None), None)
        if t is None:
            self._chal = None
            return None
        small = t.length < self.CHAL_SMALL
        for k in ((None, True), (None, False)):
            if k in dcache:                   # a full-frame run happened anyway this frame
                return dcache[k] if small or self._chal is not None else None
        if not small:
            self._chal = None
            return None
        if self._chal is None and idx % self.CHAL_EVERY:
            return None
        return run(None, fb=False)

    def _challenger_update(self, full, trks, st, trk):
        if full is None:
            return False
        if trk.x is None or trk.length >= self.CHAL_SMALL:
            self._chal = None
            return False
        Lt, ct = max(trk.length, 8.0), trk.x[:2]
        best = None
        for d in full:
            if d.kind == "plume":
                continue
            Lc = d.axis.length
            if Lc < max(self.CHAL_RATIO * Lt, self.CHAL_MIN_L) or d.score < max(self.CHAL_SCORE, trk.score + self.CHAL_MARGIN):
                continue
            if np.linalg.norm(d.axis.center - ct) < 0.5 * (Lc + Lt) + 20:
                continue                      # it is (around) what we follow
            if any(hasattr(t, "_is_distractor") and t._is_distractor(d) for t in trks):
                continue
            if best is None or d.score * Lc > best.score * best.axis.length:
                best = d
        if best is None:
            self._chal = None
            return False
        c = self._chal
        if c is not None and np.linalg.norm(best.axis.center - c["d"].axis.center) < 0.5 * c["d"].axis.length \
                and 0.67 < best.axis.length / max(c["d"].axis.length, 1.0) < 1.5:
            c["n"] += 1
            c["d"] = best
        else:
            self._chal = c = {"d": best, "n": 1}
        if c["n"] < self.CHAL_FRAMES:
            return False
        for t in trks:                         # switch every tracker to it; old lock-on templates are void
            t.adopt(best)
        for lock in self.locks:
            if lock is not None:
                lock.reset()
        self.trk = trks[0] if len(trks) == 1 else trks[1]
        self._chal = None
        return True

    @staticmethod
    def _timed_track(lock, frame):
        t = time.perf_counter()
        r = lock.track(frame)
        return r, 1e3 * (time.perf_counter() - t)

    def _choose(self, sts):
        """Hybrid arbitration (validated offline on the hard-phase GT, tools/combine_eval.py policy "hybrid").

        Rule-based tracker: best geometry while it follows a clear exhaust (PLUME / plume coast) -- but only where
        the particle filter also sees a target (smoke column after the rocket left: the filter has no support).
        Otherwise the particle filter: fewer wrong boxes, better on bodies through glare and on re-acquisition.
        An exhaust-only box is shown only if both trackers support a target, or the filter's track has seen the body."""
        if len(sts) == 1:
            return 0
        A, B = sts
        sa = A.axis is not None and A.status != "SEARCH"
        sb = B.axis is not None and B.status != "SEARCH"
        if self.trks[0].mode == "plume" and sa:
            return 0 if sb else 1
        if sb and B.status == "LOCKED":
            return 1
        if sa and A.status == "LOCKED":
            return 0
        if sb and not sa and self.trks[1].mode == "plume" and B.hits < 3:
            # exhaust-only track of the filter that never saw the rocket body, while the rule-based tracker has
            # nothing: typically the smoke column / a lit cloud after the rocket left -- show no box
            return 0
        if sa and not sb and A.status == "COAST" and self.trks[0].mode == "body" and A.hits < 3:
            # the rule-based tracker locked on something for 1-2 frames and lost it at once, and the filter never
            # took it up: too little evidence for a coasting box (v3r: a launch-tower mast after lift-off)
            return 1
        return 1 if sb else 0

    def _flames(self, trk, lock, idx, cbox, frame, cache):
        """Exhaust candidates near where `trk` expects the rocket (None = no flame search this frame)."""
        fr = None
        if trk.x is not None and (trk.miss > 0 or trk.mode == "plume"):
            ax = trk._axis("track")
            if trk.mode == "body":
                fr = roi_around(ax, frame.shape, scale=3.0, min_side=160)
            else:
                # the whole flame must fit: a window sized from the (possibly truncated) flame length shrinks
                # with it, cutting the flame shorter every frame. Also cover the lock-on box.
                side = float(np.clip(4.0 * trk.length, 320.0, 900.0))
                if lock is not None and lock.active and lock.kind == "plume":
                    side = max(side, min(900.0, 3.0 * max(lock.size)))
                fr = _square(trk.x[:2], side, frame.shape)
        elif trk.x is not None and idx % 3 == 0:
            # locked: look just behind the tail, to learn the body/flame geometry and verify alignment
            ax = trk._axis("track")
            fr = _square(ax.tail - trk.u * 0.5 * ax.length, max(160.0, 2.0 * ax.length), frame.shape)
        elif trk.x is None and trk.lost is not None and trk.lost["t"] <= trk.max_coast:
            c, L = trk.lost["c"], trk.lost["L"]
            fr = _square(c, max(200.0, 4 * L), frame.shape)
        if cbox is not None and (trk.x is None or trk.miss > 0 or trk.mode == "plume"):
            fr = cbox                         # search the predicted corridor for the exhaust
        if fr is not None:
            relaxed = trk.mode == "plume" or cbox is not None
            key = (tuple(int(v) for v in fr), relaxed, None if cbox is None else tuple(int(v) for v in cbox))
            if key not in cache:
                fl = find_flames(frame, fr, relaxed=relaxed)
                if cbox is not None:          # faint glow through cloud / fog, trusted only inside the corridor
                    # native resolution up to 640 px: a far rocket is a few-pixel point that a downscaled search loses
                    side = max(cbox[2] - cbox[0], cbox[3] - cbox[1])
                    fl = fl + find_glow(frame, cbox, max_side=int(np.clip(side, 200, 640)))
                cache[key] = fl
            return list(cache[key])
        if trk.x is None and idx % 3 == 0:
            # flame-only start (every 3rd frame): warm exhaust colour only, never plain white glare or vapour
            if "start" not in cache:
                cache["start"] = find_flames(frame, None, max_side=320, max_n=4, warm_only=True)
            return list(cache["start"])
        return None

    def step(self, idx, frame):
        t0 = time.perf_counter()
        gray = LazyGray(frame)
        thumb = cv2.resize(frame, (64, 36), interpolation=cv2.INTER_LINEAR)
        if self.cut(thumb):
            for t in self.trks:
                t.reset_scene()               # new shot: forget distractors and lost-track memory too
            self.view.reset()                 # and the inset camera: the old shot's path means nothing here
            for lock in self.locks:
                if lock is not None:
                    lock.reset()
            self.cam.reset()
            self.ex = None
        shift = self.cam.update(frame)        # camera pan -> move predictions and scene memory with it
        for t in self.trks:
            t.apply_shift(shift)
        if hasattr(self.view, "camera"):
            self.view.camera(shift)           # the inset camera follows camera shake exactly (target-locked)
        if self.ex is None or idx % self.exposure_every == 0:
            self.ex = analyze(frame)
        t1 = time.perf_counter()

        # detection: focus on the predicted ROI when tracking, fall back to full frame
        trks, trk = self.trks, self.trk       # trk = the tracker shown last frame (drives the ROI)
        n = len(trks)
        # appearance lock-on (CPU) runs in worker threads while the GPU detects: it needs only the frame
        lk_jobs = {}
        for i, (t, lock) in enumerate(zip(trks, self.locks)):
            if lock is not None and lock.active and t.x is not None:
                lk_jobs[i] = self._pool.submit(self._timed_track, lock, frame)
        # each tracker gets the detections it would get alone (its own ROI, at ROI resolution; full frame when
        # lost) -- one run per distinct window. Detections at full-frame resolution differ (a whole smoke
        # column as one long exhaust), so one tracker must not be fed the other's window.
        rois = []
        for t in trks:
            r = None
            if self.use_roi and t.x is not None and idx % self.full_every:
                r = roi_around(t._axis("track"), frame.shape)
                d = rois[0] if rois else None                 # nearly the same window as another tracker: share
                if d is not None and _iou(r, d) >= 0.8:
                    r = d
            rois.append(r)
        dcache = {}

        def run(r, fb=True):
            k = (None if r is None else tuple(int(v) for v in r), fb)
            if k not in dcache:
                d = self.det(frame, gray, r)
                if fb and self.fallback is not None and not any(x.kind != "plume" for x in d):
                    # the segmentation model found no body: the rotated-box model has higher recall on small /
                    # tilted / glare-hidden rockets, the segmentation model gives the tighter outline when it fires
                    d = d + self.fallback(frame, gray, r)
                dcache[k] = d
            return dcache[k]
        dets_t = [run(r) for r in rois]
        lks, t_lock = [None] * n, 0.0
        for i, job in lk_jobs.items():        # follow the target's current appearance
            r, dt = job.result()
            t_lock += dt
            if r is not None:
                lock = self.locks[i]
                lks[i] = (r[0], r[1], lock.kind, lock.alone)
        # extra searches only for a tracker that has lost its target: predicted corridor + small-target sweep
        extra = [[] for _ in trks]
        cboxes = []
        for t in trks:
            cb = None
            if t.corridor() is not None:      # predicted path while the rocket is hidden / lost
                cb = t.prior.corridor_box(t.frame + 1, frame.shape, damped=t.tracking_shot())
            cboxes.append(cb)
        done = {}
        for i, t in enumerate(trks):
            if cboxes[i] is not None and t.x is None:
                # lost: also look closely (ROI resolution) where the rocket is expected to be
                key = tuple(int(v) for v in cboxes[i])
                if key not in done:
                    done[key] = self.det(frame, gray, cboxes[i])
                extra[i] += done[key]
        lost = [i for i, t in enumerate(trks) if t.x is None]
        if lost and self._tiles:
            sd = []
            if self._sweep_focus is not None:                # a tile found something: look there again
                sd = self.det(frame, gray, self._sweep_focus, conf=max(0.3, self.det.conf))
                self._sweep_focus = None
            else:
                tile = self._tiles[self._sweep_k % len(self._tiles)]
                self._sweep_k += 1
                sd = [d for d in self.det(frame, gray, tile, conf=max(0.3, self.det.conf)) if d.kind != "plume"]
                if sd:
                    c = max(sd, key=lambda d: d.score).axis.center
                    self._sweep_focus = _square(c, 640, frame.shape)
            for i in lost:
                extra[i] += sd
        for i, t in enumerate(trks):
            r = rois[i]
            if r is not None and not dets_t[i] and t.miss % 2 == 0:   # ROI empty: widen the search (every 2nd frame)
                dets_t[i], rois[i] = run(None, fb=False), None
            elif r is not None and _truncated(dets_t[i], r, frame.shape):
                # a detection touches the crop border: the rocket sticks out of the ROI, so its mask (and
                # length) would be cut. Re-detect on the full frame instead of trusting a truncated body.
                dets_t[i], rois[i] = run(None, fb=False), None
        # a much bigger, stronger rocket elsewhere while we follow a small dot (bird, far clutter)?
        chal_full = self._challenger_dets(idx, frame, gray, trks, dcache, run)
        # exhaust flames near where each tracker expects the rocket (computed once per distinct window)
        fcache = {}
        flames_t = [self._flames(t, self.locks[i], idx, cboxes[i], frame, fcache) for i, t in enumerate(trks)]
        t2 = time.perf_counter()

        sun = (self.ex.hot_center, self.ex.hot_radius) if self.ex.hot_center is not None else None
        rels, asked = [None] * n, []
        for i, t in enumerate(trks):
            t.sun = sun
            if self.relation is not None and t.x is not None and t.mode == "plume" and idx % 2 == 0:
                # only the exhaust is followed: ask the learned relation where its rocket is (every 2nd frame;
                # the tracker smooths and keeps the estimate for up to 0.5 s)
                q = t.rel_query() if hasattr(t, "rel_query") else (t.x[:2], t.length)
                if q is None:
                    continue
                ext = max(q[1], 8.0)
                for qc, qe, r in asked:       # the other tracker asked about the same exhaust: reuse
                    if np.linalg.norm(np.asarray(qc) - np.asarray(q[0])) < 0.25 * qe and abs(qe - ext) < 0.3 * qe:
                        rels[i] = r
                        break
                else:
                    rels[i] = self.relation(frame, q[0], ext)
                    asked.append((q[0], ext, rels[i]))
        sts = [t.step(dets_t[i] + extra[i], flames_t[i], lock=lks[i], rel=rels[i]) for i, t in enumerate(trks)]
        for t, s_, lock in zip(trks, sts, self.locks):
            if lock is None:
                continue
            if t.x is None:
                lock.reset()
            elif s_.det is not None and s_.axis is not None and s_.axis.source != "lockon":
                # confirmed evidence: (re)take the template from what was actually found
                b = s_.det.axis.obb
                if t.mode == "body" and s_.status == "LOCKED" and s_.det.kind != "plume":
                    lock.confirm(frame, (*b.min(0), *b.max(0)), "body")
                elif t.mode == "plume" and s_.status == "PLUME":
                    lock.confirm(frame, (*b.min(0), *b.max(0)), "plume")
        ci = self._choose(sts)
        st, trk, rel, lk, roi = sts[ci], trks[ci], rels[ci], lks[ci], rois[ci]
        adopted = self._challenger_update(chal_full, trks, sts[ci], trk)
        self.trk = trk
        t3 = time.perf_counter()
        timings = {"pre": 1e3 * (t1 - t0), "detect": 1e3 * (t2 - t1), "post": 1e3 * (t3 - t2), "render": self.render_ms,
                   "lock": t_lock, "ndet": float(len(dcache))}
        timings["total"] = 1e3 * (t3 - t0) + self.render_ms   # render time of the previous frame (same cost)
        now = time.perf_counter()
        inst = 1.0 / max(1e-6, now - self.t_prev)
        self.t_prev = now
        self.fps_ema = inst if self.fps_ema == 0 else 0.9 * self.fps_ema + 0.1 * inst

        vis = draw(frame, st, self.ex, timings, self.fps_ema, idx, show_inset=self.show_inset, view=self.view)
        if roi is not None and render.DEBUG_OVERLAYS:
            cv2.rectangle(vis, roi[:2], roi[2:], (90, 90, 90), 1)
        self.render_ms = 1e3 * (time.perf_counter() - t3)

        rec = {"i": idx, "status": st.status, "score": round(st.score, 3), "scene": self.ex.kind,
               "scene_name": self.ex.name, "roi": roi is not None,
               "t": {k: round(v, 2) for k, v in timings.items()}, "wall": 1e3 * (time.perf_counter() - t0)}
        if self.view.half is not None:
            rec["inset"] = round(float(self.view.half), 1)
            if self.view.c is not None:
                rec["inset_c"] = [round(float(v), 1) for v in self.view.c]
        if st.det is not None:
            rec["det_kind"] = st.det.kind
        if adopted:
            rec["adopt"] = True
        if n > 1:
            rec["src"] = self.tracker_names[ci]
            rec["alt"] = sts[1 - ci].status
            rec["hits"] = [int(s_.hits) for s_ in sts]
        rec["mode"] = trk.mode
        rec["shot"] = bool(trk.tracking_shot())
        if lk is not None:
            rec["lock"] = [round(float(lk[1]), 2), lk[2], int(lk[3]), bool(trk._lk)]
        if rel is not None:
            rec["rel"] = round(float(rel[2]), 2)
        if np.any(shift):
            rec["cam"] = [round(float(shift[0]), 1), round(float(shift[1]), 1)]
        if st.axis is not None:
            rec["guide"] = st.axis.source
            rec.update(nose=[round(float(v), 1) for v in st.axis.nose], tail=[round(float(v), 1) for v in st.axis.tail],
                       width=round(st.axis.width, 1), obb=np.round(st.axis.obb, 1).tolist(),
                       tilt=round(st.axis.angle_deg, 1), length=round(st.axis.length, 1), miss=st.miss)
        return vis, rec
