"""Backlight router: first decide whether a picture is backlit, then hand it to the recognizer for that case.

    from rocketrt.router import BacklightRouter, RocketRecognizer
    router = BacklightRouter(backlit=RocketRecognizer(profile="backlit"), normal=RocketRecognizer(profile="normal"))
    r = router(img_bgr)
    r.route        'backlit' | 'normal'
    r.score, r.kind   backlight score (0..1, >= thr -> backlit) and type (sun / sky / haze / night / glint / glow)
    r.output       whatever the chosen branch returned (RocketRecognizer: list of detection dicts)

A branch is any callable f(img_bgr) -> result, e.g. the client's own recognizer for normally lit pictures, or None to
drop the picture (r.dropped = True, r.output = None) -- "identify or remove backlit images".

The classifier masks the rocket and its exhaust with the rocket detector before looking for backlight (a white
rocket or a bright plume is not backlight). A RocketRecognizer branch reuses those detections, so a routed picture
costs one detector pass (about 50 ms per 1080p picture on the RTX 4080 laptop, classification included).
Thresholds are recall first: a normal picture sent to the backlit branch is still recognised there, a backlit
picture sent to a normal-light recognizer is the costly mistake.
"""
from dataclasses import dataclass, field

import cv2
import numpy as np

from .backlight import TYPES_ZH, analyze

DET_SHAPE = (1080, 1920)      # the TensorRT engines have a fixed input size; other pictures are resized to it
# recogniser settings per lighting: a backlit rocket is a low-contrast silhouette and scores lower (Progress 96 at
# sunset: 0.4-0.7, normal light 0.8-0.9), so the backlit branch accepts weaker detections
PROFILES = {"normal": {"conf": 0.25}, "backlit": {"conf": 0.15}}


@dataclass
class Routed:
    route: str                    # "backlit" | "normal"
    score: float                  # backlight score
    kind: str                     # backlight type of the strongest rule ("" when normal)
    output: object = None         # result of the branch
    dropped: bool = False         # branch was None: picture removed
    cues: dict = field(default_factory=dict)

    @property
    def kind_zh(self):
        return TYPES_ZH.get(self.kind, "")


class _SharedDetector:
    """One rocket detector for the classifier and every RocketRecognizer branch (runs at the lowest threshold any
    user needs; each user filters by its own)."""
    _inst = {}

    @classmethod
    def get(cls, weights=None, conf=0.15):
        from .paths import seg_weights
        w = str(weights or seg_weights())
        floor = min(min(p["conf"] for p in PROFILES.values()), conf)
        d = cls._inst.get(w)
        if d is None or d.conf > floor:
            from .detector import RocketDetector
            d = RocketDetector(w, frame_shape=DET_SHAPE, conf=floor)
            cls._inst[w] = d
        return d


def _detect(det, img):
    """Detections in the coordinates of img (resized to DET_SHAPE for the engine and scaled back)."""
    from .geometry import LazyGray
    h, w = img.shape[:2]
    im = img if (h, w) == DET_SHAPE else cv2.resize(img, DET_SHAPE[::-1], interpolation=cv2.INTER_AREA)
    dets = det(im, LazyGray(im))
    return im, dets, np.array([w / DET_SHAPE[1], h / DET_SHAPE[0]], np.float32)


class RocketRecognizer:
    """Rocket body (+ exhaust) recognition on one picture, with the settings of a lighting profile.
    Returns a list of dicts in picture coordinates, best first:
        {"kind": "body" | "plume", "score", "box": [x0, y0, x1, y1], "nose": [x, y], "tail": [x, y],
         "obb": 4x[x, y], "polygon": Nx[x, y] or None}"""

    def __init__(self, weights=None, profile="normal", conf=None):
        self.weights = weights
        self.conf = PROFILES[profile]["conf"] if conf is None else conf
        self.det = _SharedDetector.get(weights, self.conf)

    def __call__(self, img, _shared=None):
        if _shared is not None and _shared[0] is self.det:
            _, dets, s = _shared[1:]
        else:
            _, dets, s = _detect(self.det, img)
        out = []
        for d in sorted(dets, key=lambda d: -d.score):
            if d.score < self.conf:
                continue
            poly = d.poly if d.poly is not None and not isinstance(d.poly, tuple) and len(d.poly) >= 3 else None
            out.append({"kind": d.kind, "score": round(float(d.score), 3),
                        "box": (np.asarray(d.box, np.float32).reshape(2, 2) * s).ravel().astype(np.float64).round(1).tolist(),
                        "nose": (d.axis.nose * s).astype(np.float64).round(1).tolist(), "tail": (d.axis.tail * s).astype(np.float64).round(1).tolist(),
                        "obb": (np.asarray(d.axis.obb) * s).astype(np.float64).round(1).tolist(),
                        "polygon": None if poly is None else (np.asarray(poly) * s).astype(np.float64).round(1).tolist()})
        return out


class BacklightRouter:
    def __init__(self, backlit="rocket", normal="rocket", thr=0.5, weights=None, use_detector=True):
        """backlit / normal: a callable f(img) -> result, None (drop the picture) or "rocket" (RocketRecognizer
        with that branch's profile). thr: backlight score threshold (lower -> fewer backlit pictures missed)."""
        self.thr = thr
        self.branches = {
            "backlit": RocketRecognizer(weights, "backlit") if backlit == "rocket" else backlit,
            "normal": RocketRecognizer(weights, "normal") if normal == "rocket" else normal}
        self.det = _SharedDetector.get(weights, min(PROFILES[p]["conf"] for p in PROFILES)) if use_detector else None

    def classify(self, img):
        """(Backlight result, shared detections or None) -- no branch is called."""
        if self.det is None:
            return analyze(img), None
        im, dets, s = _detect(self.det, img)
        # the classifier's statistics were taken on 1080p frames with detections >= 0.3
        return analyze(im, [d for d in dets if d.score >= 0.3]), (self.det, im, dets, s)

    def __call__(self, img):
        b, shared = self.classify(img)
        route = "backlit" if b.score >= self.thr else "normal"
        fn = self.branches[route]
        r = Routed(route=route, score=round(b.score, 3), kind=b.cue if route == "backlit" else "", cues=b.cues)
        if fn is None:
            r.dropped = True
        elif isinstance(fn, RocketRecognizer):
            r.output = fn(img, shared)
        else:
            r.output = fn(img)
        return r
