"""Backlight router: first decide whether a picture is backlit, then hand it to the recognizer for that case.

    from rocketrt.router import BacklightRouter, RocketRecognizer
    router = BacklightRouter(backlit=RocketRecognizer(profile="backlit"), normal=RocketRecognizer(profile="normal"))
    r = router(img_bgr)
    r.route        'backlit' | 'normal'
    r.score, r.kind   backlight score (0..1, >= thr -> backlit) and type (sun / sky / haze / night / glint / glow)
    r.output       whatever the chosen branch returned (RocketRecognizer: list of detection dicts)

A branch is any callable f(img_bgr) -> result, e.g. the client's own recognizer for normally lit pictures, or None to
drop the picture (r.dropped = True, r.output = None) -- "identify or remove backlit images".

Where the object is (for the backlight judgement) comes from a pluggable source (rocketrt.targets): our rocket model
(default; a RocketRecognizer branch then reuses its detections: one detector pass, about 50 ms per 1080p picture on
the RTX 4080 laptop), any YOLO model, the caller's own boxes (router(img, boxes)), or nothing. The judgement itself
is CPU only, about 3 ms.
Thresholds are recall first: a normal picture sent to the backlit branch is still recognised there, a backlit
picture sent to a normal-light recognizer is the costly mistake.
"""
from dataclasses import dataclass, field

import cv2
import numpy as np

from .backlight import TYPES_ZH, Target, analyze, targets_from_boxes
from .targets import OurRocketTargets, SharedRocketDetector, detect_rocket, make_targets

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


class RocketRecognizer:
    """Rocket body (+ exhaust) recognition on one picture, with the settings of a lighting profile.
    Returns a list of dicts in picture coordinates, best first:
        {"kind": "body" | "plume", "score", "box": [x0, y0, x1, y1], "nose": [x, y], "tail": [x, y],
         "obb": 4x[x, y], "polygon": Nx[x, y] or None}"""

    def __init__(self, weights=None, profile="normal", conf=None):
        self.weights = weights
        self.conf = PROFILES[profile]["conf"] if conf is None else conf
        self.det = SharedRocketDetector.get(weights, self.conf)

    def __call__(self, img, _shared=None):
        if _shared is not None and _shared[0] is self.det:
            _, dets, s = _shared[1:]
        else:
            _, dets, s = detect_rocket(self.det, img)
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
    def __init__(self, backlit="rocket", normal="rocket", thr=0.5, weights=None, targets="ours"):
        """backlit / normal: a callable f(img) -> result, None (drop the picture) or "rocket" (our recognizer with
        that branch's profile). thr: backlight score threshold (lower -> fewer backlit pictures missed).
        targets: where the object is, for the backlight judgement -- "ours" (our rocket model), "none",
        "yolo:WEIGHTS" (any ultralytics model, e.g. the client's), "labels:DIR", or a callable f(img, name) ->
        Target list (rocketrt.targets). Boxes passed to __call__ override it."""
        self.thr = thr
        self.branches = {
            "backlit": RocketRecognizer(weights, "backlit") if backlit == "rocket" else backlit,
            "normal": RocketRecognizer(weights, "normal") if normal == "rocket" else normal}
        self.targets = make_targets(targets, weights=weights) if isinstance(targets, str) or targets is None else targets

    def classify(self, img, boxes=None, name=None, box_format="xyxy"):
        """Backlight result only (no branch called). boxes: the object's box(es) if the caller has them."""
        if boxes is not None:
            t = boxes if boxes and isinstance(boxes[0], Target) else targets_from_boxes(boxes, img.shape, box_format)
        else:
            t = self.targets(img, name)
        return analyze(img, t)

    def __call__(self, img, boxes=None, name=None, box_format="xyxy"):
        b = self.classify(img, boxes, name, box_format)
        route = "backlit" if b.judged and b.score >= self.thr else "normal"     # not judged (negative list) -> normal
        fn = self.branches[route]
        r = Routed(route=route, score=round(b.score, 3) if b.judged else None, kind=b.cue if route == "backlit" else "",
                   cues=b.cues)
        if fn is None:
            r.dropped = True
        elif isinstance(fn, RocketRecognizer):
            shared = self.targets.last if isinstance(self.targets, OurRocketTargets) and boxes is None else None
            r.output = fn(img, shared)
        else:
            r.output = fn(img)
        return r
