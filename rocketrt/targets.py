"""Where the object is, for the backlight judge (rocketrt.backlight) -- pluggable sources, one switch:

  make_targets("ours")            our rocket model (body + exhaust masks, GPU): fewest false alarms
  make_targets("yolo:best.pt")    any ultralytics YOLO model (detect / segment / OBB), e.g. the client's own,
                                  swapped in with one argument; classes= picks the object classes
  make_targets("labels:DIR")      boxes the client already has: YOLO txt files (cls cx cy w h [conf], normalised),
                                  one per picture with the same file stem
  make_targets("none")            no object information (whole picture: more false alarms, never fewer hits)
Each returns a callable f(img_bgr, name=None) -> list[Target] in picture coordinates.

In the client's product the boxes come straight from their YOLO, no provider needed:
    backlight.is_backlit(img, boxes)
"""
from pathlib import Path

import cv2
import numpy as np

from .backlight import Target, targets_from_boxes, targets_from_dets

DET_SHAPE = (1080, 1920)      # our TensorRT engines have a fixed input size; other pictures are resized to it
FLOOR_CONF = 0.15             # our detector runs at the lowest threshold any user needs; users filter by their own


class SharedRocketDetector:
    """One instance of our rocket detector per weights file, shared by every user in the process."""
    _inst = {}

    @classmethod
    def get(cls, weights=None, conf=FLOOR_CONF):
        from .paths import seg_weights
        w = str(weights or seg_weights())
        floor = min(FLOOR_CONF, conf)
        d = cls._inst.get(w)
        if d is None or d.conf > floor:
            from .detector import RocketDetector
            d = RocketDetector(w, frame_shape=DET_SHAPE, conf=floor)
            cls._inst[w] = d
        return d


def detect_rocket(det, img):
    """(picture as fed to the engine, detections in its coordinates, scale back to img: (sx, sy))."""
    from .geometry import LazyGray
    h, w = img.shape[:2]
    im = img if (h, w) == DET_SHAPE else cv2.resize(img, DET_SHAPE[::-1], interpolation=cv2.INTER_AREA)
    return im, det(im, LazyGray(im)), np.array([w / DET_SHAPE[1], h / DET_SHAPE[0]], np.float32)


def _scaled(t, s):
    x0, y0, x1, y1 = t.box
    return Target(box=(x0 * s[0], y0 * s[1], x1 * s[0], y1 * s[1]),
                  poly=None if t.poly is None else np.asarray(t.poly, np.float32) * s, kind=t.kind, score=t.score)


class OurRocketTargets:
    """Our rocket model: body outline + exhaust (as "attached" light). .last keeps the raw detections of the last
    call so a rocket recognizer can reuse them (rocketrt.router)."""

    def __init__(self, weights=None, conf=0.3):
        self.det = SharedRocketDetector.get(weights)
        self.conf = conf
        self.last = None

    def __call__(self, img, name=None):
        im, dets, s = detect_rocket(self.det, img)
        self.last = (self.det, im, dets, s)
        return [_scaled(t, s) for t in targets_from_dets([d for d in dets if d.score >= self.conf])]


class YoloTargets:
    """Any ultralytics YOLO model (.pt / .engine / .onnx; detect, segment or OBB). use_masks: take segment outlines
    instead of boxes (more precise masking); by default boxes only, as a plain detector gives."""

    def __init__(self, weights, classes=None, conf=0.25, imgsz=640, device=None, use_masks=False):
        from ultralytics import YOLO
        self.model = YOLO(str(weights))
        self.classes, self.conf, self.imgsz, self.device, self.use_masks = classes, conf, imgsz, device, use_masks

    def __call__(self, img, name=None):
        r = self.model.predict(img, imgsz=self.imgsz, conf=self.conf, classes=self.classes, device=self.device,
                               verbose=False)[0]
        out = []
        if getattr(r, "obb", None) is not None and r.obb is not None and len(r.obb):
            for p, c in zip(r.obb.xyxyxyxy.cpu().numpy(), r.obb.conf.cpu().numpy()):
                out.append(Target(box=(p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()), poly=p, score=float(c)))
            return out
        if r.boxes is None:
            return out
        polys = r.masks.xy if (self.use_masks and r.masks is not None) else [None] * len(r.boxes)
        for b, c, p in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), polys):
            out.append(Target(box=tuple(float(v) for v in b), poly=p if p is not None and len(p) >= 3 else None,
                              score=float(c)))
        return out


def read_yolo_txt(path, shape, classes=None):
    """YOLO label / prediction txt (one object per line: cls cx cy w h [conf], normalised) -> Target list."""
    boxes, scores = [], []
    p = Path(path)
    if not p.exists():
        return []
    for line in p.read_text().split("\n"):
        v = line.split()
        if len(v) < 5 or (classes is not None and int(float(v[0])) not in classes):
            continue
        boxes.append([float(x) for x in v[1:5]])
        scores.append(float(v[5]) if len(v) > 5 else 1.0)
    return targets_from_boxes(boxes, shape, "xywhn", scores)


class LabelTargets:
    def __init__(self, folder, classes=None):
        self.folder, self.classes = Path(folder), classes

    def __call__(self, img, name=None):
        if name is None:
            return []
        return read_yolo_txt(self.folder / (Path(name).stem + ".txt"), img.shape, self.classes)


def make_targets(spec="ours", classes=None, weights=None):
    """spec: "ours" | "none" | "yolo:WEIGHTS" | "labels:DIR" (see module doc). classes: class ids to keep (yolo /
    labels). Returns f(img, name=None) -> list[Target]."""
    if spec in (None, "", "none"):
        return lambda img, name=None: []
    if spec == "ours":
        return OurRocketTargets(weights)
    kind, _, arg = spec.partition(":")
    if kind == "yolo":
        return YoloTargets(arg, classes)
    if kind == "labels":
        return LabelTargets(arg, classes)
    raise ValueError(f"unknown targets source {spec!r} (ours | none | yolo:WEIGHTS | labels:DIR)")
