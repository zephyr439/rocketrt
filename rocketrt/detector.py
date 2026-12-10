"""Rocket detector: YOLO-seg via the lean FastSeg path (default) or the stock ultralytics predictor.

Weights:
  - a .pt file: used for both full-frame and ROI inference (any input size)
  - TensorRT engines: pass the full-frame engine (e.g. rocket_seg_full.engine, 544x960); the ROI
    engine is picked up automatically if a sibling `*_roi.engine` (640x640) exists.
"""
from pathlib import Path

import numpy as np

from .geometry import axis_from_box, axis_from_obb, axis_from_points, axis_from_polygon, pts_to_poly, split_plume
from .tracker import Det


def _round32(v):
    return int(np.ceil(v / 32) * 32)


class RocketDetector:
    def __init__(self, weights, imgsz=960, roi_imgsz=640, conf=0.25, roi_conf=0.15, device=0, half=True,
                 backend="fast", frame_shape=None):
        from .paths import cuda_available
        if not cuda_available():                 # no NVIDIA GPU: CPU, fp32 (slow; fine for offline processing)
            device, half = "cpu", False
        self.conf, self.roi_conf, self.backend = conf, roi_conf, backend
        self.plume_split = True
        self.imgsz, self.roi_imgsz = imgsz, roi_imgsz
        w = Path(weights)
        if "obb" in str(w) and backend == "fast":
            backend = self.backend = "obb"      # rotated-box model: ultralytics predictor (no masks)
        if backend == "obb":
            from ultralytics import YOLO
            self.device, self.half = device, half
            self.model = YOLO(str(w), task="obb")
            self.obb_sz = (imgsz, roi_imgsz)
            self.model_roi = self.model
            if w.suffix == ".engine":            # fixed-size engines: 544x960 full frame + sibling 640x640 ROI
                self.obb_sz = ([544, 960], 640)
                roi_w = w.with_name(w.stem.replace("_full", "") + "_roi.engine")
                if roi_w.exists() and roi_w != w:
                    self.model_roi = YOLO(str(roi_w), task="obb")
                else:
                    self.obb_sz = ([544, 960], [544, 960])
            self.desc = f"obb/{w.suffix[1:]} full {self.obb_sz[0]}, roi {self.obb_sz[1]}"
        elif backend == "fast":
            from .fastseg import FastSeg
            if w.suffix == ".engine":
                full_hw = (544, 960)
                roi_w = w.with_name(w.stem.replace("_full", "") + "_roi.engine")
                roi_w = roi_w if roi_w.exists() else w
                roi_hw = (640, 640) if roi_w != w else full_hw
            else:
                h, ww = frame_shape[:2] if frame_shape is not None else (1080, 1920)
                g = imgsz / max(h, ww)
                full_hw = (_round32(h * g), _round32(ww * g))
                roi_w, roi_hw = w, (roi_imgsz, roi_imgsz)
            dev = device if isinstance(device, str) else f"cuda:{device}"
            self.full = FastSeg(str(w), full_hw, device=dev, half=half)
            self.roi = self.full if roi_w == w and roi_hw == full_hw else FastSeg(str(roi_w), roi_hw, device=dev, half=half)
            self.desc = f"fast/{w.suffix[1:]} full {full_hw[0]}x{full_hw[1]}, roi {roi_hw[0]}x{roi_hw[1]}"
        else:
            from ultralytics import YOLO
            self.model = YOLO(str(w), task="segment")
            self.device, self.half = device, half
            self.desc = f"ultralytics/{w.suffix[1:]} {imgsz}"

    def warmup(self, shape):
        """Exercise every code path once (network, NMS, roi_align, contours, numpy linalg, box prior)
        so the first real frame does not pay for kernel compilation or library initialisation."""
        from .geometry import LazyGray
        z = np.random.default_rng(0).integers(0, 255, shape, dtype=np.uint8)
        side = min(shape[0], shape[1], 512)
        conf, rconf = self.conf, self.roi_conf
        self.conf = self.roi_conf = -1.0   # every candidate passes, so NMS / masks really run
        try:
            for _ in range(5):
                self(z, LazyGray(z))
                self(z, LazyGray(z), (0, 0, side, side))
                self(z, LazyGray(z), (0, 0, side // 2, side // 2))
            axis_from_box(LazyGray(z), [10, 10, 60, 200])
        finally:
            self.conf, self.roi_conf = conf, rconf

    def _raw(self, img, is_roi, conf):
        if self.backend == "fast":
            return (self.roi if is_roi else self.full)(img, conf=conf)
        if self.backend == "obb":
            m = self.model_roi if is_roi else self.model
            r = m.predict(img, imgsz=self.obb_sz[1] if is_roi else self.obb_sz[0], conf=max(conf, 0.001),
                          device=self.device, half=self.half, verbose=False, max_det=5)[0]
            if r.obb is None or len(r.obb) == 0:
                return []
            q = r.obb.xyxyxyxy.cpu().numpy()
            return [(np.array([c[:, 0].min(), c[:, 1].min(), c[:, 0].max(), c[:, 1].max()], np.float32), float(sc),
                     ("obb", c), None, int(k)) for c, sc, k in zip(q, r.obb.conf.cpu().numpy(), r.obb.cls.cpu().numpy())]
        r = self.model.predict(img, imgsz=self.roi_imgsz if is_roi else self.imgsz, conf=max(conf, 0.001), device=self.device,
                               half=self.half, verbose=False, retina_masks=False, max_det=5)[0]
        if r.boxes is None or len(r.boxes) == 0:
            return []
        polys = r.masks.xy if r.masks is not None else [None] * len(r.boxes)
        return [(b, float(s), p if p is not None and len(p) >= 3 else None, None, int(k))
                for b, s, p, k in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), polys, r.boxes.cls.cpu().numpy())]

    def __call__(self, frame, gray, roi=None, conf=None):
        """roi: (x0, y0, x1, y1) crop to focus on. Returns a list of Det in full-frame coordinates."""
        if roi is not None:
            x0, y0, x1, y1 = roi
            raw = self._raw(frame[y0:y1, x0:x1], True, self.roi_conf if conf is None else conf)
            off = np.array([x0, y0], np.float32)
        else:
            raw = self._raw(frame, False, self.conf)
            off = np.zeros(2, np.float32)
        dets = []
        for b, s, poly, pts, cls in raw:
            b = np.asarray(b, np.float32) + np.tile(off, 2)
            if cls == EXHAUST:                  # learned exhaust (v3 models): a trusted flame cue, never a body
                d = _exhaust_det(frame, b, s, poly, None if pts is None else pts + off, off)
                if d is not None:
                    dets.append(d)
                continue
            if isinstance(poly, tuple) and poly[0] == "obb":     # rotated box: the axis comes straight from it
                ax = axis_from_obb(np.asarray(poly[1], np.float32) + off, gray)
                if ax is not None:
                    dets.append(Det(axis=ax, score=s, box=b, poly=None, kind="body"))
                continue
            poly = None if poly is None else np.asarray(poly, np.float32) + off
            kind = "body"
            if pts is not None:
                pts = pts + off
                ax = axis_from_points(pts, gray)
                if ax is not None and self.plume_split:
                    body, kind = split_plume(pts, gray, ax)   # cut a bright exhaust plume off the body
                    if kind == "trimmed":
                        ax2 = axis_from_points(body, gray)
                        if ax2 is not None:
                            ax, poly = ax2, pts_to_poly(body)
                        else:
                            kind = "body"
            elif poly is not None:
                ax = axis_from_polygon(poly, gray)
            else:
                ax = None
            if ax is None:                      # no usable mask: fall back to the diagonal/vertical prior
                ax = axis_from_box(gray, b)
            if ax is not None:
                dets.append(Det(axis=ax, score=s, box=b, poly=poly, kind=kind))
        return dets


EXHAUST = 1      # class id of the exhaust in two-class (v3) models; class 0 is the rocket body


def _exhaust_det(frame, b, s, poly, pts, off):
    """Det(kind="plume") from a learned exhaust detection: axis from its mask, pointed at the nozzle
    (brighter end), elongation from the mask's spread. warm=1: the model says it is exhaust, whatever its
    colour (pale in cloud, white core, orange at sunset)."""
    from .flame import _orient_flame
    if pts is None or len(pts) < 5:
        if isinstance(poly, tuple):                         # rotated box
            q = np.asarray(poly[1], np.float32) + off
            pts = q
        else:
            x0, y0, x1, y1 = b
            pts = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1], [(x0 + x1) / 2, (y0 + y1) / 2]], np.float32)
        poly = None
    elif poly is not None:
        poly = np.asarray(poly, np.float32) + off
    ax = axis_from_points(pts)
    if ax is None:
        return None
    h, w = frame.shape[:2]
    xi = np.clip(pts[:, 0].astype(int), 0, w - 1)
    yi = np.clip(pts[:, 1].astype(int), 0, h - 1)
    val = frame[yi, xi].max(1).astype(np.float32)
    ax, hconf = _orient_flame(ax, pts, val)
    c = pts - pts.mean(0)
    ev = np.linalg.eigvalsh(np.cov(c.T)) if len(pts) >= 3 else np.array([1.0, 1.0])
    elong = float(np.sqrt(max(ev[1], 1e-6) / max(ev[0], 1e-6)))
    return Det(axis=ax, score=float(s), box=b, poly=poly, kind="plume", warm=1.0, elong=elong, hconf=hconf, src="model")


def roi_around(axis, frame_shape, scale=4.0, min_side=320):
    """Square crop centred on the track, sized to the rocket and clipped to the frame."""
    h, w = frame_shape[:2]
    side = int(max(min_side, scale * max(axis.length, 4 * axis.width)))
    side = min(side, h, w)
    cx, cy = axis.center
    x0 = int(np.clip(cx - side / 2, 0, w - side))
    y0 = int(np.clip(cy - side / 2, 0, h - side))
    return x0, y0, x0 + side, y0 + side
