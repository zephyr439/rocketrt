"""Learned exhaust -> rocket relation (YOLO-pose, tools/train_rel.py): where the rocket is, given its exhaust.

Trained on rockets whose body and exhaust were both visible, with the body erased in half of the samples
(so the model learns to infer the rocket from the exhaust alone). Two keypoints per instance:
nozzle (the body's tail, where the exhaust starts) and nose. Used when the body itself is not detected but
its exhaust is (cloud, glare, far away, seen from behind): the body axis comes from the model instead of a
hand-written "brightest end of the flame" rule.
"""
from pathlib import Path

import numpy as np


class RelationModel:
    def __init__(self, weights, device=0, half=True, imgsz=640):
        from ultralytics import YOLO
        self.model = YOLO(str(weights), task="pose")
        from .paths import cuda_available
        if not cuda_available():
            device, half = "cpu", False
        self.device, self.half, self.imgsz = device, half, imgsz
        self.desc = f"relation/{Path(weights).suffix[1:]} {imgsz}"

    def warmup(self):
        z = np.zeros((self.imgsz, self.imgsz, 3), np.uint8)
        for _ in range(3):
            self.model.predict(z, imgsz=self.imgsz, device=self.device, half=self.half, verbose=False)

    def __call__(self, frame, centre, extent, conf=0.25):
        """Rocket inferred around an exhaust at `centre` (px) whose size is `extent` (its length, px).

        Returns (nozzle, nose, score) in frame coordinates, or None. The crop is centred on the exhaust and
        large enough to contain the rocket in front of it (like the training crops: rocket+exhaust ~ 60%)."""
        h, w = frame.shape[:2]
        side = int(np.clip(2.6 * max(extent, 12.0), 96, min(h, w)))
        x0 = int(np.clip(centre[0] - side / 2, 0, w - side))
        y0 = int(np.clip(centre[1] - side / 2, 0, h - side))
        crop = frame[y0:y0 + side, x0:x0 + side]
        r = self.model.predict(crop, imgsz=self.imgsz, conf=conf, device=self.device, half=self.half,
                               verbose=False, max_det=3)[0]
        if r.keypoints is None or r.boxes is None or len(r.boxes) == 0:
            return None
        kxy = r.keypoints.xy.cpu().numpy()                  # [n, 2, 2] in crop pixels
        kc = r.keypoints.conf.cpu().numpy() if r.keypoints.conf is not None else np.ones(kxy.shape[:2])
        bs = r.boxes.conf.cpu().numpy()
        bx = r.boxes.xyxy.cpu().numpy()
        c_loc = np.asarray(centre, np.float32) - [x0, y0]
        # the instance whose box holds the tracked exhaust, most confident first
        best, best_s = None, -1.0
        for i in range(len(bs)):
            inside = bx[i, 0] - 0.1 * side <= c_loc[0] <= bx[i, 2] + 0.1 * side and \
                bx[i, 1] - 0.1 * side <= c_loc[1] <= bx[i, 3] + 0.1 * side
            s = float(bs[i] * min(kc[i]))
            if inside and s > best_s:
                best, best_s = i, s
        if best is None:
            return None
        off = np.array([x0, y0], np.float32)
        return kxy[best, 0] + off, kxy[best, 1] + off, best_s
