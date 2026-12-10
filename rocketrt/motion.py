"""Global camera motion between consecutive frames (phase correlation on a small grey thumbnail, ~0.5 ms).

Used to tell "the rocket moved" from "the camera panned", so the tracker can keep its predictions,
distractor memory and lost-track memory anchored to the scene rather than to the screen.
Low-texture frames (clear sky) give a weak correlation peak; then the shift is reported as zero and
`reliable` is False.
"""
import cv2
import numpy as np


class CameraMotion:
    def __init__(self, width=256, min_response=0.08):
        self.w, self.min_response = width, min_response
        self.prev, self.win = None, None
        self.total = np.zeros(2)          # accumulated scene shift since reset (px, full resolution)
        self.reliable = False

    def reset(self):
        self.prev = None
        self.total[:] = 0

    def update(self, frame_bgr):
        h0, w0 = frame_bgr.shape[:2]
        s = self.w / w0
        g = cv2.cvtColor(cv2.resize(frame_bgr, (self.w, max(8, int(h0 * s))), interpolation=cv2.INTER_LINEAR),
                         cv2.COLOR_BGR2GRAY).astype(np.float32)
        if self.win is None or self.win.shape != g.shape:
            self.win = cv2.createHanningWindow((g.shape[1], g.shape[0]), cv2.CV_32F)
            self.prev = None
        shift = np.zeros(2)
        self.reliable = False
        if self.prev is not None:
            (dx, dy), resp = cv2.phaseCorrelate(self.prev, g, self.win)
            if resp >= self.min_response and abs(dx) < 0.25 * g.shape[1] and abs(dy) < 0.25 * g.shape[0]:
                shift = np.array([dx, dy]) / s
                self.reliable = True
        self.prev = g
        self.total += shift
        return shift
