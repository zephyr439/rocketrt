"""Appearance lock-on, the way range video trackers work ("correlation tracking").

Once the target is acquired, a learned template tracker (VitTrack, ~5 ms/frame on CPU) follows whatever the
target looks like right now. It does not ask "is this a rocket?" every frame, so it keeps the target when the
class detector or the exhaust-colour rules miss it: the body fading into haze, the exhaust turning pale in
cloud, a far rocket only a few pixels long.

Safety rules (a template tracker can drift onto background if it is fed its own output):
  - the template is (re)taken only from confirmed evidence: a detected body or a found exhaust flame;
  - the box size is not taken from the tracker (it bloats on faint targets): it stays at the template size;
  - an answer counts only if the tracker's own score is high enough;
  - without confirmed evidence the lock expires after `max_alone_s` (longer if the trajectory prior agrees,
    which the tracker checks).
"""
import cv2
import numpy as np


class LockOn:
    def __init__(self, onnx, fps=30.0, min_score=0.5, max_alone_s=4.0, refresh_every=10):
        cv2.setNumThreads(4)          # the DNN thread pool otherwise spins on all cores and slows the rest
        p = cv2.TrackerVit_Params()
        p.net = str(onnx)
        p.tracking_score_threshold = 0.0
        self._trk = cv2.TrackerVit_create(p)
        self.fps = fps
        self.min_score = min_score
        self.max_alone = int(max_alone_s * fps)
        self.refresh_every = refresh_every
        self.reset()

    def reset(self):
        self.kind = None        # "body" | "plume": what the template shows
        self.size = None        # template box (w, h); kept fixed between confirmations
        self.box = None         # last answer (x0, y0, x1, y1)
        self.score = 0.0
        self.alone = 0          # frames since the last confirmed evidence
        self.since = 0          # frames since the template was taken

    @property
    def active(self):
        return self.kind is not None

    def start(self, frame, box, kind):
        """Take (or refresh) the template from confirmed evidence: box = (x0, y0, x1, y1)."""
        h, w = frame.shape[:2]
        x0, y0, x1, y1 = [float(v) for v in box]
        bw, bh = max(x1 - x0, 1.0), max(y1 - y0, 1.0)
        pad = 0.1
        bw, bh = max(12.0, bw * (1 + pad)), max(12.0, bh * (1 + pad))     # tiny targets: some context
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        X0, Y0 = int(np.clip(cx - bw / 2, 0, w - 2)), int(np.clip(cy - bh / 2, 0, h - 2))
        BW, BH = int(min(bw, w - X0)), int(min(bh, h - Y0))
        if BW < 4 or BH < 4:
            return
        self._trk.init(frame, (X0, Y0, BW, BH))
        self.kind, self.size = kind, (bw, bh)
        self.box, self.score = (cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2), 1.0
        self.alone, self.since = 0, 0

    def confirm(self, frame, box, kind):
        """Confirmed evidence this frame: refresh the template when it is stale, of another kind, or off."""
        self.alone = 0
        if not self.active or kind != self.kind or self.since >= self.refresh_every or not self._agrees(box):
            self.start(frame, box, kind)

    def _agrees(self, box):
        if self.box is None:
            return False
        a, b = np.array(self.box), np.array(box, np.float64)
        ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
        iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
        inter = ix * iy
        union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
        return inter / max(union, 1e-6) >= 0.3

    def track(self, frame):
        """Follow the template into this frame. Returns (centre, score) or None when not locked / unsure."""
        if not self.active:
            return None
        self.since += 1
        self.alone += 1
        ok, bb = self._trk.update(frame)
        self.score = float(self._trk.getTrackingScore())
        if not ok or bb[2] <= 0 or bb[3] <= 0:
            self.reset()
            return None
        c = np.array([bb[0] + bb[2] / 2.0, bb[1] + bb[3] / 2.0])
        bw, bh = self.size
        self.box = (c[0] - bw / 2, c[1] - bh / 2, c[0] + bw / 2, c[1] + bh / 2)
        if self.score < self.min_score:
            return None
        return c, self.score
