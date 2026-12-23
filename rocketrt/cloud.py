"""Cloud attributes of a rocket shot (精选 auxiliary attributes, client 2026-12-21 / 12-22: a rocket hidden by cloud or
smoke is a negative factor, operators switch away at the first sign of it; clouds in the picture count less).

    from rocketrt.cloud import judge_cloud
    v = judge_cloud(img, box)
    v.occl, v.occluded          # 0..1 and yes / no (>= 0.5): cloud or smoke IN FRONT of the body
    v.cloud, v.cloudy           # 0..1 and yes / no: clouds or launch smoke anywhere in the picture

    watch = CloudWatch()        # one per channel: 穿云苗头, the first sign of the rocket passing into cloud
    st = watch.update(v.net, t)     # every judged picture, t in seconds; watch.update(None, t) when there is no box
    st.warning, st.since, st.score

occl comes from the body network (rocketrt/bodynet.py, shared with rocketrt/imaging.py: pass its outputs as net= to run
it once). An even haze or fog over the whole picture is not occlusion: it lowers the contrast / 发灰发白 scores of
rocketrt/imaging.py. cloud comes from a second small network on the whole picture; clouds move slowly, once or twice a
second is enough (with_cloud=False skips it).
"""
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .bodynet import body_net

ANALYSIS_W = 256
HERE = Path(__file__).resolve().parent
EMBED_ONNX = HERE / "cloud_mnv3s.onnx"     # MobileNetV3-small (ImageNet weights, torchvision), features + avgpool
MODEL_NPZ = HERE / "cloud_model.npz"       # fitted on AI-labelled development frames (outputs/backlight/cloud)
EMBED_W, EMBED_H = 224, 128
_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)
_net = None


def _flame_end(L, geo):
    """Which end of the box the flame is at: 'down', 'up', 'left', 'right' (the brighter end just outside the box)."""
    x0, y0, x1, y1, bw, bh = geo
    h, w = L.shape
    def mean_at(xa, ya, xb, yb):
        xa, xb = int(max(0, min(w - 1, xa))), int(max(1, min(w, xb)))
        ya, yb = int(max(0, min(h - 1, ya))), int(max(1, min(h, yb)))
        if xb <= xa or yb <= ya:
            return -1.0
        return float(np.percentile(L[ya:yb, xa:xb], 95))
    if bh >= bw:
        d = 0.35 * bh
        down, up = mean_at(x0, y1, x1, y1 + d), mean_at(x0, y0 - d, x1, y0)
        return 'down' if down >= up else 'up'
    d = 0.35 * bw
    right, left = mean_at(x1, y0, x1 + d, y1), mean_at(x0 - d, y0, x0, y1)
    return 'right' if right >= left else 'left'


def _thumb(img, width):
    """Exact halvings (2x2 box average, cheap) down to < 2x width, then area resize to width."""
    h, w = img.shape[:2]
    while w >= 2 * width:
        img = cv2.resize(img, (w // 2, h // 2), interpolation=cv2.INTER_LINEAR)
        h, w = img.shape[:2]
    if w == width:
        return img
    return cv2.resize(img, (width, max(8, round(h * width / w))), interpolation=cv2.INTER_AREA)


# ---- learned scores ---------------------------------------------------------------------------------------------
def _get_net():
    global _net
    if _net is None:
        _net = cv2.dnn.readNetFromONNX(str(EMBED_ONNX))
        _net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    return _net


def frame_embedding(small_bgr):
    """576-d MobileNetV3-small embedding of the whole picture (from the BGR thumbnail), ~2 ms on one CPU thread."""
    x = cv2.resize(small_bgr, (EMBED_W, EMBED_H), interpolation=cv2.INTER_AREA)[..., ::-1].astype(np.float32) / 255.0
    x = ((x - _MEAN) / _STD).transpose(2, 0, 1)[None].copy()
    net = _get_net()
    net.setInput(x)
    return net.forward()[0].astype(np.float32)


@dataclass
class CloudVerdict:
    """云 / 遮挡: cloud = clouds or launch smoke in the picture (0..1), occl = cloud or smoke in front of the rocket body
    (0..1, >= 0.5 = occluded). judged False: no box / box too small (as the backlight negative list)."""
    judged: bool
    cloud: float = None
    cloudy: bool = None
    occl: float = None
    occluded: bool = None
    net: dict = field(default=None, repr=False)      # body network outputs (for CloudWatch, rocketrt.imaging)

    @property
    def cloud_zh(self):
        return "画面有云/烟" if self.cloudy else ""

    @property
    def occl_zh(self):
        return "箭体被遮挡" if self.occluded else ""


_model = None


def _get_model():
    global _model
    if _model is None:
        z = np.load(MODEL_NPZ, allow_pickle=False)
        _model = {k: z[k] for k in z.files}
    return _model


def _logit(x):
    return float(1.0 / (1.0 + np.exp(-x)))


def judge_cloud(img, box, rgb=False, min_box_frac=0.15, net=None, with_cloud=True):
    """Cloud attributes of one picture: CloudVerdict. img HxWx3 uint8 (BGR, or RGB with rgb=True); box (x0, y0, x1,
    y1) of the rocket body; net: bodynet.body_net() outputs of the same picture if already computed. Not judged when
    there is no box or its long side is under min_box_frac of the picture height (as the backlight judge)."""
    if box is None or max(box[2] - box[0], box[3] - box[1]) < min_box_frac * min(img.shape[:2]):
        return CloudVerdict(judged=False)
    m = _get_model()
    if net is None:
        net = body_net(img, box, rgb)
    o = float(np.interp(net["occl"], m["occl_cal_x"], m["occl_cal_y"]))
    v = CloudVerdict(judged=True, occl=o, occluded=o >= 0.5, net=net)
    if with_cloud:
        small = _thumb(img, ANALYSIS_W)
        if rgb:
            small = np.ascontiguousarray(small[..., ::-1])
        z = (frame_embedding(small) - m["emb_mu"]) / m["emb_sd"]
        z = (z - m["pca_mean"]) @ m["pca_comp"].T
        v.cloud = _logit(float(z @ m["cloud_coef"] + m["cloud_b"]))
        v.cloudy = v.cloud >= float(m["cloud_thr"])
    return v


@dataclass
class CloudState:
    """穿云 state of one channel: warning from the first sign until the body has been clear again for CloudWatch.CLEAR_S"""
    warning: bool
    score: float                 # 0..1, >= 0.5 = this picture shows cloud / smoke newly in front of the body
    since: float = None          # when the warning began (seconds, the caller's clock)
    lost: bool = False           # the body's box was lost while the warning was on (the rocket is in the cloud)

    @property
    def zh(self):
        return ("在云中" if self.lost else "穿云") if self.warning else ""


class CloudWatch:
    """First sign of the rocket passing into cloud, one object per channel. A single picture cannot tell a body just
    veiled by thin cloud from one that has been pale in haze all along, so the body is compared with itself about one
    second earlier: a small head on the body network's features now and their change (the network runs once per judged
    picture), plus the occlusion score of the picture. A warning needs two of three (at 12 pictures per second three of four) judged pictures in a row, one very
    clear one, or a box lost right after a veiled picture (call update(None, t) while there is no box). Judge at 5-6 pictures per second: from the first contact to a hidden body it takes only 0.5-1 s.
    Trained on checked passages and on clouds blended into clean footage (outputs/backlight/cloud/pair_net.py).
    A warning only starts once the body has been judged for HIST_S: a first picture has no "before" (2026-12-23). A further
    condition, a fall of the clarity score, helped on the development clips only and was taken out again (round 29)."""
    BACK_S, BACK_MIN, BACK_MAX, KEEP_S, CLEAR_S, LOST_S = 1.0, 0.75, 1.45, 1.6, 1.0, 0.3
    HIST_S, GAP_S = 0.12, 1.0

    def __init__(self, need=2, last=3):
        """a warning needs `need` of the `last` pictures: 2 of 3 at 6 pictures per second, 3 of 4 at 12 (ChannelShot)"""
        self.need, self.last = need, last
        self.reset()

    def reset(self):
        """new shot / other camera on this channel"""
        self.hist = deque()              # (t, embedding)
        self.hot = deque(maxlen=self.last)       # (t, score >= 0.5, a warning may start)
        self.first = self.t_box = None   # first / last picture with a judged body
        self.since = self.last_hot = None

    def _may_start(self, t):
        """is there a "before"?"""
        if self.first is None or (self.t_box is not None and t - self.t_box > self.GAP_S):
            self.first = t
        self.t_box = t
        return t - self.first >= self.HIST_S - 1e-6

    def update(self, net, t):
        """net: bodynet.body_net() outputs of a judged picture (CloudVerdict.net / ImagingVerdict.raw), or None when the
        body has no box; t: seconds, increasing. Returns CloudState."""
        if net is None:
            # a dense cloud can swallow the rocket within one or two pictures: the box is gone right after a picture
            # that already showed the veil
            if self.since is None and self.hot and self.hot[-1][1] and self.hot[-1][2] and self.LOST_S <= t - self.hot[-1][0] <= 3 * self.LOST_S:
                self.since = self.last_hot = t
            return CloudState(self.since is not None, 0.0, self.since, lost=self.since is not None)
        m, e = _get_model(), net["emb"]
        while self.hist and t - self.hist[0][0] > self.KEEP_S:
            self.hist.popleft()
        back = [h for h in self.hist if self.BACK_MIN <= t - h[0] <= self.BACK_MAX]
        p = min(back, key=lambda h: abs(t - h[0] - self.BACK_S))[1] if back else (self.hist[0][1] if self.hist else e)
        self.hist.append((t, e))
        x = m["pair_w1"] @ np.concatenate([e, e - p]) + m["pair_b1"]
        x = x * np.clip(x / 6.0 + 0.5, 0.0, 1.0)                           # hard swish
        s = _logit(float(m["pair_w2"] @ x + m["pair_b2"])) + 0.5 * net["occl"]
        score = float(np.interp(s, m["watch_x"], (0.0, 0.5, 0.9, 1.0)))
        hot = score >= 0.5
        may = self._may_start(t)
        self.hot.append((t, hot, may))
        on = may and (score >= 0.9 or (hot and sum(h for u, h, _ in self.hot if t - u < 0.6) >= self.need))
        if hot and (on or self.since is not None):
            self.last_hot = t
            if self.since is None:
                self.since = t
        elif self.since is not None and t - self.last_hot >= self.CLEAR_S:
            self.since = None
        return CloudState(self.since is not None, score, self.since)
