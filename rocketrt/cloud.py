"""Cloud attributes of a rocket shot (精选 auxiliary attributes, client 2026-12-21 / 12-22: a rocket hidden by cloud or
smoke is a negative factor, operators switch away at the first sign of it; clouds in the picture count less).

    from rocketrt.cloud import judge_cloud
    v = judge_cloud(img, box)
    v.occl, v.occluded          # 0..1 and yes / no (>= 0.5): cloud or smoke IN FRONT of the body
    v.cloud, v.cloudy           # 0..1 and yes / no: clouds or launch smoke anywhere in the picture

occl comes from the body network (rocketrt/bodynet.py, shared with rocketrt/imaging.py: pass its outputs as net= to run
it once). An even haze or fog over the whole picture is not occlusion: it lowers the contrast / 发灰发白 scores of
rocketrt/imaging.py. cloud comes from a second small network on the whole picture; clouds move slowly, once or twice a
second is enough (with_cloud=False skips it).
"""
from dataclasses import dataclass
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
    v = CloudVerdict(judged=True, occl=o, occluded=o >= 0.5)
    if with_cloud:
        small = _thumb(img, ANALYSIS_W)
        if rgb:
            small = np.ascontiguousarray(small[..., ::-1])
        z = (frame_embedding(small) - m["emb_mu"]) / m["emb_sd"]
        z = (z - m["pca_mean"]) @ m["pca_comp"].T
        v.cloud = _logit(float(z @ m["cloud_coef"] + m["cloud_b"]))
        v.cloudy = v.cloud >= float(m["cloud_thr"])
    return v
