"""One small network on the rocket body's crop, shared by the imaging scores (rocketrt/imaging.py, 主体成像) and the
occlusion score (rocketrt/cloud.py, 云 / 烟遮挡): MobileNetV3-small, ImageNet weights fine-tuned on AI-labelled
development frames (outputs/backlight/imaging/finetune.py), run with OpenCV's DNN module -- no other dependency.

    out = body_net(img, box)            # dict of raw outputs in the labels' units, see OUTPUTS

The crop is a square around the box, MARGIN x its long side, PX pixels; where it runs out of the picture the border
is repeated. Only the crop region is touched, so the picture size hardly matters.
"""
from pathlib import Path

import cv2
import numpy as np

PX, MARGIN = 192, 1.4
ONNX = Path(__file__).resolve().with_name("body_mnv3s.onnx")
# labels' units: o_* = the older picture rubric (0-2, q 0-10), then the imaging rubric (0-2, clear 0-10), occl 0-2
# (cloud / smoke in front of the body), haze 0-2
OUTPUTS = ("o_dark", "o_blur", "o_q", "dark", "washed", "contrast", "blur", "detail", "clear", "occl", "haze")
SCALE = np.array([2, 2, 10, 2, 2, 2, 2, 2, 10, 2, 2], np.float32)
MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255.0
STD = np.array([0.229, 0.224, 0.225], np.float32) * 255.0
_net = None


def body_crop(img, box, px=PX, margin=MARGIN):
    """px x px uint8 crop around the box, same channel order as img"""
    H, W = img.shape[:2]
    x0, y0, x1, y1 = (float(v) for v in box)
    s = max(4.0, margin * max(x1 - x0, y1 - y0))
    a, b = 0.5 * (x0 + x1 - s), 0.5 * (y0 + y1 - s)
    X0, Y0, X1, Y1 = (int(round(v)) for v in (a, b, a + s, b + s))
    cx0, cy0, cx1, cy1 = max(0, X0), max(0, Y0), min(W, max(X1, X0 + 2)), min(H, max(Y1, Y0 + 2))
    if cx1 - cx0 < 2 or cy1 - cy0 < 2:
        return np.zeros((px, px, 3), np.uint8)
    k = px / float(max(X1 - X0, 2))
    c = img[cy0:cy1, cx0:cx1]
    q = int(1.0 / (3.0 * k))                              # a very large body: every q-th pixel is still >= 3 x px
    if q > 1:
        c = c[::q, ::q]
    l, t = int(round((cx0 - X0) * k)), int(round((cy0 - Y0) * k))
    w, h = min(px - l, max(1, int(round((cx1 - cx0) * k)))), min(px - t, max(1, int(round((cy1 - cy0) * k))))
    c = cv2.resize(c, (w, h), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
    if (w, h) != (px, px):
        c = cv2.copyMakeBorder(c, t, px - t - h, l, px - l - w, cv2.BORDER_REPLICATE)
    return c


def _load():
    global _net
    if _net is None:
        _net = cv2.dnn.readNetFromONNX(str(ONNX))
        _net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    return _net


def body_net(img, box, rgb=False):
    """{output name: value in the labels' units} for the body in box (x0, y0, x1, y1), and "emb": the 576 features (for
    rocketrt.cloud.CloudWatch)"""
    c = body_crop(img, box)
    if not rgb:
        c = c[..., ::-1]
    x = ((c.astype(np.float32) - MEAN) / STD).transpose(2, 0, 1)[None]
    net = _load()
    net.setInput(np.ascontiguousarray(x))
    y, e = net.forward(["y", "e"])
    out = dict(zip(OUTPUTS, (y[0] * SCALE).tolist()))
    out["emb"] = e[0].copy()
    return out
