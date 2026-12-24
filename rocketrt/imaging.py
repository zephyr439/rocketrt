"""主体成像: how clearly is the rocket body imaged? Separate from the backlight judge (client 2026-12-21 / 12-22: 逆光
and 主体成像 are two judgements; low light, under-exposure, fog and the like make the body low in contrast, grey or
whitish, blurred, dark or without detail, and such shots are rejected -- a smaller but clear rocket is preferred;
every dimension needs its own number).

    from rocketrt.imaging import judge_imaging
    v = judge_imaging(img, box)             # box = (x0, y0, x1, y1) of the rocket body
    v.clear                                 # 0..10 清晰度 (10 = crisp, well exposed, rich detail)
    v.dark, v.washed, v.contrast, v.blur, v.detail     # 0..1 each: 0 = no problem, >= 0.5 = a clear problem, 1 = severe
    v.unclear, v.main_zh, v.problems_zh     # reject?, the main problem, every problem >= 0.5

Size on screen, a beautiful sky, clouds in the background and backlight as such do not enter the scores (only what the
light does to the body). Input to the scores: the body network (rocketrt/bodynet.py) and the measurements the backlight
judge takes anyway; pass its result (bl=backlight.analyze(...)) to save measuring twice.
Fitted on AI-labelled development frames (labellers are AI models, not people): outputs/backlight/imaging, README 2.9.
"""
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from . import backlight as _bl
from .bodynet import OUTPUTS, body_net

MODEL_NPZ = Path(__file__).resolve().with_name("imaging_model.npz")
DIMS = ("dark", "washed", "contrast", "blur", "detail")
DIMS_ZH = {"dark": "主体偏暗", "washed": "发灰发白", "contrast": "对比度低", "blur": "主体模糊", "detail": "细节不清"}
_M = None


@dataclass
class ImagingVerdict:
    judged: bool = True
    skip: str = None                 # why not judged (backlight.SKIP_ZH key: "no_box", "box_small")
    clear: float = None              # 0..10 清晰度
    unclear: bool = None             # clear below the reject threshold (about 5 % false alarms on clearly clear shots)
    dark: float = None               # 0..1 severities, >= 0.5 = a clear problem
    washed: float = None
    contrast: float = None
    blur: float = None
    detail: float = None
    soft: float = None               # edge width in pixels of a 1080-line picture (edge_width): out of focus from about 4
    raw: dict = field(default_factory=dict)      # body network outputs (labels' units), incl. occl for rocketrt.cloud

    def dims(self):
        return {k: getattr(self, k) for k in DIMS}

    @property
    def main(self):
        """key of the strongest problem (None when none reaches 0.5)"""
        if not self.judged:
            return None
        k = max(DIMS, key=lambda d: getattr(self, d))
        return k if getattr(self, k) >= 0.5 else None

    @property
    def main_zh(self):
        return DIMS_ZH.get(self.main, "")

    @property
    def problems_zh(self):
        return [DIMS_ZH[k] for k in sorted(DIMS, key=lambda d: -getattr(self, d)) if getattr(self, k) >= 0.5] if self.judged else []


def _model():
    global _M
    if _M is None:
        z = np.load(MODEL_NPZ, allow_pickle=False)
        _M = {k: z[k] for k in z.files}
        _M["names"] = [str(n) for n in _M["names"]]
        _M["outs"] = [str(n) for n in _M["outs"]]
        _M["rows"] = np.arange(_M["feat"].shape[0])
    return _M


def _predict(x):
    """raw predictions of every output (labels' units): mean of a linear model and boosted trees"""
    M = _model()
    lin = M["lin_b"] + M["lin_w"] @ ((x - M["mu"]) / M["sd"])
    r, i = M["rows"], np.zeros(len(M["rows"]), np.int64)
    for _ in range(int(M["depth"])):
        i = np.where(M["leaf"][r, i], i, np.where(x[M["feat"][r, i]] <= M["thr"][r, i], M["left"][r, i], M["right"][r, i]))
    tree = M["base"] + np.bincount(M["out_of"], weights=M["val"][r, i], minlength=len(M["base"]))
    return 0.5 * (lin + tree)


def clear_threshold():
    """clarity below this = unclear (reject)"""
    return float(_model()["clear_thr"])


def features(bl, net):
    """model input: the backlight judge's measurements, then the body network's outputs"""
    M = _model()
    f = dict(bl.feats)
    f.update({"lg_" + k: v for k, v in bl.qfactors.items()})
    f["quality"] = bl.quality_measured if bl.quality_measured is not None else bl.quality
    f.update({"net_" + k: net[k] for k in OUTPUTS})
    x = np.array([np.nan if f.get(n) is None else f[n] for n in M["names"]], np.float64)
    return np.where(np.isfinite(x), x, M["fill"])


# out of focus: edge width (pixels of a 1080-line picture, as edge_width() reads it) -> the clarity cannot be higher than, the blur not lower than
SOFT_CLEAR = ((3.6, 10.0), (4.2, 8.0), (5.5, 5.8), (8.0, 3.5), (11.0, 2.0))
SOFT_BLUR = ((3.6, 0.0), (4.2, 0.25), (5.2, 0.5), (8.0, 0.9), (10.0, 1.0))


def edge_width(img, box, side=560):
    """How soft the body's outlines are, in pixels of a 1080-line picture: 1-1.5 = sharp, 2.5 = an enlarged standard definition
    picture, above about 4 = out of focus or smeared (a Gaussian of 3 / 6 / 12 pixels reads 3 / 6 / 9.5); None: too small.
    The body network sees the rocket shrunk to 192 pixels, so a LARGE rocket out of focus looks sharp to it; this looks at the
    picture's own pixels, in the middle `side` x `side` pixels of the box. The edges are those with the most contrast over several
    pixels (outlines, bands; not the texture a video codec leaves). Blurring an edge once more with a known width lowers its
    gradient by a factor that gives the width it had already: independent of contrast, darkness and haze. About 1.5 ms."""
    h, w = img.shape[:2]
    x0, y0, x1, y1 = box
    m = max(12.0, 0.15 * min(x1 - x0, y1 - y0))
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    a, b = min((x1 - x0) / 2 + m, side / 2), min((y1 - y0) / 2 + 0.6 * m, side / 2)
    X0, Y0, X1, Y1 = int(max(0, cx - a)), int(max(0, cy - b)), int(min(w, cx + a)), int(min(h, cy + b, y1 - 0.03 * (y1 - y0)))
    if X1 - X0 < 16 or Y1 - Y0 < 16:
        return None
    G, got = [cv2.GaussianBlur(np.ascontiguousarray(img[Y0:Y1, X0:X1, 1]).astype(np.float32), (0, 0), 0.7)], []
    for ax in (0, 1):                                                      # edges across, edges along
        width = strength = None
        for lv in range(4):                                                # wide edges are measured in smaller copies
            if lv >= len(G):
                if min(G[-1].shape) < 24:
                    break
                G.append(cv2.resize(G[-1], (G[-1].shape[1] // 2, G[-1].shape[0] // 2), interpolation=cv2.INTER_AREA))
            v = _edge_level(G[lv], ax)
            if v is None:
                break
            width, strength = v[0] * 2 ** lv, strength or v[1]
            if v[0] < 2.2:
                break
        if width is not None:
            got.append((width, strength))
    if not got:
        return None
    top = max(g[1] for g in got)
    return float(max(g[0] for g in got if g[1] >= 0.35 * top)) * 1080.0 / h        # a direction with only faint edges says nothing


def _edge_level(g, ax, s0=1.5, coarse=3.0):
    d = dict(ddepth=cv2.CV_32F, dx=1 - ax, dy=ax, scale=0.125)
    far = np.abs(cv2.Sobel(cv2.GaussianBlur(g, (0, 0), coarse), **d))
    peak = far >= cv2.dilate(far, np.ones((1, 9) if ax == 0 else (9, 1), np.uint8)) - 1e-6
    v = far[peak]
    n = int(min(max(20, 0.5 * g.shape[ax]), v.size))
    if n < 12:
        return None
    t = max(float(np.partition(v, -n)[-n]), 0.35)
    q = peak & (far >= t)
    if int(q.sum()) < 12:
        return None
    near = np.ones((1, 7) if ax == 0 else (7, 1), np.uint8)                 # the steepest step next to each edge, as it is and blurred once more
    a = cv2.dilate(np.abs(cv2.Sobel(g, **d)), near)[q]
    c = cv2.dilate(np.abs(cv2.Sobel(cv2.GaussianBlur(g, (0, 0), s0), **d)), near)[q]
    r2 = np.maximum(a / np.maximum(c, 1e-3), 1.0005) ** 2
    return float(np.sqrt(max(np.percentile(s0 ** 2 / (r2 - 1), 35) - 0.49, 0.0))), t


def judge_imaging(img, box, bl=None, net=None, rgb=None, min_box_frac=None):
    """ImagingVerdict of one picture. img HxWx3 uint8, BGR (rgb=True: RGB; default as backlight.INPUT_RGB). box: the
    rocket body, xyxy pixels. bl: backlight.analyze() result of the same picture, net: bodynet.body_net() outputs, if
    already computed. No box, or a box under min_box_frac of the picture height (default 15 %): not judged."""
    rgb = _bl.INPUT_RGB if rgb is None else rgb
    skip = _bl.skip_reason(img.shape, box, min_box_frac)
    if skip:
        return ImagingVerdict(judged=False, skip=skip)
    if bl is None:
        bl = _bl.analyze(img, _bl.targets_from_boxes([box], img.shape), min_box_frac=min_box_frac, rgb=rgb)
    if net is None:
        net = body_net(img, box, rgb)
    M = _model()
    p = _predict(features(bl, net))
    v = ImagingVerdict(raw=net)
    for j, o in enumerate(M["outs"]):
        s = float(np.interp(p[j], M["cal_x"][j], M["cal_y"][j]))
        setattr(v, o, s)
    v.soft = edge_width(img, box)
    if v.soft is not None and v.soft > SOFT_CLEAR[0][0]:
        v.clear = min(v.clear, float(np.interp(v.soft, *zip(*SOFT_CLEAR))))
        v.blur = max(v.blur, float(np.interp(v.soft, *zip(*SOFT_BLUR))))
    v.unclear = bool(v.clear < float(M["clear_thr"]))
    return v
