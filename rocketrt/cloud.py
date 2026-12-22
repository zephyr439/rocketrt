"""Cloud attributes of a rocket shot (精选 auxiliary attributes, client 2026-12-21: clouds in the picture and a rocket
hidden by cloud are negative factors; the caller filters on them).

    from rocketrt.cloud import cloud_features
    f = cloud_features(img, box, rgb=False)     # dict of measures, ~1 ms at the analysis width

Measured on a small copy of the picture (ANALYSIS_W wide). The rocket box (enlarged) and the exhaust corridor (from the
box's flame end along its long axis to the picture edge: the own plume and smoke trail are not cloud) are masked out of
the background. Cloud evidence per pixel:
  - structure: local brightness variation after removing the smooth sky gradient (cloud edges, puffs, layers); a clear
    sky and an even overcast are smooth
  - colour: clouds are neutral (R ~ B); a blue sky is blue, a twilight sky strongly coloured
Occlusion of the body: the box is split along its long axis into segments; a body seen clearly differs from the
background around it in every segment, a body partly behind cloud loses that contrast in some segments.
"""
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

ANALYSIS_W = 256
HERE = Path(__file__).resolve().parent
EMBED_ONNX = HERE / "cloud_mnv3s.onnx"     # MobileNetV3-small (ImageNet weights, torchvision), features + avgpool
MODEL_NPZ = HERE / "cloud_model.npz"       # fitted on AI-labelled development frames (outputs/backlight/cloud)
EMBED_W, EMBED_H = 224, 128
_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)
_net = None
_EPS = 1e-6


def _lum(img):
    # Rec.601 luma of a BGR float image
    return 0.114 * img[..., 0] + 0.587 * img[..., 1] + 0.299 * img[..., 2]


def _corridor_mask(h, w, box, scale):
    """Mask (uint8) of the enlarged box plus the exhaust corridor from its flame end to the picture edge."""
    x0, y0, x1, y1 = [c * scale for c in box]
    bw, bh = max(1.0, x1 - x0), max(1.0, y1 - y0)
    m = np.zeros((h, w), np.uint8)
    pad = 0.25
    cv2.rectangle(m, (int(x0 - pad * bw), int(y0 - pad * bh)), (int(x1 + pad * bw), int(y1 + pad * bh)), 1, -1)
    return m, (x0, y0, x1, y1, bw, bh)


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


_CH = ('tex_mean', 'tex_f03', 'tex_f06', 'tex_f12', 'neutral', 'sat_mean', 'b_mean', 'b_sq', 'v_mean', 'v_sq', 'edge',
       'blue', 'bright_neutral')


def cloud_features(img, box, rgb=False, width=ANALYSIS_W, small=None):
    """Measures for the cloud attributes. img: HxWx3 uint8 (BGR, or RGB with rgb=True); box: (x0, y0, x1, y1) of the
    rocket body in picture pixels. small: the thumbnail _thumb(img, width) if already made. Returns a dict of floats."""
    H, W = img.shape[:2]
    if small is None:
        small = _thumb(img, width)
    h, width = small.shape[:2]
    s = width / float(W)
    sm = small.astype(np.float32)
    if rgb:
        sm = sm[..., ::-1]
    B, G, R = sm[..., 0], sm[..., 1], sm[..., 2]
    L = 0.114 * B + 0.587 * G + 0.299 * R
    valid = L > 6.0                                          # not black letterbox bars
    m, geo = _corridor_mask(h, width, box, s)
    x0, y0, x1, y1, bw, bh = geo
    end = _flame_end(L, geo)
    if end == 'down':
        xc = 0.5 * (x0 + x1); cv2.rectangle(m, (int(xc - bw), int(y1)), (int(xc + bw), h), 1, -1)
    elif end == 'up':
        xc = 0.5 * (x0 + x1); cv2.rectangle(m, (int(xc - bw), 0), (int(xc + bw), int(y0)), 1, -1)
    elif end == 'right':
        yc = 0.5 * (y0 + y1); cv2.rectangle(m, (int(x1), int(yc - bh)), (width, int(yc + bh)), 1, -1)
    else:
        yc = 0.5 * (y0 + y1); cv2.rectangle(m, (0, int(yc - bh)), (int(x0), int(yc + bh)), 1, -1)
    bg = valid & (m == 0)
    ring = np.zeros((h, width), np.uint8)
    cv2.rectangle(ring, (int(x0 - bw), int(y0 - 0.5 * bh)), (int(x1 + bw), int(y1 + 0.5 * bh)), 1, -1)
    ringm = (ring > 0) & bg
    lv = float(np.median(L[::2, ::2][bg[::2, ::2]])) if bg.any() else float(np.median(L))
    norm = max(20.0, lv)
    sig = max(2.0, width / 24.0)
    res = L - cv2.GaussianBlur(L, (0, 0), sig)              # remove the smooth sky gradient
    tex = np.sqrt(cv2.GaussianBlur(res * res, (0, 0), 1.5)) / norm
    mx, mn = sm.max(axis=2), sm.min(axis=2)
    sat = (mx - mn) / (mx + _EPS)
    bnorm = (B - R) / (B + R + _EPS)
    edges = cv2.Canny(np.clip(L, 0, 255).astype(np.uint8), 30, 80) > 0
    vn = L / norm
    neutral = np.abs(bnorm) < 0.06
    X = np.stack([tex, tex > 0.03, tex > 0.06, tex > 0.12, neutral, sat, bnorm, bnorm * bnorm, vn, vn * vn, edges,
                  (bnorm > 0.12) & (sat > 0.15), neutral & (vn > 1.0)], axis=-1).astype(np.float32)
    f = {}
    for name, mk in (('bg', bg), ('ring', ringm)):
        mk2 = mk[::2, ::2]
        n = int(mk2.sum())
        f[name + '_frac'] = float(mk.mean())
        if n < 8:
            for k in _CH + ('b_std', 'v_std'):
                f[f'{name}_{k}'] = np.nan
            continue
        v = X[::2, ::2][mk2].mean(axis=0)
        for k, val in zip(_CH, v):
            f[f'{name}_{k}'] = float(val)
        f[name + '_b_std'] = float(np.sqrt(max(0.0, f[name + '_b_sq'] - f[name + '_b_mean'] ** 2)))
        f[name + '_v_std'] = float(np.sqrt(max(0.0, f[name + '_v_sq'] - f[name + '_v_mean'] ** 2)))
    # occlusion: per segment along the long axis, share of pixels clearly different from the ring background (body)
    xa, ya = int(max(0, np.floor(x0))), int(max(0, np.floor(y0)))
    xb, yb = int(min(width, np.ceil(x1))), int(min(h, np.ceil(y1)))
    seg_c = []
    f['box_tex'] = f['box_contrast'] = np.nan
    if xb - xa >= 2 and yb - ya >= 2 and ringm.sum() >= 20:
        rl = L[ringm]
        r_med = float(np.median(rl)); r_mad = float(np.median(np.abs(rl - r_med))) + 1.0
        rb_med = float(np.median(bnorm[ringm]))
        boxL, boxb = L[ya:yb, xa:xb], bnorm[ya:yb, xa:xb]
        d = (np.abs(boxL - r_med) > 3.0 * r_mad + 0.08 * norm) | (np.abs(boxb - rb_med) > 0.12)
        ax = 1 if bh >= bw else 0
        prof = d.mean(axis=ax)                               # per row (vertical box) or column
        for p in np.array_split(prof, 4):
            if len(p):
                seg_c.append(float(p.mean()))
        f['box_tex'] = float(tex[ya:yb, xa:xb].mean())
        f['box_contrast'] = float(np.abs(boxL - r_med).mean() / norm)
    if seg_c:
        f['seg_min'], f['seg_max'], f['seg_mean'] = min(seg_c), max(seg_c), float(np.mean(seg_c))
        f['seg_ratio'] = min(seg_c) / (max(seg_c) + 0.02)
    else:
        f['seg_min'] = f['seg_max'] = f['seg_mean'] = f['seg_ratio'] = np.nan
    f['noise'] = float(np.mean(np.abs((L - cv2.GaussianBlur(L, (0, 0), 1.0))[::2, ::2][bg[::2, ::2]]))) / norm \
        if bg.any() else np.nan
    f['box_hfrac'] = float(max(bw, bh) / h)
    f.update(_coarse(L, bnorm, bg, ringm, norm))
    return f


COARSE_W = 64


def _coarse(L, bnorm, bg, ringm, norm):
    """Large soft cloud masses: on a 64-px wide copy, fit a quadratic surface (the smooth sky gradient) to the
    background brightness and colour; a clear sky (and an even overcast) fits it, clouds leave large residuals."""
    h, w = L.shape
    cw = COARSE_W; ch = max(4, round(h * cw / w))
    Ls = cv2.resize(L, (cw, ch), interpolation=cv2.INTER_AREA)
    bs = cv2.resize(bnorm, (cw, ch), interpolation=cv2.INTER_AREA)
    ms = cv2.resize(bg.astype(np.float32), (cw, ch), interpolation=cv2.INTER_AREA) > 0.99
    rs = cv2.resize(ringm.astype(np.float32), (cw, ch), interpolation=cv2.INTER_AREA) > 0.99
    out = {}
    keys = ('q_rms', 'q_f05', 'q_f10', 'q_f20', 'qb_rms', 'qb_f05', 'q_ring_rms', 'q_ring_f10', 'qb_ring_rms')
    if ms.sum() < 30:
        return {k: np.nan for k in keys}
    yy, xx = np.mgrid[0:ch, 0:cw].astype(np.float32)
    xx = xx / cw - 0.5; yy = yy / ch - 0.5
    A = np.stack([np.ones_like(xx), xx, yy, xx * xx, yy * yy, xx * yy], axis=-1)
    Am = A[ms]
    rL = Ls - (A @ np.linalg.lstsq(Am, Ls[ms], rcond=None)[0])
    rb = bs - (A @ np.linalg.lstsq(Am, bs[ms], rcond=None)[0])
    e = np.abs(rL[ms]) / norm; eb = np.abs(rb[ms])
    out['q_rms'] = float(np.sqrt(np.mean(e * e)))
    out['q_f05'] = float((e > 0.05).mean()); out['q_f10'] = float((e > 0.10).mean()); out['q_f20'] = float((e > 0.20).mean())
    out['qb_rms'] = float(np.sqrt(np.mean(eb * eb))); out['qb_f05'] = float((eb > 0.05).mean())
    if rs.sum() >= 6:
        er = np.abs(rL[rs]) / norm
        out['q_ring_rms'] = float(np.sqrt(np.mean(er * er))); out['q_ring_f10'] = float((er > 0.10).mean())
        out['qb_ring_rms'] = float(np.sqrt(np.mean(rb[rs] ** 2)))
    else:
        out['q_ring_rms'] = out['q_ring_f10'] = out['qb_ring_rms'] = np.nan
    return out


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
    """云 / 遮挡 (auxiliary attributes of the 精选): cloud = clouds or launch smoke in the picture (0..1), occl = the
    rocket body hidden or veiled by cloud, fog, haze or smoke (0..1); the flags use the thresholds fitted at about 5 %
    false alarms on clearly clean frames. judged False: no box / box too small (as the backlight negative list)."""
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
        _model["occl_names"] = [str(n) for n in _model["occl_names"]]
    return _model


def _logit(x):
    return float(1.0 / (1.0 + np.exp(-x)))


def judge_cloud(img, box, rgb=False, min_box_frac=0.15):
    """Cloud attributes of one picture: CloudVerdict. img HxWx3 uint8 (BGR, or RGB with rgb=True); box (x0, y0, x1,
    y1) of the rocket body. Not judged when there is no box or its long side is under min_box_frac of the picture
    height (same negative list as the backlight judge)."""
    if box is None:
        return CloudVerdict(judged=False)
    H = img.shape[0]
    if max(box[2] - box[0], box[3] - box[1]) < min_box_frac * H:
        return CloudVerdict(judged=False)
    m = _get_model()
    small = _thumb(img, ANALYSIS_W)
    if rgb:
        small = np.ascontiguousarray(small[..., ::-1])
    e = frame_embedding(small)
    z = (e - m["emb_mu"]) / m["emb_sd"]
    z = (z - m["pca_mean"]) @ m["pca_comp"].T
    c = _logit(float(z @ m["cloud_coef"] + m["cloud_b"]))
    f = cloud_features(small, [v * small.shape[1] / img.shape[1] for v in box], rgb=False, small=small)
    x = np.array([f[n] for n in m["occl_names"]], np.float32)
    x = np.where(np.isnan(x), m["occl_fill"], x)
    o = _logit(float(((x - m["occl_mu"]) / m["occl_sd"]) @ m["occl_coef"] + m["occl_b"]))
    return CloudVerdict(judged=True, cloud=c, cloudy=c >= float(m["cloud_thr"]), occl=o, occluded=o >= float(m["occl_thr"]))
