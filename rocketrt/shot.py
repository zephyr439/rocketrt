"""One call for every judgement of a rocket shot (精选, after lift-off): each picture is measured once.

    from rocketrt.shot import judge_shot
    s = judge_shot(img, box)                # or judge_shot(img_rgb, box, rgb=True)
    s.backlight                             # rocketrt.backlight.BacklightVerdict  逆光: level, score 0..1, confidence
    s.imaging                               # rocketrt.imaging.ImagingVerdict      主体成像: clear 0..10, five problems 0..1
    s.cloud                                 # rocketrt.cloud.CloudVerdict          云 / 遮挡
    s.summary_zh()                          # e.g. "清晰度 7.8 | 正常 | 无遮挡"

Video: one ChannelShot per camera, steady numbers (single pictures jump by a few tenths of a point):

    ch = ChannelShot()                      # judges about 6 pictures per second, whatever the frame rate
    st = ch.update(img, box, t)             # every frame; box None when the detector found nothing; t in seconds
    st.judged, st.backlight.backlit, st.imaging.clear, st.imaging.unclear, st.imaging.problems_zh, st.occluded
    st.ready, st.why_zh                     # may be picked as far as the target goes: gone at once when the camera turns away, back when the target stays (过顶)
    st.shake                                # 晃动: how far the rocket jumps to and fro in the picture, % of its height; smaller = steadier
    st.warning                              # 穿云苗头: the first sign of passing into cloud (rocketrt.cloud.CloudWatch)
    st.as_dict()                            # plain numbers for a log or another program

The three are separate: the caller decides which of them count for a customer (client 2026-12-21).
"""
from collections import deque
from dataclasses import dataclass, field, replace

import numpy as np

from . import backlight as _bl
from .bodynet import body_net
from .cloud import CloudState, CloudVerdict, CloudWatch, _get_model as _cloud_model, judge_cloud
from .imaging import DIMS, ImagingVerdict, clear_threshold, judge_imaging
from .steady import WHY_ZH, ShakeMeter, TargetGate


@dataclass
class ShotVerdict:
    backlight: object
    imaging: ImagingVerdict
    cloud: CloudVerdict
    analysis: object = field(default=None, repr=False)      # rocketrt.backlight.Backlight: measurements, rule scores (for ChannelJudge)

    @property
    def judged(self):
        return self.imaging.judged

    def summary_zh(self):
        if not self.judged:
            return self.backlight.skip_zh
        p = [f"清晰度 {self.imaging.clear:.1f}" + (f"（{'、'.join(self.imaging.problems_zh)}）" if self.imaging.problems_zh else ""),
             self.backlight.level_name, self.cloud.occl_zh or "无遮挡"]
        if self.cloud.cloud_zh:
            p.append(self.cloud.cloud_zh)
        return " | ".join(p)


def judge_shot(img, box, rgb=None, min_box_frac=None, with_cloud=True):
    """ShotVerdict of one picture (HxWx3 uint8) and the rocket body's box (x0, y0, x1, y1) in pixels, or None.
    with_cloud=False skips "clouds somewhere in the picture" (about 3 ms; once a second is enough), not the occlusion"""
    rgb = _bl.INPUT_RGB if rgb is None else rgb
    bl = _bl.analyze(img, _bl.targets_from_boxes([box], img.shape) if box is not None else None, min_box_frac=min_box_frac, rgb=rgb)
    bv = bl.backlight_verdict()
    if not bl.judged:
        return ShotVerdict(bv, ImagingVerdict(judged=False, skip=bl.skip), CloudVerdict(judged=False), bl)
    net = bl.net or body_net(img, box, rgb)
    return ShotVerdict(bv, judge_imaging(img, box, bl=bl, net=net, rgb=rgb, min_box_frac=min_box_frac),
                       judge_cloud(img, box, rgb=rgb, min_box_frac=_bl.MIN_BOX_FRAC if min_box_frac is None else min_box_frac, net=net, with_cloud=with_cloud), bl)


class CutDetector:
    """True on the first picture after a shot cut: the median change of a 32 x 18 point sample against the picture before
    jumps far above the channel's usual change, or picture and colours change completely at once (a fast moving camera has a
    high usual change; its colours stay). A rocket flying into cloud changes the picture over many frames, a cut in one. A
    fixed camera never cuts; broadcast footage does. 504 clips, 515 cuts seen at the full frame rate, judged 6 times a second:
    92 % found (88 % without the second rule, 2026-12-23). A few microseconds per picture."""
    MIN_STEP, TIMES = 14.0, 8.0
    BIG_STEP, BIG_HIST = 25.0, 0.35         # median change of the points; share of the points whose colour class changed

    def __init__(self):
        self.last, self.hist, self.steps = None, None, deque(maxlen=25)

    def update(self, img):
        h, w = img.shape[:2]
        s = img[h // 36::max(1, h // 18), w // 64::max(1, w // 32)].astype(np.int16)
        q = (s >> 6).reshape(-1, 3)
        g = np.bincount(q[:, 0] * 16 + q[:, 1] * 4 + q[:, 2], minlength=64) / len(q)
        prev, self.last, hist, self.hist = self.last, s, self.hist, g
        if prev is None or prev.shape != s.shape:
            return prev is not None
        step = float(np.median(np.abs(s - prev).max(axis=2)))
        usual = float(np.median(self.steps)) if len(self.steps) >= 3 else 2.0
        cut = step >= self.MIN_STEP and step > self.TIMES * max(usual, 1.0)
        cut = cut or (step >= self.BIG_STEP and float(np.abs(g - hist).sum()) / 2 >= self.BIG_HIST)
        self.steps.append(min(step, 3.0 * max(usual, 1.0)))
        return cut


@dataclass
class ShotState:
    """steady verdict of one channel at one moment (ChannelShot.update)"""
    t: float
    judged: bool                                 # False: no box or box too small right now -> 未检测
    skip: str = None                             # why not judged (rocketrt.backlight.SKIP_ZH key)
    backlight: object = None                     # BacklightVerdict, smoothed with hysteresis (rocketrt.backlight.ChannelJudge)
    imaging: ImagingVerdict = None               # smoothed clarity and problems; unclear and problems_zh with hysteresis
    occl: float = None                           # 0..1 cloud / smoke in front of the body
    occluded: bool = None
    cloud: float = None                          # 0..1 clouds / smoke anywhere in the picture (once a second)
    cloudy: bool = None
    watch: CloudState = None
    ready: bool = False                          # the target is in view and has stayed (rocketrt.steady.TargetGate), looked at on every frame
    why: str = "no_target"                       # ok, or why not: no_target, turning, cloud, confirming, small
    size: float = None                           # long side of the box / picture height
    edge: float = None                           # 0..1: the body lies at the picture's edge (1 = touches it, probably cut off; 0 = at least EDGE_FREE of the height away)
    shake: float = None                          # % of the picture height (rocketrt.steady.ShakeMeter); None: less than a second of path
    raw: ShotVerdict = field(default=None, repr=False)      # the last judged picture alone

    @property
    def warning(self):
        """穿云苗头 (stays on while the rocket is in the cloud and its box is lost)"""
        return bool(self.watch is not None and self.watch.warning)

    @property
    def why_zh(self):
        return WHY_ZH.get(self.why, "")

    def as_dict(self):
        d = dict(t=round(float(self.t), 3), judged=self.judged, warning=self.warning, ready=self.ready, why=self.why)
        if self.shake is not None:
            d["shake"] = round(self.shake, 3)
        if self.size is not None:
            d["size"], d["edge"] = round(self.size, 3), round(self.edge, 3)
        if self.judged:
            b, m = self.backlight, self.imaging
            d.update(backlit=bool(b.backlit), backlight=round(float(b.score), 3), confidence=round(float(b.confidence), 3), clear=round(m.clear, 2),
                     unclear=bool(m.unclear), **{k: round(getattr(m, k), 3) for k in DIMS}, occl=round(self.occl, 3), occluded=bool(self.occluded))
            if m.soft is not None:
                d["soft"] = round(m.soft, 2)
            if self.cloud is not None:
                d["cloud"] = round(float(self.cloud), 3)
        else:
            d["skip"] = self.skip
        return d

    def summary_zh(self):
        w = self.watch.zh if self.watch is not None else ""
        if not self.judged:
            return w or (self.why_zh if self.why == "turning" else "") or _bl.SKIP_ZH.get(self.skip, "")
        p = [f"清晰度 {self.imaging.clear:.1f}" + (f"（{'、'.join(self.imaging.problems_zh)}）" if self.imaging.problems_zh else ""),
             self.backlight.level_name, "箭体被遮挡" if self.occluded else "无遮挡"]
        if self.shake is not None:
            p.append(f"晃动 {self.shake:.1f}%")
        return " | ".join(p + ([w] if w else []) + ([self.why_zh] if self.why == "confirming" else []))


@dataclass
class _SteadyImaging(ImagingVerdict):
    """ImagingVerdict whose list of problems is the smoothed one with hysteresis"""
    on: tuple = ()

    @property
    def main(self):
        return max(self.on, key=lambda d: getattr(self, d)) if self.on else None

    @property
    def problems_zh(self):
        from .imaging import DIMS_ZH
        return [DIMS_ZH[k] for k in sorted(self.on, key=lambda d: -getattr(self, d))]


class ChannelShot:
    """All judgements of one camera, steady over time. Every number is the median of the last three judged pictures, then an
    exponential average (alpha); "unclear" and the problems change only a little beyond their thresholds. 481 development
    clips (97 min, 6 pictures per second): "unclear" changes 17.5 times a minute on single pictures, 2.7 with this; mean
    distance to the median of the two seconds around, which needs the future: 0.22 -> 0.15 points. A cut in the picture
    or HOLD_S without a box starts afresh. One object per camera; not thread-safe.
    every_s: seconds between judged pictures (update() in between returns the last state); cloud_every_s: how often to look
    for clouds in the whole picture (None = never, saves about 3 ms each time). quick_s: the cloud warning looks again this
    long after a judged picture (about 12 looks a second in all; None = only the judged pictures, slower warnings).
    gate, shake: ready / why and the shake figure; both look at every frame (about 0.6 ms), so call update() for every frame."""
    HOLD_S, CLEAR_BAND, DIM_BAND, EDGE_FREE, GEO_S = 1.0, 0.3, 0.12, 0.04, 0.8

    def __init__(self, every_s=0.16, cloud_every_s=1.0, alpha=0.4, rgb=None, min_box_frac=None, detect_cuts=True, quick_s=0.06, gate=True, shake=True):
        self.every_s, self.cloud_every_s, self.alpha, self.rgb, self.min_box_frac = every_s, cloud_every_s, alpha, rgb, min_box_frac
        self.cuts, self.watch = CutDetector() if detect_cuts else None, None
        self.quick_s, self.t_quick = quick_s, None
        self.watch = self._new_watch()
        self.gate, self.meter = TargetGate() if gate else None, ShakeMeter() if shake else None
        self.state, self.t_next, self.geo = None, None, deque()
        self.reset()

    def reset(self):
        """new shot on this camera (called by itself on a cut)"""
        self.bl = _bl.ChannelJudge(every=1, rgb=self.rgb, min_box_frac=self.min_box_frac)
        self.last3, self.ema, self.unclear, self.on = deque(maxlen=3), None, None, set()
        self.t_box = self.t_cloud = self.cloud = self.cloudy = None
        self.cloud3 = deque(maxlen=3)
        self.watch.reset()

    def _new_watch(self):
        return CloudWatch() if self.quick_s is None else CloudWatch(need=3, last=4)

    def _quick_look(self, img, box, t):
        """between two judged pictures: look once more for cloud. Only the body network runs (about 5 ms) and only the
        warning can change; from the first contact to a hidden body it takes only 0.5-1 s"""
        s = self.state
        if self.t_quick is None or t < self.t_quick - 1e-6 or not s.judged or _bl.skip_reason(img.shape, box, self.min_box_frac):
            return s
        self.t_quick = t + self.quick_s
        if self.cuts is not None and self.cuts.update(img):
            self.reset()
            if self.meter is not None:
                self.meter.reset()
            return s
        self.state = replace(s, watch=self.watch.update(body_net(img, box, _bl.INPUT_RGB if self.rgb is None else self.rgb), t))
        return self.state

    def update(self, img, box, t):
        """ShotState; img HxWx3 uint8, box (x0, y0, x1, y1) in pixels or None, t seconds (increasing)"""
        s = self._judge(img, box, t)
        k = {}
        if self.meter is not None:
            k["shake"] = self.meter.update(img, box, t)
        if self.gate is not None:
            k["ready"] = self.gate.update(img, box, t, usable=None if box is None else not _bl.skip_reason(img.shape, box, self.min_box_frac), cloud=s.warning)
            k["why"] = self.gate.why
        else:
            k["ready"], k["why"] = s.judged, "ok" if s.judged else "no_target"
        while self.geo and t - self.geo[0][0] > self.GEO_S:
            self.geo.popleft()
        if box is not None:
            h, w = img.shape[:2]
            self.geo.append((t, max(box[2] - box[0], box[3] - box[1]) / h, np.clip(1 - min(box[0], box[1], w - box[2], h - box[3]) / (self.EDGE_FREE * h), 0, 1)))
        k["size"], k["edge"] = np.median(np.array(self.geo)[:, 1:], axis=0).tolist() if self.geo and box is not None else (None, None)
        self.state = replace(s, **k)
        return self.state

    def _judge(self, img, box, t):
        if self.t_next is not None and self.state is not None and self.state.t <= t < self.t_next - 1e-6:
            return self._quick_look(img, box, t)
        self.t_next, self.t_quick = t + self.every_s, None if self.quick_s is None else t + self.quick_s
        if self.cuts is not None and self.cuts.update(img):
            self.reset()
            if self.meter is not None:
                self.meter.reset()
        look = self.cloud_every_s is not None and (self.t_cloud is None or t - self.t_cloud >= self.cloud_every_s)
        s = judge_shot(img, box, rgb=self.rgb, min_box_frac=self.min_box_frac, with_cloud=look)
        if not s.judged:
            if self.t_box is not None and t - self.t_box > self.HOLD_S:
                keep = self.watch                                   # a warning stays on while the rocket is in the cloud
                self.watch = self._new_watch()
                self.reset()
                self.watch = keep
            self.state = ShotState(t, False, skip=s.imaging.skip, watch=self.watch.update(None, t), raw=s)
            return self.state
        self.t_box = t
        if look:
            self.cloud3.append(s.cloud.cloud)                                # one look a second, the median of three
            self.t_cloud, self.cloud = t, float(np.median(self.cloud3))
            self.cloudy = bool(self.cloud >= float(_cloud_model()["cloud_thr"]))
        self.bl.feed(s.analysis)
        self.last3.append([s.imaging.clear, *(getattr(s.imaging, d) for d in DIMS), s.cloud.occl])
        m = np.median(np.array(self.last3), axis=0)
        self.ema = m if self.ema is None else (1 - self.alpha) * self.ema + self.alpha * m
        c, thr = float(self.ema[0]), clear_threshold()
        self.unclear = c < thr if self.unclear is None else c < thr + (self.CLEAR_BAND if self.unclear else -self.CLEAR_BAND)
        for d, x in zip(DIMS, self.ema[1:]):
            (self.on.add if x >= 0.5 + (-self.DIM_BAND if d in self.on else self.DIM_BAND * (len(self.last3) > 1)) else self.on.discard)(d)
        im = _SteadyImaging(clear=c, unclear=bool(self.unclear), **{d: float(x) for d, x in zip(DIMS, self.ema[1:6])}, raw=s.imaging.raw, soft=s.imaging.soft, on=tuple(d for d in DIMS if d in self.on))
        self.state = ShotState(t, True, backlight=self.bl.backlight_verdict(), imaging=im, occl=float(m[6]), occluded=bool(m[6] >= 0.5),
                               cloud=self.cloud, cloudy=self.cloudy, watch=self.watch.update(s.imaging.raw, t), raw=s)
        return self.state
