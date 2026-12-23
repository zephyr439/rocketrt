"""One call for every judgement of a rocket shot (精选, after lift-off): each picture is measured once.

    from rocketrt.shot import judge_shot
    s = judge_shot(img, box)                # or judge_shot(img_rgb, box, rgb=True)
    s.backlight                             # rocketrt.backlight.BacklightVerdict  逆光: level, score 0..1, confidence
    s.imaging                               # rocketrt.imaging.ImagingVerdict      主体成像: clear 0..10, five problems 0..1
    s.cloud                                 # rocketrt.cloud.CloudVerdict          云 / 遮挡
    s.summary_zh()                          # e.g. "清晰度 7.8 | 正常 | 无遮挡"

    watch = rocketrt.cloud.CloudWatch()     # one per channel: first sign of passing into cloud
    st = watch.update(s.imaging.raw if s.judged else None, t)        # t in seconds, every judged picture (5-6 per second)

The three are separate: the caller decides which of them count for a customer (client 2026-12-21).
"""
from collections import deque
from dataclasses import dataclass

import numpy as np

from . import backlight as _bl
from .bodynet import body_net
from .cloud import CloudVerdict, judge_cloud
from .imaging import ImagingVerdict, judge_imaging


@dataclass
class ShotVerdict:
    backlight: object
    imaging: ImagingVerdict
    cloud: CloudVerdict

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
        return ShotVerdict(bv, ImagingVerdict(judged=False, skip=bl.skip), CloudVerdict(judged=False))
    net = bl.net or body_net(img, box, rgb)
    return ShotVerdict(bv, judge_imaging(img, box, bl=bl, net=net, rgb=rgb, min_box_frac=min_box_frac),
                       judge_cloud(img, box, rgb=rgb, min_box_frac=_bl.MIN_BOX_FRAC if min_box_frac is None else min_box_frac, net=net, with_cloud=with_cloud))


class CutDetector:
    """True on the first picture after a shot cut: the median change of a 32 x 18 point sample against the picture before
    jumps far above the channel's usual change (a rocket flying into cloud changes the picture over many frames, a cut
    in one). A fixed camera never cuts; broadcast footage does. A few microseconds per picture."""
    MIN_STEP, TIMES = 14.0, 8.0

    def __init__(self):
        self.last, self.steps = None, deque(maxlen=25)

    def update(self, img):
        h, w = img.shape[:2]
        s = img[h // 36::max(1, h // 18), w // 64::max(1, w // 32)].astype(np.int16)
        prev, self.last = self.last, s
        if prev is None or prev.shape != s.shape:
            return prev is not None
        step = float(np.median(np.abs(s - prev).max(axis=2)))
        usual = float(np.median(self.steps)) if len(self.steps) >= 3 else 2.0
        cut = step >= self.MIN_STEP and step > self.TIMES * max(usual, 1.0)
        self.steps.append(min(step, 3.0 * max(usual, 1.0)))
        return cut
