"""One call for every judgement of a rocket shot (精选, after lift-off): each picture is measured once.

    from rocketrt.shot import judge_shot
    s = judge_shot(img, box)                # or judge_shot(img_rgb, box, rgb=True)
    s.backlight                             # rocketrt.backlight.BacklightVerdict  逆光: level, score 0..1, confidence
    s.imaging                               # rocketrt.imaging.ImagingVerdict      主体成像: clear 0..10, five problems 0..1
    s.cloud                                 # rocketrt.cloud.CloudVerdict          云 / 遮挡
    s.summary_zh()                          # e.g. "清晰度 7.8 | 正常 | 无遮挡"

The three are separate: the caller decides which of them count for a customer (client 2026-12-21).
"""
from dataclasses import dataclass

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


def judge_shot(img, box, rgb=None, min_box_frac=None):
    """ShotVerdict of one picture (HxWx3 uint8) and the rocket body's box (x0, y0, x1, y1) in pixels, or None"""
    rgb = _bl.INPUT_RGB if rgb is None else rgb
    bl = _bl.analyze(img, _bl.targets_from_boxes([box], img.shape) if box is not None else None, min_box_frac=min_box_frac, rgb=rgb)
    bv = bl.backlight_verdict()
    if not bl.judged:
        return ShotVerdict(bv, ImagingVerdict(judged=False, skip=bl.skip), CloudVerdict(judged=False))
    net = body_net(img, box, rgb)
    return ShotVerdict(bv, judge_imaging(img, box, bl=bl, net=net, rgb=rgb, min_box_frac=min_box_frac),
                       judge_cloud(img, box, rgb=rgb, min_box_frac=_bl.MIN_BOX_FRAC if min_box_frac is None else min_box_frac, net=net))
