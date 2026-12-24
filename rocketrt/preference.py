"""Which camera is the best one FOR THIS CUSTOMER: every flaw of a shot costs points, and the customer says how many each may cost.

    from rocketrt.preference import Preference, ShotRanker
    pref = Preference.preset("均衡")                 # or Preference.load("偏好.json"), written by the settings page (tools/make_board.py)
    s = pref.score(st)                              # st: rocketrt.shot.ShotState, or its as_dict()
    s.total, s.costs, s.blocked, s.text_zh()        # 0..100, points lost per item, reason if it may not be picked

    r = ShotRanker(pref)                            # one for all cameras together
    best = r.update([st1, st2, st3], t)             # index of the camera to show, or None; does not hop between near-equal shots

score = 100 - sum over the items of (most points this item may cost) x (how bad it is, 0..1).
"How bad" comes from a fixed curve per item (CURVES): small flaws cost almost nothing, large ones the full amount. So "slightly shaky
but clear" beats "steady but backlit and grey" for one customer and not for another, and the lost points say why. An item may
also be a veto: from a given value on the shot is not picked at all."""
import json
from dataclasses import dataclass, field

import numpy as np

# item: (name, what the number is, curve: value -> how bad 0..1)
CURVES = {
    "clear": ("主体不清晰", "清晰度 0-10", ((0, 1.0), (3, 0.8), (5.9, 0.4), (7.5, 0.12), (9, 0.0))),
    "shake": ("画面晃动", "晃动，占画面高度的 %", ((0.15, 0.0), (0.4, 0.15), (0.8, 0.45), (2.0, 0.85), (3.5, 1.0))),   # 28 real clips: steady 0.1-0.2, just noticeable 0.4, clearly shaking 0.6-1, heavy 2 and more
    "backlight": ("逆光", "逆光程度 0-1", ((0.3, 0.0), (0.5, 0.5), (0.9, 1.0))),
    "occl": ("被云或烟挡住", "遮挡 0-1", ((0.2, 0.0), (0.5, 0.5), (0.8, 1.0))),
    "size": ("目标偏小", "箭体长边占画面高度", ((0.15, 1.0), (0.3, 0.55), (0.6, 0.1), (0.75, 0.0))),
    "edge": ("贴边或被切掉", "贴边 0-1", ((0.0, 0.0), (1.0, 1.0))),
    "cloud": ("画面里有云", "云 0-1", ((0.3, 0.0), (0.7, 1.0))),
    "dark": ("主体偏暗", "偏暗 0-1", ((0.2, 0.0), (1.0, 1.0))),
    "washed": ("发灰发白", "发灰发白 0-1", ((0.2, 0.0), (1.0, 1.0))),
    "contrast": ("对比度低", "对比度低 0-1", ((0.2, 0.0), (1.0, 1.0))),
    "blur": ("主体模糊", "模糊 0-1", ((0.2, 0.0), (1.0, 1.0))),
    "detail": ("细节不清", "细节不清 0-1", ((0.2, 0.0), (1.0, 1.0))),
}
EXTRA = ("dark", "washed", "contrast", "blur", "detail")          # already part of the clarity: 0 points unless someone cares about one of them
UNKNOWN = {"shake": 0.3}                                          # not measured yet (first second): neither praised nor punished; others 0

# most points per item. 均衡 follows what the client said: clarity first; rather a small clear rocket than a large grey one; backlight counts but
# does not rule a shot out; cloud in front is avoided; of two alike the steadier one
PRESETS = {
    "均衡": dict(clear=60, occl=40, shake=30, backlight=25, size=15, edge=15, cloud=10),
    "清晰优先": dict(clear=90, occl=40, shake=20, backlight=15, size=5, edge=10, cloud=5),
    "稳定优先": dict(clear=45, occl=40, shake=80, backlight=20, size=10, edge=15, cloud=10),
    "大目标优先": dict(clear=45, occl=40, shake=25, backlight=20, size=70, edge=10, cloud=10),
    "避开逆光": dict(clear=45, occl=40, shake=25, backlight=80, size=10, edge=15, cloud=10),
    "避开云": dict(clear=45, occl=80, shake=25, backlight=20, size=10, edge=15, cloud=45),
}
WHY_ZH = {"no_target": "没有目标", "turning": "镜头转动中", "cloud": "目标进云", "confirming": "目标刚出现，确认中", "small": "目标太小"}


@dataclass
class ShotScore:
    total: float                                 # 0..100
    raw: float                                   # not cut off at 0, for ordering
    costs: dict = field(default_factory=dict)    # item -> points lost, largest first
    blocked: str = None                          # why it may not be picked (Chinese), or None

    def text_zh(self, n=3):
        if self.blocked:
            return f"不选（{self.blocked}）"
        c = [f"{CURVES[k][0]} -{v:.0f}" for k, v in self.costs.items() if v >= 0.5][:n]
        return f"{self.total:.0f} 分" + (f"（{'，'.join(c)}）" if c else "")


@dataclass
class Preference:
    points: dict                                 # item -> most points it may cost (0 = does not matter)
    veto: dict = field(default_factory=dict)     # item -> value from which the shot is not picked at all (for clear and size: below which)
    name: str = "自定义"

    def __post_init__(self):
        bad = [k for k in (*self.points, *self.veto) if k not in CURVES]
        if bad:
            raise ValueError(f"unknown items {bad}; known: {list(CURVES)}")
        self.points = {k: float(np.clip(self.points.get(k, 0), 0, 100)) for k in CURVES}

    @classmethod
    def preset(cls, name="均衡"):
        return cls(dict(PRESETS[name]), name=name)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        return cls(d["points"], d.get("veto") or {}, d.get("name", "自定义"))

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(dict(version=1, name=self.name, points=self.points, veto=self.veto), f, ensure_ascii=False, indent=1)

    @staticmethod
    def badness(key, value):
        x, y = zip(*CURVES[key][2])
        return UNKNOWN.get(key, 0.0) if value is None else float(np.interp(value, x, y))

    def score(self, st):
        """ShotScore of one camera at one moment; st: ShotState or its as_dict()"""
        d = st if isinstance(st, dict) else st.as_dict()
        if not d.get("ready", d.get("judged")) or not d.get("judged"):
            return ShotScore(0.0, -1e3, {}, WHY_ZH.get(d.get("why"), "没有目标"))
        cost, block = {}, None
        for k, most in self.points.items():
            v = d.get(k)
            b = 1.0 if k == "occl" and d.get("warning") else self.badness(k, v)          # the first sign of cloud counts as hidden
            cost[k] = most * b
            lim = self.veto.get(k)
            if lim is not None and block is None and (v is not None and (v <= lim if k in ("clear", "size") else v >= lim) or (k == "occl" and d.get("warning"))):
                block = CURVES[k][0]
        raw = 100.0 - sum(cost.values())
        return ShotScore(max(0.0, raw), raw, dict(sorted(cost.items(), key=lambda c: -c[1])), block)

    def compare_zh(self, a, b, names=("A", "B")):
        """one sentence: which of two cameras, and what decides"""
        x, y = self.score(a), self.score(b)
        if x.blocked or y.blocked:
            return f"{names[0]} 和 {names[1]} 都不能选" if x.blocked and y.blocked else f"选 {names[1] if x.blocked else names[0]}：另一路{x.blocked or y.blocked}"
        if y.raw > x.raw:
            x, y, names = y, x, names[::-1]
        d = {k: y.costs[k] - x.costs[k] for k in x.costs}
        pro, con = [sorted((k for k in d if s * d[k] >= 1), key=lambda k: -s * d[k])[:2] for s in (1, -1)]
        t = f"选 {names[0]}，高 {x.raw - y.raw:.0f} 分"
        t += "：" + "、".join(f"{CURVES[k][0]}少扣 {d[k]:.0f}" for k in pro) if pro else ""
        return t + ("；虽然" + "、".join(f"{CURVES[k][0]}多扣 {-d[k]:.0f}" for k in con) if con else "")


class ShotRanker:
    """Picks one camera out of several, moment after moment. The current one stays until another is `margin` points better for
    `patience` seconds, or it may not be picked any more, or it falls `drop` points behind (then at once)."""

    def __init__(self, pref, margin=5.0, patience=0.5, drop=20.0):
        self.pref, self.margin, self.patience, self.drop = pref, margin, patience, drop
        self.cur, self.since, self.scores, self.last = None, None, [], {}

    def update(self, states, t):
        D = [s if isinstance(s, dict) else s.as_dict() for s in states]
        for i, d in enumerate(D):                                    # a detector drops single frames: while the target still counts as there, the
            if d.get("judged"):                                      # last numbers stand
                self.last[i] = d
            elif d.get("ready") and i in self.last:
                D[i] = dict(self.last[i], ready=True)
        self.scores = S = [self.pref.score(d) for d in D]
        ok = [i for i, s in enumerate(S) if not s.blocked]
        if not ok:
            self.cur = self.since = None
            return None
        best = max(ok, key=lambda i: S[i].raw)
        if self.cur is None or self.cur not in ok:
            self.cur, self.since = best, None
        gap = S[best].raw - S[self.cur].raw
        if gap <= self.margin:
            self.since = None
        else:
            self.since = t if self.since is None else self.since
            if gap >= self.drop or t - self.since >= self.patience:
                self.cur, self.since = best, None
        return self.cur
