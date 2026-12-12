"""Which frames show the rocket against sky only (client 2026-12-12: the backlight judge runs only once the rocket is
in the sky; ground, towers and water need not be handled). Marks from two labellers on the sheets of
tools/make_sky_label_sheets.py (one frame every 2 s): S sky only, H sky with a thin distant horizon strip, G ground /
pad / towers / water in view, X not a usable shot.

    from sky_only import SkyMarks
    sky = SkyMarks()
    sky.mark("Progress 96", 83.0)                       # dev video: time in the concatenated video (TileReader time)
    sky.mark("客户 1", 0.5, src="data/clips/1_1.mp4")    # or the time inside one of its files
    sky.mark("falcon9_crs14_slc40_daytime_liftoff_tracking.webm", 40.0)   # normally lit video: file name
    -> "S" / "H" / "G" / "X", or None when the two sampled frames around t disagree (shot cut) or the labellers did

usage: python tools/sky_only.py          agreement of the labellers and the share of each mark per video
"""
import bisect
import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
D = ROOT / "outputs/backlight/sky_labels"


def consensus(a, b):
    """one mark from two labellers: the same -> it; S/H -> H; anything with G -> G when the other is H; else None"""
    if a == b:
        return a
    if {a, b} == {"S", "H"}:
        return "H"
    if {a, b} == {"H", "G"}:
        return "G"
    return None


class SkyMarks:
    def __init__(self, labellers=("labeller_1.json", "labeller_2.json")):
        man = json.loads((D / "manifest.json").read_text())
        labs = [json.loads((D / f).read_text()) for f in labellers if (D / f).exists()]
        self.by = collections.defaultdict(list)
        for k, m in man.items():
            ms = [l.get(k) for l in labs]
            mk = ms[0] if len(ms) == 1 else consensus(*ms[:2])
            self.by[m["video"]].append((m["t"], mk))
        for v in self.by:
            self.by[v].sort()
        self._offsets = None

    def _offset(self, video, src):
        if self._offsets is None:
            from make_backlight_grid import ALL
            from make_backlight_wall import TileReader
            self._offsets = {}
            for title, files in ALL:
                if len(files) > 1:
                    rd, off = TileReader([(f, 0, None) for f in files]), 0.0
                    for p, _, t0, t1 in rd.segs:
                        self._offsets[(title, Path(p).name)] = off
                        off += t1 - t0
        return self._offsets.get((video, Path(src).name), 0.0)

    def mark(self, video, t, src=None):
        s = self.by.get(video)
        if not s:
            return None
        if src is not None:
            t = t + self._offset(video, src)
        ts = [x[0] for x in s]
        i = bisect.bisect_left(ts, t)
        nb = [s[j][1] for j in (i - 1, i) if 0 <= j < len(s)]
        return nb[0] if all(m == nb[0] for m in nb) else None


def main():
    man = json.loads((D / "manifest.json").read_text())
    a = json.loads((D / "labeller_1.json").read_text())
    b = json.loads((D / "labeller_2.json").read_text())
    ids = [k for k in man if k in a and k in b]
    same = sum(a[k] == b[k] for k in ids)
    print(f"{len(ids)} frames marked by both, same mark {100 * same / len(ids):.1f} %")
    print("  disagreements:", collections.Counter((a[k], b[k]) for k in ids if a[k] != b[k]).most_common())
    sky = SkyMarks()
    for v, s in sky.by.items():
        c = collections.Counter(m for _, m in s)
        print(f"  {v[:40]:40s} " + "  ".join(f"{k}:{c.get(k, 0):3d}" for k in ("S", "H", "G", "X", None)))


if __name__ == "__main__":
    main()
