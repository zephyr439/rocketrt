"""Several recordings of one launch in, a table out: every number of every camera, its total for this customer, and which camera to show.

    python tools/score_channels.py --pref 偏好.json --out scores.csv cam1.mp4=cam1_boxes.json cam2.mp4=cam2_boxes.json ...

boxes: {"<frame number>": [x0, y0, x1, y1], ...}, the rocket's box in pixels; frames without one are left out. --offset 0,1.5,0: seconds to skip at the start of
each recording so that they run in step. Prints the changes of camera with the reason. The table has one row per camera and moment (6 per second)."""
import argparse, csv, json, os, sys
from pathlib import Path
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "threads;1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2

from rocketrt.preference import CURVES, Preference, ShotRanker
from rocketrt.shot import ChannelShot


class Camera:
    def __init__(self, arg, skip):
        video, _, boxes = arg.partition("=")
        self.name, self.cap = Path(video).stem, cv2.VideoCapture(video)
        if not self.cap.isOpened():
            sys.exit(f"cannot open {video}")
        self.fps, self.i, self.skip, self.shot, self.state = self.cap.get(5) or 25.0, 0, skip, ChannelShot(), None
        self.boxes = json.loads(Path(boxes).read_text()) if boxes else {}

    def until(self, t):
        """judge every frame up to t; False at the end of the recording"""
        while self.i / self.fps - self.skip <= t:
            ok, f = self.cap.read()
            if not ok:
                return False
            u = self.i / self.fps - self.skip
            if u >= 0:
                self.state = self.shot.update(f, self.boxes.get(str(self.i)), u)
            self.i += 1
        return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cameras", nargs="+")
    ap.add_argument("--pref", help="偏好.json from the settings page, or the name of a preset; default 均衡")
    ap.add_argument("--out", default="scores.csv")
    ap.add_argument("--offset", help="seconds to skip per camera, with commas")
    a = ap.parse_args()
    pref = Preference.preset() if not a.pref else Preference.load(a.pref) if Path(a.pref).exists() else Preference.preset(a.pref)
    skip = [float(x) for x in a.offset.split(",")] if a.offset else [0.0] * len(a.cameras)
    if len(skip) != len(a.cameras):
        sys.exit("--offset needs one number per camera")
    cams, rank, last, n = [Camera(c, s) for c, s in zip(a.cameras, skip)], ShotRanker(pref), "", 0
    if len({c.name for c in cams}) < len(cams):                               # the same file name in different folders
        for i, c in enumerate(cams):
            c.name = f"{i + 1}_{c.name}"
    with open(a.out, "w", newline="", encoding="utf-8-sig") as f:            # with a mark so that Excel reads the Chinese
        w = csv.writer(f)
        w.writerow(["秒", "机位", "播这一路", "总分", "不能选的原因", "穿云报警", *(v[1] for v in CURVES.values()), *(f"{v[0]}扣分" for v in CURVES.values())])
        while all([c.until(n / 6) for c in cams]):
            t = n / 6
            n += 1
            S = [c.state.as_dict() if c.state else dict(judged=False, ready=False, why="no_target") for c in cams]
            pick = rank.update(S, t)
            for i, (c, d, s) in enumerate(zip(cams, S, rank.scores)):
                w.writerow([f"{t:.2f}", c.name, int(i == pick), "" if s.blocked else f"{s.total:.1f}", s.blocked or "", int(bool(d.get("warning"))), *(d.get(k, "") for k in CURVES), *(f"{s.costs[k]:.1f}" if k in s.costs else "" for k in CURVES)])
            now = cams[pick].name if pick is not None else "都不能选"
            if now != last:
                print(f"{t:6.1f} 秒  {now}  " + ("" if pick is None else rank.scores[pick].text_zh()) + (f"   {last} {rank.scores[prev].text_zh()}" if last and prev is not None else ""))
                last = now
            prev = pick
    print(f"{n} 个时刻，写入 {a.out}")


if __name__ == "__main__":
    main()
