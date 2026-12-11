"""False alarms of the backlight judge on NORMALLY LIT launch videos (data/test_normal): frames sampled at --fps, the
object box from our detector (stands in for the client's YOLO), judged by rocketrt.backlight. Only frames with a
detected rocket count (title cards, empty sky etc. drop out); frames without one are reported separately.

usage: eval_normal_videos.py [--dir data/test_normal] [--fps 2] [--out outputs/backlight/normal_eval] [--exclude w.json]
  --exclude: {video file name: [[t0, t1], ...]} source-second windows that are not a judgeable normal view (slates,
  onboard cameras, ...); those frames are counted separately, the "clean" line leaves them out
Writes: results.jsonl (one line per sampled frame), summary.txt, flagged_<video>.jpg (frames judged slight/backlit)."""
import argparse
import collections
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rocketrt.backlight import TYPES_ZH, Target, analyze  # noqa: E402
from rocketrt.targets import OurRocketTargets  # noqa: E402

LV = {0: "正常", 1: "轻微", 2: "逆光", 3: "强逆光"}
VID = {".mp4", ".webm", ".mov", ".mkv", ".ogv", ".avi"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(ROOT / "data/test_normal"))
    ap.add_argument("--fps", type=float, default=2.0)
    ap.add_argument("--out", default=str(ROOT / "outputs/backlight/normal_eval"))
    ap.add_argument("--exclude", default="")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tg = OurRocketTargets()
    excl = {k: v for k, v in json.loads(Path(a.exclude).read_text()).items() if not k.startswith("_")} if a.exclude else {}
    tot_clean = collections.Counter()
    rows, lines = [], []
    tot = collections.Counter()
    with open(out / "results.jsonl", "w") as fo:
        for f in sorted(p for p in Path(a.dir).iterdir() if p.suffix.lower() in VID):
            cap = cv2.VideoCapture(str(f))
            fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            step = max(1, int(round(fps / a.fps)))
            c, cc, flagged, i = collections.Counter(), collections.Counter(), [], 0
            win = excl.get(f.name, [])
            while cap.grab():
                if i % step == 0:
                    ok, im = cap.retrieve()
                    if ok:
                        boxes = [t for t in tg(im) if t.kind != "attached"][:1]
                        b = analyze(im, [Target(box=t.box) for t in boxes])
                        out_win = any(t0 <= i / fps < t1 for t0, t1 in win)
                        rec = {"video": f.name, "t": round(i / fps, 2), "box": bool(boxes), "score": round(b.score, 3),
                               "level": b.level, "cue": b.cue, "excluded": out_win}
                        fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        if boxes:
                            c[b.level] += 1
                            if not out_win:
                                cc[b.level] += 1
                            if b.level >= 1:
                                sc = 400 / im.shape[1]                       # keep a thumbnail, not the frame
                                th = cv2.resize(im, (400, int(im.shape[0] * sc)), interpolation=cv2.INTER_AREA)
                                flagged.append((b, th, rec, np.array(boxes[0].box) * sc))
                        else:
                            c["nobox"] += 1
                i += 1
            n = sum(c[k] for k in range(4))
            tot.update(c)
            tot_clean.update(cc)
            nc = sum(cc[k] for k in range(4))
            cues = collections.Counter(x[0].cue for x in flagged if x[0].level >= 2)
            lines.append(f"{f.name:52s} rocket frames {n:4d} | " + "  ".join(f"{LV[k]} {100 * c[k] / max(1, n):5.1f}%" for k in range(4))
                         + f" | no rocket {c['nobox']:3d} | backlit by {dict(cues.most_common(3))}")
            if win:
                lines.append(f"{'  clean (windows left out)':52s} rocket frames {nc:4d} | "
                             + "  ".join(f"{LV[k]} {100 * cc[k] / max(1, nc):5.1f}%" for k in range(4)))
            print(lines[-1], flush=True)
            if flagged:                                         # contact sheet of what was flagged (up to 24)
                pick = [flagged[j] for j in np.linspace(0, len(flagged) - 1, min(24, len(flagged))).round().astype(int)]
                tiles = []
                for b, th, rec, box in pick:
                    th = th.copy()
                    x0, y0, x1, y1 = box.astype(int)
                    cv2.rectangle(th, (x0, y0), (x1, y1), (255, 220, 0), 1)
                    cv2.rectangle(th, (0, 0), (400, 18), (0, 0, 0), -1)
                    cv2.putText(th, f"{rec['t']:.1f}s lv{b.level} {b.score:.2f} {b.cue}{' [excl]' if rec['excluded'] else ''}", (4, 13), 0, 0.45, (0, 255, 255), 1)
                    tiles.append(th)
                h = max(t.shape[0] for t in tiles)
                tiles = [cv2.copyMakeBorder(t, 0, h - t.shape[0], 0, 0, cv2.BORDER_CONSTANT) for t in tiles]
                while len(tiles) % 6:
                    tiles.append(np.zeros_like(tiles[0]))
                cv2.imwrite(str(out / f"flagged_{f.stem}.jpg"), np.vstack([np.hstack(tiles[k:k + 6]) for k in range(0, len(tiles), 6)]))
    n = sum(tot[k] for k in range(4))
    lines.append(f"{'ALL':52s} rocket frames {n:4d} | " + "  ".join(f"{LV[k]} {100 * tot[k] / max(1, n):5.1f}%" for k in range(4))
                 + f" | no rocket {tot['nobox']}")
    if excl:
        nc = sum(tot_clean[k] for k in range(4))
        lines.append(f"{'ALL clean (windows left out)':52s} rocket frames {nc:4d} | "
                     + "  ".join(f"{LV[k]} {100 * tot_clean[k] / max(1, nc):5.1f}%" for k in range(4)))
    (out / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[-2:]))


if __name__ == "__main__":
    main()
