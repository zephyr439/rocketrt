"""Run detector + geometry on still images (no tracking) and save annotated copies.

usage: predict_images.py --weights W img1 [img2 ...] [--out outputs/stills]
"""
import argparse
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rocketrt.detector import RocketDetector  # noqa: E402
from rocketrt.exposure import analyze  # noqa: E402
from rocketrt.render import draw  # noqa: E402
from rocketrt.tracker import TrackState  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", default=str(ROOT / "outputs" / "stills"))
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--conf", type=float, default=0.25)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    det = RocketDetector(a.weights, imgsz=a.imgsz, conf=a.conf)
    for p in a.images:
        img = cv2.imread(p)
        if img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        ex = analyze(img)
        dets = det(img, gray)
        if dets:
            d = max(dets, key=lambda d: d.score)
            st = TrackState("LOCKED", d.axis, d.score, 0, 1, d, [])
        else:
            st = TrackState("SEARCH")
        vis = draw(img.copy(), st, ex, {}, 0.0, 0)
        cv2.imwrite(str(out / (Path(p).stem + "_pred.jpg")), vis, [cv2.IMWRITE_JPEG_QUALITY, 92])
        print(f"{Path(p).name}: scene {ex.name}, {len(dets)} det(s)" +
              (f", best {st.score:.2f}, tilt {st.axis.angle_deg:+.1f} deg, len {st.axis.length:.0f}px" if dets else ""))


if __name__ == "__main__":
    main()
