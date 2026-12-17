"""Tiles where AI labellers A and B disagree (backlit yes / no, dark by 2 or more, box or scene) -> sheets X###.jpg for
labeller C, keeping the original tile ids, and <set>/disagree.json. The set folder is the one
tools/make_blind_rubric_sheets.py wrote (manifest.json, sheets/) with the labels in labels/A_*.json, labels/B_*.json.
usage: make_disagree_sheets.py <set dir>"""
import json
import sys
from pathlib import Path

import cv2
from PIL import ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from make_backlight_wall import FONTS  # noqa: E402
from make_demo_label_sheets import sheet  # noqa: E402
from make_quality_rating_sheets import tile  # noqa: E402


def main():
    D = Path(sys.argv[1]).resolve()
    man = json.loads((D / "manifest.json").read_text())
    L = {"A": {}, "B": {}}
    for p in sorted((D / "labels").glob("[AB]_*.json")):
        L[p.stem[0]].update(json.loads(p.read_text()))
    A, B = L["A"], L["B"]
    dis = sorted(k for k in man if k in A and k in B and (
        (A[k]["light"] >= 1) != (B[k]["light"] >= 1) or abs(A[k]["dark"] - B[k]["dark"]) >= 2
        or A[k]["box"] != B[k]["box"] or A[k].get("scene") != B[k].get("scene")))
    (D / "disagree.json").write_text(json.dumps(dis))
    font = ImageFont.truetype(next(str(f) for f in FONTS if f.exists()), 18)
    path = lambda k: str(Path(man[k]["path"]) if Path(man[k]["path"]).is_absolute() else ROOT / man[k]["path"])
    for n in range(0, len(dis), 12):
        tiles = [tile(cv2.imread(path(k)), man[k]["box"], k, font) for k in dis[n:n + 12]]
        cv2.imwrite(str(D / "sheets" / f"X{n // 12:03d}.jpg"), sheet(tiles), [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(len(dis), "disagreements on", (len(dis) + 11) // 12, "sheets")


if __name__ == "__main__":
    main()
