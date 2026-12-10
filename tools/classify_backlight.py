"""Sort a batch of images (or video frames) into backlit / normal (rocketrt.backlight).

usage: classify_backlight.py INPUT [INPUT ...] --out DIR [--targets ours|none|yolo:W|labels:DIR] [--thr 0.5]
                             [--every 1.0] [--no-copy]
  INPUT   image files, folders of images (searched recursively), or videos (one frame every --every seconds)
  --thr   backlight score threshold (0.5 = the rule thresholds; lower -> fewer missed backlit images, more normal
          images flagged)
  --targets  where the object is (masked out before judging; a white object / its exhaust is not backlight):
             ours        our rocket model (GPU), fewest false alarms
             yolo:W      any ultralytics YOLO model W, e.g. the client's own (--classes to pick object classes)
             labels:DIR  boxes already computed: YOLO txt per picture (same stem), "cls cx cy w h [conf]" normalised
             none        no object information (CPU only; more false alarms, never fewer hits)
Writes to DIR:
  backlight.csv          one row per image: file, backlit (1/0), score, level (0-3), type, clarity, objects used,
                         judge time, rule scores,
                         key features
  backlit/  normal/      copies of the images (video frames saved as JPEG), unless --no-copy
  sheet_backlit_NN.jpg   contact sheets (thumbnail + score + type) for a quick visual check
  sheet_normal_NN.jpg
"""
import argparse
import csv
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rocketrt.backlight import RULES, TYPES_ZH, analyze  # noqa: E402
from rocketrt.targets import make_targets  # noqa: E402

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
VID_EXT = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v", ".ts", ".flv"}
FEATS = ["mean", "p1", "p5", "contrast", "colour", "bright", "bg_sat", "bg_blob", "glint", "has_obj", "has_attached"]


def iter_inputs(paths, every):
    """Yield (name, image, source path or None): source path for image files (copied as is), None for video frames."""
    for p in map(Path, paths):
        files = sorted(x for x in p.rglob("*") if x.is_file()) if p.is_dir() else [p]
        for f in files:
            ext = f.suffix.lower()
            if ext in IMG_EXT:
                im = cv2.imread(str(f))
                if im is None:
                    print(f"  cannot read {f}", file=sys.stderr)
                    continue
                rel = f.relative_to(p) if p.is_dir() else Path(f.name)
                yield str(Path(p.name) / rel) if p.is_dir() else f.name, im, f
            elif ext in VID_EXT:
                cap = cv2.VideoCapture(str(f))
                fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
                step = max(1, int(round(every * fps)))
                i = 0
                while True:
                    ok = cap.grab()
                    if not ok:
                        break
                    if i % step == 0:
                        ok, im = cap.retrieve()
                        if ok:
                            yield f"{f.stem}_t{i / fps:08.2f}s.jpg", im, None
                    i += 1
                cap.release()


def tile(im, name, b, backlit, w=320):
    h = int(im.shape[0] * w / im.shape[1])
    t = cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA)
    t = cv2.copyMakeBorder(t, 0, 34, 0, 0, cv2.BORDER_CONSTANT, value=(30, 30, 30))
    col = (60, 60, 255) if backlit else (90, 220, 90)
    cv2.rectangle(t, (0, 0), (w - 1, h - 1), col, 3)
    cv2.putText(t, f"{b.score:.2f} {b.cue if backlit else 'normal'}", (6, h + 15), 0, 0.5, col, 1, cv2.LINE_AA)
    cv2.putText(t, name[-44:], (6, h + 29), 0, 0.36, (200, 200, 200), 1, cv2.LINE_AA)
    return t


def write_sheets(tiles, out, prefix, cols=6, per=48):
    paths = []
    for k in range(0, len(tiles), per):
        chunk = tiles[k:k + per]
        th = max(t.shape[0] for t in chunk)
        chunk = [cv2.copyMakeBorder(t, 0, th - t.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0)) for t in chunk]
        while len(chunk) % cols:
            chunk.append(np.zeros_like(chunk[0]))
        rows = [np.hstack(chunk[r:r + cols]) for r in range(0, len(chunk), cols)]
        p = out / f"sheet_{prefix}_{k // per + 1:02d}.jpg"
        cv2.imwrite(str(p), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
        paths.append(p)
    return paths


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--every", type=float, default=1.0, help="seconds between sampled video frames")
    ap.add_argument("--targets", default="ours",
                    help="where the object is: ours (our rocket model, GPU) | none | yolo:WEIGHTS (any ultralytics "
                         "model, e.g. the client's) | labels:DIR (YOLO txt per picture: cls cx cy w h [conf])")
    ap.add_argument("--classes", default="", help="object class ids to use with yolo: / labels: (comma list)")
    ap.add_argument("--no-copy", action="store_true")
    ap.add_argument("--max-sheet", type=int, default=480, help="tiles per class on the contact sheets (evenly sampled)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if not a.no_copy:
        for d in ("backlit", "normal"):
            (out / d).mkdir(exist_ok=True)
    classes = [int(c) for c in a.classes.split(",")] if a.classes else None
    targets = make_targets(a.targets, classes)
    t_judge = []
    rows, tiles = [], {"backlit": [], "normal": []}
    t0 = time.time()
    with open(out / "backlight.csv", "w", newline="", encoding="utf-8-sig") as fo:     # BOM: opens in Excel
        wr = csv.writer(fo)
        wr.writerow(["file", "backlit", "score", "level", "level_name", "type", "type_zh", "clarity", "n_objects", "judge_ms"]
                    + [f"rule_{k}" for k in RULES] + FEATS)
        for n, (name, im, src) in enumerate(iter_inputs(a.inputs, a.every)):
            tg = targets(im, name)
            t1 = time.perf_counter()
            b = analyze(im, tg)                                   # the backlight judgement itself (CPU)
            t_judge.append((time.perf_counter() - t1) * 1e3)
            lit = b.score >= a.thr
            cls = "backlit" if lit else "normal"
            wr.writerow([name, int(lit), f"{b.score:.3f}", b.level, b.level_name, b.cue if b.level else "",
                         TYPES_ZH[b.cue] if b.level else "", "" if b.clarity is None else f"{b.clarity:.2f}",
                         sum(t.kind != "attached" for t in tg), f"{t_judge[-1]:.2f}"]
                        + [f"{b.cues[k]:.3f}" for k in RULES] + [f"{b.feats.get(k, float('nan')):.4g}" for k in FEATS])
            rows.append((name, cls))
            if not a.no_copy:
                dst = out / cls / name.replace("/", "__")
                if src is not None:
                    shutil.copy2(src, dst)
                else:
                    cv2.imwrite(str(dst), im, [cv2.IMWRITE_JPEG_QUALITY, 92])
            tiles[cls].append(tile(im, name, b, lit))
            if (n + 1) % 200 == 0:
                print(f"  {n + 1} images, {(time.time() - t0) / (n + 1) * 1e3:.0f} ms each", flush=True)
    sheets = []
    for cls, ts in tiles.items():
        if ts:
            sel = np.linspace(0, len(ts) - 1, min(len(ts), a.max_sheet)).round().astype(int)
            sheets += write_sheets([ts[i] for i in sorted(set(sel))], out, cls)
    nb = sum(c == "backlit" for _, c in rows)
    print(f"{len(rows)} images: backlit {nb}, normal {len(rows) - nb}  ({(time.time() - t0) / max(1, len(rows)) * 1e3:.0f} ms "
          f"per image in total, backlight judgement alone median {np.median(t_judge):.1f} ms)\n  {out / 'backlight.csv'}\n  sheets: {', '.join(p.name for p in sheets)}")


if __name__ == "__main__":
    main()
