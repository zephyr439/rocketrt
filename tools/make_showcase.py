"""Compose a showcase video from rendered outputs: title card + clip per segment, and optional
side-by-side comparisons against the zero-shot baseline.

usage: make_showcase.py --tag final [--compare 1_2,3_0] [--out outputs/final/showcase.mp4]
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FF = str(Path(sys.executable).parent / "ffmpeg")
W, H, FPS = 1280, 720, 25
TITLES = {
    "1_0": ("Set 1 / seg 0", "Rocket on pad, sun behind: dark silhouette against a bright sky (type 1)"),
    "1_1": ("Set 1 / seg 1", "Dusk, distant silhouette, low contrast"),
    "1_2": ("Set 1 / seg 2", "Ascent straight into the sun: target inside glare, lens flare (type 1, hardest)"),
    "2_0": ("Set 2 / seg 0", "Sunset rollout, dark frame with bright sky, camera flies past (type 2)"),
    "2_1": ("Set 2 / seg 1", "Sun starburst next to the rocket (type 1)"),
    "3_0": ("Set 3", "Landed booster, sun glint on the ocean (type 3)"),
    "qf01_0": ("Qianfan polar 01", "Lift-off to tilted ascent, plume-only frames, re-acquisition"),
    "qf06_0": ("Qianfan polar 06", "Hazy over-exposed sky, sun flare, rocket exits frame"),
}


def fit(img):
    h, w = img.shape[:2]
    s = min(W / w, H / h)
    r = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    out = np.zeros((H, W, 3), np.uint8)
    y, x = (H - r.shape[0]) // 2, (W - r.shape[1]) // 2
    out[y:y + r.shape[0], x:x + r.shape[1]] = r
    return out


def card(title, sub, extra=""):
    im = np.zeros((H, W, 3), np.uint8)
    fs = min(1.6, 1100 / (cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 3)[0][0] + 1))
    cv2.putText(im, title, (80, 320), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 3, cv2.LINE_AA)
    cv2.putText(im, sub, (80, 390), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 220, 255), 2, cv2.LINE_AA)
    if extra:
        cv2.putText(im, extra, (80, 440), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (150, 255, 150), 2, cv2.LINE_AA)
    return im


def frames(path):
    cap = cv2.VideoCapture(str(path))
    while True:
        ok, f = cap.read()
        if not ok:
            break
        yield f
    cap.release()


def baseline_frames(seg_id):
    """Raw frames with the zero-shot baseline box (held between its every-3rd-frame updates)."""
    seg = next(s for s in json.loads((ROOT / "data" / "segments.json").read_text()) if s["id"] == seg_id)
    logs = {r["i"]: r for r in map(json.loads, (ROOT / "outputs" / "baseline_gdino" / f"{seg_id}.jsonl").read_text().splitlines())}
    last = None
    for i, f in enumerate(seg["frames"]):
        im = cv2.imread(str(ROOT / f))
        last = logs.get(i, last)
        lw = max(1, im.shape[1] // 600)
        if last and "obb" in last:
            p = np.array(last["obb"], np.int32)
            cv2.polylines(im, [p], True, (0, 0, 255), lw + 1)
            cv2.putText(im, f"rocket {last['score']:.2f}", (int(p[0][0]), max(15, int(p[0][1]) - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5 * lw, (0, 0, 255), lw, cv2.LINE_AA)
        yield im


def label(img, text, color):
    cv2.rectangle(img, (0, H - 34), (W, H), (0, 0, 0), -1)
    cv2.putText(img, text, (12, H - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="final")
    ap.add_argument("--segs", default=",".join(TITLES))
    ap.add_argument("--compare", default="1_2,3_0")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    src = ROOT / "outputs" / a.tag
    out = Path(a.out or src / "showcase.mp4")
    metrics = json.loads((src / "metrics.json").read_text()) if (src / "metrics.json").exists() else {}
    p = subprocess.Popen([FF, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS),
                          "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "21", "-pix_fmt", "yuv420p",
                          "-movflags", "+faststart", str(out)], stdin=subprocess.PIPE)
    put = lambda im: p.stdin.write(im.tobytes())  # noqa: E731
    intro = card("rocketrt: real-time rocket localisation under backlight",
                 "YOLO11s-seg body segmentation + axis geometry + Kalman tracking, rendered live",
                 "green = locked   orange dashed = predicted through glare   red dot = nose   inset = local-contrast lock-on")
    for _ in range(FPS * 4):
        put(intro)
    for s in a.segs.split(","):
        t, sub = TITLES[s]
        m = metrics.get(s, {})
        extra = ""
        if m:
            extra = (f"visible frames {m['n_visible']}: lock {100 * (m['lock_rate'] or 0):.0f}%, OBB IoU {m['obb_iou'] or 0:.2f}, "
                     f"centre err {100 * (m['center_err_norm'] or 0):.1f}% of length | {m['latency_ms_mean']:.1f} ms/frame")
        for _ in range(int(FPS * 2.5)):
            put(card(t, sub, extra))
        for f in frames(src / f"{s}.mp4"):
            put(fit(f))
        if s in a.compare.split(",") and (ROOT / "outputs" / "baseline_gdino" / f"{s}.jsonl").exists():
            for _ in range(int(FPS * 2)):
                put(card(t + "  -  side by side", "left: zero-shot Grounding DINO 'rocket' (~2 fps)   right: rocketrt (ours)"))
            for fb, fo in zip(baseline_frames(s), frames(src / f"{s}.mp4")):
                l = cv2.resize(fit(fb), (W // 2, H // 2))
                r = cv2.resize(fit(fo), (W // 2, H // 2))
                canvas = np.zeros((H, W, 3), np.uint8)
                canvas[H // 4:H // 4 + H // 2, :W // 2] = l
                canvas[H // 4:H // 4 + H // 2, W // 2:] = r
                cv2.putText(canvas, "zero-shot baseline", (20, H // 4 - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (80, 80, 255), 2, cv2.LINE_AA)
                cv2.putText(canvas, "rocketrt (ours)", (W // 2 + 20, H // 4 - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (80, 255, 80), 2, cv2.LINE_AA)
                put(canvas)
    p.stdin.close()
    p.wait()
    print("wrote", out)


if __name__ == "__main__":
    main()
