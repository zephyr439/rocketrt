"""Reference sheets for the client to pick the negative-list size threshold (rocketrt.backlight MIN_BOX_FRAC): real sky
frames whose rocket box is about 2 % .. 30 % of the picture height, one row per size, 3 different launches per row,
full frame with the box drawn just outside it and a 1:1 inset of the 1080p pixels. The client's H3 example (sky demo
01:08) is in the 5 % row.
Frames: the demo frame labels (box on the body, sky) and the rating batches (sky shots). -> outputs/backlight/size_check/
usage: python tools/make_size_threshold_sheet.py"""
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from eval_demo_labels import consensus, labels  # noqa: E402
from fit_quality import shots  # noqa: E402
from make_backlight_wall import FONTS  # noqa: E402

LEVELS = [0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30]
PER_SHEET = len(LEVELS)                        # rows per picture: all in one long picture
INSET_BELOW = 0.15                             # larger objects are clear in the tile itself: no inset
# --hd: everything 1.34x larger (tiles ~1070 x 600), the most that stays within 8000 px tall (upload limit)
K = float(sys.argv[sys.argv.index("--scale") + 1]) if "--scale" in sys.argv else (1.34 if "--hd" in sys.argv else 1.0)
k = lambda v: int(round(v * K))
PER_ROW, TW, TH, STRIP, HEAD_W, TOP = 3, k(800), k(450), k(36), k(200), k(96)
INSET = k(180)                                # 1:1 inset, 1080p pixels
OUT = ROOT / "outputs/backlight/size_check"
H3 = ("H3（客户指出，演示 01:08）", "data/test_web2/h3_tf2_tanegashima_sun_haze/clip.mp4", 70.395, [916.3, 364.0, 940.1, 416.2])


def pretty(v):
    """file names of the rating batches -> short readable names ("falcon9_crs14_slc40_....webm" -> "Falcon9 CRS14")"""
    if not re.search(r"\.(webm|mp4|ogv|mkv)$", v):
        return v
    t = v.split("_")[:2]
    fixed = {"falcon9": "Falcon 9", "atlasv": "Atlas V", "nrol69": "NROL-69", "crs12": "CRS-12", "crs14": "CRS-14",
             "crs19": "CRS-19", "ax1": "Ax-1", "ldcm": "LDCM"}
    if all(x in fixed for x in t):
        return " ".join(fixed[x] for x in t)
    return " ".join(x.upper() if any(c.isdigit() for c in x) and not x[0].isdigit() and len(x) <= 6 and x[:6] != "falcon"
                    else x.capitalize() for x in t)


def key(v):
    return re.sub(r"[^a-z0-9]", "", pretty(v).lower().replace("#2", ""))


def same_launch(a, b):
    a, b = key(a), key(b)
    return a.startswith(b) or b.startswith(a)


def inside(b, m=8):
    """box clear of the picture edges (a rocket cut by the edge is a poor size reference)"""
    return b[0] > m and b[1] > m and b[2] < 1920 - m and b[3] < 1080 - m


def pool():
    """[(video, image path, box, size)] -- size = box long side / picture height"""
    out = []
    D = ROOT / "outputs/backlight/demo_labels"
    man = json.loads((D / "manifest.json").read_text())
    C = consensus(labels())
    for k, m in man.items():
        c = C.get(k)
        if not m["box"] or not c or c["scene"] != "S" or c["box"] != "ok" or (c["vis"] or 0) < 1:
            continue
        b = m["box"]
        if not inside(b):
            continue
        out.append((m["video"], D / "frames" / f"{k}.jpg", b, max(b[2] - b[0], b[3] - b[1]) / 1080.0))
    for s in shots():
        if not s["sky"] or s["check"]:
            continue
        b = s["box"][0] if isinstance(s["box"][0], (list, tuple)) else s["box"]
        if not inside(b) or s["video"].startswith("H3"):        # H3 appears once: the client's example
            continue
        out.append((s["video"], s["path"], b, max(b[2] - b[0], b[3] - b[1]) / 1080.0))
    return out


def pick(P):
    """per level up to PER_ROW frames of different launches within +-12 % of the level; a launch is used once (H3 only
    as the client's example)"""
    P = [p for p in P if not p[0].startswith("H3")]
    used, rows = [], []
    rng = np.random.default_rng(7)
    for L in LEVELS:
        cand = [p for p in P if abs(p[3] - L) <= 0.12 * L]
        rng.shuffle(cand)
        cand.sort(key=lambda p: (any(same_launch(p[0], u) for u in used), abs(p[3] - L) / L > 0.06))
        row = []
        if L == 0.05:
            row.append(("H3", None, H3[3], max(H3[3][2] - H3[3][0], H3[3][3] - H3[3][1]) / 1080.0))
        for p in cand:
            if len(row) >= PER_ROW:
                break
            if any(same_launch(p[0], q[0]) for q in row):
                continue
            row.append(p)
            used.append(p[0])
        rows.append((L, row))
    return rows


def frame(p):
    if p[1] is not None:
        return cv2.imread(str(p[1]))
    cap = cv2.VideoCapture(str(ROOT / H3[1]))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(H3[2] * (cap.get(cv2.CAP_PROP_FPS) or 25.0) + 1e-6))
    ok, im = cap.read()
    return im


def tile(im, box, inset=True):
    if im.shape[:2] != (1080, 1920):
        im = cv2.resize(im, (1920, 1080), interpolation=cv2.INTER_AREA)
    s = TW / 1920.0
    t = cv2.resize(im, (TW, TH), interpolation=cv2.INTER_AREA)
    x0, y0, x1, y1 = box
    cv2.rectangle(t, (int(x0 * s) - k(4), int(y0 * s) - k(4)), (int(x1 * s) + k(4), int(y1 * s) + k(4)), (0, 230, 255), k(1))
    if not inset:
        return t
    cx, cy = int((x0 + x1) / 2), int((y0 + y1) / 2)
    a, b = min(max(0, cx - INSET // 2), 1920 - INSET), min(max(0, cy - INSET // 2), 1080 - INSET)
    ins = im[b:b + INSET, a:a + INSET].copy()
    t[TH - INSET - 4:TH - 4, TW - INSET - 4:TW - 4] = ins
    cv2.rectangle(t, (TW - INSET - 5, TH - INSET - 5), (TW - 4, TH - 4), (255, 255, 255), 1)
    return t


def main():
    rows = pick(pool())
    sheets = [rows[i:i + PER_SHEET] for i in range(0, len(rows), PER_SHEET)]
    font = next(str(f) for f in FONTS if f.exists())
    fonts = {}
    OUT.mkdir(parents=True, exist_ok=True)
    for n, part in enumerate(sheets, 1):
        W = HEAD_W + PER_ROW * TW
        Hh = TOP + len(part) * (TH + STRIP)
        canvas = np.full((Hh, W, 3), 24, np.uint8)
        texts = []
        for r, (L, row) in enumerate(part):
            y = TOP + r * (TH + STRIP)
            texts.append(((k(14), y + TH // 2 - k(30)), f"约 {100 * L:.0f}%", k(34), (255, 255, 255)))
            texts.append(((k(14), y + TH // 2 + k(14)), f"1080p 约 {L * 1080:.0f} 像素", k(18), (190, 190, 190)))
            for j, p in enumerate(row):
                x = HEAD_W + j * TW
                canvas[y:y + TH, x:x + TW] = tile(frame(p), p[2], inset=L < INSET_BELOW)
                name = H3[0] if p[1] is None else pretty(p[0])
                texts.append(((x + k(8), y + TH + k(7)), f"{name} · 框长边 = 画面高度的 {100 * p[3]:.1f}%（{p[3] * 1080:.0f} 像素）", k(18),
                              (255, 210, 120) if p[1] is None else (220, 220, 220)))
        lo, hi = 100 * part[0][0], 100 * part[-1][0]
        part_txt = f"第 {n}/{len(sheets)} 张，" if len(sheets) > 1 else ""
        texts.append(((k(14), k(12)), f"箭体框大小参考（{part_txt}{lo:.0f}%–{hi:.0f}%）：每行一档，按箭体框长边占画面高度的比例排列。"
                      "请选一档作为门槛，小于这一档的画面不做逆光判断（目前默认 5%）。", k(26), (255, 255, 255)))
        texts.append(((k(14), k(54)), "黄框 = 箭体框（画在框外 4 像素，不挡住箭体）"
                      + (f"；{100 * INSET_BELOW:.0f}% 以下的档，右下角小图 = 1080p 原尺寸局部（{INSET}×{INSET} 像素）" if lo < 100 * INSET_BELOW else "")
                      + "。画面均为只有天空背景的发射视频帧。", k(20), (200, 200, 200)))
        im = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
        d = ImageDraw.Draw(im)
        for (x, y), t, size, col in texts:
            fonts.setdefault(size, ImageFont.truetype(font, size))
            d.text((x, y), t, font=fonts[size], fill=col)
        name = ("size_levels" if len(sheets) == 1 else f"size_levels_{n}") + ("_hd" if K > 1 else "") + ".jpg"
        im.save(OUT / name, quality=95 if K > 1 else 88)
        print(OUT / name, im.size)
    for L, row in rows:
        print(f"{100 * L:4.0f}%: " + ", ".join(f"{pretty(p[0])} {100 * p[3]:.1f}%" for p in row))


if __name__ == "__main__":
    main()
