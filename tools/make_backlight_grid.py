"""Monitor wall of ALL development videos (any number of tiles, auto grid): every video is played completely, time-lapsed
into --seconds, and judged frame by frame (rocketrt.backlight) with the graded output: level (normal / slight /
backlit / strongly backlit), score, type and object clarity. For reviewing misses and odd verdicts across every scene.

usage: make_backlight_grid.py [--out outputs/backlight/grid/backlight_grid.mp4] [--seconds 60] [--cols 6]
                              [--videos V1 V2 ...] [--targets ours|none|yolo:W] [--font font.ttc]
  default videos: client clips, test_web, test_web2, test_web3 (never test_web4, the blind set)
"""
import argparse
import collections
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from make_backlight_wall import FONTS, TileReader  # noqa: E402
from rocketrt.backlight import TYPES_ZH, Target, analyze  # noqa: E402
from rocketrt.targets import make_targets  # noqa: E402

FFMPEG = str(Path(sys.executable).parent / "ffmpeg")
FPS = 25
D = ROOT / "data"
LEVEL_COL = {0: (70, 200, 70), 1: (0, 210, 240), 2: (0, 130, 255), 3: (40, 40, 235)}       # BGR: green yellow orange red
LEVEL_ZH = {0: "正常", 1: "轻微", 2: "逆光", 3: "强逆光"}
ALL = [  # (title, [video files])
    ("客户 1", [D / f"clips/1_{k}.mp4" for k in range(3)]), ("客户 2", [D / f"clips/2_{k}.mp4" for k in range(2)]),
    ("客户 3", [D / "clips/3_0.mp4"]), ("千帆 01", [D / "clips/qf01_0.mp4"]), ("千帆 06", [D / "clips/qf06_0.mp4"]),
    ("Antares", [D / "test_web/antares_oa8_sun_haze/clip.mp4"]), ("Artemis II", [D / "test_web/artemis2_sls_sun_pad/clip.mp4"]),
    ("Mars 2020", [D / "test_web/mars2020_atlasv_glare/clip.mp4"]), ("Mars 2020 #2", [D / "test_web/mars2020_atlasv_glare/clip2.mp4"]),
    ("NROL-91", [D / "test_web/nrol91_deltaivheavy_washout/clip.mp4"]), ("Psyche", [D / "test_web/psyche_falconheavy_overexposed/clip.mp4"]),
    ("Psyche #2", [D / "test_web/psyche_falconheavy_overexposed/clip2.mp4"]), ("Roman", [D / "test_web/roman_falconheavy_sunrise/clip.mp4"]),
    ("Roman 降落", [D / "test_web/roman_falconheavy_sunrise/clip_landing.mp4"]),
    ("Angara-A5", [D / "test_web2/angara_a5_plesetsk_sunglare/clip.mp4"]), ("Ariane 5", [D / "test_web2/ariane5_va248_kourou_sunset/clip.mp4"]),
    ("Delta II", [D / "test_web2/delta2heavy_grail_haze_tracking/clip.mp4"]), ("H3", [D / "test_web2/h3_tf2_tanegashima_sun_haze/clip.mp4"]),
    ("LVM3", [D / "test_web2/lvm3_m6_sriharikota_fog_washout/clip.mp4"]), ("Progress 96", [D / "test_web2/progress96_soyuz_baikonur_sunset/clip.mp4"]),
    ("Progress 96 升空", [D / "test_web2/progress96_soyuz_baikonur_sunset/clip_launch.mp4"]),
    ("Soyuz-2.1b", [D / "test_web2/soyuz21b_plesetsk_sun_liftoff/clip.mp4"]),
    ("CRS-21", [D / "test_web3/crs21_falcon9_pad_sunset_sunrise_drone.mp4"]), ("CRS-35", [D / "test_web3/crs35_falcon9_jellyfish_twilight.webm"]),
    ("Nuri", [D / "test_web3/nuri_kslv2_flight1_naro_low_sun.webm"]), ("SAOCOM 1A", [D / "test_web3/saocom1a_falcon9_vandenberg_twilight_landing.webm"]),
    ("Starship IFT-2", [D / "test_web3/starship_ift2_starbase_sunrise_nasa.webm"]), ("STS-116", [D / "test_web3/sts116_shuttle_discovery_night_launch.webm"]),
    ("Terrier", [D / "test_web3/terrier_malemute_wallops_predawn_vapor_tracers.webm"]), ("Vega VV14", [D / "test_web3/vv14_vega_kourou_night_launch.webm"]),
]


def fit(im, tw, th):
    h, w = im.shape[:2]
    s = min(tw / w, th / h)
    nw, nh = int(round(w * s)), int(round(h * s))
    out = np.zeros((th, tw, 3), np.uint8)
    x0, y0 = (tw - nw) // 2, (th - nh) // 2
    out[y0:y0 + nh, x0:x0 + nw] = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA)
    return out, s, x0, y0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "outputs/backlight/grid/backlight_grid.mp4"))
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--cols", type=int, default=6)
    ap.add_argument("--videos", nargs="*", default=None)
    ap.add_argument("--targets", default="ours")
    ap.add_argument("--font", default="")
    a = ap.parse_args()
    tiles = [(Path(v).stem, [Path(v)]) for v in a.videos] if a.videos else ALL
    cols = min(a.cols, len(tiles))
    rows = (len(tiles) + cols - 1) // cols
    TW = 1920 // cols // 2 * 2
    TH = TW * 9 // 16 // 2 * 2
    BAR = max(22, TH // 7)
    HEAD = 52
    W, H = cols * TW, HEAD + rows * (TH + BAR)
    H += H % 2
    font = a.font or next((str(f) for f in FONTS if f.exists()), None)
    if font is None:
        sys.exit("no font with Chinese glyphs found; pass --font")
    f_title, f_stat, f_head, f_small = (ImageFont.truetype(font, s) for s in (max(12, TW // 22), max(13, TW // 20), 21, 15))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    tg = make_targets(a.targets)
    readers = [TileReader([(p, 0, None) for p in files]) for _, files in tiles]
    speed = [max(1.0, r.total / a.seconds) for r in readers]          # each video completely within --seconds
    hist = [collections.deque(maxlen=int(a.seconds * FPS)) for _ in tiles]
    stats = [collections.Counter() for _ in tiles]
    enc = subprocess.Popen([FFMPEG, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
                            "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "21", "-preset", "medium",
                            "-pix_fmt", "yuv420p", a.out], stdin=subprocess.PIPE)
    n_out = int(a.seconds * FPS)
    t_start = time.time()
    for k in range(n_out):
        canvas = np.zeros((H, W, 3), np.uint8)
        texts = []
        for i, ((title, _), rd) in enumerate(zip(tiles, readers)):
            r0, c0 = HEAD + (i // cols) * (TH + BAR), (i % cols) * TW
            im = rd.frame(k / FPS * speed[i])
            if im is None:
                continue
            boxes = [t for t in tg(im) if t.kind != "attached"][:1]          # stands in for the client's YOLO box
            t1 = time.perf_counter()
            b = analyze(im, [Target(box=t.box) for t in boxes])
            ms = (time.perf_counter() - t1) * 1e3
            lv = b.level
            hist[i].append(lv)
            stats[i][lv] += 1
            tile, s, x0, y0 = fit(im, TW, TH)
            for t in boxes:
                bx = np.array(t.box) * s + [x0, y0, x0, y0]
                cv2.rectangle(tile, (int(bx[0]), int(bx[1])), (int(bx[2]), int(bx[3])), (255, 220, 0), 1)
            col = LEVEL_COL[lv]
            ttl = f"{title}  ×{speed[i]:.1f}" if speed[i] > 1.05 else title
            cv2.rectangle(tile, (2, 2), (int(f_title.getlength(ttl)) + 12, f_title.size + 8), (18, 18, 18), -1)
            cv2.rectangle(tile, (0, 0), (TW - 1, TH - 1), col, 2 + lv)
            block = np.full((TH + BAR, TW, 3), 18, np.uint8)
            block[:TH] = tile
            hs = list(hist[i])                                              # whole history so far, newest right
            if hs:
                strip = np.array([LEVEL_COL[v] for v in hs], np.uint8)[None]
                block[TH + BAR - 4:] = cv2.resize(strip, (TW, 4), interpolation=cv2.INTER_NEAREST)
            canvas[r0:r0 + TH + BAR, c0:c0 + TW] = block
            cl = b.clarity
            typ = TYPES_ZH.get(b.cue, b.cue) if lv >= 1 else ""
            texts += [((c0 + 6, r0 + 3), ttl, f_title, (255, 255, 255)),
                      ((c0 + 5, r0 + TH + 2), f"{LEVEL_ZH[lv]} {b.score:.2f} {typ}", f_stat, col[::-1]),
                      ((c0 + TW - 118, r0 + TH + 4), f"清晰 {'-' if cl is None else f'{cl:.2f}'}  {ms:.0f}ms", f_title, (190, 190, 190))]
        pim = Image.fromarray(canvas[..., ::-1])
        d = ImageDraw.Draw(pim)
        d.text((12, 12), f"全部 {len(tiles)} 段视频 · 逐帧逆光判别（原图 + 目标框 → CPU）· 每格把整段视频压缩到 {a.seconds:.0f} 秒播完",
               font=f_head, fill=(255, 255, 255))
        x = W - 560
        for lv in range(4):
            d.rectangle([x, 18, x + 14, 32], fill=LEVEL_COL[lv][::-1])
            d.text((x + 18, 14), LEVEL_ZH[lv], font=f_small, fill=(230, 230, 230))
            x += 80
        d.text((x + 6, 14), "底条 = 档位历史", font=f_small, fill=(200, 200, 200))
        for xy, txt, fnt, fill in texts:
            d.text(xy, txt, font=fnt, fill=fill)
        enc.stdin.write(np.ascontiguousarray(np.asarray(pim)[..., ::-1]).tobytes())
        if (k + 1) % 100 == 0:
            print(f"  {k + 1}/{n_out} frames, {(time.time() - t_start) / (k + 1):.2f} s per output frame", flush=True)
    enc.stdin.close()
    enc.wait()
    for (title, _), c in zip(tiles, stats):
        tot = max(1, sum(c.values()))
        print(f"{title:18s} " + "  ".join(f"{LEVEL_ZH[l]} {100 * c[l] / tot:5.1f}%" for l in range(4)))
    print(a.out)


if __name__ == "__main__":
    main()
