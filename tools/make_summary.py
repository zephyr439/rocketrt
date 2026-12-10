"""Summary video of the current system on three groups of footage: the original training set, the footage found
later (partly used for training), and held-out test videos that never touched training.

Rendered clips (rocketrt.run --out) are cut to highlight windows, letterboxed to 1280x720 @ 30 fps, captioned
(Chinese, Microsoft YaHei) and joined with title / section / credit cards.
usage: make_summary.py [--render outputs/summary_v32/render] [--out outputs/summary_v32/summary.mp4]
"""
import argparse
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
FF = str(Path(sys.executable).parent / "ffmpeg")
W, H, FPS = 1280, 720, 30
_FONTS = [Path.home() / ".fonts/msyh.ttc", Path("/mnt/c/Windows/Fonts/msyh.ttc"), Path("C:/Windows/Fonts/msyh.ttc"),
          Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"), Path("/System/Library/Fonts/PingFang.ttc")]
FONT = next((str(p) for p in _FONTS if p.exists()), None)          # any CJK font (Microsoft YaHei preferred)
FONT_B = next((str(p) for p in (Path("/mnt/c/Windows/Fonts/msyhbd.ttc"), Path("C:/Windows/Fonts/msyhbd.ttc")) if p.exists()), FONT)

S1, S2, S3 = "原始训练集", "后来收集的训练视频", "从未参与训练的测试视频"
# (render name, start s, end s, speed, group, title, description)
SEGMENTS = [
    ("1_0", 0, None, 0.5, S1, "第 1 组 · 塔架前逆光剪影", "太阳在火箭背后，箭体是亮天空前的一道暗影（图片序列，半速）"),
    ("1_1", 0, None, 0.5, S1, "第 1 组 · 黄昏远景剪影", "低对比度的远处剪影（半速）"),
    ("1_2", 0, None, 0.5, S1, "第 1 组 · 冲向太阳（最难）", "火箭飞进太阳眩光和镜头光斑里（半速）"),
    ("2_0", 0, None, 0.5, S1, "第 2 组 · 夕阳转运", "整体偏暗、天空很亮，镜头掠过（半速）"),
    ("2_1", 0, None, 0.5, S1, "第 2 组 · 太阳星芒紧贴火箭", "星芒和火箭重叠（半速）"),
    ("3_0", 0, None, 0.5, S1, "第 3 组 · 海面镜面反光", "回收船上的助推器，海面碎高光（半速）"),
    ("qf01", 0, 24, 1.0, S1, "千帆极轨 01", "起飞 → 倾斜爬升 → 飞出画面；右上角小窗始终把火箭放在中间"),
    ("qf06", 0, 20, 1.0, S1, "千帆极轨 06", "雾化过曝的天空、太阳眩光"),
    ("psyche1", 14, 46, 1.0, S2, "Falcon Heavy · Psyche（NASA）", "阴天过曝：起飞后画面几乎全白，随后在灰白雾和云里远距离跟踪"),
    ("psyche2", 0, 14, 1.0, S2, "Falcon Heavy · Psyche 旗杆机位（NASA）", "几乎全白的天空；不会锁到旗杆和倒计时牌上"),
    ("antares", 10, 40, 1.0, S2, "Antares · Cygnus OA-8（NASA）", "日出后迎着低空太阳：火箭从太阳眩光前穿过，之后天空发白只剩尾焰"),
    ("ariane5", 0, None, 1.0, S3, "Ariane 5 · VA248，库鲁（日落）",
     "日落剪影、橙色尾焰、只看得到尾焰的特写；本段实测命中率约 94%（SAM 2 真值，每秒 5 帧）"),
    ("angara", 0, 6, 1.0, S3, "Angara-A5 · 普列谢茨克（太阳眩光）", "塔架背后是过曝的太阳和地面雾气"),
    ("angara", 17, 34, 1.0, S3, "Angara-A5 · 普列谢茨克（太阳眩光）",
     "点火、起飞、爬升进眩光；整段实测命中率约 91%（SAM 2 真值，每秒 5 帧）"),
]
SECTIONS = {
    S1: ("① 原始训练集", ["客户提供的 3 组逆光图片序列和 2 段千帆发射视频", "这些场景参与了训练，代表系统在见过的场景上的表现"]),
    S2: ("② 后来收集的训练视频", ["NASA 公开的逆光、过曝发射视频（test_web）", "其中部分镜头经人工审核后加入了训练（箭体和尾焰两类）"]),
    S3: ("③ 从未参与训练的测试视频", ["第二批公开视频（test_web2）：新火箭、新发射场", "训练从未使用，同一场发射的图片也已排除；第三批盲测视频未使用"]),
}
TITLE = ("逆光 / 过曝场景下的火箭实时识别", ["rocketrt · 2026-12-10 最新版",
         "检测 + 规则跟踪器与粒子滤波逐帧择优 + 尾焰推算箭体 + 锁定目标的放大小窗",
         "以下画面全部是系统逐帧处理的原样输出；左上角为每帧耗时（渲染时含视频编码，比纯处理略慢）"])
LEGEND = ["绿色框：锁定的箭体    黄色框：箭体看不清时由尾焰推算的位置    橙色虚线：被遮挡时按轨迹预测",
          "右上角小窗：锁定目标的放大画面（局部对比度增强）"]
CREDITS = ("素材来源", [
    "原始训练集：客户提供",
    "Falcon Heavy / Psyche：NASA/Michelle Stone，编辑 NASA/Isaac Watson（KSC），公有领域",
    "Antares / Cygnus OA-8：NASA Wallops Flight Facility，公有领域",
    "Ariane 5 VA248：Arianespace（Arianespace TV），CC BY 3.0",
    "Angara-A5（2025-06-19）：Ministry of Defence of the Russian Federation (mil.ru)，CC BY 4.0",
    "均经 Wikimedia Commons 或 images.nasa.gov 直接下载；画面叠加了识别结果"])


def font(size, bold=False):
    return ImageFont.truetype(FONT_B if bold else FONT, size)


def text_img(img, items):
    """items: (x, y, text, size, rgb, bold)"""
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(pil)
    for x, y, s, size, rgb, bold in items:
        d.text((x, y), s, font=font(size, bold), fill=rgb)
    return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


def card(title, lines, accent=(120, 200, 255), legend=None):
    im = np.full((H, W, 3), (24, 18, 14), np.uint8)
    cv2.rectangle(im, (80, 236), (86, 236 + 64 + 46 * len(lines)), accent[::-1], -1)
    items = [(110, 230, title, 46, (255, 255, 255), True)]
    for k, s in enumerate(lines):
        items.append((112, 310 + 46 * k, s, 24, (205, 215, 230), False))
    if legend:
        for k, s in enumerate(legend):
            items.append((112, 590 + 34 * k, s, 19, (150, 230, 160), False))
    return text_img(im, items)


def fit(img):
    h, w = img.shape[:2]
    s = min(W / w, H / h)
    r = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    out = np.zeros((H, W, 3), np.uint8)
    y, x = (H - r.shape[0]) // 2, (W - r.shape[1]) // 2
    out[y:y + r.shape[0], x:x + r.shape[1]] = r
    return out


def caption_layer(group, title, desc):
    """Pre-rendered caption bar (BGR image + alpha mask) for the bottom of the frame."""
    bar = np.zeros((H, W, 3), np.uint8)
    col = {S1: (120, 200, 255), S2: (255, 210, 120), S3: (140, 240, 150)}[group]
    tag = {S1: "原始训练集（训练用过）", S2: "后来收集（部分训练用过）", S3: "从未参与训练"}[group]
    bar = text_img(bar, [(24, H - 78, tag, 18, col, True), (24, H - 54, title, 24, (255, 255, 255), True),
                         (24 + 12 + int(font(24, True).getlength(title)), H - 50, desc, 18, (215, 220, 230), False)])
    mask = np.zeros((H, W), np.float32)
    mask[H - 86:, :] = 0.62
    txt = (bar.max(2) > 0).astype(np.float32)
    return bar, mask, txt


def apply_caption(f, cap):
    bar, mask, txt = cap
    out = f.astype(np.float32) * (1 - mask[..., None])
    out = np.where(txt[..., None] > 0, bar.astype(np.float32), out)
    return out.astype(np.uint8)


def segment_frames(path, t0, t1, speed):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    i0 = int(round(t0 * fps))
    i1 = n if t1 is None else min(n, int(round(t1 * fps)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, i0)
    cur_i, cur = i0 - 1, None
    k = 0
    while True:
        want = i0 + int(k / FPS * speed * fps)       # source frame shown at output frame k
        if want >= i1:
            break
        while cur_i < want:
            ok, f = cap.read()
            if not ok:
                cap.release()
                return
            cur_i, cur = cur_i + 1, f
        yield cur
        k += 1
    cap.release()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--render", default=str(ROOT / "outputs/summary_v32/render"))
    ap.add_argument("--out", default=str(ROOT / "outputs/summary_v32/summary.mp4"))
    a = ap.parse_args()
    rd = Path(a.render)
    p = subprocess.Popen([FF, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS),
                          "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "21", "-pix_fmt", "yuv420p",
                          "-movflags", "+faststart", a.out], stdin=subprocess.PIPE)

    def put(img, seconds=None, n=None):
        for _ in range(n if n is not None else int(seconds * FPS)):
            p.stdin.write(img.tobytes())

    def fade(img, seconds):
        k = int(seconds * FPS)
        for j in range(k):
            a_ = min(1.0, j / 8.0, (k - j) / 8.0)
            p.stdin.write((img.astype(np.float32) * a_).astype(np.uint8).tobytes())

    fade(card(TITLE[0], TITLE[1], (255, 255, 255), LEGEND), 6.0)
    group = None
    total = 0
    for name, t0, t1, speed, g, title, desc in SEGMENTS:
        if g != group:
            group = g
            fade(card(*SECTIONS[g], accent={S1: (120, 200, 255), S2: (255, 210, 120), S3: (140, 240, 150)}[g]), 3.5)
        cap = caption_layer(g, title, desc)
        cnt = 0
        for f in segment_frames(rd / f"{name}.mp4", t0, t1, speed):
            p.stdin.write(apply_caption(fit(f), cap).tobytes())
            cnt += 1
        total += cnt
        print(f"{name:8s} {t0}-{t1} x{speed}: {cnt / FPS:5.1f} s", flush=True)
    fade(card(*CREDITS, accent=(200, 200, 200)), 8.0)
    p.stdin.close()
    p.wait()
    print("video seconds (clips only):", round(total / FPS, 1), "->", a.out)


if __name__ == "__main__":
    main()
