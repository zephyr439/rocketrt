"""Monitor wall rendered straight from the videos: every tile shows the frame, the object box of a plain single-frame
detector (stands in for the client's YOLO: one axis-aligned box per frame, nothing when it misses), the backlight
verdict, and the MEASURED time of the backlight judgement of that very frame (rocketrt.backlight.analyze on the
1080p frame, one CPU thread, the detector not included). Only the rocket-on-screen spans are played
(tools/find_rocket_segments.py); videos are ordered longest first, shorter ones loop. No tracker, so it is light.

--sky: the client's use (2026-12-12: judged only once the rocket is in the sky): only the sky-only spans of
tools/make_sky_segments.py are played (pad, lift-off and ground shots cut out), the box is the axis-aligned box of the
rocket body held by our tracking system (rocketrt.run --log, outputs/backlight/tracklogs; stands in for the client's
YOLO), and a frame without a held body is not judged. Backlit test videos first, then the normally lit ones.

usage: make_backlight_live_mosaic.py --videos 0-8 --cols 3 --rows 3 --tile-w 640 --out wall_1.mp4
  --videos: indices into the longest-first list (printed at start), e.g. 0-8 or 9-17,19
  --rows:   pad the grid to this many rows (black), so walls of different sizes can be joined
  --tile-w: tile width in pixels (height 16:9; text scales with it); 3 x 640 = a 1920-wide wall
  --part:   "1/3" etc.: which group of videos this wall is, shown in the title
  A picture not judged (no box, or a box below the negative-list size) gets a big magenta cross.
  --sky:    sky-only demo (see above)
  --views:  backlight,quality (default): two videos from one judge pass, <out>_backlight.mp4 (逆光判别: level colour,
            degree, type, 主体偏暗) and <out>_quality.mp4 (画质判别: quality colour, smoothed 0-10, main issue, the
            画质最佳 badge); "both" = the earlier combined tile
  --boxes:  box file of the sky demo ({source file: {frame index: box}}, tools/fill_sky_boxes.py); default the sky demo's
  --head:   header text instead of the sky-demo description (e.g. a showcase group title)
  --keep-order: play the videos in the order of the segments file instead of longest first
  per-frame records (box, level, score, judge ms) go next to the video as .jsonl

Timing: two passes. Pass 1 judges every tile frame under the conditions of the README speed numbers: the frames of a
few output frames are decoded first, then judged back to back on one CPU thread, nothing else in between (no decoding,
drawing or encoding running at the same time). Pass 2 decodes again and draws; it does not judge. So the time shown
for a frame is the measured time of that very judgement, comparable with the README."""
import argparse
import collections
import json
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
from make_backlight_compare import SHAPE, source_time  # noqa: E402
from make_backlight_grid import ALL, LEVEL_COL, LEVEL_ZH  # noqa: E402
from make_backlight_wall import FONTS, TileReader  # noqa: E402
from rocketrt.backlight import LEVELS, TYPES_ZH, BestShot, Target, analyze, level_of  # noqa: E402

FFMPEG = str(Path(sys.executable).parent / "ffmpeg")
FPS = 25
TW, TH, BAR, HEAD = 480, 270, 26, 50          # tile size: set from --tile-w in main (text scales by TW / 480)
CROSS = (255, 0, 255)                          # BGR magenta: the cross over a picture that is not judged
# what each tile shows is smoothed as rocketrt.backlight.ChannelJudge / BestShot do (every frame judged and timed;
# the smoothing only changes what is displayed): backlight score time constant 0.4 s with a +-0.05 hysteresis band,
# a new "backlit" shown only after the score held above the band for SM_ON_AFTER s (ChannelJudge on_after=3: 3
# judgements at every=5, 25 fps; back to not backlit at once), the normal / slight colour boundary 0.2 with a +-0.1
# band (ChannelJudge level_band), quality for the "best" badge about 2 s, and the badge moves only when another tile
# is one point better
SM_TAU, SM_BAND, SM_ON_AFTER, LEVEL_BAND, Q_TAU, BADGE_MARGIN = 0.4, 0.05, 0.4, 0.1, 2.0, 0.1
Res = collections.namedtuple("Res", "score conf level cue quality issue issue_zh dark")
# quality view (画质判别): tile frame colour by the smoothed 0-10 quality
QCOL = {0: (70, 200, 70), 1: (0, 210, 240), 2: (0, 130, 255), 3: (40, 40, 235)}       # BGR: green yellow orange red
QNAME = {0: "画质好 ≥7", 1: "一般 5–7", 2: "差 3–5", 3: "很差 <3"}


def q_band(q):
    return 0 if q >= 0.7 else 1 if q >= 0.5 else 2 if q >= 0.3 else 3


_LOGS = {}
_FILLED = {}
_META = {}
FILLED = ROOT / "outputs/backlight/sky_demo/boxes_filled.json"     # tools/fill_sky_boxes.py: a box on (nearly) every frame


def filled_box(path, t, width):
    """the sky demo's box at time t of this file (tools/fill_sky_boxes.py: tracker / detector / short gaps filled),
    in pixels of a frame `width` wide, or None"""
    path = Path(path)
    if not _FILLED:
        _FILLED.update({ROOT / f: r for f, r in json.loads(FILLED.read_text()).items()})
    if path not in _FILLED:
        return None
    if path not in _META:
        cap = cv2.VideoCapture(str(path))
        _META[path] = (cap.get(cv2.CAP_PROP_FPS) or 25.0, cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        cap.release()
    fps, w = _META[path]
    b = _FILLED[path].get(str(int(t * fps + 1e-6)))
    if b is None:
        return None
    s = width / w
    return [v * s for v in b[:4]]


def tracker_box(path, t, width):
    """axis-aligned box (pixels of a frame `width` wide) of the rocket body our tracker held at time t of this file
    (status LOCKED, body mode), or None"""
    path = Path(path)
    if path not in _LOGS:
        log = ROOT / "outputs/backlight/tracklogs" / f"{path.parent.name}__{path.stem}.jsonl"
        cap = cv2.VideoCapture(str(path))
        fps, w = cap.get(cv2.CAP_PROP_FPS) or 25.0, cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        cap.release()
        rows = {}
        for r in map(json.loads, open(log)) if log.exists() else []:
            if r.get("status") == "LOCKED" and r.get("mode") == "body" and r.get("obb"):
                rows[r["i"]] = np.asarray(r["obb"], np.float32)
        _LOGS[path] = (fps, w, rows)
    fps, w, rows = _LOGS[path]
    o = rows.get(int(t * fps + 1e-6))
    if o is None:
        return None
    s = width / w
    return [float(o[:, 0].min() * s), float(o[:, 1].min() * s), float(o[:, 0].max() * s), float(o[:, 1].max() * s)]


def slim(res):
    """the parts of a Backlight result the wall draws"""
    return (res.score, res.conf, res.level, res.cue, res.quality, res.issue, res.issue_zh, getattr(res, "dark", None))


def judge_pass(page, readers, n_out, boxes_of, chunk=8, warm=20):
    """{(k, tile): (box, slim result or None, ms)} -- every tile frame judged back to back on preloaded frames
    (the README speed-test condition), `chunk` output frames at a time"""
    out, done = {}, 0
    t_start = time.time()
    for k0 in range(0, n_out, chunk):
        batch = []
        for k in range(k0, min(n_out, k0 + chunk)):
            for i, rd in enumerate(readers):
                im = rd.frame(k / FPS)
                if im is None:
                    continue
                if im.shape[:2] != SHAPE:
                    im = cv2.resize(im, SHAPE[::-1], interpolation=cv2.INTER_AREA)
                batch.append((k, i, im, boxes_of(i, rd, k / FPS, im)))
        if warm:                                  # first calls pay one-off set-up costs: not timed
            for _, _, im, b in batch[:warm]:
                analyze(im, [Target(box=b)] if b else [])
            warm = 0
        for k, i, im, b in batch:
            if b is None and boxes_of.skip_without_box:
                out[(k, i)] = (None, None, 0.0)
                continue
            tg = [Target(box=b)] if b else []
            t0 = time.perf_counter()
            res = analyze(im, tg)                 # the judgement, as the client would call it
            ms = (time.perf_counter() - t0) * 1000
            out[(k, i)] = (b, slim(res) if getattr(res, "judged", True) else None, ms)   # None: negative list
        done = min(n_out, k0 + chunk)
        if done % 250 < chunk:
            el = time.time() - t_start
            print(f"  judged {done}/{n_out} frames, about {el / done * (n_out - done) / 60:.0f} min left", flush=True)
    ms = np.array([v[2] for v in out.values() if v[1] is not None])
    print(f"judge pass: {len(ms)} judgements, median {np.median(ms):.2f} ms, mean {ms.mean():.2f}, "
          f"p95 {np.percentile(ms, 95):.2f}", flush=True)
    return out


def parse_idx(s):
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b) + 1)) if b else [int(a)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", required=True)
    ap.add_argument("--cols", type=int, default=4)
    ap.add_argument("--rows", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-seconds", type=float, default=8.0)
    ap.add_argument("--max-seconds", type=float, default=0, help="cut short (testing)")
    ap.add_argument("--segments", default="")
    ap.add_argument("--sky", action="store_true")
    ap.add_argument("--tile-w", type=int, default=480)
    ap.add_argument("--part", default="")
    ap.add_argument("--views", default="backlight,quality",
                    help="comma list of backlight | quality | both; several -> one video each (<out>_<view>.mp4)")
    ap.add_argument("--boxes", default="")
    ap.add_argument("--head", default="")
    ap.add_argument("--keep-order", action="store_true")
    ap.add_argument("--no-score", action="store_true",
                    help="badge shows the level only (the smoothed score can sit just under 0.5 while the hysteresis still shows backlit)")
    a = ap.parse_args()
    global TW, TH, BAR, FILLED
    if a.boxes:
        FILLED = Path(a.boxes).resolve()
    S = a.tile_w / 480.0
    u = lambda v: int(round(v * S))
    TW, TH, BAR = a.tile_w, a.tile_w * 9 // 16, u(26)
    if not a.segments:
        boxed = ROOT / "outputs/backlight/sky_segments_boxed.json"          # tools/fill_sky_boxes.py
        a.segments = str(boxed if a.sky and boxed.exists() and FILLED.exists() else
                         ROOT / "outputs/backlight" / ("sky_segments.json" if a.sky else "rocket_segments.json"))
    cv2.setNumThreads(1)                   # same condition as the speed numbers in the README (one CPU thread)
    from rocketrt.targets import OurRocketTargets

    segs = json.loads(Path(a.segments).read_text())
    normal = set(segs.get("_normal", []))
    titles = [t for t, _ in ALL] + [t for t in segs if not t.startswith("_") and t not in dict(ALL)]
    vids = [(title, [(ROOT / f, t0, t1) for f, t0, t1 in segs[title]]) for title in titles if segs.get(title)]
    if not a.keep_order:
        vids = sorted(vids, key=lambda v: (v[0] in normal, -TileReader(v[1]).total))    # backlit first, longest first
    page = [vids[i] for i in parse_idx(a.videos)]
    print("videos:", ", ".join(t for t, _ in page), flush=True)
    readers = [TileReader(sg) for _, sg in page]
    rows = max(a.rows, (len(page) + a.cols - 1) // a.cols)
    W, H = a.cols * TW, HEAD + rows * (TH + BAR)
    H += H % 2
    dur = max(a.min_seconds, max(r.total for r in readers))
    if a.max_seconds:
        dur = min(dur, a.max_seconds)
    n_out = int(dur * FPS)
    font = next(str(f) for f in FONTS if f.exists())
    f_head = ImageFont.truetype(font, 19)
    f_title, f_stat, f_small = (ImageFont.truetype(font, u(sz)) for sz in (14, 15, 14))
    f_legend = ImageFont.truetype(font, 14)
    single = None if a.sky else OurRocketTargets()

    def boxes_of(i, rd, t, im):
        if a.sky:
            src, src_t = source_time(rd, t % rd.total)
            if FILLED.exists():
                return filled_box(ROOT / src, src_t, im.shape[1])
            return tracker_box(ROOT / src, src_t, im.shape[1])
        sb = [x for x in single(im) if x.kind != "attached"][:1]
        return list(sb[0].box) if sb else None
    boxes_of.skip_without_box = a.sky
    judged = judge_pass(page, readers, n_out, boxes_of)
    readers = [TileReader(sg) for _, sg in page]           # fresh readers for the drawing pass
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    views = [v for v in a.views.split(",") if v]
    outs = {v: (out if len(views) == 1 else out.with_name(f"{out.stem}_{v}{out.suffix}")) for v in views}
    encs = {v: subprocess.Popen([FFMPEG, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
                                 "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "22", "-preset", "medium",
                                 "-pix_fmt", "yuv420p", str(o)], stdin=subprocess.PIPE) for v, o in outs.items()}
    logf = open(out.with_suffix(".jsonl"), "w")
    sums = np.zeros(len(page))
    cnts = np.zeros(len(page))
    qema = [None] * len(page)                  # smoothed quality per tile (ChannelJudge.quality): shown + badge
    sema, son, seen = [None] * len(page), [None] * len(page), [None] * len(page)   # smoothed score, state, last src/t
    spend, slvl = [None] * len(page), [None] * len(page)   # time a new "backlit" has held; shown level
    sm_a, q_a = 1 - np.exp(-1 / (FPS * SM_TAU)), 1 - np.exp(-1 / (FPS * Q_TAU))
    pick = BestShot(BADGE_MARGIN)
    t_start = time.time()
    for k in range(n_out):
        t = k / FPS
        total_ms, n_judged = 0.0, 0
        placed = []                            # (i, c0, r0, tile picture with box, title, res, lv, ms)
        for i, ((title, _), rd) in enumerate(zip(page, readers)):
            im = rd.frame(t)
            if im is None:
                continue
            if im.shape[:2] != SHAPE:
                im = cv2.resize(im, SHAPE[::-1], interpolation=cv2.INTER_AREA)
            src, src_t = source_time(rd, t % rd.total)
            if (k, i) not in judged:
                continue
            b, r, ms = judged[(k, i)]                 # judged and timed in pass 1
            sb = [Target(box=b)] if b else []
            res = Res(*r) if r else None
            if res:
                sums[i] += ms
                cnts[i] += 1
                total_ms += ms
                n_judged += 1
            logf.write(json.dumps({"k": k, "video": title, "src": src, "src_t": round(src_t, 3),
                                   "box": [round(float(v), 1) for v in sb[0].box] if sb else None,
                                   **({"score": round(res.score, 3), "conf": round(res.conf, 3), "level": res.level,
                                       "quality": None if res.quality is None else round(res.quality, 3),
                                       "issue": res.issue, "dark": None if res.dark is None else round(res.dark, 3),
                                       "ms": round(ms, 3)} if res else {})},
                                  ensure_ascii=False) + "\n")
            c0, r0 = (i % a.cols) * TW, HEAD + (i // a.cols) * (TH + BAR)
            s = TW / SHAPE[1]
            tile = cv2.resize(im, (TW, TH), interpolation=cv2.INTER_AREA)
            if sb:
                x0, y0, x1, y1 = (np.array(sb[0].box) * s).astype(int)
                cv2.rectangle(tile, (x0, y0), (x1, y1), (255, 220, 0), max(1, u(1)))
            if seen[i] is None or seen[i][0] != src or abs(src_t - seen[i][1]) > 0.5:   # new segment: start fresh
                sema[i] = son[i] = qema[i] = spend[i] = slvl[i] = None
            seen[i] = (src, src_t)
            lv = 0
            if res:
                sema[i] = res.score if sema[i] is None else sema[i] + sm_a * (res.score - sema[i])
                if son[i] is None:
                    son[i] = sema[i] >= 0.5
                elif sema[i] >= 0.5 + SM_BAND:
                    if not son[i]:
                        spend[i] = 0.0 if spend[i] is None else spend[i] + 1.0 / FPS
                        son[i] = spend[i] >= SM_ON_AFTER - 1e-9
                elif sema[i] < 0.5 - SM_BAND:
                    son[i] = False
                if son[i] or sema[i] < 0.5 + SM_BAND:
                    spend[i] = None
                slv = level_of(sema[i])[0]
                lv = max(2, slv) if son[i] else min(1, slv)
                if slvl[i] is not None and lv < 2 and slvl[i] < 2 and lv != slvl[i]:
                    b = LEVELS[0][0]               # normal / slight boundary: moves only LEVEL_BAND past it
                    if not ((lv > slvl[i] and sema[i] >= b + LEVEL_BAND) or (lv < slvl[i] and sema[i] < b - LEVEL_BAND)):
                        lv = slvl[i]
                slvl[i] = lv
                qema[i] = (None if res.quality is None else res.quality if qema[i] is None
                           else qema[i] + q_a * (res.quality - qema[i]))
            else:
                sema[i] = son[i] = qema[i] = spend[i] = slvl[i] = None
            placed.append((i, c0, r0, tile, title + (" · 正常光照" if title in normal else ""), res, lv, ms, bool(sb)))
        where = {p[0]: p for p in placed}
        bi = pick.update([qema[i] if i in where else None for i in range(len(page))])
        for view in views:
            canvas = np.zeros((H, W, 3), np.uint8)
            texts = []
            for i, c0, r0, tile0, shown, res, lv, ms, has_box in placed:
                tile = tile0.copy()
                if view == "quality":
                    qv = qema[i]
                    qb = None if res is None or qv is None else q_band(qv)
                    col = (110, 110, 110) if qb is None else QCOL[qb]
                    thick = u(2) + (3 - qb if qb is not None else 0)
                else:
                    col = LEVEL_COL[lv] if res else (110, 110, 110)
                    thick = u(2) + lv
                cv2.rectangle(tile, (u(2), u(2)), (int(f_title.getlength(shown)) + u(10), u(20)), (18, 18, 18), -1)
                if res is None:                        # not judged: a big cross over the picture
                    cv2.line(tile, (0, 0), (TW - 1, TH - 1), CROSS, u(5), cv2.LINE_AA)
                    cv2.line(tile, (TW - 1, 0), (0, TH - 1), CROSS, u(5), cv2.LINE_AA)
                cv2.rectangle(tile, (0, 0), (TW - 1, TH - 1), col, thick)
                block = np.full((TH + BAR, TW, 3), 18, np.uint8)
                block[:TH] = tile
                canvas[r0:r0 + TH + BAR, c0:c0 + TW] = block
                texts.append(((c0 + u(6), r0 + u(3)), shown, f_title, (255, 255, 255)))
                if res is None:                        # sky demo: no rocket body held in this frame -> nothing to judge
                    texts.append(((c0 + u(5), r0 + TH + u(4)), "目标框过小，这一帧不检测" if has_box else "无框，这一帧不检测",
                                  f_stat, CROSS[::-1]))
                    continue
                if view == "quality":
                    qv = qema[i]
                    main = "画质 -" if qv is None else f"画质 {10 * qv:.1f}"
                    side = res.issue_zh if (res.issue and qv is not None and qv < 0.6) else ""
                    mcol = (190, 190, 190) if qv is None else QCOL[q_band(qv)][::-1]
                    scol = (200, 200, 200)
                elif view == "backlight":
                    typ = TYPES_ZH.get(res.cue, res.cue) if lv >= 1 else ""
                    main = f"{LEVEL_ZH[lv]} {typ}" if a.no_score else f"{LEVEL_ZH[lv]} {sema[i]:.2f} {typ}"
                    side = "主体偏暗" if (res.dark or 0) >= 0.5 else ""
                    mcol, scol = LEVEL_COL[lv][::-1], (255, 170, 120)
                else:                                  # both, as before
                    typ = TYPES_ZH.get(res.cue, res.cue) if lv >= 1 else ""
                    main = f"{LEVEL_ZH[lv]} {sema[i]:.2f} {typ}"
                    why = "主体偏暗" if (res.dark or 0) >= 0.5 else (res.issue_zh if res.issue else "")
                    side = "画质 -" if res.quality is None else f"画质 {10 * res.quality:.1f}" + (f" {why}" if why else "")
                    mcol, scol = LEVEL_COL[lv][::-1], (140, 255, 170)
                texts += [((c0 + u(5), r0 + TH + u(4)), main, f_stat, mcol),
                          ((c0 + u(12) + int(f_stat.getlength(main)), r0 + TH + u(5)), side, f_small, scol)]
                tm = f"{ms:.1f} ms（均 {sums[i] / cnts[i]:.1f}）"
                if a.sky:                              # every judged tile has a box here: the time alone, right-aligned
                    texts.append(((c0 + TW - u(8) - int(f_small.getlength(tm)), r0 + TH + u(6)), tm, f_small, (150, 230, 255)))
                else:
                    texts += [((c0 + TW - u(50) - int(f_small.getlength(tm)), r0 + TH + u(6)), tm, f_small, (150, 230, 255)),
                              ((c0 + TW - u(38), r0 + TH + u(6)), "有框" if has_box else "无框", f_small,
                               (190, 190, 190) if has_box else (120, 160, 255))]
            badge = view != "backlight" and bi is not None
            if badge:                                  # the shot the quality score would put on air
                _, c0, r0 = where[bi][:3]
                cv2.rectangle(canvas, (c0 + TW - u(92), r0 + u(2)), (c0 + TW - u(3), r0 + u(22)), (0, 200, 255), -1)
            pim = Image.fromarray(canvas[..., ::-1])
            d = ImageDraw.Draw(pim)
            what = {"backlight": "逆光判别", "quality": "画质判别", "both": "逆光程度 + 画质"}[view]
            if a.sky and a.head:
                part = f"第 {a.part} 组 · " if a.part else ""
                d.text((10, 4), f"【{what}】{part}{a.head} · 原速，{len(page)} 路同时播放 · 框 = 跟踪系统锁定的箭体（代替客户 YOLO）",
                       font=f_head, fill=(255, 230, 140))
            elif a.sky:
                part = f"第 {a.part} 组 · " if a.part else ""
                d.text((10, 4), f"【{what}】{part}只判天空背景：只保留火箭升空后、背景只有天空和云的画面（发射台和地面段已剪掉）· 原速，"
                                f"{len(page)} 路同时播放 · 框 = 跟踪系统锁定的箭体（代替客户 YOLO）",
                       font=f_head, fill=(255, 230, 140))
            else:
                d.text((10, 4), f"【{what}】原图 + 单帧检测的正矩形框（模拟客户 YOLO）· 原速，{len(page)} 路同时播放 · "
                                "右下角是这一帧判别的实测耗时", font=f_head, fill=(255, 230, 140))
            if badge:
                _, c0, r0 = where[bi][:3]
                d.text((c0 + TW - u(86), r0 + u(3)), "画质最佳", font=f_small, fill=(0, 0, 0))
            x = 10
            legend = ([(QCOL[j], QNAME[j]) for j in range(4)] if view == "quality"
                      else [(LEVEL_COL[j], LEVEL_ZH[j]) for j in range(4)])
            for c, name in legend:
                d.rectangle([x, 31, x + 12, 43], fill=c[::-1])
                d.text((x + 16, 28), name, font=f_legend, fill=(230, 230, 230))
                x += 22 + int(f_legend.getlength(name)) + 12
            d.line([(x + 2, 32), (x + 14, 44)], fill=CROSS[::-1], width=3)
            d.line([(x + 14, 32), (x + 2, 44)], fill=CROSS[::-1], width=3)
            d.text((x + 18, 28), "不检测（无框 / 目标框过小）", font=f_legend, fill=(230, 230, 230))
            x += 18 + int(f_legend.getlength("不检测（无框 / 目标框过小）")) + 6
            if view == "quality":
                note = "画质 0–10（已平滑约 2 秒），不足 6 时写主要原因 · 橙色角标 = 画质最佳（别的画面高 1 分才换）"
            elif view == "backlight":
                note = "逆光程度（已平滑）≥0.5 逆光，≥0.9 强逆光 · 主体偏暗 = 箭体比周围暗（不算逆光）"
            else:
                note = "逆光程度（已平滑）≥0.5 逆光，≥0.9 强逆光 · 画质 = 目标可观测度 0–10 · 橙色角标 = 画质最佳（防抖）"
            d.text((x + 10, 28), note, font=f_legend, fill=(200, 200, 200))
            summ = (f"本帧 {n_judged} 路判别合计 {total_ms:.1f} ms · CPU 单线程，每路按 1080p 原图送入，"
                    "耗时不含目标检测")
            d.text((W - 10 - int(f_legend.getlength(summ)), 28), summ, font=f_legend, fill=(150, 230, 255))
            for xy, txt, fnt, fill in texts:
                d.text(xy, txt, font=fnt, fill=fill)
            encs[view].stdin.write(np.ascontiguousarray(np.asarray(pim)[..., ::-1]).tobytes())
        if (k + 1) % 250 == 0:
            el = time.time() - t_start
            print(f"  drawn {k + 1}/{n_out} frames, {el / (k + 1):.2f} s per frame, about {el / (k + 1) * (n_out - k - 1) / 60:.0f} min left",
                  flush=True)
    for e in encs.values():
        e.stdin.close()
        e.wait()
    logf.close()
    print(", ".join(str(o) for o in outs.values()),
          f"{n_out / FPS:.1f} s, {W}x{H}, judge mean {sums.sum() / max(1, cnts.sum()):.2f} ms over {int(cnts.sum())} judgements")


if __name__ == "__main__":
    main()
