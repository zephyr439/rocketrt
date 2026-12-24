"""Writes the settings page: one HTML file, opens in any browser without a network. The customer says what matters most (points per flaw), sees at once how
that orders real shots, why, and which camera would have been shown; saves 偏好.json for rocketrt.preference.Preference.load().

    python tools/make_board.py spec.json 评分设置.html            (--reuse: only rebuild the page around the last measurements)

spec.json: {"title": "...", "note": "...",
  "pieces":   [{"clip": "a.mp4", "boxes": "a.json", "t0": 3.0, "seconds": 2.0}, ...],      # single shots to compare, two seconds each
  "channels": [{"clip": "b.mp4", "boxes": "b.json", "t0": 0.0, "name": "1 号机位"}, ...],   # shown side by side as cameras of one launch
  "channel_seconds": 15}
boxes: {"<frame number>": [x0, y0, x1, y1], ...} the rocket's box in pixels, frames without one left out. Everything is measured here by
rocketrt.shot.ChannelShot, frame by frame. Needs ffmpeg with VP9."""
import base64, json, os, subprocess, sys
from pathlib import Path
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "threads;1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import cv2
import numpy as np

from rocketrt import preference as P
from rocketrt.shot import ChannelShot

FFMPEG = next((str(p) for p in (Path(sys.executable).with_name("ffmpeg"),) if p.exists()), "ffmpeg")
KEEP = ("judged", "ready", "why", "warning", *P.CURVES)


def measure(clip, boxes, t_end):
    """[(t, state)] from the start of the clip to t_end, about 6 per second"""
    cap = cv2.VideoCapture(str(clip))
    fps, ch, i, out, last = cap.get(5) or 25.0, ChannelShot(), 0, [], None
    while i < t_end * fps:
        ok, f = cap.read()
        if not ok:
            break
        b = boxes.get(str(i))
        s = ch.update(f, b, i / fps)
        if s.t != last:
            last = s.t
            out.append((i / fps, s.as_dict()))
        i += 1
    cap.release()
    return out


def slim(d):
    return {k: (round(d[k], 3) if isinstance(d[k], float) else d[k]) for k in KEEP if d.get(k) is not None}


def media(clip, t0, seconds, width, crf, base_dir):
    """[webm, first picture as jpg, mp4], base64: Chromium and Firefox on Linux play VP9 without extra codecs, iPhones want H.264"""
    vf = f"scale={width}:-2:flags=area,fps=25"
    webm = subprocess.run([FFMPEG, "-v", "error", "-ss", str(t0), "-t", str(seconds), "-i", str(clip), "-an", "-vf", vf, "-c:v", "libvpx-vp9", "-crf", str(crf), "-b:v", "0",
                           "-row-mt", "1", "-threads", "4", "-cpu-used", "3", "-pix_fmt", "yuv420p", "-f", "webm", "pipe:1"], check=True, capture_output=True).stdout
    jpg = subprocess.run([FFMPEG, "-v", "error", "-ss", str(t0), "-i", str(clip), "-frames:v", "1", "-vf", f"scale={width}:-2:flags=area", "-q:v", "6", "-f", "mjpeg", "pipe:1"],
                         check=True, capture_output=True).stdout
    mp4 = base_dir / f"_{os.getpid()}.mp4"                                    # mp4 needs a real file
    subprocess.run([FFMPEG, "-v", "error", "-y", "-ss", str(t0), "-t", str(seconds), "-i", str(clip), "-an", "-vf", vf, "-c:v", "libx264", "-crf", str(crf - 4), "-preset", "slow", "-threads", "4",
                    "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(mp4)], check=True)
    b64 = lambda b: base64.b64encode(b).decode()
    out = [b64(webm), "data:image/jpeg;base64," + b64(jpg), b64(mp4.read_bytes())]
    mp4.unlink()
    return out


def config():
    return dict(curves={k: dict(name=v[0], what=v[1], curve=v[2]) for k, v in P.CURVES.items()}, extra=P.EXTRA, unknown=P.UNKNOWN, why=P.WHY_ZH,
                presets={n: P.Preference.preset(n).points for n in P.PRESETS})


def main(spec, out, reuse=None):
    base = Path(spec).resolve().parent
    S = json.loads(Path(spec).read_text(encoding="utf-8"))
    if reuse == "--reuse":                                                     # the page changed, not the footage: take the last measurements
        return write(S, json.loads((base / "board_data.json").read_text(encoding="utf-8")), out)
    load = lambda p: json.loads((base / p).read_text())
    items, chans = [], []
    for n, c in enumerate(S.get("pieces", [])):
        t0, sec = float(c.get("t0", 0)), float(c.get("seconds", 2))
        R = [d for t, d in measure(base / c["clip"], load(c["boxes"]), t0 + sec) if t >= t0]
        J = [d for d in R if d["judged"] and d["ready"]]
        if len(J) < 0.6 * len(R) or not J:
            print("left out, no steady target:", c["clip"])
            continue
        v = {k: float(np.median([d[k] for d in J if d.get(k) is not None])) for k in P.CURVES if any(d.get(k) is not None for d in J)}
        items.append(dict(v={**slim(v), "judged": True, "ready": True, "warning": False}, m=media(base / c["clip"], t0, sec, 640, c.get("crf", 30), base), src=c.get("name", "")))
        print(n, c["clip"], {k: round(x, 2) for k, x in v.items()}, len(items[-1]["m"][0]) // 1024, "KB", flush=True)
    T = float(S.get("channel_seconds", 15))
    for n, c in enumerate(S.get("channels", [])):
        t0 = float(c.get("t0", 0))
        R = [(round(t - t0, 3), slim(d)) for t, d in measure(base / c["clip"], load(c["boxes"]), t0 + T) if t >= t0]
        chans.append(dict(name=c.get("name", f"{n + 1} 号机位"), rows=R, m=media(base / c["clip"], t0, T, 480, c.get("crf", 34), base)))
        print("channel", n, len(R), len(chans[-1]["m"][0]) // 1024, "KB", flush=True)
    D = dict(items=items, channels=chans, seconds=T)
    (base / "board_data.json").write_text(json.dumps(D, ensure_ascii=False), encoding="utf-8")
    write(S, D, out)


def write(S, D, out):
    page = (ROOT / "tools/board/page.html").read_text(encoding="utf-8")
    data = json.dumps(dict(title=S.get("title", "精选画面评分"), note=S.get("note", ""), **D), ensure_ascii=False).replace("</", "<\\/")
    for mark, text in (("/*CFG*/", "const CFG = " + json.dumps(config(), ensure_ascii=False) + ";"), ("/*CORE*/", (ROOT / "tools/board/core.js").read_text(encoding="utf-8")), ("/*DATA*/", "const DATA = " + data + ";")):
        page = page.replace(mark, text)
    Path(out).write_text(page, encoding="utf-8")
    print(out, round(len(page) / 1e6, 1), "MB")


if __name__ == "__main__":
    main(*sys.argv[1:4])
