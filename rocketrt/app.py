"""Click-and-demo web app: drop a video (or pick a sample / camera / stream URL) and watch the rocket
being annotated in real time, side by side with the original.

  python -m rocketrt.app            # then open http://localhost:7860 in a browser
  python -m rocketrt.app --port 8000 --weights weights/rocket_seg.pt

The model is loaded once. Each "start" opens a session that reads the source at its native frame rate
(stale frames are dropped if processing falls behind, as with a live camera), runs the same Pipeline as
the CLI, and publishes frames to an MJPEG stream plus live statistics to /api/stats.
"""
import argparse
import os
import json
import re
import threading
import time
from collections import Counter, deque
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, Response, jsonify, request, send_from_directory

from .detector import RocketDetector
from .io import VideoSink, VideoSource
from .pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
UPLOADS = ROOT / "data" / "uploads"
OUTDIR = ROOT / "outputs" / "app"
LOGDIR = OUTDIR / "logs"           # per-frame records of every demo session (for diagnosing what was seen)
cv2.setNumThreads(4)

SAMPLES = [   # (id, title, path relative to ROOT, group: train = original set, web = collected later and partly
              #  used for training, test = never used for training). Download with: python tools/get_samples.py
    ("1_2", "冲向太阳：目标进入眩光与光斑（最难）", "data/clips/1_2.mp4", "train"),
    ("qf01_0", "千帆极轨01：起飞 → 倾斜爬升 → 出画/重新捕获", "data/clips/qf01_0.mp4", "train"),
    ("qf06_0", "千帆极轨06：雾化过曝天空、太阳眩光", "data/clips/qf06_0.mp4", "train"),
    ("2_1", "太阳星芒紧贴火箭", "data/clips/2_1.mp4", "train"),
    ("3_0", "海面镜面碎高光（回收助推器）", "data/clips/3_0.mp4", "train"),
    ("2_0", "夕阳转运，整体偏暗 + 高光，镜头掠过", "data/clips/2_0.mp4", "train"),
    ("1_0", "塔架前逆光剪影", "data/clips/1_0.mp4", "train"),
    ("1_1", "黄昏远景剪影", "data/clips/1_1.mp4", "train"),
    ("t_psyche", "Falcon Heavy（Psyche）：阴天过曝、穿云", "data/test_web/psyche_falconheavy_overexposed/clip.mp4", "web"),
    ("t_antares", "Antares OA-8：日出后雾霾中迎着太阳", "data/test_web/antares_oa8_sun_haze/clip.mp4", "web"),
    ("t_roman", "Falcon Heavy（Roman）：日出、太阳贴着整流罩", "data/test_web/roman_falconheavy_sunrise/clip.mp4", "web"),
    ("t_landing", "Falcon Heavy 助推器回收：逆光雾霾 + 海面反光", "data/test_web/roman_falconheavy_sunrise/clip_landing.mp4", "web"),
    ("t_artemis", "SLS（Artemis II）：太阳紧贴台上火箭剪影（弱项）", "data/test_web/artemis2_sls_sun_pad/clip.mp4", "web"),
    ("t_atlas", "Atlas V（Mars 2020）：黄色眩光天空中爬升、手持晃动", "data/test_web/mars2020_atlasv_glare/clip.mp4", "test"),
    ("t_atlas2", "Atlas V：海面反光 + 远距跟踪", "data/test_web/mars2020_atlasv_glare/clip2.mp4", "test"),
    ("t_delta", "Delta IV Heavy（NROL-91）：几乎全白的过曝天空", "data/test_web/nrol91_deltaivheavy_washout/clip.mp4", "test"),
    ("t_ariane5", "Ariane 5（VA248）：库鲁日落剪影", "data/test_web2/ariane5_va248_kourou_sunset/clip.mp4", "test"),
    ("t_angara", "Angara-A5：普列谢茨克，迎着太阳眩光起飞", "data/test_web2/angara_a5_plesetsk_sunglare/clip.mp4", "test"),
]
_SAMPLE = {k: (t, p) for k, t, p, _ in SAMPLES}
SCENE_CN = {"NORMAL": "正常曝光", "BACKLIT-HOT": "① 高曝光区 / 雾化", "LOW-KEY+HIGHLIGHTS": "② 整体偏暗 + 高光",
            "SPECULAR-GLINT": "③ 镜面碎高光"}
STATUS_CN = {"LOCKED": "锁定", "COAST": "预测中（目标被遮挡）", "PLUME": "按尾焰推算箭体（箭体看不清）", "SEARCH": "搜索中"}


def _safe_name(name):
    stem, suf = Path(name).stem, Path(name).suffix.lower()
    stem = re.sub(r"[^\w\-]+", "_", stem, flags=re.UNICODE).strip("_")[:60] or "video"
    return f"{time.strftime('%m%d_%H%M%S')}_{stem}{suf or '.mp4'}"


VIDEO_EXT = {".mp4", ".mov", ".mkv", ".avi", ".m4v", ".webm", ".ts", ".flv", ".wmv", ".mpg", ".mpeg", ".mts", ".m2ts"}


def _to_wsl_path(val):
    """Normalise a user-typed path; on WSL / Linux, Windows-style paths are mapped (below). On native Windows
    the path is used as typed (quotes / file:// removed)."""
    if os.name == "nt":
        val = val.strip().strip('"').strip("'")
        if val.lower().startswith("file:///"):
            from urllib.parse import unquote
            val = unquote(val[8:])
        return val
    return _to_wsl_path_posix(val)


def _to_wsl_path_posix(val):
    """Windows-style paths -> paths this (WSL) process can open:
    C:\\Users\\x\\a.mp4 -> /mnt/c/Users/x/a.mp4;  \\\\wsl.localhost\\Ubuntu\\home\\x -> /home/x (also \\\\wsl$\\...);
    file:///C:/... and quoted paths ("Copy as path") too."""
    val = val.strip().strip('"').strip("'")
    if val.lower().startswith("file:///"):
        from urllib.parse import unquote
        val = unquote(val[8:])
    m = re.match(r"^[\\/]{2}wsl(?:\.localhost|\$)[\\/][^\\/]+(.*)$", val, flags=re.I)
    if m:
        return (m.group(1).replace("\\", "/") or "/")
    m = re.match(r"^([A-Za-z]):[\\/]?(.*)$", val)
    if m:
        return f"/mnt/{m.group(1).lower()}/" + m.group(2).replace("\\", "/")
    return val


def _win_path(p):
    """/mnt/c/Users/x -> C:\\Users\\x (for display); other WSL paths unchanged."""
    m = re.match(r"^/mnt/([a-z])(/.*)?$", p)
    return (m.group(1).upper() + ":" + (m.group(2) or "/").replace("/", "\\")) if m else p


def _browse_roots():
    if os.name == "nt":                                   # native Windows: user folders + drives
        roots, home = [], Path.home()
        for sub, label in (("Desktop", "桌面"), ("Downloads", "下载"), ("Videos", "视频"), ("Documents", "文档")):
            if (home / sub).is_dir():
                roots.append({"name": label, "path": str(home / sub)})
        import string
        for c in string.ascii_uppercase:
            if Path(f"{c}:/").exists():
                roots.append({"name": f"{c} 盘", "path": f"{c}:\\"})
        roots.append({"name": "本项目 data 文件夹", "path": str(ROOT / "data")})
        return roots
    roots = []
    users = [u for u in sorted(Path("/mnt/c/Users").glob("*")) if u.is_dir() and u.name not in
             ("Public", "Default", "Default User", "All Users", "defaultuser0", "WsiAccount")] if Path("/mnt/c/Users").exists() else []
    for u in users:
        for sub, label in (("Desktop", "桌面"), ("Downloads", "下载"), ("Videos", "视频"), ("Documents", "文档")):
            if (u / sub).is_dir():
                roots.append({"name": f"{label}（{u.name}）", "path": str(u / sub)})
    for d in sorted(Path("/mnt").glob("[a-z]")):
        if d.is_dir():
            roots.append({"name": f"{d.name.upper()} 盘", "path": str(d)})
    roots.append({"name": "WSL 主目录", "path": str(Path.home())})
    roots.append({"name": "本项目 data 文件夹", "path": str(ROOT / "data")})
    return roots


def _resolve_source(spec):
    """'sample:1_2' | 'upload:<file>' | 'camera:0' | 'url:rtsp://...' | 'path:<file>' (Windows paths ok)."""
    kind, _, val = spec.partition(":")
    val = val.strip().strip('"')
    if kind == "sample":
        title, rel = _SAMPLE[val]
        return str(ROOT / rel), title
    if kind == "upload":
        p = (UPLOADS / Path(val).name)
        return str(p), Path(val).name
    if kind == "camera":
        return str(int(val or 0)), f"摄像头 {int(val or 0)}"
    if kind in ("url", "path"):
        if kind == "path" or not re.match(r"^[a-z]+://", val):
            val = _to_wsl_path(val)
            if val.isdigit():
                return val, f"摄像头 {val}"
            return val, Path(val).name
        return val, val
    raise ValueError(f"unknown source: {spec}")


class Session(threading.Thread):
    def __init__(self, pipe, source, name, loop, save, compare):
        super().__init__(daemon=True)
        self.pipe, self.name, self.save, self.compare = pipe, name, save, compare
        self.src = VideoSource(source, realtime=True, loop=loop)
        self.cond = threading.Condition()
        self.seq, self.latest = 0, None
        self.status, self.error, self.output = "starting", "", ""
        self.stats = {}
        self._halt = False
        self.counts = Counter()
        self.lat = deque(maxlen=30)
        self.det_ms = deque(maxlen=30)
        self.lat_hist = deque(maxlen=120)
        self.disp_fps, self._t_last = 0.0, None
        self.t_start = time.time()

    def stop(self):
        self._halt = True
        self.src.resume()

    def _publish(self, orig, vis):
        h, w = vis.shape[:2]
        tw = 960 if self.compare else 1280
        s = min(1.0, tw / w)
        size = (int(w * s), int(h * s))
        v = cv2.resize(vis, size, interpolation=cv2.INTER_LINEAR) if s < 1 else vis.copy()
        if self.compare and orig is not None:
            v = np.hstack([orig, np.full((v.shape[0], 6, 3), 30, np.uint8), v])
        with self.cond:
            self.latest = v
            self.seq += 1
            self.cond.notify_all()

    def run(self):
        sink = None
        try:
            W, H = self.src.size
            self.status = "warming"
            self.pipe.reset((W, H), self.src.fps)
            if self.save:
                OUTDIR.mkdir(parents=True, exist_ok=True)
                self.output = f"{Path(self.name).stem[:40]}_{time.strftime('%H%M%S')}_annotated.mp4"
                self.output = re.sub(r"[^\w\-.]+", "_", self.output, flags=re.UNICODE)
                sink = VideoSink(str(OUTDIR / self.output), (W, H), self.src.fps)
            self.status = "running"
            last_loop = 0
            LOGDIR.mkdir(parents=True, exist_ok=True)
            logf = open(LOGDIR / f"{time.strftime('%m%d_%H%M%S')}_{re.sub(r'[^\w-]+', '_', Path(self.name).stem)[:30]}.jsonl", "w")
            for idx, frame in self.src.frames():
                if self._halt:
                    break
                if self.src.cur_loop != last_loop:           # first frame of a new loop: start a fresh track
                    last_loop = self.src.cur_loop
                    self.pipe.reset((W, H), self.src.fps)
                orig = None
                if self.compare:
                    s = min(1.0, 960 / W)
                    orig = cv2.resize(frame, (int(W * s), int(H * s)), interpolation=cv2.INTER_LINEAR) if s < 1 else frame.copy()
                vis, rec = self.pipe.step(idx, frame)
                if sink is not None:
                    sink.write(vis)
                self._publish(orig, vis)
                now = time.perf_counter()
                if self._t_last is not None:
                    inst = 1.0 / max(1e-6, now - self._t_last)
                    self.disp_fps = inst if self.disp_fps == 0 else 0.9 * self.disp_fps + 0.1 * inst
                self._t_last = now
                self.counts[rec["status"]] += 1
                self.lat.append(rec["wall"])
                self.det_ms.append(rec["t"]["detect"])
                self.lat_hist.append(round(rec["wall"], 1))
                self.stats = rec
                self.status = "paused" if self.src.paused else "running"
                logf.write(json.dumps({**{k: v for k, v in rec.items() if k != "scene_name"},
                                       "pos": idx, "loop": self.src.cur_loop, "dropped": self.src.dropped}) + "\n")
            self.status = "stopped" if self._halt else "finished"
        except Exception as e:  # surface errors in the UI instead of dying silently
            self.status, self.error = "error", f"{type(e).__name__}: {e}"
        finally:
            self.src.close()
            if sink is not None:
                sink.close()
            try:
                logf.close()
            except NameError:
                pass

    def snapshot(self):
        r = self.stats or {}
        n = sum(self.counts.values()) or 1
        return {
            "status": self.status, "error": self.error, "name": self.name,
            "frames": sum(self.counts.values()), "dropped": self.src.dropped,
            "pos": self.src.pos, "n_frames": self.src.n_frames, "loops": self.src.loops,
            "src_fps": round(self.src.fps, 2), "size": list(self.src.size),
            "disp_fps": round(self.disp_fps, 1),
            "proc_ms": round(float(np.mean(self.lat)), 1) if self.lat else 0.0,
            "det_ms": round(float(np.mean(self.det_ms)), 1) if self.det_ms else 0.0,
            "lat_hist": list(self.lat_hist),
            "track": r.get("status", "SEARCH"), "track_cn": STATUS_CN.get(r.get("status", "SEARCH"), ""),
            "score": r.get("score", 0.0), "tilt": r.get("tilt"), "length": r.get("length"), "miss": r.get("miss", 0),
            "scene": r.get("scene_name", ""), "scene_cn": SCENE_CN.get(r.get("scene_name", ""), ""),
            "share": {k: round(100 * (self.counts[k] + (self.counts["PLUME"] if k == "COAST" else 0)) / n, 1)
                      for k in ("LOCKED", "COAST", "SEARCH")},
            "output": self.output if self.status in ("finished", "stopped") else "",
            "elapsed": round(time.time() - self.t_start, 1),
        }


class Engine:
    def __init__(self, weights, tracker="hybrid"):
        from .paths import lockon_weights, obb_weights, relation_weights
        self.det = RocketDetector(weights, frame_shape=(1080, 1920))
        fb = obb_weights()                                     # rotated-box model, used when seg finds nothing
        self.fallback = RocketDetector(str(fb), frame_shape=(1080, 1920)) if fb else None
        lo, rl = lockon_weights(), relation_weights()
        rel = None
        if rl:
            from .relation import RelationModel
            rel = RelationModel(rl)
        self.pipe = Pipeline(self.det, fallback=self.fallback, relation=rel, lockon=str(lo) if lo else None,
                             tracker=tracker)
        self.pipe.reset((1920, 1080), 30.0)          # warm up once at start-up
        self.session = None
        self.lock = threading.Lock()
        self.gen = 0                                  # increments on every new session
        try:
            import torch
            self.gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "无（CPU 运行，较慢）"
        except Exception:
            self.gpu = "?"

    def start(self, spec, loop, save, compare, tracker=None):
        with self.lock:
            self.stop()
            if tracker in ("hybrid", "rules", "pf"):
                self.pipe.tracker_kind = tracker      # takes effect at the session's pipe.reset()
            src, name = _resolve_source(spec)
            s = Session(self.pipe, src, name, loop, save, compare)
            self.session = s
            self.gen += 1
            s.start()
            return s

    def stop(self):
        s = self.session
        if s is not None and s.is_alive():
            s.stop()
            s.join(timeout=5)


def create_app(engine):
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 ** 3

    @app.get("/")
    def index():
        return Response(PAGE, mimetype="text/html")

    @app.get("/api/info")
    def info():
        return jsonify(detector=engine.det.desc, gpu=engine.gpu)

    @app.get("/api/sources")
    def sources():
        ups = sorted(UPLOADS.glob("*"), key=lambda p: p.stat().st_mtime, reverse=True) if UPLOADS.exists() else []
        return jsonify(samples=[{"id": k, "title": t, "group": g} for k, t, rel, g in SAMPLES if (ROOT / rel).exists()],
                       uploads=[{"id": p.name, "title": p.name, "mb": round(p.stat().st_size / 2 ** 20, 1)} for p in ups[:20]])

    @app.get("/api/browse")
    def browse():
        """Folder listing for the in-page file picker (server is bound to localhost only)."""
        raw = request.args.get("path", "").strip()
        if not raw:
            return jsonify(ok=True, path="", shown="", parent=None, dirs=[], files=[], roots=_browse_roots())
        d = Path(_to_wsl_path(raw)).expanduser()
        if d.is_file():
            d = d.parent
        if not d.is_dir():
            return jsonify(ok=False, error=f"找不到文件夹：{raw}"), 404
        dirs, files = [], []
        try:
            for e in sorted(d.iterdir(), key=lambda e: e.name.lower()):
                if e.name.startswith(".") or e.name.startswith("$"):
                    continue
                try:
                    if e.is_dir():
                        dirs.append({"name": e.name, "path": str(e)})
                    elif e.suffix.lower() in VIDEO_EXT:
                        files.append({"name": e.name, "path": str(e), "mb": round(e.stat().st_size / 2 ** 20, 1)})
                except OSError:
                    continue
        except PermissionError:
            return jsonify(ok=False, error=f"没有权限打开：{_win_path(str(d))}"), 403
        parent = str(d.parent) if d.parent != d else None
        return jsonify(ok=True, path=str(d), shown=_win_path(str(d)), parent=parent, dirs=dirs, files=files,
                       roots=_browse_roots())

    @app.post("/api/upload")
    def upload():
        f = request.files.get("file")
        if f is None or not f.filename:
            return jsonify(ok=False, error="没有收到文件"), 400
        UPLOADS.mkdir(parents=True, exist_ok=True)
        name = _safe_name(f.filename)
        f.save(UPLOADS / name)
        cap = cv2.VideoCapture(str(UPLOADS / name))
        ok = cap.isOpened() and cap.read()[0]
        cap.release()
        if not ok:
            (UPLOADS / name).unlink(missing_ok=True)
            return jsonify(ok=False, error="无法解码这个文件，请换一个视频格式（mp4/mov/mkv/avi…）"), 400
        return jsonify(ok=True, id=name)

    @app.post("/api/start")
    def start():
        j = request.get_json(force=True)
        try:
            engine.start(j["source"], bool(j.get("loop")), bool(j.get("save")), bool(j.get("compare", True)),
                         j.get("tracker"))
            return jsonify(ok=True)
        except Exception as e:
            msg = str(e)
            if msg.startswith("cannot open source"):
                src = msg.replace("cannot open source", "").strip()
                msg = f"无法打开输入源：{src}"
                if src.isdigit():
                    msg += "（WSL 里无法直接访问 USB 摄像头，可以改用 RTSP/HTTP 视频流，或先录成视频文件）"
                else:
                    msg += "（请检查路径或地址是否正确）"
            return jsonify(ok=False, error=msg), 400

    @app.post("/api/<action>")
    def control(action):
        s = engine.session
        if s is None:
            return jsonify(ok=False)
        if action == "pause":
            s.src.pause()
            s.status = "paused"
        elif action == "resume":
            s.src.resume()
        elif action == "stop":
            engine.stop()
        return jsonify(ok=True)

    @app.get("/api/stats")
    def stats():
        s = engine.session
        return jsonify(s.snapshot() if s else {"status": "idle"})

    @app.get("/stream")
    def stream():
        def gen():
            last_gen, last_seq = -1, -1
            while True:
                s = engine.session
                if s is None:
                    time.sleep(0.2)
                    continue
                if engine.gen != last_gen:
                    last_gen, last_seq = engine.gen, -1
                with s.cond:
                    if s.seq == last_seq:
                        s.cond.wait(timeout=1.0)
                    if s.seq == last_seq or s.latest is None:
                        continue
                    img, last_seq = s.latest, s.seq
                ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 82])
                if ok:
                    yield b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(jpg)).encode() + \
                          b"\r\n\r\n" + jpg.tobytes() + b"\r\n"
        return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame",
                        headers={"Cache-Control": "no-cache, no-store", "X-Accel-Buffering": "no"})

    @app.get("/download/<path:name>")
    def download(name):
        return send_from_directory(OUTDIR, Path(name).name, as_attachment=True)

    return app


PAGE = r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>rocketrt · 逆光火箭实时识别</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
:root{--bg:#0f1218;--panel:#171b23;--line:#262c38;--text:#e6e9ef;--mute:#8b93a7;--acc:#4ade80;--warn:#fb923c;--bad:#f87171;--blue:#60a5fa}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:14px/1.5 -apple-system,"Segoe UI","Microsoft YaHei",sans-serif}
header{display:flex;align-items:baseline;gap:16px;padding:12px 20px;border-bottom:1px solid var(--line)}
header h1{font-size:18px;margin:0;font-weight:600}header .sub{color:var(--mute);font-size:12px}
main{display:grid;grid-template-columns:1fr 360px;gap:16px;padding:16px 20px;height:calc(100vh - 52px)}
.viewer{display:flex;flex-direction:column;min-width:0}
.screen{position:relative;flex:1;background:#000;border:1px solid var(--line);border-radius:10px;overflow:hidden;display:flex;align-items:center;justify-content:center;padding-top:26px}
.frame{position:relative;max-width:100%;max-height:100%;line-height:0}
.frame img{display:block;max-width:100%;max-height:calc(100vh - 150px);object-fit:contain}
.caps{position:absolute;bottom:100%;left:0;right:0;display:flex;pointer-events:none;line-height:1.6}
.caps span{flex:1;text-align:center;font-size:13px;color:#cbd5e1;padding-bottom:4px}
.placeholder{position:absolute;inset:0;display:flex;flex-direction:column;align-items:center;justify-content:center;color:var(--mute);gap:8px;text-align:center}
.placeholder b{font-size:20px;color:var(--text)}
.controls{display:flex;gap:10px;align-items:center;margin-top:10px;flex-wrap:wrap}
button{background:#252b37;color:var(--text);border:1px solid #333b4a;border-radius:7px;padding:7px 14px;cursor:pointer;font-size:14px}
button:hover{background:#2e3544}button.primary{background:#1f6f43;border-color:#2b8a57}button.primary:hover{background:#25804f}
button:disabled{opacity:.4;cursor:default}
select{background:#10141b;color:var(--text);border:1px solid #333b4a;border-radius:6px;padding:3px 6px;font-size:13px}
label.chk{display:flex;align-items:center;gap:5px;color:var(--mute);cursor:pointer;user-select:none}
.progress{flex:1;min-width:120px;height:6px;background:#252b37;border-radius:3px;overflow:hidden}.progress div{height:100%;width:0;background:var(--blue)}
aside{display:flex;flex-direction:column;gap:12px;overflow-y:auto}
.card{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:12px 14px}
.card h3{margin:0 0 8px;font-size:13px;color:var(--mute);font-weight:500;letter-spacing:.5px}
.drop{border:2px dashed #3a4253;border-radius:9px;padding:18px 10px;text-align:center;color:var(--mute);cursor:pointer;transition:.15s}
.drop.over{border-color:var(--acc);background:#16261d;color:var(--text)}
.bar{height:4px;background:#252b37;border-radius:2px;margin-top:8px;overflow:hidden;display:none}.bar div{height:100%;width:0;background:var(--acc)}
.list{display:flex;flex-direction:column;gap:4px;max-height:200px;overflow-y:auto}
.item{padding:6px 9px;border-radius:6px;cursor:pointer;border:1px solid transparent;font-size:13px}
.item:hover{background:#1f2430;border-color:#2c3341}.item.active{border-color:var(--acc);background:#16261d}
.item small{color:var(--mute)}
.row{display:flex;gap:6px}.row input{flex:1;background:#10141b;color:var(--text);border:1px solid #333b4a;border-radius:7px;padding:7px 9px;font-size:13px;min-width:0}
.stats{display:grid;grid-template-columns:1fr 1fr;gap:8px}
.stat{background:#10141b;border-radius:8px;padding:7px 9px}.stat .k{color:var(--mute);font-size:11px}.stat .v{font-size:20px;font-weight:600;font-variant-numeric:tabular-nums}
.stat .v small{font-size:12px;color:var(--mute);font-weight:400}
.chip{display:inline-block;padding:2px 9px;border-radius:99px;font-size:12px;font-weight:600}
.LOCKED{background:#14532d;color:#86efac}.COAST{background:#7c2d12;color:#fdba74}.PLUME{background:#713f12;color:#fde047}.SEARCH{background:#374151;color:#d1d5db}
.wide{grid-column:1/3}
canvas{width:100%;height:46px;display:block}
.share{display:flex;height:8px;border-radius:4px;overflow:hidden;margin-top:4px}.share div{height:100%}
.legend{display:grid;grid-template-columns:auto 1fr;gap:4px 8px;font-size:12px;color:var(--mute);align-items:center}
.sw{width:22px;height:0;border-top:3px solid}
.err{color:var(--bad);font-size:12px;margin-top:6px;white-space:pre-wrap}
a.dl{color:var(--acc)}
.row2{display:flex;gap:8px;margin-bottom:8px}.row2 button{flex:1}
button.big{padding:10px 12px;font-size:14px;font-weight:600}
.uptxt{font-size:12px;color:var(--mute);margin-top:4px;min-height:0}
.modal{position:fixed;inset:0;background:rgba(0,0,0,.6);display:flex;align-items:center;justify-content:center;z-index:50}
.modal[hidden]{display:none}
.mbox{background:var(--panel);border:1px solid var(--line);border-radius:12px;width:min(920px,94vw);height:min(640px,88vh);display:flex;flex-direction:column}
.mhead{display:flex;align-items:center;gap:12px;padding:10px 14px;border-bottom:1px solid var(--line)}
.mhead .mpath{flex:1;color:var(--mute);font-size:12px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;direction:rtl;text-align:left}
.mbody{flex:1;display:grid;grid-template-columns:200px 1fr;min-height:0}
.mroots{border-right:1px solid var(--line);padding:8px;overflow-y:auto;display:flex;flex-direction:column;gap:2px}
.mmain{padding:8px 12px;display:flex;flex-direction:column;gap:8px;min-height:0}
.mlist{flex:1;overflow-y:auto;display:flex;flex-direction:column;gap:2px}
.fi{padding:6px 9px;border-radius:6px;cursor:pointer;font-size:13px;display:flex;gap:8px;border:1px solid transparent}
.fi:hover{background:#1f2430;border-color:#2c3341}.fi .mb{margin-left:auto;color:var(--mute);font-size:12px}
.fi.vid{color:#bbf7d0}.empty{color:var(--mute);font-size:13px;padding:10px}
</style></head><body>
<header><h1>🚀 逆光火箭实时识别</h1><span class="sub" id="info">加载中…</span></header>
<main>
 <section class="viewer">
  <div class="screen" id="screen">
   <div class="frame"><img id="stream" alt="">
    <div class="caps" id="caps"><span>原始输入</span><span>实时标注（rocketrt）</span></div></div>
   <div class="placeholder" id="ph"><b>拖入一个视频，或在右侧选择示例</b><span>支持 mp4 / mov / mkv / avi，也可以接摄像头或 RTSP 视频流</span></div>
  </div>
  <div class="controls">
   <button id="btnPause" disabled>⏸ 暂停</button>
   <button id="btnStop" disabled>⏹ 停止</button>
   <label class="chk"><input type="checkbox" id="optCompare" checked> 原画对比</label>
   <label class="chk"><input type="checkbox" id="optLoop" checked> 循环播放</label>
   <label class="chk"><input type="checkbox" id="optSave"> 保存标注视频</label>
   <label class="chk" title="结合版：规则跟踪器 + 粒子滤波逐帧择优（默认，最准）；规则版：只用规则跟踪器（更快）">跟踪器
    <select id="optTracker"><option value="hybrid">结合版（默认）</option><option value="rules">规则版（更快）</option><option value="pf">粒子滤波</option></select></label>
   <div class="progress" title="播放进度"><div id="prog"></div></div>
   <span id="posTxt" style="color:var(--mute);font-size:12px;min-width:90px;text-align:right"></span>
  </div>
  <div id="errBox" class="err"></div>
 </section>
 <aside>
  <div class="card"><h3>输入视频</h3>
   <div class="row2">
    <button class="primary big" id="btnBrowse" title="弹出系统的文件选择窗口（可以进入 Windows 任意文件夹，左侧“Linux”里是 WSL 的文件）">📂 浏览本机文件…</button>
    <button class="big" id="btnFolder" title="直接在文件夹里点选视频，原地播放，不复制文件（大文件更快）">🗂 在文件夹中选择</button>
   </div>
   <div class="drop" id="drop">⬇ 也可以把视频文件直接拖到这里</div>
   <input type="file" id="file" accept="video/*,.mkv,.flv,.ts,.mts,.m2ts,.wmv" hidden>
   <div class="bar" id="upBar"><div></div></div><div class="uptxt" id="upTxt"></div>
   <h3 style="margin-top:12px" id="trainH" hidden>示例 ①：原始训练集（训练用过）</h3>
   <div class="list" id="samples"></div>
   <h3 style="margin-top:12px" id="webH" hidden>示例 ②：后来收集的公开视频（部分镜头参与了训练）</h3>
   <div class="list" id="webs"></div>
   <h3 style="margin-top:12px" id="testH" hidden>示例 ③：从未参与训练的公开视频</h3>
   <div class="list" id="tests"></div>
   <div class="uptxt" id="noSamples" hidden>示例视频未下载：运行 <code>python tools/get_samples.py</code>，或直接选择自己的视频。</div>
   <h3 style="margin-top:12px" id="upH" hidden>已上传</h3>
   <div class="list" id="uploads"></div>
   <h3 style="margin-top:12px">摄像头 / 网络流 / 本地路径</h3>
   <div class="row"><input id="srcTxt" placeholder="C:\Users\…\a.mp4 · \\wsl.localhost\… · /home/… · rtsp://… · 0"><button id="btnSrc">开始</button></div>
  </div>
  <div class="card"><h3>实时状态</h3>
   <div class="stats">
    <div class="stat wide"><div class="k">跟踪状态</div><div class="v" style="font-size:15px"><span class="chip SEARCH" id="sTrack">—</span> <small id="sScore"></small></div></div>
    <div class="stat wide"><div class="k">逆光类型（自动判别）</div><div class="v" style="font-size:15px" id="sScene">—</div></div>
    <div class="stat"><div class="k">处理延迟 / 帧</div><div class="v" id="sLat">—<small> ms</small></div></div>
    <div class="stat"><div class="k">输出帧率</div><div class="v" id="sFps">—<small> fps</small></div></div>
    <div class="stat"><div class="k">火箭倾角</div><div class="v" id="sTilt">—</div></div>
    <div class="stat"><div class="k">箭体长度</div><div class="v" id="sLen">—</div></div>
    <div class="stat wide"><div class="k">每帧处理耗时（最近 120 帧，ms）</div><canvas id="spark" width="600" height="80"></canvas></div>
    <div class="stat wide"><div class="k">本段统计：<span style="color:#86efac">锁定</span> / <span style="color:#fdba74">预测</span> / 搜索</div>
     <div class="share"><div id="shL" style="background:#22c55e"></div><div id="shC" style="background:#f97316"></div><div id="shS" style="background:#4b5563"></div></div>
     <div style="font-size:12px;color:var(--mute);margin-top:4px" id="sShare"></div></div>
   </div>
   <div id="dlBox" style="margin-top:8px;font-size:13px"></div>
  </div>
  <div class="card"><h3>图例</h3>
   <div class="legend">
    <span class="sw" style="border-color:#50ff50"></span><span>绿色实线：检测锁定的箭体旋转框</span>
    <span class="sw" style="border-color:#ffaa00;border-top-style:dashed"></span><span>橙色虚线：目标在眩光/遮挡中，按轨迹预测</span>
    <span class="sw" style="border-color:#ffe600"></span><span>黄色：箭体看不清时，按尾焰（细线）推算出的箭体位置</span>
    <span class="sw" style="border-color:#00dcff"></span><span>青色：分割轮廓与运动轨迹</span>
    <span style="color:#ff5050;font-size:16px;text-align:center">●</span><span>红点：箭头（自动判定方向）</span>
    <span class="sw" style="border-color:#5a5a5a"></span><span>灰色方框：锁定后的 ROI 聚焦检测区域</span>
    <span>▣</span><span>右上小窗：目标局部对比度增强放大</span>
   </div>
  </div>
 </aside>
</main>
<div class="modal" id="fbModal" hidden><div class="mbox">
 <div class="mhead"><b>选择视频文件</b><span class="mpath" id="fbPath"></span><button id="fbClose" title="关闭">✕</button></div>
 <div class="mbody">
  <div class="mroots" id="fbRoots"></div>
  <div class="mmain">
   <div class="row"><button id="fbUp" title="上一级">⬆ 上一级</button><input id="fbGo" placeholder="也可以粘贴文件夹路径后回车"></div>
   <div class="mlist" id="fbList"></div>
   <div class="err" id="fbErr"></div>
  </div>
 </div>
</div></div>
<script>
const $ = id => document.getElementById(id);
let current = null, running = false, paused = false, streamOn = false;

async function api(path, body) {
  const r = await fetch(path, body === undefined ? {} : {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)});
  return r.json();
}
function ensureStream() {
  if (!streamOn) { $('stream').src = '/stream?t=' + Date.now(); streamOn = true; }
}
async function start(source, label) {
  $('errBox').textContent = '';
  document.querySelectorAll('.item').forEach(e => e.classList.toggle('active', e.dataset.src === source));
  const r = await api('/api/start', {source, loop: $('optLoop').checked, save: $('optSave').checked, compare: $('optCompare').checked,
                                     tracker: $('optTracker').value});
  if (!r.ok) { $('errBox').textContent = '无法开始：' + (r.error || ''); return; }
  current = source; ensureStream();
  $('caps').style.display = $('optCompare').checked ? 'flex' : 'none';
}
function addItem(list, src, title, sub) {
  const d = document.createElement('div');
  d.className = 'item'; d.dataset.src = src;
  d.innerHTML = title + (sub ? ' <small>' + sub + '</small>' : '');
  d.onclick = () => start(src, title);
  list.appendChild(d);
}
async function loadSources() {
  const s = await api('/api/sources');
  $('samples').innerHTML = ''; $('uploads').innerHTML = ''; $('tests').innerHTML = ''; $('webs').innerHTML = '';
  const L = {train: $('samples'), web: $('webs'), test: $('tests')};
  s.samples.forEach(x => addItem(L[x.group] || $('samples'), 'sample:' + x.id, x.title, ''));
  $('trainH').hidden = !s.samples.some(x => x.group === 'train');
  $('webH').hidden = !s.samples.some(x => x.group === 'web');
  $('testH').hidden = !s.samples.some(x => x.group === 'test');
  $('noSamples').hidden = s.samples.length > 0;
  s.uploads.forEach(x => addItem($('uploads'), 'upload:' + x.id, x.title, x.mb + ' MB'));
  $('upH').hidden = s.uploads.length === 0;
  document.querySelectorAll('.item').forEach(e => e.classList.toggle('active', e.dataset.src === current));
}
function upload(file) {
  const fd = new FormData(); fd.append('file', file);
  const xhr = new XMLHttpRequest(); const bar = $('upBar'), fill = bar.firstElementChild;
  bar.style.display = 'block'; fill.style.width = '0';
  const mb = x => (x / 1048576).toFixed(0);
  $('upTxt').textContent = '上传中：' + file.name;
  xhr.upload.onprogress = e => { if (e.lengthComputable) { fill.style.width = (100 * e.loaded / e.total) + '%';
    $('upTxt').textContent = `上传中：${file.name}  ${(100 * e.loaded / e.total).toFixed(0)}%（${mb(e.loaded)} / ${mb(e.total)} MB）`; } };
  xhr.upload.onload = () => { $('upTxt').textContent = '上传完成，正在检查视频…'; };
  xhr.onload = async () => {
    bar.style.display = 'none'; $('upTxt').textContent = '';
    let r = {}; try { r = JSON.parse(xhr.responseText); } catch (e) {}
    if (!r.ok) { $('errBox').textContent = '上传失败：' + (r.error || xhr.status); return; }
    await loadSources(); start('upload:' + r.id, file.name);
  };
  xhr.onerror = () => { bar.style.display = 'none'; $('upTxt').textContent = ''; $('errBox').textContent = '上传失败（网络错误）'; };
  xhr.open('POST', '/api/upload'); xhr.send(fd);
}
const drop = $('drop');
drop.onclick = () => $('file').click();
$('btnBrowse').onclick = () => $('file').click();
// in-page folder browser: pick a video where it is (no copy)
let fbCur = '';
async function fbOpen(path) {
  $('fbErr').textContent = '';
  const r = await fetch('/api/browse?path=' + encodeURIComponent(path || '')).then(x => x.json()).catch(() => ({ok: false, error: '网络错误'}));
  if (!r.ok) { $('fbErr').textContent = r.error || '打不开'; return; }
  fbCur = r.path; localStorage.setItem('fbLast', r.path || '');
  $('fbPath').textContent = r.shown || '请选择左侧的位置';
  $('fbRoots').innerHTML = '';
  r.roots.forEach(x => { const d = document.createElement('div'); d.className = 'fi'; d.textContent = '📌 ' + x.name;
    d.title = x.path; d.onclick = () => fbOpen(x.path); $('fbRoots').appendChild(d); });
  const L = $('fbList'); L.innerHTML = '';
  if (!r.path) { L.innerHTML = '<div class="empty">← 先在左边选一个位置（桌面、下载、各个磁盘、WSL 主目录…）</div>'; return; }
  r.dirs.forEach(x => { const d = document.createElement('div'); d.className = 'fi'; d.innerHTML = '📁 <span></span>';
    d.querySelector('span').textContent = x.name; d.onclick = () => fbOpen(x.path); L.appendChild(d); });
  r.files.forEach(x => { const d = document.createElement('div'); d.className = 'fi vid';
    d.innerHTML = '🎬 <span></span><span class="mb">' + x.mb + ' MB</span>'; d.querySelector('span').textContent = x.name;
    d.title = '点击开始识别'; d.onclick = () => { $('fbModal').hidden = true; start('path:' + x.path, x.name); }; L.appendChild(d); });
  if (!r.dirs.length && !r.files.length) L.innerHTML = '<div class="empty">这个文件夹里没有子文件夹或视频文件</div>';
  $('fbUp').disabled = !r.parent; $('fbUp').onclick = () => r.parent && fbOpen(r.parent);
}
$('btnFolder').onclick = () => { $('fbModal').hidden = false; fbOpen(localStorage.getItem('fbLast') || ''); };
$('fbClose').onclick = () => { $('fbModal').hidden = true; };
$('fbModal').onclick = e => { if (e.target === $('fbModal')) $('fbModal').hidden = true; };
$('fbGo').onkeydown = e => { if (e.key === 'Enter' && e.target.value.trim()) fbOpen(e.target.value.trim()); };
document.addEventListener('keydown', e => { if (e.key === 'Escape') $('fbModal').hidden = true; });
$('file').onchange = e => { if (e.target.files[0]) upload(e.target.files[0]); e.target.value = ''; };
['dragenter', 'dragover'].forEach(ev => document.addEventListener(ev, e => { e.preventDefault(); drop.classList.add('over'); }));
['dragleave', 'drop'].forEach(ev => document.addEventListener(ev, e => { e.preventDefault(); if (ev === 'drop' || e.target === drop) drop.classList.remove('over'); }));
document.addEventListener('drop', e => { const f = e.dataTransfer.files[0]; if (f) upload(f); });
$('btnSrc').onclick = () => {
  const v = $('srcTxt').value.trim(); if (!v) return;
  const spec = /^\d+$/.test(v) ? 'camera:' + v : (/^[a-z]+:\/\//i.test(v) ? 'url:' + v : 'path:' + v);
  start(spec, v);
};
$('btnPause').onclick = async () => { await api(paused ? '/api/resume' : '/api/pause', {}); };
$('btnStop').onclick = async () => { await api('/api/stop', {}); };
$('optCompare').onchange = () => { if (current) start(current); };
$('optTracker').onchange = () => { if (current) start(current); };

function spark(vals) {
  const c = $('spark'), g = c.getContext('2d'); g.clearRect(0, 0, c.width, c.height);
  if (!vals || vals.length < 2) return;
  const max = Math.max(40, ...vals), w = c.width, h = c.height;
  g.strokeStyle = '#334155'; g.setLineDash([4, 4]); g.beginPath();
  const y33 = h - h * 33.3 / max; g.moveTo(0, y33); g.lineTo(w, y33); g.stroke(); g.setLineDash([]);
  g.fillStyle = '#64748b'; g.font = '18px sans-serif'; g.fillText('33ms = 30fps', 6, y33 - 4);
  g.strokeStyle = '#60a5fa'; g.lineWidth = 2; g.beginPath();
  vals.forEach((v, i) => { const x = i * w / 119, y = h - h * v / max; i ? g.lineTo(x, y) : g.moveTo(x, y); });
  g.stroke();
}
async function poll() {
  try {
    const s = await api('/api/stats');
    running = ['running', 'paused', 'warming', 'starting'].includes(s.status);
    paused = s.status === 'paused';
    if (s.status !== 'idle') ensureStream();          // e.g. page reloaded while a session is running
    $('ph').style.display = (s.status === 'idle') ? 'flex' : 'none';
    $('btnPause').disabled = !running; $('btnStop').disabled = !running;
    $('btnPause').textContent = paused ? '▶ 继续' : '⏸ 暂停';
    if (s.status === 'error') $('errBox').textContent = '出错：' + s.error;
    if (s.status !== 'idle') {
      const t = $('sTrack'); t.className = 'chip ' + s.track; t.textContent = s.track_cn || '—';
      $('sScore').textContent = s.track !== 'SEARCH' ? '置信度 ' + (s.score || 0).toFixed(2) : '';
      $('sScene').textContent = s.scene_cn || '—';
      $('sLat').innerHTML = (s.proc_ms || 0).toFixed(1) + '<small> ms（检测 ' + (s.det_ms || 0).toFixed(1) + '）</small>';
      $('sFps').innerHTML = (s.disp_fps || 0).toFixed(0) + '<small> / 源 ' + s.src_fps + ' fps</small>';
      $('sTilt').innerHTML = s.tilt == null ? '—' : (s.tilt > 0 ? '+' : '') + s.tilt.toFixed(1) + '<small>°</small>';
      $('sLen').innerHTML = s.length == null ? '—' : s.length.toFixed(0) + '<small> px</small>';
      spark(s.lat_hist);
      const sh = s.share || {LOCKED: 0, COAST: 0, SEARCH: 0};
      $('shL').style.width = sh.LOCKED + '%'; $('shC').style.width = sh.COAST + '%'; $('shS').style.width = sh.SEARCH + '%';
      $('sShare').textContent = `锁定 ${sh.LOCKED}% · 预测 ${sh.COAST}% · 搜索 ${sh.SEARCH}% · 已处理 ${s.frames} 帧 · 丢帧 ${s.dropped}`;
      if (s.n_frames > 0) {
        $('prog').style.width = Math.min(100, 100 * s.pos / s.n_frames) + '%';
        $('posTxt').textContent = `${s.pos} / ${s.n_frames}` + (s.loops ? `  ×${s.loops + 1}` : '');
      } else { $('prog').style.width = '0'; $('posTxt').textContent = s.status === 'running' ? '直播流' : ''; }
      $('dlBox').innerHTML = s.output ? `✅ 已保存：<a class="dl" href="/download/${encodeURIComponent(s.output)}">下载标注视频</a>` : '';
      if (s.status === 'finished') $('posTxt').textContent += '  已结束';
    }
  } catch (e) {}
  setTimeout(poll, 300);
}
api('/api/info').then(i => { $('info').textContent = `模型：YOLO11s-seg · ${i.detector} · GPU：${i.gpu}`; });
loadSources(); poll();
</script></body></html>
"""


def main():
    ap = argparse.ArgumentParser()
    from .paths import seg_weights
    ap.add_argument("--weights", default=str(seg_weights() or ""),
                    help="default: weights/rocket_seg_v3r2_full.engine if built (tools/build_engines.py), else rocket_seg_v3r2.pt")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--tracker", default="hybrid", choices=["rules", "pf", "hybrid"])
    a = ap.parse_args()
    print("loading model ...", flush=True)
    engine = Engine(a.weights, tracker=a.tracker)
    print(f"detector: {engine.det.desc}", flush=True)
    print(f"\n  rocketrt demo ready ->  http://localhost:{a.port}\n", flush=True)
    create_app(engine).run(host=a.host, port=a.port, threaded=True, debug=False, use_reloader=False)


if __name__ == "__main__":
    main()
