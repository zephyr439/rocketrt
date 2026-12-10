"""Threaded video input / output.

VideoSource reads frames on a background thread from a file, camera index or stream URL (RTSP/HTTP).
  realtime=True : behaves like a live feed. Files are paced at their native fps, and if processing
                  falls behind, stale frames are dropped so latency stays bounded.
  realtime=False: every frame is delivered in order (offline rendering / evaluation).
VideoSink encodes through an ffmpeg pipe (H.264) on its own thread and can also show a live window.
"""
import queue
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import cv2


class VideoSource:
    def __init__(self, src, realtime=False, qsize=4, loop=False):
        self.src = int(src) if str(src).isdigit() else str(src)
        self.cap = cv2.VideoCapture(self.src)
        if not self.cap.isOpened():
            raise RuntimeError(f"cannot open source {src}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        if not (1.0 <= self.fps <= 240.0):
            self.fps = 30.0
        self.size = (int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        self.n_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self.is_file = isinstance(self.src, str) and Path(self.src).exists()
        self.realtime = realtime
        self.loop = loop and self.is_file
        self.q = queue.Queue(maxsize=1 if realtime else qsize)
        self.dropped = 0
        self.pos = 0                 # position within the file (frames), for progress display
        self.loops = 0               # loops completed by the reader (it may run one frame ahead)
        self.cur_loop = 0            # loop of the frame most recently handed to the consumer
        self._stop = False
        self._run_ok = threading.Event()
        self._run_ok.set()           # cleared = paused
        self.t = threading.Thread(target=self._run, daemon=True)
        self.started = False         # reading starts on first iteration (after model warm-up)

    def start(self):
        if not self.started:
            self.started = True
            self.t.start()

    def pause(self):
        self._run_ok.clear()

    def resume(self):
        self._run_ok.set()

    @property
    def paused(self):
        return not self._run_ok.is_set()

    def _put(self, item):
        if self.realtime and item is not None:
            try:
                self.q.put_nowait(item)
            except queue.Full:                      # consumer is behind: replace the stale frame
                try:
                    self.q.get_nowait()
                    self.dropped += 1
                except queue.Empty:
                    pass
                self.q.put_nowait(item)
            return
        while not self._stop:                       # bounded waits so close() never deadlocks
            try:
                self.q.put(item, timeout=0.1)
                return
            except queue.Full:
                continue

    def _run(self):
        idx, t0 = 0, time.perf_counter()
        base = 0                                    # idx at the last (re)start of pacing
        while not self._stop:
            if not self._run_ok.is_set():           # paused: wait, then restart the pacing clock
                self._run_ok.wait(0.1)
                if self._run_ok.is_set():
                    t0, base = time.perf_counter(), idx
                continue
            ok, f = self.cap.read()
            if not ok:
                if self.loop:
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    self.pos, self.loops = 0, self.loops + 1
                    t0, base = time.perf_counter(), idx
                    continue
                break
            if self.realtime and self.is_file:          # emulate a live camera
                d = t0 + (idx - base) / self.fps - time.perf_counter()
                if d > 0:
                    time.sleep(d)
            self._put((idx, f, self.loops))
            idx += 1
            self.pos += 1
        self._put(None)
        self.cap.release()

    def __iter__(self):
        return self.frames()

    def frames(self, idle=None, period=0.004):
        """Yield (idx, frame). While waiting for the next frame, call idle() every `period` seconds
        (used to keep a laptop GPU from dropping to low-power clocks between frames)."""
        self.start()
        while True:
            try:
                item = self.q.get(timeout=period) if idle else self.q.get()
            except queue.Empty:
                idle()
                continue
            if item is None:
                return
            idx, f, self.cur_loop = item
            yield idx, f

    def close(self):
        self._stop = True
        self._run_ok.set()
        if self.started:
            self.t.join(timeout=2.0)
        else:
            self.cap.release()


def _has_nvenc(ff):
    try:
        r = subprocess.run([ff, "-v", "error", "-f", "lavfi", "-i", "nullsrc=s=256x256:d=0.1", "-c:v", "h264_nvenc",
                            "-f", "null", "-"], capture_output=True, timeout=20)
        return r.returncode == 0
    except Exception:
        return False


class VideoSink:
    def __init__(self, path, size, fps, show=False, crf=20, encoder="auto"):
        self.show = show
        self.q = queue.Queue(maxsize=8)
        self.proc = None
        if path:
            ff = shutil.which("ffmpeg") or str(Path(sys.executable).parent / "ffmpeg")
            w, h = size
            use_nv = encoder == "nvenc" or (encoder == "auto" and _has_nvenc(ff))
            # NVENC: H.264 on the GPU's dedicated encoder, which keeps the CPU free for the pipeline
            enc = (["-c:v", "h264_nvenc", "-preset", "p4", "-cq", str(crf + 3)] if use_nv else
                   ["-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf)])
            self.encoder = "h264_nvenc" if use_nv else "libx264"
            self.proc = subprocess.Popen(
                [ff, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", f"{fps:.3f}",
                 "-i", "-", *enc, "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)
        else:
            self.encoder = None
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()
        self.quit = False

    def _run(self):
        while True:
            f = self.q.get()
            if f is None:
                break
            if self.proc:
                self.proc.stdin.write(memoryview(f))   # zero-copy (frame is C-contiguous)

    def write(self, frame):
        self.q.put(frame)
        if self.show:
            cv2.imshow("rocketrt", frame)
            if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                self.quit = True

    def close(self):
        self.q.put(None)
        self.t.join()
        if self.proc:
            self.proc.stdin.close()
            self.proc.wait()
        if self.show:
            cv2.destroyAllWindows()
