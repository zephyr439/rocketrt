"""Real-time rocket localisation on a video stream.

  python -m rocketrt.run --source data/videos/x.mp4 --out outputs/demo/x.mp4
  python -m rocketrt.run --source 0 --show --realtime          # webcam / capture card
  python -m rocketrt.run --source rtsp://... --show --realtime

--realtime emulates a live feed: files are paced at their native fps and stale frames are dropped when
processing falls behind. Without it, every frame is processed in order (offline render). --log writes
per-frame results as JSON lines for evaluation.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .detector import RocketDetector
from .io import VideoSink, VideoSource
from .pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
cv2.setNumThreads(4)  # fewer threads = less jitter; the work per frame is small


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    _eng = ROOT / "weights" / "rocket_seg_v3_full.engine"   # v3: body + exhaust classes
    ap.add_argument("--weights", default=str(_eng if _eng.exists() else ROOT / "weights" / "rocket_seg.pt"),
                    help="default: TensorRT engine if built, else the .pt")
    ap.add_argument("--out", default="")
    ap.add_argument("--log", default="")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--realtime", action="store_true")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--roi-imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25, help="full-frame confidence threshold")
    ap.add_argument("--roi-conf", type=float, default=0.15, help="lower threshold inside the tracked ROI")
    ap.add_argument("--no-roi", action="store_true", help="always run full-frame detection")
    ap.add_argument("--backend", default="fast", choices=["fast", "ultra"], help="lean GPU path or stock ultralytics")
    ap.add_argument("--full-every", type=int, default=15, help="full-frame check every N frames while tracking")
    ap.add_argument("--no-inset", action="store_true")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--exposure-every", type=int, default=3, help="re-run exposure analysis every N frames")
    ap.add_argument("--encoder", default="auto", choices=["auto", "nvenc", "x264"])
    ap.add_argument("--no-plume-split", action="store_true", help="do not cut bright exhaust off body masks")
    ap.add_argument("--no-prior", action="store_true", help="disable the trajectory prior (ablation)")
    _fb = ROOT / "weights" / "rocket_obb_full.engine"
    ap.add_argument("--fallback", default=str(_fb) if _fb.exists() else "",
                    help="second (rotated-box) detector used when the main one finds nothing; 'none' to disable")
    _rl = ROOT / "weights" / "rocket_rel.engine"
    _rl = _rl if _rl.exists() else ROOT / "weights" / "rocket_rel.pt"
    ap.add_argument("--relation", default=str(_rl) if _rl.exists() else "",
                    help="learned exhaust->rocket relation model (YOLO-pose); 'none' = off")
    _lo = ROOT / "weights" / "sot_vittrack_2023sep.onnx"
    ap.add_argument("--lockon", default=str(_lo) if _lo.exists() else "",
                    help="VitTrack ONNX for the appearance lock-on (follows the target between detections); 'none' = off")
    ap.add_argument("--tracker", default="hybrid", choices=["rules", "pf", "hybrid"], help="hybrid (default: both trackers, per-frame arbitration), rule-based only, or particle filter only")
    ap.add_argument("--ablate", default="", help="comma list of RocketTracker class flags to switch off (ablation)")
    ap.add_argument("--alpha-len", type=float, default=None, help="tracker length smoothing (0..1)")
    ap.add_argument("--no-nose-anchor", action="store_true")
    ap.add_argument("--gpu-keepalive", type=int, default=0,
                    help="in --realtime mode, run a tiny GPU op while idle so laptop GPUs keep their clocks up")
    a = ap.parse_args()

    src = VideoSource(a.source, realtime=a.realtime)
    W, H = src.size
    det = RocketDetector(a.weights, imgsz=a.imgsz, roi_imgsz=a.roi_imgsz, conf=a.conf, roi_conf=a.roi_conf,
                         backend=a.backend, frame_shape=(H, W))
    print("detector:", det.desc, flush=True)
    from .tracker import RocketTracker
    for flag in filter(None, a.ablate.split(",")):
        setattr(RocketTracker, flag, False)
    fb = None
    if a.fallback and a.fallback != "none":
        fb = RocketDetector(a.fallback, imgsz=a.imgsz, roi_imgsz=a.roi_imgsz, conf=a.conf, roi_conf=a.roi_conf,
                            frame_shape=(1080, 1920))
    rel = None
    if a.relation and a.relation != "none":
        from .relation import RelationModel
        rel = RelationModel(a.relation)
    pipe = Pipeline(det, fallback=fb, relation=rel, tracker=a.tracker, lockon=None if a.lockon in ("", "none") else a.lockon, use_prior=not a.no_prior, use_roi=not a.no_roi, full_every=a.full_every, exposure_every=a.exposure_every,
                    show_inset=not a.no_inset)
    det.plume_split = not a.no_plume_split
    pipe.reset((W, H), src.fps)
    if a.alpha_len is not None:
        pipe.trk.alpha_len = a.alpha_len
    if a.no_nose_anchor:
        pipe.trk.nose_anchor = False
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    sink = VideoSink(a.out, (W, H), src.fps, show=a.show, encoder=a.encoder)
    logf = open(a.log, "w") if a.log else None

    n, lat = 0, []
    idle = None
    if a.realtime and a.gpu_keepalive:
        import torch
        _k = torch.zeros((256, 256), device="cuda", dtype=torch.float16)

        def idle():
            torch.mm(_k, _k)
            torch.cuda.synchronize()
    for idx, frame in src.frames(idle=idle):
        vis, rec = pipe.step(idx, frame)
        sink.write(vis)
        lat.append(rec.pop("wall"))
        if logf:
            rec.pop("scene_name", None)
            logf.write(json.dumps(rec) + "\n")
        n += 1
        if sink.quit or (a.max_frames and n >= a.max_frames):
            break
    sink.close()
    src.close()
    if logf:
        logf.close()
    lat = np.array(lat[3:] if len(lat) > 10 else lat)   # steady state: skip the stream start-up frames
    print(f"frames {n}  dropped {src.dropped}  latency ms: mean {lat.mean():.1f}  p50 {np.median(lat):.1f}  "
          f"p95 {np.percentile(lat, 95):.1f}  max {lat.max():.1f}  -> sustained {1000 / lat.mean():.0f} fps")


if __name__ == "__main__":
    main()
