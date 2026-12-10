"""Where the model files are, and which compute device to use.

The repository ships the portable weights (.pt / .onnx, ~58 MB). TensorRT engines (*.engine) are built per machine
with `python tools/build_engines.py` (they are tied to the GPU and driver) and are preferred when present.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "weights"


def _first(*names):
    for n in names:
        p = WEIGHTS / n
        if p.exists():
            return p
    return None


def seg_weights():
    """Main detector (YOLO11s-seg, classes: 0 rocket body, 1 exhaust). v3r2: v3 fine-tuned with rotated (tilted /
    sideways / inverted) and degraded (blur / low-res) copies; v3 is the fallback if v3r2 is missing."""
    return _first("rocket_seg_v3r2_full.engine", "rocket_seg_v3r2.pt", "rocket_seg_v3_full.engine", "rocket_seg_v3.pt")


def obb_weights():
    """Rotated-box fallback detector, used only when the main one finds no body."""
    return _first("rocket_obb_full.engine", "rocket_obb.pt")


def relation_weights():
    """Exhaust -> rocket relation model (YOLO11s-pose: nozzle and nose keypoints)."""
    return _first("rocket_rel.engine", "rocket_rel.pt")


def lockon_weights():
    """VitTrack ONNX for the appearance lock-on (OpenCV, CPU)."""
    return _first("sot_vittrack_2023sep.onnx")


def cuda_available():
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False
