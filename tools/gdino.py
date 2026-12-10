"""Grounding DINO zero-shot detector wrapper (used for auto-labelling keyframes)."""
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "weights" / "hf"


class GDino:
    def __init__(self, model_id="IDEA-Research/grounding-dino-base", device="cuda"):
        self.device = device
        self.proc = AutoProcessor.from_pretrained(model_id, cache_dir=CACHE)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id, cache_dir=CACHE).to(device).eval()

    @torch.inference_mode()
    def __call__(self, img: Image.Image, labels, box_thr=0.25, text_thr=0.2):
        inputs = self.proc(images=img, text=[labels], return_tensors="pt").to(self.device)
        out = self.model(**inputs)
        r = self.proc.post_process_grounded_object_detection(
            out, inputs.input_ids, threshold=box_thr, text_threshold=text_thr,
            target_sizes=[img.size[::-1]])[0]
        names = r.get("text_labels", r.get("labels"))
        return [(b.tolist(), float(s), str(n)) for b, s, n in zip(r["boxes"], r["scores"], names)]
