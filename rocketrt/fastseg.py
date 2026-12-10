"""Lean YOLO-seg inference: GPU letterbox -> model (.pt or TensorRT .engine) -> GPU NMS -> masks at proto
resolution, contours only inside each box, mapped back to frame coordinates.

This avoids the generic ultralytics post-processing, which upsamples every mask to full frame
resolution and traces contours there (the dominant per-frame cost at 1080p).
"""
import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from ultralytics.nn.autobackend import AutoBackend


def _flatten(o):
    if isinstance(o, (list, tuple)):
        for e in o:
            yield from _flatten(e)
    elif isinstance(o, dict):
        for e in o.values():
            yield from _flatten(e)
    elif torch.is_tensor(o):
        yield o


class FastSeg:
    def __init__(self, weights, imgsz, device="cuda:0", half=True):
        """imgsz: (h, w) network input. Must match the engine's input shape when using .engine."""
        self.dev = torch.device(device)
        self.model = AutoBackend(weights, device=self.dev, fp16=half)
        self.half = half
        self.ih, self.iw = imgsz
        self.dtype = torch.float16 if half else torch.float32

    @torch.inference_mode()
    def __call__(self, img_bgr, conf=0.25, iou=0.5, max_det=8, max_side=384):
        """Returns [(box_xyxy, score, contour_poly or None, mask_pts or None, class)] in frame coordinates.

        mask_pts: (N, 2) pixel centres of the mask, used for the axis fit (all components, so a rocket
        split by a tower arm still fits as one body). contour_poly: the largest outline, for drawing.
        """
        h0, w0 = img_bgr.shape[:2]
        g = min(self.ih / h0, self.iw / w0)
        nh, nw = int(round(h0 * g)), int(round(w0 * g))
        px, py = (self.iw - nw) // 2, (self.ih - nh) // 2
        t = torch.from_numpy(np.ascontiguousarray(img_bgr)).to(self.dev, non_blocking=True)
        t = t.permute(2, 0, 1).flip(0).unsqueeze(0).to(self.dtype)      # BGR->RGB, NCHW
        t = F.interpolate(t, size=(nh, nw), mode="bilinear", align_corners=False)
        x = torch.full((1, 3, self.ih, self.iw), 114.0, device=self.dev, dtype=self.dtype)
        x[:, :, py:py + nh, px:px + nw] = t
        x /= 255.0

        outs = list(_flatten(self.model(x)))
        preds = next(o for o in outs if o.ndim == 3)
        proto = next(o for o in outs if o.ndim == 4)
        p = preds[0].float().T                                          # [N, 4+nc+32]
        nc = p.shape[1] - 4 - 32
        sc, cls = p[:, 4:4 + nc].max(1)
        keep = sc > conf
        if not keep.any():
            return []
        p, sc, cls = p[keep], sc[keep], cls[keep]
        b = torch.cat([p[:, :2] - p[:, 2:4] / 2, p[:, :2] + p[:, 2:4] / 2], 1)
        k = torchvision.ops.batched_nms(b, sc, cls, iou)[:max_det]     # per class: body and exhaust overlap
        b, sc, cls, coef = b[k], sc[k], cls[k], p[k, 4 + nc:]
        pr = proto[0].float()                                           # [32, ph, pw]
        ph, pw = pr.shape[1:]
        logits = (coef @ pr.view(32, -1)).view(-1, 1, ph, pw)          # [k, 1, ph, pw]
        s = ph / self.ih                                                # proto scale (1/4)
        bo = (b - torch.tensor([px, py, px, py], device=b.device)) / g  # boxes in frame coords
        bo[:, 0::2] = bo[:, 0::2].clamp(0, w0)
        bo[:, 1::2] = bo[:, 1::2].clamp(0, h0)
        bo_np, sc_np, cl_np = bo.cpu().numpy(), sc.cpu().numpy(), cls.cpu().numpy()

        dets = []
        for i in range(len(sc_np)):
            X0, Y0 = np.floor(bo_np[i, :2]).astype(int)
            X1, Y1 = np.ceil(bo_np[i, 2:]).astype(int)
            Wb, Hb = max(1, X1 - X0), max(1, Y1 - Y0)
            r = min(1.0, max_side / max(Wb, Hb))                        # bound the cost for huge boxes
            Wo, Ho = max(1, int(round(Wb * r))), max(1, int(round(Hb * r)))
            # box in proto coords (frame -> input -> proto), resample logits exactly onto the box grid
            pb = (torch.tensor([[X0, Y0, X1, Y1]], device=b.device, dtype=torch.float32) * g
                  + torch.tensor([px, py, px, py], device=b.device)) * s
            roi = torchvision.ops.roi_align(logits[i:i + 1], [pb], output_size=(Ho, Wo),
                                            spatial_scale=1.0, sampling_ratio=2, aligned=True)
            mk = (roi[0, 0] > 0).to(torch.uint8).cpu().numpy()
            poly = pts = None
            if mk.any():
                ys, xs = np.nonzero(mk)
                if len(xs) > 4000:
                    sel = np.linspace(0, len(xs) - 1, 4000).astype(int)
                    ys, xs = ys[sel], xs[sel]
                pts = np.stack([X0 + (xs + 0.5) / r, Y0 + (ys + 0.5) / r], 1).astype(np.float32)
                cnts, _ = cv2.findContours(mk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                c = max(cnts, key=cv2.contourArea).reshape(-1, 2).astype(np.float32)
                if len(c) >= 3:
                    poly = np.stack([X0 + (c[:, 0] + 0.5) / r, Y0 + (c[:, 1] + 0.5) / r], 1).astype(np.float32)
            dets.append((bo_np[i].astype(np.float32), float(sc_np[i]), poly, pts, int(cl_np[i])))
        return dets
