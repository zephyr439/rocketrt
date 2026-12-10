"""Ground truth for the HARD phases (rocket hidden in cloud / glare, only its exhaust visible, far and tiny,
white-out, rocket gone) on test_web clips, and the evaluation against it.

Every sampled frame gets a category and a point = where the rocket is:
  body     the body is visible: point = body centre, box = body box
  exhaust  only the exhaust is visible: point = the exhaust's nozzle end (the rocket sits right there)
  unseen   the rocket is in the picture but not visible at all (thick cloud, white-out): point interpolated
           between the neighbouring labelled frames (approximate, reported separately)
  empty    no rocket in the picture (title card, wide shot without it, it left the frame)

usage:
  gt_hard.py build  <video> <name> [--rate 2.5]    sample frames, v3 + Grounding DINO candidates, auto labels
  gt_hard.py sheets <name> [--only auto|review|all]   review sheets outputs/gt_hard/<name>/sheet_*.jpg
  gt_hard.py apply  <name>                            decisions data/gt_hard/<name>.decisions.json -> <name>.json
  gt_hard.py eval   <name> <pipeline log.jsonl>       metrics for one clip
Decisions file: {"ranges": [[k0, k1, rule], ...]} over SAMPLE indices k (as printed on the sheets), applied in
order; rule is one of
  "auto"                  keep the automatic label
  "body"                  body = the v3 / GDINO body candidate (force)
  "exhaust:dx,dy"         exhaust; the nozzle is the end of the exhaust mask in direction (dx, dy)
  "unseen" | "empty"
  "point:x,y" | "point:x,y,exhaust"   manual point (full-frame pixels), category body (default) or exhaust
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

FR = ROOT / "data" / "frames_gt"
GT = ROOT / "data" / "gt_hard"
SH = ROOT / "outputs" / "gt_hard"


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


# ------------------------------------------------------------------------------------------------ build
def build(video, name, rate):
    from PIL import Image
    from gdino import GDino
    from rocketrt.detector import RocketDetector
    from rocketrt.geometry import LazyGray
    v = cv2.VideoCapture(str(video))
    fps = v.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(v.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, int(round(fps / rate)))
    W, H = int(v.get(cv2.CAP_PROP_FRAME_WIDTH)), int(v.get(cv2.CAP_PROP_FRAME_HEIGHT))
    det = RocketDetector(str(ROOT / "weights" / "rocket_seg_v3_full.engine"), frame_shape=(H, W))
    det.warmup((H, W, 3))
    gd = GDino()
    (FR / name).mkdir(parents=True, exist_ok=True)
    recs, last = [], None
    for k, i in enumerate(range(0, n, step)):
        v.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, f = v.read()
        if not ok:
            break
        cv2.imwrite(str(FR / name / f"frame_{i:06d}.jpg"), f, [cv2.IMWRITE_JPEG_QUALITY, 90])
        g = LazyGray(f)
        ds = det(f, g)
        if last is not None:                      # also look closely where the rocket was (small targets)
            side = 480
            x0 = int(np.clip(last[0] - side / 2, 0, W - side)); y0 = int(np.clip(last[1] - side / 2, 0, H - side))
            ds += det(f, g, (x0, y0, x0 + side, y0 + side))
        bodies = [d for d in ds if d.kind != "plume" and d.score >= 0.4]
        exh = [d for d in ds if d.kind == "plume" and d.src == "model" and d.score >= 0.35]
        raw = gd(Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)), ["rocket", "rocket exhaust flame", "tower"], box_thr=0.3)
        gr = [(b, s) for b, s, l in raw if l.strip() == "rocket" and (b[2] - b[0]) * (b[3] - b[1]) < 0.25 * W * H]
        gf = [(b, s) for b, s, l in raw if "flame" in l]
        rec = {"k": k, "i": i, "w": W, "h": H,
               "bodies": [{"box": [round(float(x), 1) for x in d.box], "c": [round(float(x), 1) for x in d.axis.center],
                           "s": round(float(d.score), 2), "L": round(float(d.axis.length), 1)} for d in bodies],
               "exh": [{"box": [round(float(x), 1) for x in d.box], "s": round(float(d.score), 2),
                        "pts": (d.poly if d.poly is not None else d.axis.obb).astype(float).round(1).tolist()} for d in exh],
               "gd_rocket": [[round(float(x), 1) for x in b] + [round(float(s), 2)] for b, s in gr],
               "gd_flame": [[round(float(x), 1) for x in b] + [round(float(s), 2)] for b, s in gf]}
        # automatic label: a body both the model and Grounding DINO agree on is trusted
        agree = [b for b in rec["bodies"] if any(iou(b["box"], g[:4]) >= 0.3 for g in rec["gd_rocket"])]
        if agree:
            b = max(agree, key=lambda b: b["s"])
            rec["auto"] = {"cat": "body", "point": b["c"], "box": b["box"], "conf": "agree"}
        elif rec["bodies"]:
            b = max(rec["bodies"], key=lambda b: b["s"])
            rec["auto"] = {"cat": "body", "point": b["c"], "box": b["box"], "conf": "model-only"}
        elif rec["exh"]:
            e = max(rec["exh"], key=lambda e: e["s"])
            pts = np.array(e["pts"])
            rec["auto"] = {"cat": "exhaust", "point": pts.mean(0).round(1).tolist(), "conf": "exhaust"}
        else:
            rec["auto"] = {"cat": "unknown", "point": None, "conf": "none"}
        if rec["auto"]["point"] is not None:
            last = rec["auto"]["point"]
        recs.append(rec)
        if k % 50 == 0:
            print(name, k, i, rec["auto"]["cat"], rec["auto"]["conf"], flush=True)
    GT.mkdir(parents=True, exist_ok=True)
    (GT / f"{name}.cands.json").write_text(json.dumps({"video": str(video), "fps": fps, "step": step, "frames": recs}))
    print(name, len(recs), "frames sampled every", step)


# ------------------------------------------------------------------------------------------------ sheets
def sheets(name, only):
    d = json.loads((GT / f"{name}.cands.json").read_text())
    recs = d["frames"]
    out = SH / name
    out.mkdir(parents=True, exist_ok=True)
    for p in out.glob("sheet_*.jpg"):
        p.unlink()
    # where to look for frames without a point: the nearest known point in time
    known = [(r["k"], r["auto"]["point"]) for r in recs if r["auto"]["point"] is not None]
    tiles, sheet = [], 0
    sel = [r for r in recs if only == "all" or (only == "review" and r["auto"]["conf"] != "agree")
           or (only == "auto" and r["auto"]["conf"] == "agree")]
    for r in sel:
        im = cv2.imread(str(FR / name / f"frame_{r['i']:06d}.jpg"))
        H, W = im.shape[:2]
        p = r["auto"]["point"]
        if p is None and known:
            p = min(known, key=lambda t: abs(t[0] - r["k"]))[1]
        p = p or [W / 2, H / 2]
        lw = 2
        for g in r["gd_rocket"]:
            cv2.rectangle(im, (int(g[0]), int(g[1])), (int(g[2]), int(g[3])), (0, 165, 255), 1)
        for g in r["gd_flame"]:
            cv2.rectangle(im, (int(g[0]), int(g[1])), (int(g[2]), int(g[3])), (255, 0, 255), 1)
        for b in r["bodies"]:
            cv2.rectangle(im, (int(b["box"][0]), int(b["box"][1])), (int(b["box"][2]), int(b["box"][3])), (0, 255, 0), lw)
        for e in r["exh"]:
            cv2.polylines(im, [np.array(e["pts"], np.int32)], True, (255, 255, 0), lw)
        if r["auto"]["point"] is not None:
            cv2.drawMarker(im, (int(p[0]), int(p[1])), (0, 0, 255), cv2.MARKER_CROSS, 24, 2)
        # crop 640x360 around the point (small rockets stay visible), plus a small full-frame thumbnail
        x0 = int(np.clip(p[0] - 320, 0, max(0, W - 640))); y0 = int(np.clip(p[1] - 180, 0, max(0, H - 360)))
        crop = im[y0:y0 + 360, x0:x0 + 640]
        crop = cv2.resize(crop, (480, 270))
        th = cv2.resize(im, (120, 68))
        crop[0:68, 480 - 120:480] = th
        txt = f"{r['k']} i{r['i']} {r['auto']['cat'][:4]} {r['auto']['conf'][:5]} ({x0},{y0})"
        cv2.putText(crop, txt, (3, 265), 0, 0.42, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(crop, txt, (3, 265), 0, 0.42, (0, 255, 255), 1, cv2.LINE_AA)
        tiles.append(crop)
        if len(tiles) == 20:
            _flush(tiles, out / f"sheet_{sheet:03d}.jpg"); tiles, sheet = [], sheet + 1
    if tiles:
        _flush(tiles, out / f"sheet_{sheet:03d}.jpg"); sheet += 1
    print(name, len(sel), "frames,", sheet, "sheets ->", out)


def _flush(tiles, path):
    cols = 4
    tiles = tiles + [np.zeros_like(tiles[0])] * ((cols - len(tiles) % cols) % cols)
    cv2.imwrite(str(path), np.vstack([np.hstack(tiles[r:r + cols]) for r in range(0, len(tiles), cols)]),
                [cv2.IMWRITE_JPEG_QUALITY, 85])


# ------------------------------------------------------------------------------------------------ apply
def nozzle(pts, d):
    pts = np.asarray(pts, float)
    d = np.asarray(d, float) / (np.linalg.norm(d) + 1e-9)
    t = pts @ d
    sel = pts[t >= t.max() - 0.08 * (t.max() - t.min() + 1e-6)]
    return sel.mean(0)


def apply(name):
    d = json.loads((GT / f"{name}.cands.json").read_text())
    dec = json.loads((GT / f"{name}.decisions.json").read_text())
    recs = {r["k"]: r for r in d["frames"]}
    lab = {k: dict(r["auto"]) for k, r in recs.items()}
    for k0, k1, rule in dec["ranges"]:
        for k in range(k0, k1 + 1):
            if k not in recs:
                continue
            r = recs[k]
            if rule == "auto":
                continue
            if rule == "body":
                bs = r["bodies"] or [{"box": g[:4], "c": [(g[0] + g[2]) / 2, (g[1] + g[3]) / 2]} for g in r["gd_rocket"]]
                if bs:
                    b = bs[0] if not r["bodies"] else max(r["bodies"], key=lambda b: b["s"])
                    lab[k] = {"cat": "body", "point": b["c"], "box": b["box"]}
                else:
                    lab[k] = {"cat": "unseen", "point": None}
            elif rule.startswith("exhaust") or (rule.startswith("autoexh") and r["auto"]["cat"] == "exhaust"):
                dx, dy = (float(v) for v in rule.split(":")[1].split(","))
                if r["exh"]:
                    e = max(r["exh"], key=lambda e: e["s"])
                    lab[k] = {"cat": "exhaust", "point": nozzle(e["pts"], (dx, dy)).round(1).tolist()}
                elif r["gd_flame"]:
                    g = max(r["gd_flame"], key=lambda g: g[4])
                    pts = [[g[0], g[1]], [g[2], g[1]], [g[2], g[3]], [g[0], g[3]]]
                    lab[k] = {"cat": "exhaust", "point": nozzle(pts, (dx, dy)).round(1).tolist()}
                else:
                    lab[k] = {"cat": "unseen", "point": None}
            elif rule.startswith("autoexh"):
                continue                     # a body (or unknown): keep the automatic label
            elif rule in ("unseen", "empty"):
                lab[k] = {"cat": rule, "point": None}
            elif rule.startswith("point:"):
                v = rule.split(":")[1].split(",")
                lab[k] = {"cat": v[2] if len(v) > 2 else "body", "point": [float(v[0]), float(v[1])]}
            else:
                raise ValueError(rule)
    # unseen / unknown: interpolate between the nearest labelled frames (gaps up to 3 s), else excluded
    ks = sorted(lab)
    pts = {k: lab[k]["point"] for k in ks if lab[k].get("point") is not None and lab[k]["cat"] in ("body", "exhaust")}
    rate = d["fps"] / d["step"]
    for k in ks:
        if lab[k]["cat"] in ("unseen", "unknown"):
            prv = [j for j in pts if j < k]; nxt = [j for j in pts if j > k]
            if prv and nxt and (min(nxt) - max(prv)) / rate <= 3.0:
                a, b = max(prv), min(nxt)
                t = (k - a) / (b - a)
                lab[k] = {"cat": "unseen", "point": (np.array(pts[a]) * (1 - t) + np.array(pts[b]) * t).round(1).tolist()}
            else:
                lab[k] = {"cat": "unseen" if lab[k]["cat"] == "unseen" else "unknown", "point": None}
    out = {"video": d["video"], "fps": d["fps"], "step": d["step"],
           "w": d["frames"][0]["w"], "h": d["frames"][0]["h"],
           "frames": [{"k": k, "i": recs[k]["i"], **lab[k]} for k in ks]}
    (GT / f"{name}.json").write_text(json.dumps(out, indent=0))
    from collections import Counter
    print(name, Counter(x["cat"] for x in out["frames"]))


# ------------------------------------------------------------------------------------------------ eval
def evaluate(name, log):
    g = json.loads((GT / f"{name}.json").read_text())
    R = {}
    for l in open(log):
        r = json.loads(l)
        R[r["i"]] = r
    H = g["frames"][0]
    res = {}
    for f in g["frames"]:
        r = R.get(f["i"])
        if r is None:
            continue
        cat = f["cat"]
        if cat == "unknown" or (cat == "unseen" and f["point"] is None):
            continue                    # no reference position (long invisible gap): not scored
        shown = "obb" in r and r["status"] != "SEARCH"
        m = res.setdefault(cat, {"n": 0, "shown": 0, "hit": 0, "wrong": 0, "err": []})
        m["n"] += 1
        if not shown:
            continue
        m["shown"] += 1
        if f["point"] is None:          # empty: any box is a false box
            m["wrong"] += 1
            continue
        o = np.array(r["obb"], float)
        lo, hi = o.min(0), o.max(0)
        ext = max(float(max(hi - lo)), 20.0)
        p = np.array(f["point"])
        c = (lo + hi) / 2
        # hit: the point is inside the box (expanded by 25% of its size, at least 10 px)
        pad = max(10.0, 0.25 * ext)
        inside = (p >= lo - pad).all() and (p <= hi + pad).all()
        e = float(np.linalg.norm(c - p))
        side = float(min(g.get("w", 1920), g.get("h", 1080)))
        m["hit"] += inside
        m["wrong"] += (not inside) and e > max(0.1 * side, 1.5 * ext)
        m["err"].append(e / side)
    for cat, m in res.items():
        m["err_med"] = round(float(np.median(m["err"])), 3) if m["err"] else None
        del m["err"]
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("args", nargs="*")
    ap.add_argument("--rate", type=float, default=2.5)
    ap.add_argument("--only", default="all")
    a = ap.parse_args()
    if a.cmd == "build":
        build(a.args[0], a.args[1], a.rate)
    elif a.cmd == "sheets":
        sheets(a.args[0], a.only)
    elif a.cmd == "apply":
        apply(a.args[0])
    elif a.cmd == "eval":
        print(json.dumps(evaluate(a.args[0], a.args[1]), indent=1))


if __name__ == "__main__":
    main()
