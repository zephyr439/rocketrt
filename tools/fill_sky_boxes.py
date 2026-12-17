"""A box on every frame of the sky demo (client: their YOLO gives a box on every frame handed to the judge).
The demo's boxes come from our tracking system (rocketrt.run --log), which gives one only while it holds the rocket
body -- not while searching, re-acquiring after a loss or following the exhaust. Per frame:
  tracker   the tracker's held body (axis-aligned box of its oriented box)
  detector  our rocket model on that single frame (body detection nearest to the neighbouring boxes)
Where the body cannot be found the frames are not given a made-up box (checked by eye: such boxes sat on smoke, the
exhaust or empty sky -- the body is hidden by glare, exhaust, smoke or has left the picture):
  - stretches with a box on fewer than half of the frames over CUT_S seconds are cut out of the demo as a whole
    (whole stretches only, so the video stays continuous); the client's YOLO would give no box there either;
  - each segment piece starts at its first and ends at its last real box (a gap at either end can only be followed
    from one side and cannot be checked);
  - a gap inside a piece is filled by following the picture -- VitTrack (OpenCV) forward from the box before it and
    backward from the box after it, blended by position (the camera may pan meanwhile) -- only if it is at most
    SHORT_GAP frames long; longer gaps stay without a box (the demo shows them as not judged). Accepting longer gaps
    where both directions agreed was tried and dropped: on the checked samples both had stuck to the exhaust.
  vit       box filled that way;  interp  VitTrack failed in a short gap: straight line between the two boxes
Finally the stretches the judge would not judge anyway (box below the negative-list size rocketrt.backlight.
MIN_BOX_FRAC, or no box) are cut when they are long: CUT_S seconds or more (not-judged runs separated by less than
BRIDGE_S of judged frames count as one, so a box hovering around the threshold does not chop the video). Shorter
ones stay and are shown crossed out (not judged).
-> outputs/backlight/sky_demo/boxes_real.json   (tracker + detector boxes; reused if present)
   outputs/backlight/sky_demo/boxes_filled.json {source file: {frame index: [x0, y0, x1, y1, source]}}
   outputs/backlight/sky_segments_boxed.json   (sky_segments.json without the cut stretches)
usage: python tools/fill_sky_boxes.py"""
import collections
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
D = ROOT / "outputs/backlight/sky_demo"
CUT_S = 3.0              # a stretch with boxes on fewer than half of its frames, this long or longer, is cut
MIN_PIECE_S = 2.0        # pieces left shorter than this after cutting are dropped too
TRACK_W = 960            # VitTrack runs on frames this wide
SHORT_GAP = 12           # frames (0.5 s at 25 fps): such a gap is always filled
BRIDGE_S = 1.0           # judged frames shorter than this between two not-judged runs do not split them
AGREE_IOU = None         # longer gaps: never filled (None); a number = filled where both directions agree this well


def spans_by_file(segs):
    out = collections.defaultdict(list)
    for title, ss in segs.items():
        if title.startswith("_"):
            continue
        for f, t0, t1 in ss:
            fps = cv2.VideoCapture(str(ROOT / f)).get(cv2.CAP_PROP_FPS) or 25.0
            out[f].append((title, int(t0 * fps + 1e-6), int(t1 * fps + 1e-6), fps))
    return out


def tracker_rows(path):
    return tracker_rows_at(ROOT / "outputs/backlight/tracklogs" / f"{path.parent.name}__{path.stem}.jsonl")


def tracker_rows_at(log):
    """{frame index: [x0, y0, x1, y1]} of the body the tracker held (status LOCKED, body mode), from a rocketrt.run log"""
    rows = {}
    for r in map(json.loads, open(log)) if log.exists() else []:
        if r.get("status") == "LOCKED" and r.get("mode") == "body" and r.get("obb"):
            o = np.asarray(r["obb"], np.float32)
            rows[r["i"]] = [float(o[:, 0].min()), float(o[:, 1].min()), float(o[:, 0].max()), float(o[:, 1].max())]
    return rows


def centre(b):
    return np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])


def real_boxes(spans):
    """{file: {i: [x0, y0, x1, y1, "tracker" | "detector"]}}"""
    p = D / "boxes_real.json"
    if p.exists():
        return {f: {int(i): b for i, b in r.items()} for f, r in json.loads(p.read_text()).items()}
    from rocketrt.targets import OurRocketTargets
    det = OurRocketTargets(conf=0.25)
    out = {}
    for f, sp in spans.items():
        trk = tracker_rows(ROOT / f)
        cap = cv2.VideoCapture(str(ROOT / f))
        boxes = {}
        for _, i0, i1, _ in sp:
            boxes.update({i: trk[i] + ["tracker"] for i in range(i0, i1 + 1) if i in trk})
            missing = [i for i in range(i0, i1 + 1) if i not in boxes]
            if missing:
                cap.set(cv2.CAP_PROP_POS_FRAMES, missing[0])
                pos = missing[0] - 1
                for i in missing:
                    im = None
                    while pos < i:
                        ok, im = cap.read()
                        pos += 1
                        if not ok:
                            im = None
                            break
                    if im is None:
                        continue
                    cand = [t for t in det(im) if t.kind != "attached"]
                    if cand:
                        ref = boxes[min(boxes, key=lambda k: abs(k - i))] if boxes else None
                        best = (min(cand, key=lambda t: np.linalg.norm(centre(t.box) - centre(ref))) if ref
                                else max(cand, key=lambda t: t.score))
                        boxes[i] = [float(v) for v in best.box] + ["detector"]
        out[f] = boxes
        print(f"real boxes {f}: {len(boxes)}", flush=True)
    p.write_text(json.dumps({f: {str(i): b for i, b in r.items()} for f, r in out.items()}))
    return out


def keep_pieces(real, i0, i1, fps):
    """pieces of [i0, i1] left after cutting the stretches where the body cannot be found"""
    has = np.array([i in real for i in range(i0, i1 + 1)], float)
    w = max(1, min(len(has), int(CUT_S * fps)))
    cov = np.convolve(has, np.ones(w) / w, mode="same")[:len(has)]
    low = cov < 0.5
    cut = np.zeros(len(has), bool)
    k = 0
    while k < len(low):
        if not low[k]:
            k += 1
            continue
        j = k
        while j + 1 < len(low) and low[j + 1]:
            j += 1
        a, b = k, j
        while a > 0 and not has[a - 1]:            # widen to the real boxes around the stretch
            a -= 1
        while b + 1 < len(has) and not has[b + 1]:
            b += 1
        if (b - a + 1) >= CUT_S * fps:
            cut[a:b + 1] = True
        k = j + 1
    pieces, k = [], 0
    while k < len(cut):
        if cut[k]:
            k += 1
            continue
        j = k
        while j + 1 < len(cut) and not cut[j + 1]:
            j += 1
        if (j - k + 1) >= MIN_PIECE_S * fps:
            pieces.append((i0 + k, i0 + j))
        k = j + 1
    return pieces


def box_iou(p, q):
    ix = max(0.0, min(p[2], q[2]) - max(p[0], q[0]))
    iy = max(0.0, min(p[3], q[3]) - max(p[1], q[1]))
    u = (p[2] - p[0]) * (p[3] - p[1]) + (q[2] - q[0]) * (q[3] - q[1]) - ix * iy
    return ix * iy / u if u > 0 else 0.0


def vit():
    from rocketrt.paths import lockon_weights
    p = cv2.TrackerVit_Params()
    p.net = str(lockon_weights())
    p.tracking_score_threshold = 0.0
    return cv2.TrackerVit_create(p)


def follow(frames, box, s):
    """VitTrack from box (source pixels) on the first frame through the rest; [(box or None, score)] per frame"""
    t = vit()
    x0, y0, x1, y1 = (v * s for v in box[:4])
    t.init(frames[0], (int(x0), int(y0), max(2, int(x1 - x0)), max(2, int(y1 - y0))))
    out = []
    for im in frames[1:]:
        ok, (x, y, w, h) = t.update(im)
        sc = float(t.getTrackingScore())
        out.append(([x / s, y / s, (x + w) / s, (y + h) / s], sc) if ok else (None, 0.0))
    return out


def fill_gaps(f, real, i0, i1):
    """{i: box} for every frame of [i0, i1]"""
    cap = cv2.VideoCapture(str(ROOT / f))
    W = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    s = TRACK_W / W
    boxes = {i: real[i] for i in range(i0, i1 + 1) if i in real}
    known = sorted(boxes)
    gaps, k = [], i0
    while k <= i1:
        if k in boxes:
            k += 1
            continue
        j = k
        while j + 1 <= i1 and j + 1 not in boxes:
            j += 1
        gaps.append((k, j))
        k = j + 1
    for a, b in gaps:
        pa = max([i for i in known if i < a], default=None)
        pb = min([i for i in known if i > b], default=None)
        lo, hi = (pa if pa is not None else a), (pb if pb is not None else b)
        cap.set(cv2.CAP_PROP_POS_FRAMES, lo)
        frames = []
        for _ in range(lo, hi + 1):
            ok, im = cap.read()
            if not ok:
                break
            frames.append(cv2.resize(im, (TRACK_W, int(im.shape[0] * s)), interpolation=cv2.INTER_AREA))
        if len(frames) < hi - lo + 1:
            continue
        fw = follow(frames, boxes[pa], s) if pa is not None else None              # frames lo+1 .. hi
        bw = follow(frames[::-1], boxes[pb], s)[::-1] if pb is not None else None   # frames lo .. hi-1
        for i in range(a, b + 1):
            f_ = fw[i - lo - 1] if fw else (None, 0.0)
            b_ = bw[i - lo] if bw else (None, 0.0)
            wgt = (i - lo) / max(1, hi - lo) if (fw and bw) else (0.0 if fw else 1.0)
            cand = [(c, (1 - wgt) if c is f_[0] else wgt) for c in (f_[0], b_[0]) if c is not None]
            if not cand:
                if pa is not None and pb is not None:
                    w = (i - pa) / (pb - pa)
                    boxes[i] = [(1 - w) * p + w * q for p, q in zip(boxes[pa][:4], boxes[pb][:4])] + ["interp"]
                else:
                    boxes[i] = boxes[pa if pa is not None else pb][:4] + ["interp"]
                continue
            tw = sum(w for _, w in cand) or 1.0
            c = sum(centre(bx) * w for bx, w in cand) / tw
            # size: straight line between the two real boxes (VitTrack keeps its template size)
            if pa is not None and pb is not None:
                w = (i - pa) / (pb - pa)
                sz = (1 - w) * (np.array(boxes[pa][2:4]) - boxes[pa][:2]) + w * (np.array(boxes[pb][2:4]) - boxes[pb][:2])
            else:
                r = boxes[pa if pa is not None else pb]
                sz = np.array(r[2:4]) - r[:2]
            iou = box_iou(f_[0], b_[0]) if (f_[0] is not None and b_[0] is not None) else None
            if b - a + 1 > SHORT_GAP and (AGREE_IOU is None or iou is None or iou < AGREE_IOU):
                continue                          # the two directions disagree: the body is not to be seen
            boxes[i] = [float(c[0] - sz[0] / 2), float(c[1] - sz[1] / 2), float(c[0] + sz[0] / 2), float(c[1] + sz[1] / 2), "vit",
                        round(f_[1], 3), round(b_[1], 3), None if iou is None else round(iou, 3), b - a + 1]
    return boxes


def split_unjudged(res, a, b, fps, short_side, frac):
    """sub-pieces of [a, b] without the long not-judged stretches (box below frac x short side, or no box)"""
    nj = np.array([i not in res or max(res[i][2] - res[i][0], res[i][3] - res[i][1]) < frac * short_side
                   for i in range(a, b + 1)])
    runs, k = [], 0
    while k < len(nj):
        if not nj[k]:
            k += 1
            continue
        j = k
        while j + 1 < len(nj) and nj[j + 1]:
            j += 1
        if runs and k - runs[-1][1] - 1 < BRIDGE_S * fps:
            runs[-1][1] = j                                      # bridge a short judged spell
        else:
            runs.append([k, j])
        k = j + 1
    keep = np.ones(len(nj), bool)
    for k, j in runs:
        if (j - k + 1) >= CUT_S * fps:
            keep[k:j + 1] = False
    out, k = [], 0
    while k < len(keep):
        if not keep[k]:
            k += 1
            continue
        j = k
        while j + 1 < len(keep) and keep[j + 1]:
            j += 1
        if (j - k + 1) >= MIN_PIECE_S * fps:
            out.append((a + k, a + j))
        k = j + 1
    return out


def main():
    from rocketrt.backlight import MIN_BOX_FRAC
    cv2.setNumThreads(4)
    segs = json.loads((ROOT / "outputs/backlight/sky_segments.json").read_text())
    spans = spans_by_file(segs)
    real = real_boxes(spans)
    out, new_segs, count, cuts = {}, collections.defaultdict(list), collections.defaultdict(collections.Counter), []
    for f, sp in spans.items():
        res = {}
        cap = cv2.VideoCapture(str(ROOT / f))
        short_side = min(cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        for title, i0, i1, fps in sp:
            pieces = []
            for a, b in keep_pieces(real[f], i0, i1, fps):      # each piece from its first to its last real box
                r = [i for i in range(a, b + 1) if i in real[f]]
                if r and (r[-1] - r[0] + 1) >= MIN_PIECE_S * fps:
                    pieces.append((r[0], r[-1]))
            subs = []
            for a, b in pieces:
                res.update(fill_gaps(f, real[f], a, b))
                subs += split_unjudged(res, a, b, fps, short_side, MIN_BOX_FRAC)
            prev = i0
            for a, b in subs:
                if a > prev:
                    cuts.append((title, round(prev / fps, 1), round((a - prev) / fps, 1)))
                prev = b + 1
                new_segs[title].append([f, round(a / fps, 3), round(b / fps, 3)])
            if prev <= i1:
                cuts.append((title, round(prev / fps, 1), round((i1 - prev + 1) / fps, 1)))
            for a, b in subs:
                for i in range(a, b + 1):
                    small = i in res and max(res[i][2] - res[i][0], res[i][3] - res[i][1]) < MIN_BOX_FRAC * short_side
                    count[title]["small" if small else (res[i][4] if i in res else "none")] += 1
        out[f] = {str(i): [round(v, 1) for v in bx[:4]] + list(bx[4:]) for i, bx in sorted(res.items())}
        print(f"{f}: " + "; ".join(f"{t} {dict(count[t])}" for t in dict.fromkeys(t for t, *_ in sp)), flush=True)
    (D / "boxes_filled.json").write_text(json.dumps(out))
    ns = {k: v for k, v in new_segs.items()}
    if "_normal" in segs:
        ns["_normal"] = segs["_normal"]
    (ROOT / "outputs/backlight/sky_segments_boxed.json").write_text(json.dumps(ns, ensure_ascii=False, indent=1))
    tot = collections.Counter()
    for c in count.values():
        tot.update(c)
    n = sum(tot.values())
    print("cut stretches >= 3 s (video, start s, length s):", [c for c in cuts if c[2] >= CUT_S])
    print("per video kept s:", {t: round(sum(b - a for _, a, b in v), 1) for t, v in new_segs.items()})
    print(f"kept frames {n}, cut {sum(c[2] for c in cuts):.1f} s;", {k: f"{v} ({100 * v / n:.1f} %)" for k, v in tot.items()})


if __name__ == "__main__":
    main()
