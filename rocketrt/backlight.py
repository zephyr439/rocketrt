"""Is the photographed object backlit?  Fast CPU judgement (about 3-4 ms per 1080p picture, one thread), any object
(rocket today, aircraft etc. later), from the picture plus where the object is (a detection box from any detector).

    from rocketrt.backlight import is_backlit, backlight_score
    is_backlit(img_bgr, box)                 # -> bool;  box = (x0, y0, x1, y1) pixels, a list of boxes, or None
    is_backlit(img_bgr, yolo_xywhn, box_format="xywhn")      # YOLO normalised centre / size
    backlight_score(img_bgr, box)            # -> 0..1 (>= 0.5 backlit); rank candidate cameras, lowest = best lit

Use case: several cameras see the object at the same moment; the director prefers a shot where the object is NOT
backlit. Operating point: recall first (a backlit shot judged normal is the costly mistake).

How: everything is measured on a 480-px thumbnail. The object box (and light the object makes itself: a rocket's
exhaust: clipped regions touching the box, small or streak-shaped -- never a compact sun blob) is masked out, so a white object or a bright
plume is not mistaken for backlight. Then per-type rules (RULES), any one firing -> backlit:
  sun    soft, low-contrast picture with a clipped light source in the background
  sky    a large part (>= 15 %) of the background clipped white (over-exposed sky the object stands in)
  haze   washed out: lifted black level and little colour (veiling glare)
  night  dark picture with a strong light in the background
  glint  dense specular specks (sun glitter on water)
  glow   dark object / ground under a bright, smooth sky (silhouette at dawn / dusk)
  skyglow  the same when nothing clips (tone-mapped video): much brighter featureless sky over a dark foreground
  subject  open sky around the object and the object clearly darker than that sky (its unlit side faces the camera);
           needs the object box -- in a plain blue sky nothing else shows the light direction
Each rule gives a score in [0, 1] (0.5 on its threshold); the backlight score is the largest.
Thresholds: chosen on the client set + test_web2 / test_web frames (coarse labels data/backlight_labels.json) so that
each rule keeps >= 95 % of its own type while firing as rarely as possible on normal frames.

Why not rocketrt.exposure: it types every frame for the tracker and flags any large clipped area -- on normally lit
launch footage (Qianfan 01: green hills, white exhaust, white tower) 100 % of the frames.
"""
from dataclasses import dataclass, field

import cv2
import numpy as np

THUMB_W = 480            # full analysis width (the rules were set on it)
DEFAULT_WIDTH = 240      # default: half of it, about 40 % faster, same blind-label recall (small objects -> THUMB_W)
# light the object makes itself, when only a box is given: a clipped region touching the box counts as the object's
# if it is a streak (exhaust plume: long / short axis >= ATTACH_ELONG) of at most ATTACH_ELONG_MAX box areas, or a tiny
# speck (<= ATTACH_MAX box areas). A compact blob there is the sun right behind the object -- never masked.
ATTACH_MAX = 0.1
ATTACH_ELONG_MAX = 12.0
ATTACH_ELONG = 2.0
# lift-off fireball / exhaust: a clipped region of any shape whose centre lies beyond the tail end of the object
# (along its long axis), up to this many box areas, is the object's own light as well
ATTACH_TAIL_MAX = 40.0
ATTACH_TAIL_MIN_MEAN = 80.0     # ... in pictures at least this bright (mean grey level)
_TOPHAT_K = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
# blue minus red of the picture's top third above which the sky is deep blue = the camera looks away from the sun
# (glowing skies toward the sun are whitish or warm: blind labels median -21, front-lit normal videos +32 .. +54)
SKY_BLUE_MAX = 20.0
RAMP_SCALE = 2.0
SMALL_OBJECT_PX = 24     # fast mode (width < THUMB_W): objects shorter than this at that width are analysed at full width         # rule ramps: half-width x this around each threshold (0.5 stays exactly on the threshold)


LEVELS = [(0.2, 0, "顺光/正常"), (0.5, 1, "轻微逆光/侧逆光"), (0.9, 2, "逆光"), (9.9, 3, "强逆光")]


def level_of(score):
    """Graded backlight: 0 normal (< 0.2), 1 slight / side backlight (0.2-0.5), 2 backlit (0.5-0.9), 3 strongly backlit
    (>= 0.9). Levels 2-3 are what is_backlit() reports as True."""
    for hi, lv, name in LEVELS:
        if score < hi:
            return lv, name
    return 3, LEVELS[-1][2]


@dataclass
class Backlight:
    score: float                 # 0..1, max over the rules
    cue: str                     # strongest rule
    cues: dict = field(default_factory=dict)
    feats: dict = field(default_factory=dict)

    @property
    def backlit(self):
        return self.score >= 0.5

    @property
    def level(self):
        return level_of(self.score)[0]

    @property
    def level_name(self):
        return level_of(self.score)[1]

    @property
    def clarity(self):
        """0..1 how distinct and large the object is (None without an object box): low = hazy, washed out or tiny."""
        c = self.feats.get("clarity", np.nan)
        return None if c != c else float(c)

    def is_backlit(self, thr=0.5):
        return self.score >= thr


@dataclass
class Target:
    """Where the object is -- any kind of object, from any detector.
    box: (x0, y0, x1, y1) in picture pixels. poly: optional outline (N x 2 px), more precise than the box.
    kind: "target" = the object; "attached" = light the object makes itself (rocket exhaust, landing lights): masked
    out like the object, but not the subject of the silhouette measure."""
    box: tuple
    poly: object = None
    kind: str = "target"
    score: float = 1.0
    tail: object = None     # optional (x, y) of the exhaust end (a tracker knows it); plain tall boxes: the bottom


def targets_from_dets(dets):
    """rocketrt.detector Det list -> Target list (body = target, exhaust = attached)."""
    out = []
    for d in dets:
        pts = d.poly if d.poly is not None and not isinstance(d.poly, tuple) and len(d.poly) >= 3 else d.axis.obb
        out.append(Target(box=tuple(float(v) for v in d.box), poly=np.asarray(pts, np.float32),
                          kind="attached" if d.kind == "plume" else "target", score=float(d.score)))
    return out


def targets_from_boxes(boxes, shape=None, fmt="xyxy", scores=None):
    """Boxes from any detector -> Target list. boxes: one box or a list. fmt: "xyxy" pixels, "xywh" pixels
    (top-left + size), or "xywhn" (YOLO normalised centre + size; needs shape = picture (h, w))."""
    if boxes is None:
        return []
    boxes = list(boxes)
    if boxes and np.isscalar(boxes[0]):
        boxes = [boxes]
    out = []
    for k, b in enumerate(boxes):
        b = [float(v) for v in b[:4]]
        if fmt == "xywh":
            b = [b[0], b[1], b[0] + b[2], b[1] + b[3]]
        elif fmt == "xywhn":
            h, w = shape[:2]
            b = [(b[0] - b[2] / 2) * w, (b[1] - b[3] / 2) * h, (b[0] + b[2] / 2) * w, (b[1] + b[3] / 2) * h]
        out.append(Target(box=tuple(b), score=1.0 if scores is None else float(scores[k])))
    return out


def _ramp(x, lo, hi):
    v = (x - lo) / (hi - lo)
    return 0.0 if v <= 0.0 else (1.0 if v >= 1.0 else float(v))


def _thumb(img, width=None):
    width = width or THUMB_W
    h, w = img.shape[:2]
    while w >= 2 * width:                # exact halving: bilinear at 1/2 is a 2x2 box average, ~10x cheaper than AREA
        img = cv2.resize(img, (w // 2, h // 2), interpolation=cv2.INTER_LINEAR)
        h, w = img.shape[:2]
    if w == width:
        return img
    return cv2.resize(img, (width, max(8, round(h * width / w))), interpolation=cv2.INTER_AREA)


def _cc(mask):
    # BBDT: same components as the default, ~3x faster here
    return cv2.connectedComponentsWithStatsWithAlgorithm(mask, 8, cv2.CV_32S, cv2.CCL_BBDT)


def _q(x, q):
    """Same value as np.percentile(x, 100 * q) (linear interpolation), via partition: much less overhead."""
    x = np.asarray(x, np.float64).ravel()
    i = q * (x.size - 1)
    lo = int(i)
    hi = min(lo + 1, x.size - 1)
    p = np.partition(x, (lo, hi))
    return float(p[lo] + (p[hi] - p[lo]) * (i - lo))


def _pct(hist_cum, n, q):
    return float(np.searchsorted(hist_cum, q * n))


def measure(img_bgr, targets=None, attached="auto", width=None):
    """All features the rules use (plus a few object-centred ones for inspection). targets: Target list, Det list
    or None. attached="auto": with plain boxes (no "attached" region given), clipped regions touching the object box
    and streak-shaped are taken as the object's own light (a rocket's exhaust); see ATTACH_*."""
    if targets and not isinstance(targets[0], Target):
        targets = targets_from_dets(targets)
    targets = targets or []
    h0, w0 = img_bgr.shape[:2]
    small = _thumb(img_bgr, width)
    H, W = small.shape[:2]
    sc = W / w0
    g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    gf = g.astype(np.float32)
    cum = np.cumsum(cv2.calcHist([g], [0], None, [256], [0, 256]).ravel())
    n = g.size
    f = {"p1": _pct(cum, n, 0.01), "p5": _pct(cum, n, 0.05), "p50": _pct(cum, n, 0.50), "p75": _pct(cum, n, 0.75),
         "p95": _pct(cum, n, 0.95), "p999": _pct(cum, n, 0.999), "mean": cv2.mean(g)[0]}
    f["peak_ratio"] = f["p999"] / max(f["p50"], 1.0)          # brightest light against the typical level
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    f["colour"] = float(cv2.mean(hsv)[1])                                       # mean saturation (0..255)
    mag = cv2.magnitude(cv2.Sobel(gf, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gf, cv2.CV_32F, 0, 1, ksize=3))
    # gradients per pixel grow when the picture is shrunk: bring the value to the 480-px scale the rules were set on
    f["contrast"] = float(mag.mean()) * (W / 480.0) ** 0.46
    # smooth bright area (veiling glow): large-scale blur on a 1/8 image, gradient inside its brightest 10 %
    tiny = cv2.resize(gf, (max(4, W // 8), max(4, H // 8)), interpolation=cv2.INTER_AREA)
    tb = cv2.GaussianBlur(tiny, (0, 0), sigmaX=W / 96)
    bl = cv2.resize(tb, (W, H), interpolation=cv2.INTER_LINEAR)
    gm = (bl >= np.percentile(tb, 90) - 1e-3).view(np.uint8)
    f["glare_smooth"] = cv2.mean(mag, mask=gm)[0] / (f["contrast"] + 1e-6)
    f["bright"] = np.count_nonzero(g > max(180.0, f["p75"])) / n
    f["top_bottom"] = cv2.mean(g[: H // 3])[0] - cv2.mean(g[2 * H // 3:])[0]
    tbgr = cv2.mean(small[: H // 3])
    f["top_blue"] = tbgr[0] - tbgr[2]          # blue minus red of the top third: a deep blue sky faces away from the sun
    # share of the picture that is bright daylight-blue sky (a night or dark scene has none)
    s2 = small[::2, ::2]                                       # every 2nd pixel is plenty for a share of the picture
    f["day_sky"] = float(np.count_nonzero((s2[..., 0] >= s2[..., 2].astype(np.int16) + 25) & (hsv[::2, ::2, 2] >= 110))
                         / max(1, s2.shape[0] * s2.shape[1]))
    kt = 7 if W == 480 else max(3, int(round(7 * W / 480.0)) | 1)      # speck size scales with the analysis width
    th = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, _TOPHAT_K if kt == 7 else
                          cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kt, kt)))
    spk = ((th > 40) & (g >= max(f["p95"], 160))).astype(np.uint8)
    n2, _, st2, _ = _cc(spk) if spk.any() else (0, None, None, None)
    amax_spk = 12.0 * (W / 480.0) ** 2
    # specks per 10 000 pixels of the 480-px picture
    f["glint"] = float((st2[1:, cv2.CC_STAT_AREA] <= max(2.0, amax_spk)).sum() / (n * (480.0 / W) ** 2) * 1e4) if n2 > 1 else 0.0

    # ---- the object and its own light are not background
    def region(t):
        m = np.zeros((H, W), np.uint8)
        if t.poly is not None and len(t.poly) >= 3:
            cv2.fillPoly(m, [np.round(np.asarray(t.poly, np.float32) * sc).astype(np.int32)], 1)
        else:
            x0, y0, x1, y1 = (np.asarray(t.box, np.float32) * sc).round().astype(int)
            cv2.rectangle(m, (max(0, x0), max(0, y0)), (min(W - 1, x1), min(H - 1, y1)), 1, -1)
        return m

    objs = [t for t in targets if t.kind != "attached"]
    obj = np.zeros((H, W), np.uint8)
    for t in targets:
        obj |= region(t)
    if targets:
        k = max(3, int(0.01 * W) | 1)
        obj = cv2.dilate(obj, np.ones((k, k), np.uint8))
    f["has_obj"] = float(bool(objs))
    f["has_attached"] = float(any(t.kind == "attached" for t in targets))
    cc_bg = None                       # clipped background components, if the attach step already labelled them
    if attached == "auto" and objs and not f["has_attached"]:
        clip = ((g >= 235) & (obj == 0)).astype(np.uint8)
        n0, lab0, st0, cen0 = _cc(clip)
        cc_bg = (n0, lab0, st0, cen0, ())
        if n0 > 1:
            near = np.zeros((H, W), np.uint8)
            amax = amax_streak = 0.0
            for t in objs:
                x0, y0, x1, y1 = np.asarray(t.box, np.float32) * sc
                m = 0.15 * max(x1 - x0, y1 - y0, 4.0)
                cv2.rectangle(near, (int(max(0, x0 - m)), int(max(0, y0 - m))),
                              (int(min(W - 1, x1 + m)), int(min(H - 1, y1 + m))), 1, -1)
                amax += ATTACH_MAX * max(1.0, (x1 - x0) * (y1 - y0))
                amax_streak += ATTACH_ELONG_MAX * max(1.0, (x1 - x0) * (y1 - y0))
            touch = np.unique(lab0[(near > 0) & (clip > 0)])
            keep = []
            axes = []                                   # (centre, unit vector to the tail, half length, half width, area)
            for t in objs:
                x0, y0, x1, y1 = np.asarray(t.box, np.float32) * sc
                c = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
                bw, bh = x1 - x0, y1 - y0
                if t.tail is not None:
                    u = np.asarray(t.tail, np.float32) * sc - c
                    u = u / max(1e-6, float(np.hypot(*u)))
                elif bh >= 1.3 * bw:
                    u = np.array([0.0, 1.0])            # upright object: exhaust below
                else:
                    u = None
                axes.append((c, u, max(bw, bh) / 2, max(2.0, min(bw, bh) / 2), max(1.0, bw * bh)))
            for l in touch[touch > 0]:
                a = st0[l, cv2.CC_STAT_AREA]
                tail_side = False
                for c, u, hl, hw, ab in axes:
                    # daylight only: at night the exhaust is the only light and does silhouette the body
                    if u is None or a > ATTACH_TAIL_MAX * ab or f["mean"] < ATTACH_TAIL_MIN_MEAN:
                        continue
                    d = cen0[l] - c
                    along, across = float(d @ u), abs(float(d[0] * u[1] - d[1] * u[0]))
                    tail_side |= along >= 0.8 * hl and across <= max(3.0 * hw, 0.6 * hl)
                if a <= amax or a < 3 or tail_side:    # a speck next to the object, or its exhaust / fireball
                    keep.append(l)
                elif a <= amax_streak:
                    # larger: only a streak (exhaust plume) is the object's; a compact blob is the sun / a light
                    # source right behind the object -- the most backlit case of all, never masked
                    x, y, bw, bh = st0[l, :4]
                    mo = cv2.moments((lab0[y:y + bh, x:x + bw] == l).view(np.uint8), binaryImage=True)
                    c20, c02, c11 = mo["mu20"], mo["mu02"], mo["mu11"]    # principal axes of the region
                    r = np.sqrt(((c20 - c02) / 2) ** 2 + c11 ** 2)
                    lo, hi = (c20 + c02) / 2 - r, (c20 + c02) / 2 + r
                    if hi >= ATTACH_ELONG ** 2 * max(lo, 1e-6):
                        keep.append(l)
            touch = np.array(keep, np.int32)
            cc_bg = (n0, lab0, st0, cen0, touch)
            if len(touch):
                lut = np.zeros(n0, np.uint8)
                lut[touch] = 1
                obj |= lut[lab0]
                f["has_attached"] = 1.0
    bg = obj == 0
    nbg = np.count_nonzero(bg)
    f["bg_sat"] = (np.count_nonzero((g >= 235) & bg) / nbg) if nbg else np.count_nonzero(g >= 235) / n
    # shape of the largest clipped background region: the sun (or a lamp) is one compact round blob; sun-lit cloud
    # tops, lift-off smoke and plume fragments are ragged (1 = a disc filling the circle around its centre)
    f["bg_blob_round"] = f["bg_halo_warm"] = np.nan
    if cc_bg is None:
        cl = ((g >= 235) & bg).view(np.uint8)
        cc_bg = (*_cc(cl), ()) if cl.any() else (0, None, None, None, ())
    nc, labc, stc, cenc, gone = cc_bg            # the same components as labelling (g >= 235) & bg afresh
    if nc > 1:
        areas = stc[:, cv2.CC_STAT_AREA].copy()
        areas[0] = 0
        if len(gone):
            areas[np.asarray(gone)] = 0                                   # attached = the object's own light
        j = int(np.argmax(areas))
        if areas[j] > 0:
            x, y, bw_, bh_ = stc[j, :4]
            sp = max(1, int(np.sqrt(bw_ * bh_ / 4000.0)))               # big region: a sample of its pixels
            ys, xs = np.nonzero(labc[y:y + bh_:sp, x:x + bw_:sp] == j)
            ys, xs = ys * sp, xs * sp
            r2 = float(((xs + x - cenc[j][0]) ** 2 + (ys + y - cenc[j][1]) ** 2).max())
            f["bg_blob_round"] = float(stc[j, cv2.CC_STAT_AREA] / (np.pi * max(r2, 1.0)))
            # colour of the ring around it (1..3 radii): glare of a low sun sits in a warm or white sky, sun-lit
            # cloud tops sit in blue sky -- (red - blue) / brightness, so a dark ring is not counted as warm
            rr_, (cx, cy) = np.sqrt(max(r2, 1.0)), cenc[j]
            ax0, ax1 = int(max(0, cx - 3 * rr_)), int(min(W, cx + 3 * rr_ + 1))
            ay0, ay1 = int(max(0, cy - 3 * rr_)), int(min(H, cy + 3 * rr_ + 1))
            st_ = max(1, int(np.sqrt((ay1 - ay0) * (ax1 - ax0) / 1200.0)))  # a sample of ~1200 px is enough
            yy, xx = np.mgrid[ay0:ay1:st_, ax0:ax1:st_]
            dd = np.hypot(xx - cx, yy - cy)
            ann = (dd > rr_) & (dd <= 3 * rr_) & bg[ay0:ay1:st_, ax0:ax1:st_] & (g[ay0:ay1:st_, ax0:ax1:st_] < 235)
            if np.count_nonzero(ann) >= 10:
                ca = small[ay0:ay1:st_, ax0:ax1:st_][ann].astype(np.float32)
                f["bg_halo_warm"] = _q((ca[:, 2] - ca[:, 0]) / (ca.sum(axis=1) + 30.0), 0.5)
    sat = ((g >= 245) & bg).view(np.uint8)
    n3, _, st3, cen3 = _cc(sat) if sat.any() else (0, None, None, None)
    f["bg_blob"] = float(st3[1:, cv2.CC_STAT_AREA].max() / n) if n3 > 1 else 0.0
    # the same against the picture's own white point: some video never reaches 235 (limited-range "TV" levels,
    # white ~ 215), so a light source in it is never "clipped" in absolute terms
    if f["p999"] >= 235:
        f["bg_blob_rel"] = f["bg_blob"]
        nl, stl, cenl = n3, st3, cen3
    else:
        nl, _, stl, cenl = _cc(((g >= max(120.0, f["p999"] - 8)) & bg).astype(np.uint8))
        f["bg_blob_rel"] = float(stl[1:, cv2.CC_STAT_AREA].max() / n) if nl > 1 else 0.0
    # object-centred: distance of the largest light source in object sizes, the object against its sky, clarity
    f["silh"] = f["ring_sat"] = f["src_dist"] = np.nan
    f["sky_v"] = f["sky_std"] = f["sky_frac"] = f["obj_px"] = f["obj_rel"] = f["clarity"] = f["lit_frac"] = np.nan
    f["obj_warm"] = f["obj_npx"] = np.nan
    if objs:
        b = max(objs, key=lambda t: t.score)
        x0, y0, x1, y1 = np.asarray(b.box, np.float32) * sc
        L = max(4.0, float(max(x1 - x0, y1 - y0)))
        m = 0.6 * L
        X0, Y0, X1, Y1 = int(max(0, x0 - m)), int(max(0, y0 - m)), int(min(W, x1 + m + 1)), int(min(H, y1 + m + 1))
        bm = region(b)[Y0:Y1, X0:X1] > 0
        ring = bg[Y0:Y1, X0:X1]
        gw = g[Y0:Y1, X0:X1]
        if nl > 1:                                                   # largest light source (own white point)
            i = 1 + int(np.argmax(stl[1:, cv2.CC_STAT_AREA]))
            f["src_dist"] = float(np.hypot(cenl[i][0] - (x0 + x1) / 2, cenl[i][1] - (y0 + y1) / 2) / L)
        # ---- the object itself against the sky right around it (open-sky shots: nothing in the background shows
        # the light direction, only the object does -- a backlit body shows its unlit side, darker than the sky).
        # Brightness = V (max of B, G, R): a saturated blue sky is dark in grey levels but bright to the eye.
        # The sky reference is the bright part of the surround (towers, trees or ground next to the object are
        # darker than the sky and must not pull the reference down); sky_frac = how much of the surround is sky.
        vw = hsv[Y0:Y1, X0:X1, 2]
        sky = ring & (vw < 245)
        if sky.sum() >= 20:
            cw = small[Y0:Y1, X0:X1]
            idx = np.flatnonzero(sky)
            idx = idx[:: max(1, len(idx) // 4000)]                   # a sample is enough for the statistics
            sv = vw.ravel()[idx].astype(np.float32)
            f["sky_v"] = _q(sv, 0.75)
            like = sv >= 0.85 * f["sky_v"]
            f["sky_frac"] = float(like.mean())
            f["sky_std"] = float(sv[like].std()) if like.any() else np.nan
            px = cw.reshape(-1, 3)[idx[like]].astype(np.float32)
            sky_bgr = np.array([_q(px[:, c], 0.5) for c in range(3)], np.float32)
            bx0, by0 = int(max(0, x0)) - X0, int(max(0, y0)) - Y0        # only the box itself is searched
            bx1, by1 = int(min(W, x1 + 1)) - X0, int(min(H, y1 + 1)) - Y0
            cb, vb, mb = cw[by0:by1, bx0:bx1], vw[by0:by1, bx0:bx1], bm[by0:by1, bx0:bx1]
            dd = cb.astype(np.float32) - sky_bgr
            d2 = (dd * dd).sum(axis=2)
            o = mb & (d2 > 900) & (vb < 245)                          # object pixels: unlike the sky (> 30), not clipped
            f["obj_px"] = float(o.sum() / max(1, mb.sum()))
            # lit side: part of the box clearly brighter than the sky (clipped pixels included) -- a front- or
            # side-lit body has one, a body in its own shadow does not
            # bright regions that run out of the box are the exhaust (or the sun behind), not the body's lit side
            lit = (vw >= min(250.0, 1.1 * f["sky_v"])).astype(np.uint8)
            nlit, llab, lst, _ = _cc(lit)
            if nlit > 1:
                inb = np.zeros(lit.shape, bool)
                inb[by0:by1, bx0:bx1] = True
                out_px = np.bincount(llab[~inb].ravel(), minlength=nlit)
                keep = out_px <= 0.25 * lst[:, cv2.CC_STAT_AREA]            # mostly inside the box
                keep[0] = False
                litb = keep[llab[by0:by1, bx0:bx1]]
            else:
                litb = np.zeros(mb.shape, bool)
            f["lit_frac"] = float((litb & mb).sum() / max(1, mb.sum()))
            if o.sum() >= max(6, 0.03 * mb.sum()):
                f["obj_rel"] = _q(vb[o], 0.5) / max(f["sky_v"], 1.0)
                # colour of the object against the sky (red minus blue): a side in its own shadow is lit only by the
                # blue sky and comes out cooler; sun-lit paint (white, grey or dark) comes out warmer than the sky.
                # Separates dark paint / soot / distant haze in normal light from a backlit body (normal-lit test
                # set data/test_normal, 2026-12-10)
                co = cb[o].astype(np.float32)
                f["obj_warm"] = _q(co[:, 2] - co[:, 0], 0.5) - float(sky_bgr[2] - sky_bgr[0])
                f["obj_npx"] = float(o.sum()) * (480.0 / W) ** 2              # object pixels, at the 480 scale
            # clarity of the object: how different it is from the sky (colour distance of its most distinct third)
            # and how large it is (long side in thumbnail pixels; 24 px = 5 % of the picture width)
            if mb.any():
                sep = _q(np.sqrt(d2[mb]), 0.70) / 80.0
                f["clarity"] = float(np.sqrt(min(1.0, sep) * min(1.0, L / (0.05 * W))))
    # a clearly lit object (much brighter than the bright part of its surround): front light, even in a dark
    # picture (a pad under floodlights at night)
    f["subj_lit"] = float(f.get("obj_rel", np.nan) >= 1.6)
    return f


#   (feature, ">=" or "<=", threshold, ramp half-width)    score 0.5 exactly at the threshold
# dict order = priority of the reported type when several rules are equally sure (most specific first)
RULES = {
    "sun":   [("contrast", "<=", 40.0, 10.0), ("bg_sat", ">=", 0.007, 0.004),  # soft picture + clipped light source
              ("bg_blob_round", ">=", 0.2, 0.05)],                             # that is a compact blob, not ragged clouds
    "sun_glare": [("contrast", "<=", 40.0, 10.0), ("bg_sat", ">=", 0.007, 0.004),  # or ragged glare of a low sun:
                  ("bg_halo_warm", ">=", 0.0, 0.015)],                          # in a warm / white sky, not in blue sky
    "sky":   [("bg_sat", ">=", 0.15, 0.05)],                                  # >= 15 % of the background clipped white
    "glow":  [("p1", "<=", 54.0, 10.0), ("bright", "<=", 0.137, 0.05),       # dark object / ground under a glowing,
              ("top_bottom", ">=", 20.0, 8.0), ("glare_smooth", ">=", 0.65, 0.08),  # smooth sky
              ("top_blue", "<=", SKY_BLUE_MAX, 8.0)],                         # that is not a deep blue sky
    # tone-mapped footage where nothing clips (no pixel >= 235): a much brighter, featureless sky over a dark
    # foreground. Added after test_web3 CRS-21 (sun behind the tower, graded NASA drone video) was missed; fires on
    # none of the 1481 labelled normal frames.
    # (normal-lit test set: a deep blue sky over dark trees matched too; the glowing sky toward the sun is not deep
    # blue -- CRS-21: blue minus red about -18, front-lit pads +54)
    "skyglow": [("top_bottom", ">=", 60.0, 10.0), ("glare_smooth", "<=", 0.1, 0.05), ("p1", "<=", 60.0, 10.0),
                ("top_blue", "<=", SKY_BLUE_MAX, 8.0)],
    # open sky around the object (uniform, bright): only the object shows the light -- its unlit side faces the
    # camera when it is darker than the sky right around it (client question 2026-12-10: blue sky + body)
    # (normal-lit test set: a front-lit body can be darker than the sky too -- dark paint, a sooty booster, a small
    # rocket in haze -- so a merely darker body must also be cooler than the sky and large enough to measure; a body
    # far darker than the sky is a silhouette whatever its colour)
    "subject": [("obj_rel", "<=", 0.85, 0.05), ("sky_frac", ">=", 0.35, 0.1), ("sky_v", ">=", 90.0, 20.0),
                ("lit_frac", "<=", 0.12, 0.04),                               # and no lit side brighter than the sky
                ("obj_warm", "<=", 10.0, 5.0), ("obj_npx", ">=", 30.0, 7.5)],
    "subject_dark": [("obj_rel", "<=", 0.55, 0.05), ("sky_frac", ">=", 0.35, 0.1), ("sky_v", ">=", 90.0, 20.0),
                     ("lit_frac", "<=", 0.12, 0.04), ("obj_npx", ">=", 30.0, 7.5)],
    "haze":  [("p5", ">=", 130.0, 15.0), ("colour", "<=", 42.0, 8.0)],        # washed out: lifted blacks, little colour
    "night": [("mean", "<=", 105.0, 15.0), ("bg_blob_rel", ">=", 0.003, 0.002),  # dark frame, strong light in the
              ("peak_ratio", ">=", 2.5, 0.5), ("subj_lit", "<=", 0.5, 0.01),         # background, object not lit up,
              ("day_sky", "<=", 0.03, 0.01)],   # and no daylit blue sky (deep blue sky is dark in grey levels; a dark
                                                # foreground framing a sunny view -- normal-lit test set)
    "glint": [("glint", ">=", 60.0, 20.0)],                                   # sun glitter on water
}
TYPES_ZH = {"glint": "水面反光", "night": "暗场强光源", "haze": "雾化发白", "sun": "太阳/强光源", "sky": "大面积过曝",
            "glow": "辉光剪影", "skyglow": "天空泛白", "subject": "机身背光", "subject_dark": "机身背光",
            "sun_glare": "太阳/强光源"}


def cues(f):
    """Score of each rule in [0, 1] (0.5 = on the threshold); a rule is the minimum over its conditions."""
    c = {}
    for name, conds in RULES.items():
        s = 1.0
        for k, op, thr, hw in conds:
            x = f.get(k, np.nan)
            if x is None or x != x:
                s = 0.0
                break
            h = RAMP_SCALE * hw
            s = min(s, _ramp(x, thr - h, thr + h) if op == ">=" else _ramp(-x, -thr - h, -thr + h))
        c[name] = s
    return c


def analyze(img_bgr, targets=None, attached="auto", width=None):
    """Full result (score, strongest rule, all rule scores, features). targets: Target list (see targets_from_boxes),
    rocketrt.detector detections, or None (whole picture = background: a white object or exhaust may then look like
    clipped sky -> more false alarms, never fewer hits). width: analysis width in pixels (default DEFAULT_WIDTH =
    240, with objects smaller than SMALL_OBJECT_PX there analysed at THUMB_W = 480; pass 480 for the full width)."""
    width = width or DEFAULT_WIDTH
    if width < THUMB_W and targets:
        # fast mode: a small object would be only a few pixels wide at the reduced width -- its own brightness can no
        # longer be measured, so such pictures are analysed at the full width
        t0 = targets_from_dets(targets) if not isinstance(targets[0], Target) else targets
        objs = [t for t in t0 if t.kind != "attached"]
        if objs:
            b = max(objs, key=lambda t: t.score)
            if max(b.box[2] - b.box[0], b.box[3] - b.box[1]) * width / img_bgr.shape[1] < SMALL_OBJECT_PX:
                width = THUMB_W
    f = measure(img_bgr, targets, attached, width)
    c = cues(f)
    k = max(c, key=c.get)
    return Backlight(score=float(c[k]), cue=k, cues=c, feats=f)


def backlight_score(img_bgr, boxes=None, box_format="xyxy", width=None):
    """0..1, >= 0.5 = backlit. boxes: the object's detection box(es) or None."""
    return analyze(img_bgr, targets_from_boxes(boxes, img_bgr.shape, box_format), width=width).score


def is_backlit(img_bgr, boxes=None, box_format="xyxy", thr=0.5, width=None):
    """True if the object is judged backlit. boxes: (x0, y0, x1, y1) pixels, a list of boxes, or None;
    box_format "xyxy" | "xywh" | "xywhn" (YOLO normalised). thr: lower -> fewer backlit shots missed.
    width: analysis width (default 240 with a full-width fallback for small objects; 480 = full width)."""
    return backlight_score(img_bgr, boxes, box_format, width) >= thr


class ChannelJudge:
    """One per video channel: the lighting of a shot changes over seconds, not frames, so judge only every
    `every`-th frame and smooth the score (exponential average). At 25 fps, every=5 is 5 judgements per second at
    one fifth of the CPU, and the verdict no longer flickers around the threshold.

        judge = ChannelJudge(every=5)
        for frame, boxes in channel:
            backlit, score, result = judge.update(frame, boxes)
    """

    def __init__(self, every=5, alpha=0.4, thr=0.5, width=None, box_format="xyxy", offset=0):
        """offset: with many channels in one process, give channel i offset=i so that their judged frames are
        spread over the `every` frames and the CPU load stays even (the first call always judges)."""
        self.every, self.alpha, self.thr, self.width, self.box_format = every, alpha, thr, width, box_format
        self.n, self.ema, self.last = offset % every, None, None

    def update(self, img_bgr, boxes=None):
        """(backlit, smoothed score, last full Backlight result); judges only every `every`-th call."""
        if self.last is None or self.n % self.every == 0:
            r = analyze(img_bgr, targets_from_boxes(boxes, img_bgr.shape, self.box_format), width=self.width)
            self.ema = r.score if self.ema is None else (1 - self.alpha) * self.ema + self.alpha * r.score
            self.last = r
        self.n += 1
        return self.ema >= self.thr, self.ema, self.last


def rank_shots(shots, box_format="xyxy", width=None):
    """Director helper: shots = [(img_bgr, boxes), ...] from the candidate cameras at one moment.
    Returns (scores, order): the backlight score of every shot, and the shot indices from best to worst: lowest
    backlight level first (level_of), within a level the clearer object first (pick order[0]; any shot with score
    < 0.5 is judged not backlit)."""
    res = [analyze(im, targets_from_boxes(b, im.shape, box_format), width=width) for im, b in shots]
    scores = [r.score for r in res]
    # least backlit level first; within a level the clearer object first; then the lower score
    order = sorted(range(len(res)), key=lambda i: (res[i].level, -(res[i].clarity or 0.0), res[i].score))
    return scores, order


if __name__ == "__main__":       # python -m rocketrt.backlight picture.jpg [x0 y0 x1 y1]
    import sys
    import time
    im = cv2.imread(sys.argv[1])
    box = [float(v) for v in sys.argv[2:6]] if len(sys.argv) >= 6 else None
    t = targets_from_boxes(box, im.shape)
    analyze(im, t)                                        # the first call includes OpenCV start-up
    t0 = time.perf_counter()
    r = analyze(im, t)
    ms = (time.perf_counter() - t0) * 1e3
    print(f"backlit={r.backlit}  score={r.score:.3f}  type={r.cue if r.backlit else '-'} "
          f"{TYPES_ZH.get(r.cue, '') if r.backlit else ''}  ({ms:.1f} ms)")
