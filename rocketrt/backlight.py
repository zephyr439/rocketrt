"""Is the photographed object backlit, and how well can it be seen?  Fast CPU judgement (about 3 ms per 1080p picture,
one thread), any object (rocket today, aircraft etc. later), from the picture plus where the object is (a detection
box from any detector).

    from rocketrt.backlight import is_backlit, backlight_score, analyze, rank_shots
    is_backlit(img_bgr, box)                 # -> bool;  box = (x0, y0, x1, y1) pixels, a list of boxes, or None
    is_backlit(img_bgr, yolo_xywhn, box_format="xywhn")      # YOLO normalised centre / size
    backlight_score(img_bgr, box)            # -> 0..1 backlight degree (>= 0.5 backlit; 0.9+ strongly backlit)
    r = analyze(img_bgr, targets_from_boxes(box))
    r.quality, r.issue_zh                    # 0..1 how well the object's shape / detail can be seen, main problem
    rank_shots([(img, box), ...])            # -> (scores, shot indices best first by quality)

Use case: several cameras see the object at the same moment; the director picks the shot where the object's shape and
detail are seen best (client 2026-12-11) -- backlight is one cause of a poor shot and is reported on its own
(is_backlit, recall first: a backlit shot judged normal is the costly mistake); quality covers it and the others
(dim or hazy picture, a dark object, glare at the object, a tiny or blurred object). Both are fitted to / checked
against 330 shots rated blind by three AI raters -- vision subagents, not people (outputs/backlight/ratings).

Negative list (MIN_BOX_FRAC, SKIP_ZH): no object box, or a box shorter than 15 % of the picture height -> not judged;
the result says so (judged False, skip) and is_backlit / backlight_score return None. The size threshold is
adjustable per call: is_backlit(img, box, min_box_frac=0.08); 0 judges every size.
Channel order: OpenCV BGR by default; RGB pictures (the client's product): INPUT_RGB = True or rgb=True per call.

Sky only (SKY_ONLY = True, client 2026-12-12): the product starts the judge once the rocket is in the sky, so the
picture has no ground, towers or water; the rules for such scenes (glint, glow, skyglow, night, sun_glare) are off and
their measurements skipped, and a glare rule covers a large part of the sky washed out by a strong light / lens flare.

How: everything is measured on a 240-px thumbnail. The object box (and light the object makes itself: a rocket's
exhaust: clipped regions touching the box, small or streak-shaped, or beyond its tail, or -- sky only, pitched-over
rocket -- below it, rocket lying nearly flat -- beside one end of the box; never a compact sun blob beside it) is masked out, so a white object or a bright plume is not mistaken for backlight; a dark picture lit by
that flame is lit by the object itself (own_lit: never backlit -- no shot is backlit at ignition). Then per-type rules
(RULES), any one firing -> backlit:
  sun    soft, low-contrast picture with a clipped light source in the background
  sky    a large part (>= 15 %) of the background clipped white (over-exposed sky the object stands in)
  haze   washed out: lifted black level and little colour (veiling glare), with a bright sky
  night  dark picture with a strong light in the background                        [off when SKY_ONLY]
  glint  dense specular specks (sun glitter on water)                              [off when SKY_ONLY]
  glow   dark object / ground under a bright, smooth sky (dawn / dusk silhouette) [off when SKY_ONLY]
  skyglow  the same when nothing clips (tone-mapped video): bright featureless sky over dark ground [off when SKY_ONLY]
  subject  open sky around the object and the object clearly darker than that sky (its unlit side faces the camera),
           with a bright sky behind it (bg_light >= BG_LIGHT: luminance of a grey / white / warm sky, V of a clear
           blue one); needs the object box -- in a plain blue sky nothing else shows the light direction. The sky
           the body is compared with is at most as bright as the blue sky in the picture (a sunlit white cloud behind
           the body is no light source). In a grey / white sky (sky_sat < GREY_SKY_SAT: overcast, snow, fog, white
           haze) the body must be clearly darker (subject_grey, obj_rel <= GREY_REL)
  subject_warm  the same in a warm-coloured sky (sunrise / sunset glow), which need not be bright: a body darker and
           cooler than that sky
  subject_twi  a clearly dark body (silhouette, no lit side) against a deep-blue / blue-violet twilight sky: coloured,
           not bright (sun below the horizon), not yet night [off unless TWILIGHT_BACKLIGHT: client 2026-12-21,
           that is low light, reported as .dark only]
  glare  a part of the sky washed out near-white (not bluish) and the object darker than the sky around it
Backlight and a dark subject are separate (client 2026-12-14: a dark rocket in a dull grey overcast sky "is not
backlight, but the subject is darker than its surroundings, so the picture is poor"): without a bright or warm-glowing
sky behind the object it is not backlit; how dark it looks is .dark (>= 0.5: 主体偏暗) and lowers the quality.
Each rule gives a score in [0, 1] (0.5 on its threshold); the largest is the confidence (conf, the yes/no). The
backlight score shown is that confidence below 0.5 and the fitted severity above it (graded_score), so a sun right at
the object reads ~0.95 and a body a little darker than a glowing sky ~0.55 instead of both 1.00.
Quality: the object analysed at a fixed scale (_subject) -- its level against its background and how far it stands
apart from it, its own tonal spread, the detail inside, the steepness of its outline and its blur (q_crisp, edge
sharpness independent of contrast), its size -- plus a few picture measures; a product of soft steps
(QUALITY), one failure is enough to make a shot poor.
Thresholds: chosen on the client set + test_web2 / test_web frames (coarse labels data/backlight_labels.json) so that
each rule keeps >= 95 % of its own type while firing as rarely as possible on normal frames.

Why not rocketrt.exposure: it types every frame for the tracker and flags any large clipped area -- on normally lit
launch footage (Qianfan 01: green hills, white exhaust, white tower) 100 % of the frames.
"""
import threading
import warnings
from dataclasses import dataclass, field
from pathlib import Path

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
# a picture darker than this (mean grey level) whose clipped light is that flame is lit by the object itself: what glows
# around the object is lit by it too, so the silhouette / dark-scene rules do not apply (own_lit)
ATTACH_TAIL_MIN_MEAN = 80.0
# ... but not when the sky right around the object is bright (sky_v, 75th percentile of the ring around the box): a
# flame-lit night sky never reached it on the development sets (labelled own_lit frames: sky_v <= 180, a deep blue
# moonlit sky), a sunset sky over dark smoke / ground or a sun transit with a dark surround does (blind photo set 14:
# Kuaizhou-11 Y8 sunrise, sun just below the rocket, sky_v 202; Starlink 12 sun transit). Round 20
OWN_LIT_SKY_MAX = 190.0
# sky only: a rocket's exhaust trails DOWN the picture, also when the rocket is pitched over (a near-square box, no
# usable axis), and in such a box the clipped flame may start a little below it. A clipped region of at most
# ATTACH_ELONG_MAX box areas whose centre lies below the box (centre at least PLUME_DOWN half box lengths lower than
# the box centre, outside the box) and that touches the box or the strip PLUME_GAP half box lengths below it is the
# object's own flame. (Development set 6, 2026-12-16: 36 false "sun" frames on the own flame of pitched rockets --
# Delta IV, Atlas V at dusk, Shuttle, Mengzhou -- 36 -> 14, no labelled backlight lost on any development set.)
# The sun right behind the object (centre inside or beside the box) is never masked.
PLUME_DOWN = 0.4
PLUME_GAP = 1.0
# only for a box that is not clearly upright (long side < PLUME_ASPECT x short side): an upright rocket has its axis
# rule above; below it a sun disc the rocket has just climbed past must stay (Starlink sun transit)
PLUME_ASPECT = 3.0
# sky only, a rocket lying nearly flat (box at least SIDE_FLAME_WIDE x as wide as tall): its flame sits beside one end of
# the box, at about the same height. A clipped region of at most ATTACH_ELONG_MAX box areas whose centre lies beyond
# either end along the box's long side (same band as the tail rule) is its own flame. (2026-12-17, Progress 83: 5 false
# "sun" frames on the flame of a near-horizontal Soyuz, plus 1 on Delta II; no labelled backlight lost on any
# development set.) The sun behind the body (centre inside the box or above / below it) is still never masked.
SIDE_FLAME_WIDE = 1.3
_TOPHAT_K = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
# blue minus red of the picture's top third above which the sky is deep blue = the camera looks away from the sun
# (glowing skies toward the sun are whitish or warm: blind labels median -21, front-lit normal videos +32 .. +54)
SKY_BLUE_MAX = 20.0
RAMP_SCALE = 2.0         # rule ramps: half-width x this around each threshold (0.5 stays exactly on the threshold)
# Sky-only operation (client 2026-12-12: the product starts the judge only once the rocket is in the sky -- the picture
# has no ground, towers or water). The rules for scenes with ground are then off and their measurements skipped:
# water glint, a dark foreground under a glowing sky (glow, skyglow), a dark scene with a light in it (night), the
# ragged glare of a low sun over the horizon (sun_glare). On sky-only frames they added false alarms, no hits.
# SKY_ONLY = False restores them for footage with ground in view.
SKY_ONLY = True
GROUND_RULES = ("sun_glare", "glow", "skyglow", "night", "glint")
# A dark body against a deep-blue / blue-violet twilight sky (sun below the horizon, rule subject_twi): client
# 2026-12-21 (君琪, on Gaofen-3 02 dawn, PIESAT dusk) -- this is low light / under-exposure, NOT backlight; it is
# reported as 主体偏暗 (.dark) only. True restores the 2026-12-17 reading (round 9: twilight silhouette = backlight).
TWILIGHT_BACKLIGHT = False
SUBJ_PX = 128.0          # the object is analysed with its long side at about this many pixels (quality measures)
# channel order of the pictures passed in: OpenCV order BGR by default; the client's product passes RGB (2026-12-14) --
# set INPUT_RGB = True there, or pass rgb=True per call. Colour matters (deep blue sky, warm / cool object, warm halo):
# read the wrong way round, red and blue swap. Only the small analysis pictures are swapped, never the full frame.
INPUT_RGB = False
# fast mode (width < THUMB_W): objects shorter than this at that width are analysed at full width
SMALL_OBJECT_PX = 24


LEVELS = [(0.2, 0, "顺光/正常"), (0.5, 1, "轻微逆光/侧逆光"), (0.9, 2, "逆光"), (9.9, 3, "强逆光")]

# ---- negative list (负面清单): pictures that are not judged at all; the result says so (judged False, skip = reason)
# and is_backlit / backlight_score return None. Client 2026-12-14: no box or a too small box -> not judged; further
# entries are agreed with the client before they are added.
#   no_box     no object box (the judge needs to know where the object is)
#   box_small  box long side < min_box_frac x the picture's short side (the height of a landscape picture).
#              Default MIN_BOX_FRAC = 15 %, the client's choice (2026-12-14, from a sheet of example frames 2-30 %:
#              the rockets in their real footage are all larger). Every entry point takes min_box_frac= to change it
#              per call (0 = judge all). Labelled sky frames, box on the body (1168, AI labellers): the yes/no matched
#              the labels on 79 % of the frames below 5 %, 85-87 % in every size band above.
MIN_BOX_FRAC = 0.15
SKIP_ZH = {"no_box": "无目标框，未检测", "box_small": "目标框过小，未检测"}


# confidence (把握度, client 2026-12-18: give a confidence besides the severity so the business layer can set its own
# cut-off): the strongest rule's confidence mapped to the share of AI labellers (not humans) who call such a frame
# backlit (light >= 1, slight or more). Monotone fit, 2026-12-23 (after the learned light level): 5,463 sky frames, every
# frame judged by a model that never saw its launch. The yes/no threshold (confidence 0.5) sits at about 0.52. Unlike
# score, it does not grow with severity: a sure but mild backlight and a blinding one both read high.
CONF_CAL = ((0.0, 0.1, 0.25, 0.4, 0.5, 0.65, 0.77, 0.9, 1.0), (0.06, 0.30, 0.46, 0.50, 0.52, 0.63, 0.70, 0.86, 0.94))


# learned veto (2026-12-18): when the rules call a frame backlit, a gradient-boosting model on the same measurements
# (trained on the development sets' AI labels, not humans: probability that labellers see backlight) vetoes the verdict
# when it finds backlight very unlikely (p < VETO_T). Tested blind twice before use (frozen before any look): test_web9
# clear not backlit 7 -> 6, dim not backlit 15 -> 12; test_web10 12 -> 10, 7 -> 5; clear backlit 20 / 22 both with and
# without it. Plain numpy trees (backlight_veto.npz, exported from scikit-learn; outputs/backlight/round15), no extra
# dependency, ~0.1 ms, only run when the rules say backlit. A vetoed frame is shown at most VETO_CAP ("slight").
# OFF by default: the labellers it learned from call a dark body in a blue or violet sky "no light" (dim, light 0),
# while the client counts it as backlight (2026-12-10: in a blue sky the body shows the light; demo Qianfan 01: 15
# frames would be vetoed) and the user counts a dark body in a violet dawn sky as slight backlight (LSAR-01B). Turn it on
# (USE_VETO = True) only if the labellers' stricter reading is wanted. Development sets (in-sample): dim not backlit
# 126 -> 101, clear not backlit 53 -> 46, strong unchanged.
USE_VETO = False
VETO_CAP = 0.3
VETO_FILE = Path(__file__).with_name("backlight_veto.npz")
_VETO = None


def _veto_model():
    global _VETO
    if _VETO is None:
        fn = VETO_FILE if VETO_FILE.exists() else Path(__file__).resolve().parents[1] / "rocketrt" / VETO_FILE.name
        if not fn.exists():                                # a copy of this module outside the package (replays)
            import importlib.util
            fn = Path(importlib.util.find_spec("rocketrt").origin).parent / VETO_FILE.name
        z = np.load(fn)
        _VETO = {k: z[k] for k in z.files}
        _VETO["names"] = [str(n) for n in _VETO["names"]]
        _VETO["rows"] = np.arange(_VETO["feat"].shape[0])
    return _VETO


def veto_prob(f):
    """0..1: the learned model's probability that labellers would call a frame with measurements f backlit"""
    V = _veto_model()
    x = np.array([f.get(n, np.nan) if f.get(n) is not None else np.nan for n in V["names"]], np.float64)
    r, idx = V["rows"], np.zeros(len(V["rows"]), np.int64)
    for _ in range(V["feat"].shape[1].bit_length()):
        xv = x[V["feat"][r, idx]]
        go_left = np.where(np.isnan(xv), V["mleft"][r, idx] == 1, xv <= V["thr"][r, idx])
        idx = np.where(V["leaf"][r, idx] == 1, idx, np.where(go_left, V["left"][r, idx], V["right"][r, idx]))
    return float(1.0 / (1.0 + np.exp(-(float(V["base"]) + V["val"][r, idx].sum()))))


# learned light level (round 24, 2026-12-23): is there a light behind the rocket at all? The rules measure "darker than a
# bright sky" / "washed out"; under a bright overcast or in front of sunlit clouds a normally lit body meets them too
# (33 launches picked for cloud, outputs/backlight/blind16: 25 of 194 clearly not backlit frames called backlit). A small
# model on the same measurements and on the body network's view of the rocket (rocketrt/bodynet.py, the network the
# imaging and cloud scores run anyway) predicts the level AI labellers gave (mean of their 0-3, capped at 2; not humans;
# a slight light with a body nobody calls dark counts as 0). It corrects the rules' confidence:
#   level below 0.5 -> not backlit whatever the rules say (LIGHT_CAP), level from 1.0 on -> backlit even if no rule fires
#   (LIGHT_FLOOR), in between the rules decide; a dark body in a blue daytime sky (rule subject_dark, sky at least
#   BLUE_SIL bluer than red and that bright) is never vetoed: client 2026-12-10, in a blue sky the body shows the light.
# 10 folds by launch, 5,463 sky frames: strong 109 -> 111 of 114, clear not backlit 85 -> 15 of 2,664, dark without a light
# source 159 -> 79 of 1,655. Needs backlight_light.npz and body_mnv3s.onnx next to this file; without them the rules decide
# alone. USE_LIGHT = False: rules only (about 4 ms less per picture when nothing else runs the body network).
USE_LIGHT = True
LIGHT_CAP = ((0.1, 0.3, 0.5, 0.9), (0.0, 0.15, 0.5, 1.0))
LIGHT_FLOOR = ((0.5, 1.0, 1.5), (0.0, 0.5, 1.0))
BLUE_SIL = (20.0, 130.0)
# a visible sun disc (round 27, 2026-12-23): a round clipped spot with a halo that falls off evenly all around, within SUN_DISC_NEAR
# body lengths of the rocket and not in the flame's direction, is a light behind the rocket however well the body is still seen.
# The learned level had been trained on sky-only frames and vetoed such wide shots (Ceres-1 Y10, ZQ-2E Y7: ground in the
# picture, crisp body). A flame, a logo or a sunlit cloud is not round, has no even halo or lies behind the tail.
SUN_DISC_MIN, SUN_DISC_NEAR, SUN_DISC_CONF = 0.018, 2.5, 0.75      # diameter / picture width; body lengths; confidence it gives
LIGHT_FILE = Path(__file__).with_name("backlight_light.npz")
_LIGHT = None


def _light_model():
    """the learned light level's arrays, or False when a file is missing (rules only)"""
    global _LIGHT
    if _LIGHT is None:
        try:
            from rocketrt import bodynet as bn             # also for a copy of this module outside the package (replays)
            fn = LIGHT_FILE if LIGHT_FILE.exists() else Path(bn.__file__).with_name(LIGHT_FILE.name)
            z = np.load(fn)
            if not bn.ONNX.exists():
                raise FileNotFoundError(bn.ONNX)
        except (ImportError, OSError) as e:
            import warnings
            warnings.warn(f"backlight: learned light level off ({e}), rules only")
            _LIGHT = False
            return _LIGHT
        M = {k: z[k] for k in z.files}
        n = [str(x) for x in M["names"]]
        M["names"] = [x for x in n if not x.startswith(("cue_", "net_"))]
        M["cues"] = [x[4:] for x in n if x.startswith("cue_")]
        M["outs"] = [x[4:] for x in n if x.startswith("net_")]
        M["rows"], M["body_net"] = np.arange(M["feat"].shape[0]), bn.body_net
        _LIGHT = M
    return _LIGHT


def light_level(f, lg, c, net):
    """0..2: the light behind the rocket (0 none, 1 slight, 2 clear) from the measurements f, the quality factors lg, the
    rule scores c and the body network's outputs net"""
    M = _light_model()
    x = [lg.get(n[3:], np.nan) if n.startswith("lg_") else f.get(n, np.nan) for n in M["names"]]
    x += [c.get(n, 0.0) for n in M["cues"]] + [net[n] for n in M["outs"]]
    x = np.array([np.nan if v is None else v for v in x], np.float64)
    r, i = M["rows"], np.zeros(len(M["rows"]), np.int64)
    for _ in range(int(M["depth"])):
        v = x[M["feat"][r, i]]
        left = np.where(np.isnan(v), M["mleft"][r, i] == 1, v <= M["thr"][r, i])
        i = np.where(M["leaf"][r, i] == 1, i, np.where(left, M["left"][r, i], M["right"][r, i]))
    tree = float(M["base"]) + float(M["val"][r, i].sum())
    return float(min(2.0, max(0.0, 0.5 * (tree + float(M["lin_w"] @ net["emb"]) + float(M["lin_b"])))))


def sun_disc(img, box):
    """(x, y, diameter) in pixels of a sun disc near the object, or None (either channel order)"""
    W = 480
    k = W / img.shape[1]
    s = _thumb(img, W)
    H = s.shape[0]
    n, _, st, ct = cv2.connectedComponentsWithStats((s.min(axis=2) >= 246).astype(np.uint8), connectivity=8)
    if n < 2:
        return None
    grey = None
    b = [float(v) * k for v in box]
    bw, bh = b[2] - b[0], b[3] - b[1]
    L = max(bw, bh)
    for i in range(1, n):
        x, y, w, h, a = (int(v) for v in st[i])
        r = float(np.sqrt(a / np.pi))
        if 2 * r < SUN_DISC_MIN * W or a > 0.12 * W * H:
            continue
        edge = x <= 1 or y <= 1 or x + w >= W - 1
        if min(a / (np.pi / 4 * w * h), 1.2) * min(w, h) / max(w, h) < (0.62 if edge else 0.72):
            continue
        cx, cy = ct[i]
        dx, dy = max(b[0] - cx, 0.0, cx - b[2]), max(b[1] - cy, 0.0, cy - b[3])
        if np.hypot(dx, dy) > SUN_DISC_NEAR * L:
            continue
        if grey is None:
            grey = s.astype(np.float32).mean(axis=2)
        q = 4.2 * r
        yy, xx = np.mgrid[max(0, int(cy - q)):min(H, int(cy + q) + 1), max(0, int(cx - q)):min(W, int(cx + q) + 1)]
        d, P = np.hypot(xx - cx, yy - cy) / r, grey[yy, xx]
        sec = np.floor((np.arctan2(yy - cy, xx - cx) + np.pi) / (np.pi / 4)).astype(int) % 8
        ring = [[np.median(P[m]) for m in ((d >= lo) & (d < hi) & (sec == j) for j in range(8)) if m.sum() >= 2]
                for lo, hi in ((1.35, 1.9), (2.4, 3.2), (3.4, 4.2))]
        if min(len(v) for v in ring) < 4:
            continue
        f = [float(np.median(v)) for v in ring]
        if f[0] < 200 or f[0] - f[1] < 4 or f[1] - f[2] < 1 or np.std(ring[0]) > 16:
            continue
        if bh >= bw:                                    # in the flame's direction: only a very sharp round spot in a dark sky
            tail = cy > b[3] - 0.1 * L and abs(cx - (b[0] + b[2]) / 2) < 0.6 * L + 0.5 * (cy - b[3])
        else:
            tail = dx > 0 and dy < 0.35 * L
        if tail and (f[0] - f[1] < 40 or np.std(ring[0]) > 13 or dx < 0.25 * bw):
            continue
        return cx / k, cy / k, 2 * r / k
    return None


def confidence_of(conf):
    """0..1: share of labellers who would call a frame with this rule confidence backlit (CONF_CAL)"""
    return None if conf is None else float(np.interp(conf, CONF_CAL[0], CONF_CAL[1]))


def level_of(score):
    """Graded backlight: 0 normal (< 0.2), 1 slight / side backlight (0.2-0.5), 2 backlit (0.5-0.9), 3 strongly backlit
    (>= 0.9). Levels 2-3 are what is_backlit() reports as True."""
    for hi, lv, name in LEVELS:
        if score < hi:
            return lv, name
    return 3, LEVELS[-1][2]


@dataclass
class Backlight:
    score: float                 # 0..1 backlight degree (逆光程度): >= 0.5 backlit; above 0.5 graded by severity;
                                 # None when not judged (negative list, see judged / skip)
    cue: str                     # strongest rule (None when not judged)
    cues: dict = field(default_factory=dict)
    feats: dict = field(default_factory=dict)
    conf: float = 0.0            # confidence of the strongest rule (the yes/no: >= 0.5)
    quality: float = None        # 0..1 how well the object's shape and detail can be seen (None without a box)
    issue: str = None            # main reason of a poor shot (ISSUES_ZH key), None when quality >= 0.6
    qfactors: dict = field(default_factory=dict)
    quality_measured: float = None   # quality from the measures alone (QUALITY), before the crop network's correction
    crop_term: float = None          # the crop network's correction (labels' 0..10 scale), None when not run
    dark: float = None               # 0..1 the object imaged darker than its surroundings (>= 0.5: 主体偏暗), any cause
    light: float = None              # learned light level behind the object, 0 none .. 2 clear (None: rules only)
    sun: tuple = None                # (x, y, diameter) of a visible sun disc near the object, when it decided
    net: dict = field(default=None, repr=False)      # body network outputs (rocketrt.bodynet), when it was run
    veto: float = None               # learned veto probability (USE_VETO; None when not run); < VETO_T: vetoed
    judged: bool = True              # False: on the negative list, nothing was judged
    skip: str = None                 # why not judged: SKIP_ZH key ("no_box", "box_small")

    @property
    def dark_zh(self):
        return "主体偏暗" if self.dark is not None and self.dark >= 0.5 else ""

    @property
    def skip_zh(self):
        return SKIP_ZH.get(self.skip, "") if self.skip else ""

    @property
    def backlit(self):
        """True / False, None when not judged"""
        return None if not self.judged else self.score >= 0.5

    @property
    def issue_zh(self):
        return ISSUES_ZH.get(self.issue, "") if self.issue else ""

    @property
    def level(self):
        return None if not self.judged else level_of(self.score)[0]

    @property
    def level_name(self):
        return self.skip_zh if not self.judged else level_of(self.score)[1]

    @property
    def clarity(self):
        """0..1 how distinct and large the object is (None without an object box): low = hazy, washed out or tiny."""
        c = self.feats.get("clarity", np.nan)
        return None if c != c else float(c)

    def is_backlit(self, thr=0.5):
        return None if not self.judged else self.score >= thr

    @property
    def confidence(self):
        """0..1 把握度: share of labellers who would call this frame backlit (CONF_CAL); None when not judged"""
        return None if not self.judged else confidence_of(self.conf)

    def backlight_verdict(self):
        """the backlight judgement alone (逆光判别), see BacklightVerdict"""
        if not self.judged:
            return BacklightVerdict(judged=False, skip=self.skip)
        return _bl_verdict(self.score, self.score >= 0.5, self.cue, self.dark, confidence=self.confidence)

    def quality_verdict(self):
        """the picture-quality judgement alone (画质判别), see QualityVerdict"""
        if not self.judged:
            return QualityVerdict(judged=False, skip=self.skip)
        return _q_verdict(self.quality, self.issue, self.qfactors)


# ---- two separate judgements (user 2026-12-16: keep the quality score and the best-shot pick, but give backlight and
# quality as two separate outputs and displays). Both come from one measurement of the picture; judge() returns both,
# judge_backlight() / judge_quality() one of them (same cost: the backlight rules use the subject measures too).
@dataclass
class BacklightVerdict:
    """逆光判别: is there a strong light behind the object, how strong, which kind. dark is the lighting flag 主体偏暗
    (the object imaged darker than its surroundings, any cause: backlight, overcast, dark paint); it is not backlight."""
    judged: bool                 # False: negative list (no box / box too small), nothing judged
    skip: str = None             # SKIP_ZH key when not judged
    backlit: bool = None         # the yes/no (score >= 0.5; with ChannelJudge: the smoothed state with hysteresis)
    score: float = None          # 0..1 backlight degree, >= 0.5 backlit, >= 0.9 strongly backlit
    level: int = None            # 0 normal, 1 slight / side, 2 backlit, 3 strongly backlit
    level_name: str = ""
    type: str = None             # strongest rule (RULES key) from level 1 on, else None
    type_zh: str = ""
    dark: float = None           # 0..1, >= 0.5: 主体偏暗
    confidence: float = None     # 0..1 把握度: share of labellers who would call it backlit (CONF_CAL; smoothed in
                                 # ChannelJudge). score says how strong, confidence how sure

    @property
    def dark_flag(self):
        return None if not self.judged or self.dark is None else self.dark >= 0.5

    @property
    def dark_zh(self):
        return "主体偏暗" if self.dark_flag else ""

    @property
    def skip_zh(self):
        return SKIP_ZH.get(self.skip, "") if self.skip else ""


@dataclass
class QualityVerdict:
    """画质判别: how well the object's shape and detail can be seen (size, contrast, outline, blur, detail, glare...)."""
    judged: bool
    skip: str = None
    quality: float = None        # 0..1 (rank_shots / BestShot order by it)
    score: float = None          # the same on 0..10
    issue: str = None            # main reason of a poor shot (ISSUES_ZH key) when quality < 0.6
    issue_zh: str = ""
    factors: dict = field(default_factory=dict)

    @property
    def skip_zh(self):
        return SKIP_ZH.get(self.skip, "") if self.skip else ""


def _bl_verdict(score, on, cue, dark, lv=None, confidence=None):
    if lv is None:
        lv = level_of(score)[0]
        lv = max(2, lv) if on else min(1, lv)        # the level agrees with the yes/no (smoothed state)
    typ = cue if lv >= 1 else None
    return BacklightVerdict(judged=True, backlit=bool(on), score=float(score), level=lv, level_name=LEVELS[lv][2],
                            type=typ, type_zh=TYPES_ZH.get(typ, "") if typ else "", dark=dark, confidence=confidence)


def _q_verdict(q, issue, factors):
    if q is None:
        return QualityVerdict(judged=True)
    return QualityVerdict(judged=True, quality=float(q), score=round(10.0 * q, 1), issue=issue,
                          issue_zh=ISSUES_ZH.get(issue, "") if issue else "", factors=dict(factors or {}))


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


def _pyramid(img, width=None):
    """[full, 1/2, 1/4, ...] exact halvings down to < 2x width, and the analysis thumbnail (width wide)."""
    width = width or THUMB_W
    levels = [img]
    h, w = img.shape[:2]
    while w >= 2 * width:                # exact halving: bilinear at 1/2 is a 2x2 box average, ~10x cheaper than AREA
        img = cv2.resize(img, (w // 2, h // 2), interpolation=cv2.INTER_LINEAR)
        levels.append(img)
        h, w = img.shape[:2]
    if w == width:
        return levels, img
    return levels, cv2.resize(img, (width, max(8, round(h * width / w))), interpolation=cv2.INTER_AREA)


def _thumb(img, width=None):
    return _pyramid(img, width)[1]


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


def _subject(levels, box, rgb=False):
    """The object itself, analysed at a fixed scale (its long side ~ SUBJ_PX pixels, from the pyramid level just above
    that): its level against the background around it, the detail inside it, the sharpness of its outline, its size.
    Background = the box surroundings (0.6 object lengths) without clipped light and its glow; object = pixels in the
    box that differ in colour from that background."""
    full = levels[0]
    H0, W0 = full.shape[:2]
    x0, y0, x1, y1 = (float(v) for v in box)
    L = max(4.0, x1 - x0, y1 - y0)
    s = min(1.0, SUBJ_PX / L)
    k = 0
    while k + 1 < len(levels) and levels[k + 1].shape[1] / W0 >= s:
        k += 1
    src = levels[k]
    ls = src.shape[1] / W0
    m = 0.6 * L
    X0, Y0 = int(max(0, (x0 - m) * ls)), int(max(0, (y0 - m) * ls))
    X1, Y1 = int(min(src.shape[1], (x1 + m) * ls + 1)), int(min(src.shape[0], (y1 + m) * ls + 1))
    cw = src[Y0:Y1, X0:X1]
    if rgb:
        cw = cv2.cvtColor(cw, cv2.COLOR_RGB2BGR)
    f = {"q_len": L / W0, "q_width": min(x1 - x0, y1 - y0) * 1920.0 / W0}
    if cw.shape[0] < 4 or cw.shape[1] < 4:
        return f
    r = s / ls
    if r < 0.999:
        cw = cv2.resize(cw, (max(4, round(cw.shape[1] * r)), max(4, round(cw.shape[0] * r))), interpolation=cv2.INTER_AREA)
    H, W = cw.shape[:2]
    sx, sy = W / max(1, X1 - X0), H / max(1, Y1 - Y0)
    bx0, by0 = max(0, int((x0 * ls - X0) * sx)), max(0, int((y0 * ls - Y0) * sy))
    bx1, by1 = min(W, int(np.ceil((x1 * ls - X0) * sx))), min(H, int(np.ceil((y1 * ls - Y0) * sy)))
    if bx1 - bx0 < 1 or by1 - by0 < 1:
        return f
    inb = np.zeros((H, W), np.uint8)
    inb[by0:by1, bx0:bx1] = 1
    kk = max(3, int(0.06 * max(by1 - by0, bx1 - bx0)) | 1)
    near = cv2.dilate(inb, np.ones((kk, kk), np.uint8))
    Y = cv2.cvtColor(cw, cv2.COLOR_BGR2GRAY)
    light = cv2.dilate((Y >= 235).view(np.uint8), np.ones((5, 5), np.uint8))
    ring = (near == 0) & (light == 0)
    if np.count_nonzero(ring) < 20:
        ring = near == 0
    if np.count_nonzero(ring) < 10:
        return f
    idx = np.flatnonzero(ring)
    idx = idx[:: max(1, len(idx) // 3000)]                         # a sample of the background is enough
    cw2 = cw.reshape(-1, 3)
    bgc = np.array([_q(cw2[idx, c], 0.5) for c in range(3)], np.float32)
    Yb = _q(Y.ravel()[idx], 0.5)
    Yf = Y.astype(np.float32)
    mag = cv2.magnitude(cv2.Sobel(Yf, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(Yf, cv2.CV_32F, 0, 1, ksize=3))
    f["q_ring_grad"] = float(mag.ravel()[idx].mean())               # texture / contrast of the surroundings
    # contrast-normalised edge sharpness: gradient / (8 x local 7x7 range) is ~1/w for an edge blurred over w pixels
    # (0.5 for a hard step) whatever the edge's contrast; upper percentile over the pixels with real local contrast in
    # the box (+15 %). q_sharp below divides by the object-vs-background step and reads a crisp low-contrast body as
    # blurred; q_crisp follows the labellers' blur marks twice as closely (demo labels 2026-12-13: Spearman -0.57 vs
    # -0.27). Not solved by it: a bright plume edge inside the box still reads as crisp (client's Delta II example).
    mg = int(0.15 * max(bx1 - bx0, by1 - by0))
    sl = (slice(max(0, by0 - mg), min(H, by1 + mg)), slice(max(0, bx0 - mg), min(W, bx1 + mg)))
    Ys = Yf[sl]
    if Ys.shape[0] >= 3 and Ys.shape[1] >= 3:
        k7 = np.ones((7, 7), np.uint8)
        rng = cv2.dilate(Ys, k7) - cv2.erode(Ys, k7)
        e = rng >= 12.0
        if np.count_nonzero(e) >= 8:
            f["q_crisp"] = _q(mag[sl][e] / (8.0 * rng[e]), 0.9)
    # object pixels: in the box, colour unlike the background, not clipped light (only the box is searched)
    dd = cw[by0:by1, bx0:bx1].astype(np.float32) - bgc
    o = ((dd * dd).sum(axis=2) > 625.0) & (light[by0:by1, bx0:bx1] == 0)
    if np.count_nonzero(o) >= 6:
        yb_, mb_ = Yf[by0:by1, bx0:bx1], mag[by0:by1, bx0:bx1]
        yo = yb_[o]
        med = _q(yo, 0.5)
        f["q_abs"] = med / 255.0                                   # level of the object (dark = murky)
        f["q_rel"] = med / max(Yb, 8.0)                            # against its background (< 1 = darker)
        f["q_rms"] = float(yo.std()) / max(float(yo.mean()), 10.0)  # its own tonal spread (washed out = flat)
        # inside the outline (outside the box counts as background: pad with zeros before eroding)
        oi = cv2.erode(o.view(np.uint8), np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
        f["q_tex"] = float(mb_[oi].mean()) if np.count_nonzero(oi) >= 4 else 0.0   # detail inside the outline
        edge = o & ~oi
        if edge.any():                                             # outline steepness for its step: blur / softness
            f["q_sharp"] = _q(mb_[edge], 0.9) / max(abs(med - Yb), 8.0)
    return f



# 2026-12-19 (photo_set1 blind test): a low sun right beside a large box (landing first stage in close-up) was taken
# for the object's own flame because it sat in the lower half of the box, the flame side. The exhaust is under the
# body or a streak along its axis, from the bottom edge down; a compact, round clipped blob beside the box (centroid
# outside its width and inside its height: next to the body, not below it) that lies wholly inside the picture (a
# plume runs out of the frame) is a light source. SUN_FILL: share of its bounding box it fills; SUN_ELONG: long /
# short axis at most; SUN_BELOW: how far (box heights) it may reach under the box bottom; SUN_EDGE: margin (picture
# widths) to the picture edge inside black bars. Development data: no labelled frame changed (round 18, README 2.4.23).
SUN_FILL, SUN_ELONG, SUN_BELOW, SUN_EDGE = 0.5, 2.0, 0.1, 0.04


def _beside(stl, d, c, bw, bh):
    """blob centroid outside the box's width and inside its height, and the blob not reaching more than SUN_BELOW box
    heights under the box bottom (the exhaust zone)"""
    return abs(d[0]) > bw / 2 and abs(d[1]) <= bh / 2 and stl[1] + stl[3] <= c[1] + bh / 2 + SUN_BELOW * bh


def _active(g, dark=30):
    """picture area inside black letterbox / pillarbox bars: (x0, y0, x1, y1), end exclusive"""
    rows, cols = g.max(axis=1), g.max(axis=0)
    y0, y1, x0, x1 = 0, len(rows), 0, len(cols)
    while y0 < y1 - 1 and rows[y0] < dark:
        y0 += 1
    while y1 - 1 > y0 and rows[y1 - 1] < dark:
        y1 -= 1
    while x0 < x1 - 1 and cols[x0] < dark:
        x0 += 1
    while x1 - 1 > x0 and cols[x1 - 1] < dark:
        x1 -= 1
    return x0, y0, x1, y1


def _compact(lab, st, l, act):
    """clipped region l is a compact round blob (sun disc) lying wholly inside the picture area act"""
    x, y, bw, bh = st[l, :4]
    a = st[l, cv2.CC_STAT_AREA]
    if a < 12 or a < SUN_FILL * bw * bh:
        return False
    e = SUN_EDGE * lab.shape[1]                    # soft picture edges (old video, vignetting) count as the edge
    if x <= act[0] + e or y <= act[1] + e or x + bw >= act[2] - e or y + bh >= act[3] - e:
        return False                               # runs out of the picture: an exhaust plume, not a disc in the sky
    mo = cv2.moments((lab[y:y + bh, x:x + bw] == l).view(np.uint8), binaryImage=True)
    c20, c02, c11 = mo["mu20"], mo["mu02"], mo["mu11"]
    r = np.sqrt(((c20 - c02) / 2) ** 2 + c11 ** 2)
    lo, hi = (c20 + c02) / 2 - r, (c20 + c02) / 2 + r
    return hi <= SUN_ELONG ** 2 * max(lo, 1e-6)


def measure(img_bgr, targets=None, attached="auto", width=None, rgb=None):
    """All features the rules use (plus a few object-centred ones for inspection). targets: Target list, Det list
    or None. attached="auto": with plain boxes (no "attached" region given), clipped regions touching the object box
    and streak-shaped are taken as the object's own light (a rocket's exhaust); see ATTACH_*."""
    if targets and not isinstance(targets[0], Target):
        targets = targets_from_dets(targets)
    targets = targets or []
    h0, w0 = img_bgr.shape[:2]
    levels, small = _pyramid(img_bgr, width)
    rgb = INPUT_RGB if rgb is None else rgb
    if rgb:                                    # RGB input: swap on the small picture only (cheap)
        small = cv2.cvtColor(small, cv2.COLOR_RGB2BGR)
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
    tbgr = cv2.mean(small[: H // 3])
    f["top_blue"] = tbgr[0] - tbgr[2]          # blue minus red of the top third: a deep blue sky faces away from the sun
    if not SKY_ONLY:                           # measurements of the ground rules (see SKY_ONLY)
        # smooth bright area (veiling glow): large-scale blur on a 1/8 image, gradient inside its brightest 10 %
        tiny = cv2.resize(gf, (max(4, W // 8), max(4, H // 8)), interpolation=cv2.INTER_AREA)
        tb = cv2.GaussianBlur(tiny, (0, 0), sigmaX=W / 96)
        bl = cv2.resize(tb, (W, H), interpolation=cv2.INTER_LINEAR)
        gm = (bl >= np.percentile(tb, 90) - 1e-3).view(np.uint8)
        f["glare_smooth"] = cv2.mean(mag, mask=gm)[0] / (f["contrast"] + 1e-6)
        f["bright"] = np.count_nonzero(g > max(180.0, f["p75"])) / n
        f["top_bottom"] = cv2.mean(g[: H // 3])[0] - cv2.mean(g[2 * H // 3:])[0]
        # share of the picture that is bright daylight-blue sky (a night or dark scene has none)
        s2 = small[::2, ::2]                                   # every 2nd pixel is plenty for a share of the picture
        f["day_sky"] = float(np.count_nonzero((s2[..., 0] >= s2[..., 2].astype(np.int16) + 25) & (hsv[::2, ::2, 2] >= 110))
                             / max(1, s2.shape[0] * s2.shape[1]))
        kt = 7 if W == 480 else max(3, int(round(7 * W / 480.0)) | 1)  # speck size scales with the analysis width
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
    f["own_tail"] = 0.0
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
                if SKY_ONLY and max(x1 - x0, y1 - y0) < PLUME_ASPECT * min(x1 - x0, y1 - y0):
                    cv2.rectangle(near, (int(max(0, x0 - m)), int(max(0, y1))),
                                  (int(min(W - 1, x1 + m)), int(min(H - 1, y1 + PLUME_GAP * max(x1 - x0, y1 - y0) / 2))),
                                  1, -1)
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
                axes.append((c, u, max(bw, bh) / 2, max(2.0, min(bw, bh) / 2), max(1.0, bw * bh), bw, bh))
            own_tail = 0
            act = _active(g)
            for l in touch[touch > 0]:
                a = st0[l, cv2.CC_STAT_AREA]
                tail_side = False
                sunlike = _compact(lab0, st0, l, act)
                for c, u, hl, hw, ab, bw_, bh_ in axes:
                    # day and night: the object's own flame is never backlight (client 2026-12-11: no shot is backlit
                    # at ignition; earlier this was daylight-only)
                    d = cen0[l] - c
                    if u is not None and a <= ATTACH_TAIL_MAX * ab:
                        along, across = float(d @ u), abs(float(d[0] * u[1] - d[1] * u[0]))
                        tail_side |= (along >= 0.8 * hl and across <= max(3.0 * hw, 0.6 * hl)
                                      and not (sunlike and _beside(st0[l], d, c, bw_, bh_)))   # round blob beside the body: sun
                    if SKY_ONLY and a <= ATTACH_ELONG_MAX * ab and max(bw_, bh_) < PLUME_ASPECT * min(bw_, bh_):
                        tail_side |= (d[1] >= PLUME_DOWN * hl
                                      and not (abs(d[0]) <= bw_ / 2 and abs(d[1]) <= bh_ / 2)
                                      and not (sunlike and _beside(st0[l], d, c, bw_, bh_)))
                    if SKY_ONLY and u is None and bw_ >= SIDE_FLAME_WIDE * bh_ and a <= ATTACH_ELONG_MAX * ab:
                        tail_side |= abs(float(d[0])) >= 0.8 * hl and abs(float(d[1])) <= max(3.0 * hw, 0.6 * hl)
                if tail_side:
                    own_tail += a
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
            f["own_tail"] = own_tail / n
            cc_bg = (n0, lab0, st0, cen0, touch)
            if len(touch):
                lut = np.zeros(n0, np.uint8)
                lut[touch] = 1
                obj |= lut[lab0]
                f["has_attached"] = 1.0
    bg = obj == 0
    nbg = np.count_nonzero(bg)
    f["bg_sat"] = (np.count_nonzero((g >= 235) & bg) / nbg) if nbg else np.count_nonzero(g >= 235) / n
    # ---- veiling glare (sky-only shots; client 2026-12-12: a large strong light source and lens flare are poor shots):
    # share of the sky that is near-white and not bluish -- washed out by a strong light (sky-only batch of ratings:
    # separates the shots rated "strong glare / flare" with AUC 0.96; white cloud or smoke and a pale blue sky are
    # what plain near-white also counted)
    hs2, b2 = hsv[::2, ::2], bg[::2, ::2]
    # brightest part of the background (V, without the object and its own light): a real backlight has a bright sky
    # behind the object; a dull overcast sky does not (client 2026-12-14: a dark rocket in a grey overcast sky is not
    # backlight, it is a poor picture)
    bv = hs2[..., 2][b2]
    g2 = g[::2, ::2]
    by = g2[b2]
    if bv.size < 20:                 # (nearly) all background taken as the object's own light: a washed-out picture
        bv = hs2[..., 2].ravel()     # -> the whole picture (demo check 2026-12-15: Psyche #2 glare frames)
        by = g2.ravel()
    f["bg_v95"] = _q(bv.astype(np.float32), 0.95)
    # brightness, not the largest colour channel (V): a dull brown haze or a grey sky has a V well above its brightness
    # (development set 6: PSLV-C61 dawn haze, a sun-transit camera's brown sky, GSLV grey haze -- 21 false alarms)
    f["bg_y95"] = _q(by.astype(np.float32), 0.95)
    # a warm (not blue) glowing sky -- toward a low sun -- needs less brightness to count: up to WARM_BONUS grey levels
    # are added when blue minus red of the top third is -15 or lower (none at -5 and above)
    # In a clear blue sky the body itself shows the light (client 2026-12-10: "蓝天背景+舰体 ... 顺光+逆光就体现在舰体上，
    # 舰体是亮还是暗"): there the sky's V counts as before (a deep blue sky is dark in grey levels). From a grey / white
    # / brown sky only real brightness counts (client 2026-12-14: a dark rocket in a dull overcast sky is not backlit).
    blue = _ramp(f["top_blue"], BLUE_SKY_LO, BLUE_SKY_HI)
    f["bg_light"] = (f["bg_y95"] + (f["bg_v95"] - f["bg_y95"]) * blue
                     + WARM_BONUS * _ramp(-f["top_blue"], 5.0, 15.0))
    s2b = small[::2, ::2]
    # blue sky in the background (blue minus red >= 25) and how bright it is (75th percentile of its V): the reference
    # for the body when a sunlit white cloud stands behind it (see BLUE_REF_MIN)
    bsky = (s2b[..., 0].astype(np.int16) - s2b[..., 2] >= 25) & b2
    nbsky = np.count_nonzero(bsky)
    f["bg_blue"] = float(nbsky / max(1, np.count_nonzero(b2)))
    f["blue_v"] = _q(hs2[..., 2][bsky].astype(np.float32), 0.75) if nbsky >= 20 else np.nan
    # glare whitens / warms the sky; a pale blue sky is no glare
    notblue = s2b[..., 0].astype(np.int16) - s2b[..., 2] <= 10
    f["glare_white"] = float(np.count_nonzero((hs2[..., 2] >= 205) & (hs2[..., 1] <= 60) & notblue & b2)
                             / max(1, np.count_nonzero(b2)))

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
        if areas[j] > 0 and not SKY_ONLY:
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
    f["obj_warm"] = f["obj_npx"] = f["sky_ref"] = f["sky_rb"] = f["sky_sat"] = np.nan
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
            # colour of that sky: red minus blue (> 0 warm) and saturation (0 grey .. 1 pure colour)
            f["sky_rb"] = float(sky_bgr[2] - sky_bgr[0])
            f["sky_sat"] = float((sky_bgr.max() - sky_bgr.min()) / max(float(sky_bgr.max()), 1.0))
            # reference the body is compared with: the bright part of the surround -- but at most as bright as the
            # blue sky when a good part of the background is blue: a sunlit white cloud behind the body is brighter
            # than the sky without being a light source (2026-12-17, see BLUE_REF_MIN)
            f["sky_ref"] = f["sky_v"]
            if f["bg_blue"] >= BLUE_REF_MIN and f["blue_v"] == f["blue_v"]:
                f["sky_ref"] = min(f["sky_v"], f["blue_v"])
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
                f["obj_rel"] = _q(vb[o], 0.5) / max(f["sky_ref"], 1.0)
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
    if objs:
        f.update(_subject(levels, max(objs, key=lambda t: t.score).box, rgb))
    # a clearly lit object (much brighter than the bright part of its surround): front light, even in a dark
    # picture (a pad under floodlights at night)
    f["subj_lit"] = float(f.get("obj_rel", np.nan) >= 1.6)
    # the body against the sky around it (obj_rel) for the sun rules; 1.0 (neutral) when it cannot be measured
    orl = f.get("obj_rel", np.nan)
    f["body_rel"] = float(orl) if orl is not None and orl == orl else 1.0
    # a dark picture whose light is the object's own exhaust / fireball (clipped, beyond its tail): what glows around
    # the object is lit by that, not by the sky -- unless the sky right around the object is bright (OWN_LIT_SKY_MAX):
    # then the picture is dark elsewhere (smoke, ground, clouds) and the sky is daylight (round 20)
    sv = f.get("sky_v", np.nan)
    f["own_lit"] = float(f["own_tail"] > 0 and f["mean"] < ATTACH_TAIL_MIN_MEAN
                         and not (sv == sv and sv >= OWN_LIT_SKY_MAX))
    return f


#   (feature, ">=" or "<=", threshold, ramp half-width)    score 0.5 exactly at the threshold
# dict order = priority of the reported type when several rules are equally sure (most specific first)
# brightest background (V, 95th percentile, object and its own light excluded) a body-darker-than-sky or washed-out
# picture needs to count as backlit: client 2026-12-14 -- a dark rocket in a dull grey overcast sky "is not backlight"
# (a poor picture: quality, issue rel / dark). Rubric labels (639 sky frames, boxes >= 15 %, two AI labellers): among
# frames with a dark body this separates labelled backlight from merely dark with AUC 0.89.
BG_LIGHT = 180.0
# a warm glowing sky (sunrise / sunset haze; rubric labels: "golden / tan hazy glowing sky") counts from 150 on: of the
# labelled-slight frames the plain threshold dropped, this recovers 5 of 11 and none of the 75 labelled not backlit
WARM_BONUS = 30.0
BLUE_SKY_LO, BLUE_SKY_HI = 30.0, 50.0   # top_blue: from luminance (<= LO) to V (>= HI)
# the picture rubric's "subject dark" flag: object level / background level (q_rel) at or below DARK_REL -> 0.5 and up.
# Rubric labels: catches 70 % of the frames labelled dark (82 % of clearly dark), flags 8 % of the others.
DARK_REL = 0.86
# share of the background that is blue sky from which the body's reference is at most that blue sky's brightness
# (sky_ref): 2026-12-17, Soyuz-2.1b Ionosfera-M -- a lit grey body in front of a bright sunlit cumulus in a blue sky,
# 5 false "subject" frames -> 0; nothing else changed on any development set
BLUE_REF_MIN = 0.2
# twilight silhouette (subject_twi): body / sky at most TWI_REL; sky V (75th percentile around the box) between
# TWI_SKY_LO (darker = night, the flame is the only light) and TWI_SKY_HI (brighter = daytime blue sky)
TWI_REL, TWI_SKY_LO, TWI_SKY_HI = 0.6, 40.0, 150.0
# clipped share of the background for the sun rules: threshold 0.7 %, ramp half-width 0.002 (was 0.004: the ramp then
# reached below 0 %, so a few clipped pixels -- a sunlit cloud edge, flame specks at night -- already gave 0.25, the
# "slight" level). 2026-12-17: the yes/no cannot change (same threshold); of the frames this takes out of the slight
# level, AI labellers saw no light on 94 % (the base rate of the whole set) -- it was noise
SUN_SAT, SUN_SAT_HW = 0.007, 0.002
# grey / white sky (saturation of the sky around the box below GREY_SKY_SAT: overcast, snow, fog, white haze): the body
# must be clearly darker than the sky (obj_rel <= GREY_REL instead of 0.85) to count as backlit (subject_grey). A
# bright flat sky makes a lit grey or white body look a little darker than the sky without any light behind it
# (client 2026-12-14: a dark rocket in a grey overcast sky is not backlight). 2026-12-18, development sets (3,211 sky
# frames incl. test_web8): clear not backlit 69 -> 50 (snow fog, snowy overcast at Baikonur, white haze, overcast),
# strong 65/66 unchanged; coloured skies (sunrise / sunset glow, user 2026-12-17) keep 0.85
GREY_SKY_SAT, GREY_REL = 0.10, 0.80
# the sun rules need a body that is not clearly brighter than its surround (body_rel <= BODY_LIT_REL): a body lit up
# brighter than the sky around it faces the light, so a clipped spot elsewhere in the picture (a sunlit cloud edge, a
# glint, a small bright patch far from the rocket) is not behind it. 2026-12-18, development sets (3,211 sky frames):
# clear not backlit 50 -> 40 (Naro flight 3 pale haze 8, CRS-14, STS-114), strong and border unchanged. obj_rel (body
# pixels only), not q_rel: a bright flame inside the box would lift q_rel (Shenzhou-24 sunrise: q_rel 1.8, obj_rel 0.95)
BODY_LIT_REL = 1.2
# the same for the haze rule (washed-out picture): a body brighter than the hazy sky around it (body_rel above
# HAZE_LIT_REL) is lit from the front. 2026-12-18, development sets incl. test_web9 (3,734 sky frames): clear not
# backlit 44 -> 41 (Tianhui-2 01 pale pink haze 2, Starlink 2-4 overcast 1), nothing else changed
HAZE_LIT_REL = 1.1
# glare: the body darker than the sky right around it (q_rel). Round 19 (2026-12-19) tried 0.8 against over-exposed
# front-lit scenes (exposure x1.4 false alarms 8.7 -> 7.0 %, as recorded 58 -> 56); the blind test on test_web13 then
# lost a clearly backlit frame (Titan IV A-20 sun transit, q_rel 0.898) -> back to 0.9 (README 2.4.25).
GLARE_REL = 0.9
RULES = {
    "sun":   [("contrast", "<=", 40.0, 10.0), ("bg_sat", ">=", SUN_SAT, SUN_SAT_HW),  # soft picture + clipped light
              ("bg_blob_round", ">=", 0.2, 0.05),                              # that is a compact blob, not ragged clouds
              ("body_rel", "<=", BODY_LIT_REL, 0.05)],                         # body not lit up from the front
    "sun_glare": [("contrast", "<=", 40.0, 10.0), ("bg_sat", ">=", SUN_SAT, SUN_SAT_HW),  # or ragged glare of a low sun:
                  ("bg_halo_warm", ">=", 0.0, 0.015),                           # in a warm / white sky, not in blue sky
                  ("body_rel", "<=", BODY_LIT_REL, 0.05)],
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
                ("bg_light", ">=", BG_LIGHT, 8.0),                              # a bright sky behind it (not overcast)
                ("lit_frac", "<=", 0.12, 0.04),                               # and no lit side brighter than the sky
                ("obj_warm", "<=", 10.0, 5.0), ("obj_npx", ">=", 30.0, 7.5),
                ("own_lit", "<=", 0.5, 0.01),                                 # not lit by its own flame (night)
                ("sky_sat", ">=", GREY_SKY_SAT, 0.01)],                       # a sky with some colour ...
    "subject_grey": [("obj_rel", "<=", GREY_REL, 0.05), ("sky_frac", ">=", 0.35, 0.1), ("sky_v", ">=", 90.0, 20.0),
                     ("bg_light", ">=", BG_LIGHT, 8.0), ("lit_frac", "<=", 0.12, 0.04),
                     ("obj_warm", "<=", 10.0, 5.0), ("obj_npx", ">=", 30.0, 7.5), ("own_lit", "<=", 0.5, 0.01),
                     ("sky_sat", "<=", GREY_SKY_SAT, 0.01)],                  # ... or a grey / white one: clearly darker
    "subject_dark": [("obj_rel", "<=", 0.55, 0.05), ("sky_frac", ">=", 0.35, 0.1), ("sky_v", ">=", 90.0, 20.0),
                     ("bg_light", ">=", BG_LIGHT, 8.0),
                     ("lit_frac", "<=", 0.12, 0.04), ("obj_npx", ">=", 30.0, 7.5),
                     ("own_lit", "<=", 0.5, 0.01)],
    # a dark body against a warm-coloured sky (sunrise / sunset glow: red well above blue, clearly coloured, not grey)
    # is backlit even when that sky is not bright (user 2026-12-17: a dark body in a coloured dawn sky counts as
    # backlight; a dark body in a grey overcast stays not backlit, client 2026-12-14). Stricter on the body than
    # subject: cooler than the sky (lit only by the sky), no lit side. Development sets, 2,038 sky frames: Starlink 4-18
    # sunrise glow 0 -> 19 of 31 level-1 frames, one more clearly backlit frame (sun-transit exposure), 5 more frames
    # labelled dark but not backlit (Meteor-M sunset, Ariane 5 dusk, Starlink 12 sun transit), none labelled clearly
    # not backlit.
    "subject_warm": [("obj_rel", "<=", 0.85, 0.05), ("sky_frac", ">=", 0.35, 0.1), ("sky_v", ">=", 130.0, 20.0),
                     ("sky_rb", ">=", 40.0, 8.0), ("sky_sat", ">=", 0.35, 0.05),
                     ("lit_frac", "<=", 0.12, 0.04), ("obj_warm", "<=", 0.0, 5.0), ("obj_npx", ">=", 30.0, 7.5),
                     ("own_lit", "<=", 0.5, 0.01)],
    # a dark body against a deep-blue / blue-violet twilight sky (sun below the horizon: the sky is the light behind
    # the rocket; user 2026-12-16 / 12-17: a dark body in a deep-blue or purple dawn sky is backlit, client 2026-12-10:
    # in a blue sky the body shows the light). Only a twilight sky (not bright: a daytime blue sky stays with subject,
    # whose bright-sky and cool-body conditions keep front-lit dark paint out) that still has clear colour (not night),
    # a clearly dark body (silhouette) with no lit side; the own flame may light the picture (dark picture at twilight).
    "subject_twi": [("obj_rel", "<=", TWI_REL, 0.03), ("sky_frac", ">=", 0.35, 0.1),
                    ("sky_v", ">=", TWI_SKY_LO, 10.0), ("sky_v", "<=", TWI_SKY_HI, 10.0),
                    ("sky_rb", "<=", -30.0, 8.0), ("sky_sat", ">=", 0.35, 0.05),
                    ("lit_frac", "<=", 0.01, 0.004), ("obj_npx", ">=", 30.0, 7.5)],
    # veiling glare of a strong light (sun just outside the frame, lens flare): a part of the sky washed out near-white
    # and the object darker than the sky right around it (client group 2026-12-12; sky-only ratings: fires on none of
    # the 106 shots rated not backlit)
    # 2026-12-18: and a bright background (veiling glare of a strong light; a dull white overcast or a pale sky with a
    # darker body is not): development sets, clear not backlit 40 -> 37, dim not backlit 106 -> 104, one border frame
    "glare": [("glare_white", ">=", 0.1, 0.03), ("q_rel", "<=", GLARE_REL, 0.05), ("bg_light", ">=", 215.0, 5.0)],
    # washed out: lifted blacks, little colour (34, was 42 -- 2026-12-15: pale blue / pale cloudy skies with a lit body
    # sat right on the old limit; rubric labels 7.4 -> 6.0 % false alarms, normal-lit videos 4.2 -> 2.9 %, no labelled
    # backlight lost)
    # 2026-12-16: and a soft picture overall (low edge contrast): veiling glare of a strong light flattens the whole
    # picture, a bright flat overcast does not (the outline of the rocket and the clouds stay crisp). New development
    # set data/bl_dev5 (snowy / grey overcast at Baikonur): false alarms 26.9 -> 5.4 %; old rubric dev 6.3 -> 5.7 %,
    # recall unchanged (84 / 108, clear 21 / 21); normal-lit videos 2.9 -> 1.9 %; blind labels and guard unchanged.
    "haze":  [("p5", ">=", 130.0, 15.0), ("colour", "<=", 34.0, 8.0),
              ("bg_light", ">=", BG_LIGHT, 8.0),                                # by a strong light, not a dull haze
              ("contrast", "<=", 5.5, 1.5),
              ("body_rel", "<=", HAZE_LIT_REL, 0.05)],                         # and the body not lit up
    "night": [("mean", "<=", 105.0, 15.0), ("bg_blob_rel", ">=", 0.003, 0.002),  # dark frame, strong light in the
              ("peak_ratio", ">=", 2.5, 0.5), ("subj_lit", "<=", 0.5, 0.01),         # background, object not lit up,
              ("day_sky", "<=", 0.03, 0.01),    # no daylit blue sky (deep blue sky is dark in grey levels; a dark
                                                # foreground framing a sunny view -- normal-lit test set)
              ("own_lit", "<=", 0.5, 0.01)],    # and the light is not the object's own flame (night lift-off)
    "glint": [("glint", ">=", 60.0, 20.0)],                                   # sun glitter on water
}
TYPES_ZH = {"glint": "水面反光", "night": "暗场强光源", "haze": "雾化发白", "sun": "太阳/强光源", "sky": "大面积过曝",
            "glow": "辉光剪影", "skyglow": "天空泛白", "subject": "机身背光", "subject_grey": "机身背光", "subject_dark": "机身背光", "subject_warm": "机身背光", "subject_twi": "机身背光",
            "sun_glare": "太阳/强光源", "glare": "大片强光/光晕", "light": "背后有光"}


def cues(f):
    """Score of each rule in [0, 1] (0.5 = on the threshold); a rule is the minimum over its conditions."""
    c = {}
    for name, conds in RULES.items():
        if SKY_ONLY and name in GROUND_RULES:
            continue
        if name == "subject_twi" and not TWILIGHT_BACKLIGHT:
            continue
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


# ---- subject quality: how well the object's shape and detail can be seen (what a director picks a camera by).
# Client 2026-12-11: backlight is one cause of a poor shot (reported on its own), but the real criterion is the
# clarity and observable detail of the target; a dark target in a dim scene is poor too, and the target should stand
# out brighter than its surroundings. 2026-12-12: the judge runs only once the rocket is in the sky; a large strong
# light source and lens flare are poor shots too.
# Fitted on 484 shots rated blind by three AI raters -- independent vision subagents, not people (0-10, mean; rater
# against the other two: Spearman 0.95-0.97), outputs/backlight/ratings + ratings2 (270 of them sky-only). Each factor
# is a soft step (logistic, rising -- every input is oriented so that larger is better) on one measurement; the quality
# is their product -- one failure is enough to make a shot poor -- capped by the glare of a strong light.
# Held out by whole video (leave-one-video-out) on the sky-only shots: Spearman 0.75, 85 % of cross-scene pairs in
# the raters' order. The raters matched the client on the client's three channels and on the client group's example
# of a negative case (shuttle with sun glare and lens flare) without knowing them.
def _sun_at(f):
    """0..1: a compact clipped light of real size (not a clipped sky) within ~1 object length of the object."""
    bs = f.get("bg_sat", 0.0)
    rd = f.get("bg_blob_round", np.nan)
    sd = f.get("src_dist", np.nan)
    return (_ramp(bs, 0.002, 0.008) * (1.0 - _ramp(bs, 0.1, 0.2)) * _ramp(0.0 if rd != rd else rd, 0.15, 0.3)
            * (1.0 - _ramp(9.0 if sd != sd else sd, 0.75, 1.0)))


def _glare_at(f):
    """0..1: how much of the sky is washed out near-white by a strong light (veiling glare / lens flare)"""
    return _ramp(float(np.sqrt(f.get("glare_white", 0.0))), 0.15, 0.5)


def _nz(x, d):
    return d if x is None or x != x else x


#   name: (measurement -> model input, mean, sd, slope a, centre c)   factor = 1 / (1 + exp(-a * ((x - mean) / sd - c)))
QUALITY = {
    "len":       (lambda f: np.log(f["q_len"]), -2.2256, 0.9474, 0.8639, -1.6037),
    "contrast":  (lambda f: np.log(max(f["contrast"], 0.1)), 1.9246, 0.9433, 0.0500, -9.2729),
    "sun_at":    (lambda f: -_sun_at(f), -0.0179, 0.1274, 1.1969, -7.5108),
    "abs":       (lambda f: _nz(f.get("q_abs"), 0.3), 0.4719, 0.1582, 2.3322, -2.1908),
    "sharp":     (lambda f: np.log(max(_nz(f.get("q_sharp"), 3.0), 0.3)), 1.7989, 0.7141, 0.2391, -0.1263),
    "tex":       (lambda f: np.log1p(_nz(f.get("q_tex"), 0.0)), 3.8536, 0.9647, 0.7711, -3.6975),
    "top_blue":  (lambda f: float(np.clip(f["top_blue"], -40.0, 60.0)), 25.1331, 28.3937, 0.4643, -1.8672),
    "rel":       (lambda f: float(np.clip(_nz(f.get("q_rel"), 1.0), 0.0, 2.0)), 1.1274, 0.4199, 1.0787, -3.8818),
    "crisp":     (lambda f: np.log(max(_nz(f.get("q_crisp"), 0.15), 0.02)), -1.2524, 0.1946, 1.1015, -1.9572),
    "sep":       (lambda f: abs(np.log(max(_nz(f.get("q_rel"), 1.0) or 1.0, 0.05))), 0.3546, 0.2539, 1.0836, -1.9550),
}
# fitted 2026-12-13 on rating batches 1 + 2 (485 shots) and the demo labels (715 sky frames with the box on the body,
# three AI labellers); leave one video out: demo frames 0.71 -> 0.77 Spearman, same video 0.54 -> 0.64
QUALITY_SCALE = 4.0566
# log factor of a typical good shot (raters >= 7): the factor furthest below it is the main reason of a poor shot
QUALITY_REF = {"len": -0.161, "contrast": -0.486, "sun_at": -0.0, "abs": -0.018, "sharp": -0.596, "tex": -0.035,
               "top_blue": -0.226, "rel": -0.009, "crisp": -0.076, "sep": -0.125}
ISSUES_ZH = {"len": "目标太小", "contrast": "画面发灰", "sun_at": "强光紧挨目标", "abs": "目标偏暗",
             "sharp": "轮廓发虚", "tex": "看不清细节", "top_blue": "朝着亮天空", "rel": "目标比背景暗",
             "crisp": "画面模糊", "sep": "目标与背景难分",
             "glare": "大片强光/光晕", "look": "整体看不清"}


def quality_of(f):
    """(quality 0..1 or None without an object, main issue key or None, per-factor log values)."""
    if "q_len" not in f:
        return None, None, {}
    lg = {}
    for k, (fx, mu, sd, a, c) in QUALITY.items():
        z = float(np.clip(a * ((fx(f) - mu) / sd - c), -30.0, 30.0))
        lg[k] = -float(np.log1p(np.exp(-z)))                     # log of the logistic factor
    q = float(np.clip(QUALITY_SCALE * np.exp(sum(lg.values())), 0.0, 1.0))
    issue = min(lg, key=lambda k: lg[k] - QUALITY_REF[k]) if q < 0.6 else None
    # a large part of the sky washed out by a strong light / lens flare caps the quality (client group 2026-12-12: a
    # negative case; sky-only ratings: shots with >= 30 % of such sky average 1.8 / 10)
    cap = _glare_cap(f)
    if cap < q:
        q, issue = cap, ("glare" if cap < 0.6 else issue)
    return q, issue, lg


def _glare_cap(f):
    return 1.0 - 0.8 * _ramp(float(np.sqrt(f.get("glare_white", 0.0))), 0.3, 0.55)


# ---- learned look of the object (client 2026-12-13: a big but clearly blurred rocket was rated 6.7 and marked
# 画质最佳). The measures above see size, contrast, outline and blur one by one, not what a viewer takes in at a glance
# (a soft or smeared body, a plume swamping it). A small ImageNet network (MobileNetV3-small, torchvision weights,
# BSD-3) looks at the box crop (box + 50 % margin, square, CROP_NET["px"] pixels) and a linear head fitted on the same
# ratings turns its 576 features into a correction:
#     quality (0..10) = b + k x measured quality (0..10) + head(crop),  then the glare cap as above.
# Built and validated by tools/build_quality_crop_net.py (numbers there and in its output); without the weights file,
# or with USE_CROP_NET = False, the measured quality is used as before.
CROP_NET = {"file": "quality_crop_mnv3s192.onnx", "px": 192, "margin": 1.5, "b": 0.0, "k": 1.0}
USE_CROP_NET = False                # off until the weights file is built (work paused: backlight first)
_crop_tls = threading.local()                       # cv2.dnn nets are not shared between threads: one per thread


def _crop_net():
    net = getattr(_crop_tls, "net", None)
    if net is None:
        path = Path(__file__).resolve().parent.parent / "weights" / CROP_NET["file"]
        net = False
        if path.exists():
            try:
                net = cv2.dnn.readNetFromONNX(str(path))
            except cv2.error as e:
                warnings.warn(f"backlight: crop network {path} not loaded ({e}); measured quality only")
        else:
            warnings.warn(f"backlight: crop network {path} missing; measured quality only")
        _crop_tls.net = net
    return net


def crop_for_net(img_bgr, box, px=None, margin=None):
    """The square crop the network sees: box long side x margin around the box centre (at least 16 px before the
    margin), mirrored at the picture edges, resized to px x px (area-averaged when shrinking, cubic when enlarging)."""
    px = px or CROP_NET["px"]
    margin = margin or CROP_NET["margin"]
    x0, y0, x1, y1 = (float(v) for v in box)
    L = max(x1 - x0, y1 - y0, 16.0) * margin
    n = int(L)
    a, b = int((x0 + x1) / 2 - L / 2), int((y0 + y1) / 2 - L / 2)
    H, W = img_bgr.shape[:2]
    if a >= 0 and b >= 0 and a + n <= W and b + n <= H:
        c = img_bgr[b:b + n, a:a + n]
    else:                                                   # cv2.BORDER_REFLECT: fedcba|abcdefgh|hgfedcb

        def idx(s, N):
            i = np.arange(s, s + n)
            i = np.where(i < 0, -i - 1, i)
            return np.clip(np.where(i >= N, 2 * N - i - 1, i), 0, N - 1)

        c = img_bgr[np.ix_(idx(b, H), idx(a, W))]
    return cv2.resize(c, (px, px), interpolation=cv2.INTER_AREA if L > px else cv2.INTER_CUBIC)


def crop_term(img_bgr, box, rgb=False):
    """The crop network's correction (0..10 scale), None without the network."""
    net = _crop_net()
    if net is False:
        return None
    c = crop_for_net(img_bgr, box)
    if rgb:
        c = cv2.cvtColor(c, cv2.COLOR_RGB2BGR)
    net.setInput(np.ascontiguousarray(c.transpose(2, 0, 1)[None], dtype=np.float32))
    return float(net.forward().ravel()[0])


def quality_with_crop(q, c, f, lg):
    """(quality 0..1, issue): the measured quality q corrected by the crop network's term c, glare cap kept."""
    qs = float(np.clip((CROP_NET["b"] + CROP_NET["k"] * 10.0 * q + c) / 10.0, 0.0, 1.0))
    cap = _glare_cap(f)
    if cap < qs:
        return cap, ("glare" if cap < 0.6 else None)
    if qs >= 0.6:
        return qs, None
    if q >= 0.6:                         # the measures find nothing wrong, the network sees a poor look
        return qs, "look"
    return qs, min(lg, key=lambda k: lg[k] - QUALITY_REF[k])


# ---- graded backlight (client 2026-12-11: two channels both showed 1.00, the one with the sun right at the rocket
# should read much worse). The yes/no stays the rules' (score >= 0.5, recall first); above 0.5 the number is the
# severity the raters gave, fitted on the same blind ratings (0 none .. 3 severe, mean of the three AI raters):
#   severity = 0.59 + 0.89 x rule confidence + 1.33 x sun at the object + 0.24 x sky glare - 0.090 x quality (0..10)
# mapped linearly so that rated 'slight' (1) -> 0.5 and 2.5 -> 0.9 (strongly backlit), capped at 1.0.
SEVERITY = {"mu": (0.4491, 0.0423, 0.1913, 4.4821), "sd": (0.4155, 0.1932, 0.3543, 1.8468),
            "w": (0.3695, 0.2563, 0.0865, -0.1667), "b": 0.6914, "lo": 1.0, "hi": 2.5}


def graded_score(conf, f, quality):
    """Backlight score shown to the user: the rules' confidence below 0.5, the fitted severity above."""
    if conf < 0.5:
        return float(conf)
    x = (conf, _sun_at(f), _glare_at(f), 10.0 * quality if quality is not None else SEVERITY["mu"][3])
    sev = SEVERITY["b"] + sum(w * (v - m) / s for v, m, s, w in zip(x, SEVERITY["mu"], SEVERITY["sd"], SEVERITY["w"]))
    return float(0.5 + 0.4 * min(1.25, max(0.0, (sev - SEVERITY["lo"]) / (SEVERITY["hi"] - SEVERITY["lo"]))))


def analyze(img_bgr, targets=None, attached="auto", width=None, crop_net=None, min_box_frac=None, rgb=None, net=None):
    """Full result (score, strongest rule, all rule scores, features). targets: Target list (see targets_from_boxes),
    or rocketrt.detector detections (the box is expected to come with every picture). width: analysis width in pixels (default DEFAULT_WIDTH =
    240, with objects smaller than SMALL_OBJECT_PX there analysed at THUMB_W = 480; pass 480 for the full width).
    crop_net: correct the quality with the crop network (default USE_CROP_NET; see CROP_NET).
    rgb: the picture is RGB, not OpenCV's BGR (default INPUT_RGB).
    net: rocketrt.bodynet.body_net() outputs of the same picture and box, if already computed (USE_LIGHT needs them).
    Negative list: without an object box, or with a box long side below min_box_frac x the picture height (default
    MIN_BOX_FRAC = 15 %; 0 = judge every size), nothing is judged -- the result has judged False, skip "no_box" /
    "box_small" (SKIP_ZH), score / level / quality None."""
    width = width or DEFAULT_WIDTH
    b = None
    if targets:
        t0 = targets_from_dets(targets) if not isinstance(targets[0], Target) else targets
        objs = [t for t in t0 if t.kind != "attached"]
        if objs:
            b = max(objs, key=lambda t: t.score)            # the object the quality is about (as in measure)
    skip = skip_reason(img_bgr.shape, b.box if b is not None else None, min_box_frac)
    if skip:
        return Backlight(score=None, cue=None, judged=False, skip=skip)
    if width < THUMB_W and b is not None:
        # fast mode: a small object would be only a few pixels wide at the reduced width -- its own brightness can no
        # longer be measured, so such pictures are analysed at the full width
        if max(b.box[2] - b.box[0], b.box[3] - b.box[1]) * width / img_bgr.shape[1] < SMALL_OBJECT_PX:
            width = THUMB_W
    rgb = INPUT_RGB if rgb is None else rgb
    f = measure(img_bgr, targets, attached, width, rgb)
    c = cues(f)
    k = max(c, key=c.get)
    q, issue, lg = quality_of(f)
    qm, ct = q, None
    if q is not None and b is not None and (USE_CROP_NET if crop_net is None else crop_net):
        ct = crop_term(img_bgr, b.box, rgb)
        if ct is not None:
            q, issue = quality_with_crop(qm, ct, f, lg)
    rel = f.get("q_rel")
    dark = None if rel is None or rel != rel else float(_ramp(-rel, -DARK_REL - 0.05, -DARK_REL + 0.05))
    conf, vp, light, sun = float(c[k]), None, None, None
    if USE_LIGHT and b is not None and _light_model():
        if net is None:
            net = _light_model()["body_net"](img_bgr, b.box, rgb)
        light = light_level(f, lg, c, net)
        floor = float(np.interp(light, *LIGHT_FLOOR))
        if floor > conf:
            conf, k = floor, (k if conf >= 0.2 else "light")
        cap = float(np.interp(light, *LIGHT_CAP))
        if f.get("sky_rb", 0.0) <= -BLUE_SIL[0] and f.get("sky_v", 0.0) >= BLUE_SIL[1]:
            cap = max(cap, c["subject_dark"])
        conf = min(conf, cap)
        if conf < SUN_DISC_CONF and f.get("bg_sat", 0.0) >= 0.0005:
            sun = sun_disc(img_bgr, b.box)
            if sun is not None:
                conf, k = SUN_DISC_CONF, "sun"
    if USE_VETO and conf >= 0.5:
        vp = veto_prob(f)
        if vp < float(_veto_model()["veto_t"]):
            conf = min(conf, VETO_CAP)                     # vetoed: at most "slight"
    # the backlight severity stays on the measured quality it was fitted with
    return Backlight(score=graded_score(conf, f, qm), cue=k, cues=c, feats=f, conf=conf, quality=q, issue=issue,
                     qfactors=lg, quality_measured=qm, crop_term=ct, dark=dark, veto=vp, light=light, net=net, sun=sun)


def skip_reason(shape, box, min_box_frac=None):
    """Negative list: None if the picture is judged, else the reason ("no_box", "box_small"). box: the object's box
    (x0, y0, x1, y1) in pixels or None; shape: the picture's shape; min_box_frac: None = MIN_BOX_FRAC."""
    if box is None:
        return "no_box"
    frac = MIN_BOX_FRAC if min_box_frac is None else min_box_frac
    if max(box[2] - box[0], box[3] - box[1]) < frac * min(shape[0], shape[1]):
        return "box_small"
    return None


def backlight_score(img_bgr, boxes=None, box_format="xyxy", width=None, min_box_frac=None, rgb=None):
    """0..1 backlight degree: >= 0.5 = backlit, graded by severity above (0.9+ strongly backlit); None = not judged
    (no box, or a box too small: min_box_frac, default MIN_BOX_FRAC). boxes: the object's detection box(es)."""
    return analyze(img_bgr, targets_from_boxes(boxes, img_bgr.shape, box_format), width=width,
                   min_box_frac=min_box_frac, rgb=rgb).score


def is_backlit(img_bgr, boxes=None, box_format="xyxy", thr=0.5, width=None, min_box_frac=None, rgb=None):
    """True if the object is judged backlit, None if not judged (no box, or a box long side below min_box_frac x the
    picture height; default MIN_BOX_FRAC = 0.15, 0 = judge every size).
    boxes: (x0, y0, x1, y1) pixels, a list of boxes, or None;
    box_format "xyxy" | "xywh" | "xywhn" (YOLO normalised). thr: lower -> fewer backlit shots missed.
    width: analysis width (default 240 with a full-width fallback for small objects; 480 = full width)."""
    s = backlight_score(img_bgr, boxes, box_format, width, min_box_frac, rgb)
    return None if s is None else s >= thr


def judge(img_bgr, boxes=None, box_format="xyxy", width=None, min_box_frac=None, rgb=None):
    """Both judgements from one measurement: (BacklightVerdict 逆光判别, QualityVerdict 画质判别).
    Arguments as is_backlit(). Not judged (negative list): both have judged False and skip set."""
    r = analyze(img_bgr, targets_from_boxes(boxes, img_bgr.shape, box_format), width=width, min_box_frac=min_box_frac,
                rgb=rgb)
    return r.backlight_verdict(), r.quality_verdict()


def judge_backlight(img_bgr, boxes=None, box_format="xyxy", width=None, min_box_frac=None, rgb=None):
    """逆光判别 only (BacklightVerdict): backlit yes/no, degree, level, type, and the 主体偏暗 flag."""
    return judge(img_bgr, boxes, box_format, width, min_box_frac, rgb)[0]


def judge_quality(img_bgr, boxes=None, box_format="xyxy", width=None, min_box_frac=None, rgb=None):
    """画质判别 only (QualityVerdict): 0..10 quality and the main reason of a poor shot."""
    return judge(img_bgr, boxes, box_format, width, min_box_frac, rgb)[1]


class ChannelJudge:
    """One per video channel: the lighting of a shot changes over seconds, not frames, so judge only every
    `every`-th frame and smooth the score (exponential average). At 25 fps, every=5 is 5 judgements per second at
    one fifth of the CPU. The yes/no has a hysteresis band: it turns backlit at thr + band and back at thr - band, so
    it does not flicker around the threshold. The quality is smoothed more slowly (q_alpha, about 2 s at 5
    judgements per second) -- it ranks the cameras (BestShot).
    Replayed on every frame of the demo (2026-12-15): verdict flips 14.6 per channel-minute judging every frame
    alone, 2.4 with the smoothing alone, 1.6 with smoothing + band; agreement with the rubric labels 90.9 -> 91.1 %.
    2026-12-17 (tools/regress_backlight.py, 190 development clips, ~6 judgements per second): a new "backlit" is shown
    only after it held on_after judgements in a row (back to not backlit at once: no extra false alarms when the
    rocket leaves the light), and the shown level crosses the normal / slight boundary 0.2 only level_band past it
    (the colour no longer flickers there; the yes/no is not affected by it).

        judge = ChannelJudge(every=5)
        for frame, boxes in channel:
            backlit, score, result = judge.update(frame, boxes)
    """

    def __init__(self, every=5, alpha=0.4, thr=0.5, width=None, box_format="xyxy", offset=0, min_box_frac=None,
                 rgb=None, band=0.05, q_alpha=0.1, on_after=3, level_band=0.1):
        """offset: with many channels in one process, give channel i offset=i so that their judged frames are
        spread over the `every` frames and the CPU load stays even (the first call always judges).
        min_box_frac: negative-list size threshold for this channel (None = MIN_BOX_FRAC). band: hysteresis around thr
        (0 = plain threshold). q_alpha: smoothing of the quality per judgement (1 = none). on_after: judgements in a
        row a new "backlit" must hold before it is shown (1 = at once; turning back is always at once). level_band:
        hysteresis of the shown level around the normal / slight boundary 0.2 (0 = none)."""
        self.every, self.alpha, self.thr, self.width, self.box_format = every, alpha, thr, width, box_format
        self.min_box_frac, self.rgb, self.band, self.q_alpha = min_box_frac, rgb, band, q_alpha
        self.on_after, self.level_band = on_after, level_band
        self.n, self.ema, self.last, self.on = offset % every, None, None, None
        self.pending, self.lv = 0, None  # judgements a new "backlit" has held so far; the shown level
        self.cema = None                 # smoothed rule confidence (for the verdict's confidence)
        self.quality = None              # smoothed subject quality (0..1), None while the object has no box

    def update(self, img_bgr, boxes=None):
        """(backlit, smoothed score, last full Backlight result); judges only every `every`-th call.
        The smoothed subject quality is in .quality. A picture on the negative list (no box, box too small) gives
        (None, None, result with judged False) and restarts the smoothing."""
        if self.last is None or self.n % self.every == 0:
            self.feed(analyze(img_bgr, targets_from_boxes(boxes, img_bgr.shape, self.box_format), width=self.width,
                              min_box_frac=self.min_box_frac, rgb=self.rgb))
        self.n += 1
        if self.ema is None:                 # last judged picture was on the negative list
            return None, None, self.last
        return self.on, self.ema, self.last

    def feed(self, r):
        """Advance the smoothing by one judged picture's result r (a Backlight): what update() does after analyze().
        Replays of logged results (tools/regress_backlight.py) call it directly."""
        if not r.judged:
            self.ema, self.quality, self.last, self.on, self.pending, self.lv = None, None, r, None, 0, None
            self.cema = None
            return
        self.ema = r.score if self.ema is None else (1 - self.alpha) * self.ema + self.alpha * r.score
        self.cema = r.conf if self.cema is None else (1 - self.alpha) * self.cema + self.alpha * r.conf
        if self.on is None:
            self.on = self.ema >= self.thr
        elif self.ema >= self.thr + self.band:
            if not self.on:
                self.pending += 1
                if self.pending >= self.on_after:
                    self.on = True
        elif self.ema < self.thr - self.band:
            self.on = False
        if self.on or self.ema < self.thr + self.band:
            self.pending = 0
        lv = level_of(self.ema)[0]
        lv = max(2, lv) if self.on else min(1, lv)
        if self.lv is not None and self.level_band > 0 and lv < 2 and self.lv < 2 and lv != self.lv:
            b = LEVELS[0][0]                                      # normal / slight boundary (0.2)
            if not ((lv > self.lv and self.ema >= b + self.level_band) or (lv < self.lv and self.ema < b - self.level_band)):
                lv = self.lv
        self.lv = lv
        if r.quality is None:
            self.quality = None
        else:
            self.quality = r.quality if self.quality is None else (1 - self.q_alpha) * self.quality + self.q_alpha * r.quality
        self.last = r

    def backlight_verdict(self):
        """逆光判别 of this channel, smoothed (state with hysteresis, smoothed degree); None before the first call"""
        if self.last is None:
            return None
        if self.ema is None:
            return BacklightVerdict(judged=False, skip=self.last.skip)
        return _bl_verdict(self.ema, self.on, self.last.cue, self.last.dark, lv=self.lv,
                           confidence=confidence_of(self.cema))

    def quality_verdict(self):
        """画质判别 of this channel, smoothed quality (main issue from the last judged picture); None before the first
        call"""
        if self.last is None:
            return None
        if self.ema is None:
            return QualityVerdict(judged=False, skip=self.last.skip)
        return _q_verdict(self.quality, self.last.issue, self.last.qfactors)


class BestShot:
    """Which camera to put on air, without hopping between near-equal shots: the current pick is kept until another
    channel's smoothed quality beats it by `margin` (0..1 scale; 0.1 = one point of the 0-10 score), or it loses its
    box. Feed it the ChannelJudge.quality values (None = no judged object).
    Replayed on the demo (2026-12-15): badge switches per minute 107 taking the best shot of every frame, 9.6 with
    the one-point margin, 7.5 with the margin and the ChannelJudge quality smoothing.

        pick = BestShot()
        best = pick.update([j.quality for j in judges])      # index or None
    """

    def __init__(self, margin=0.1):
        self.margin, self.cur = margin, None

    def update(self, qualities):
        ok = [(q, i) for i, q in enumerate(qualities) if q is not None]
        if not ok:
            self.cur = None
            return None
        q_best, i_best = max(ok)
        if self.cur is None or self.cur >= len(qualities) or qualities[self.cur] is None \
                or q_best > qualities[self.cur] + self.margin:
            self.cur = i_best
        return self.cur


def rank_shots(shots, box_format="xyxy", width=None, results=False, min_box_frac=None, rgb=None):
    """Director helper: shots = [(img_bgr, boxes), ...] from the candidate cameras at one moment.
    Returns (scores, order): the backlight score of every shot, and the shot indices from best to worst by subject
    quality (how well the object's shape and detail can be seen -- backlight, a dim or hazy picture, glare, a tiny or
    blurred object all lower it); shots not judged (no box, box too small: score None) come last.
    results=True: (scores, order, [Backlight])."""
    res = [analyze(im, targets_from_boxes(b, im.shape, box_format), width=width, min_box_frac=min_box_frac, rgb=rgb)
           for im, b in shots]
    scores = [r.score for r in res]
    order = sorted(range(len(res)), key=lambda i: (res[i].quality is None, -(res[i].quality or 0.0), res[i].score or 0.0))
    return (scores, order, res) if results else (scores, order)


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
    if not r.judged:
        print(f"not judged: {r.skip} {r.skip_zh}")
        sys.exit(0)
    print(f"backlit={r.backlit}  score={r.score:.3f}  type={r.cue if r.backlit else '-'} "
          f"{TYPES_ZH.get(r.cue, '') if r.backlit else ''}  quality={'-' if r.quality is None else f'{10 * r.quality:.1f}/10'}"
          f" {r.issue_zh}  ({ms:.1f} ms)")
