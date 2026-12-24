// The scoring of rocketrt/preference.py in the browser. CFG (items, curves, presets) is written into the page from the Python module, so both give the same
// numbers (tools/board/check.js compares them).
const EXTRA = CFG.extra, KEYS = Object.keys(CFG.curves), MAIN = KEYS.filter(k => !EXTRA.includes(k)), LOW = ['clear', 'size'];

function badness(k, v) {
  if (v === null || v === undefined) return CFG.unknown[k] || 0;
  const c = CFG.curves[k].curve;
  if (v <= c[0][0]) return c[0][1];
  for (let i = 1; i < c.length; i++) if (v <= c[i][0]) return c[i - 1][1] + (c[i][1] - c[i - 1][1]) * (v - c[i - 1][0]) / (c[i][0] - c[i - 1][0]);
  return c[c.length - 1][1];
}
function bads(d) { const o = {}; for (const k of KEYS) o[k] = k === 'occl' && d.warning ? 1 : badness(k, d[k]); return o; }

function score(d, pref) {
  const live = d.ready === undefined ? d.judged : d.ready;
  if (!live || !d.judged) return { total: 0, raw: -1000, costs: {}, blocked: CFG.why[d.why] || '没有目标' };
  const b = bads(d), costs = {}; let sum = 0, blocked = null;
  for (const k of KEYS) {
    costs[k] = (pref.points[k] || 0) * b[k]; sum += costs[k];
    const lim = pref.veto[k], v = d[k];
    if (lim !== undefined && lim !== null && !blocked && ((v !== null && v !== undefined && (LOW.includes(k) ? v <= lim : v >= lim)) || (k === 'occl' && d.warning))) blocked = CFG.curves[k].name;
  }
  return { total: Math.max(0, 100 - sum), raw: 100 - sum, costs, blocked };
}

// what decides between two shots, and which slider would turn it round
function compare(a, b, pref) {
  let x = score(a, pref), y = score(b, pref), win = 0, A = a, B = b;
  if (x.blocked && y.blocked) return { win: null };
  if (x.blocked || (!y.blocked && y.raw > x.raw)) { [x, y] = [y, x]; [A, B] = [B, A]; win = 1; }
  if (y.blocked) return { win, blocked: y.blocked, pro: [], con: [], flips: [] };
  const gap = x.raw - y.raw, bx = bads(A), by = bads(B), diff = KEYS.map(k => [k, y.costs[k] - x.costs[k]]);
  const pro = diff.filter(d => d[1] >= 1).sort((p, q) => q[1] - p[1]), con = diff.filter(d => d[1] <= -1).sort((p, q) => p[1] - q[1]).map(d => [d[0], -d[1]]);
  const flips = [];
  for (const k of KEYS) {
    const e = by[k] - bx[k], w = pref.points[k] || 0; if (Math.abs(e) < .03) continue;
    const to = w - gap / e;                                        // gap(w') = gap + (w' - w) * e = 0
    if (to >= 0 && to <= 100 && Math.abs(to - w) >= 1) flips.push([k, w, e > 0 ? Math.floor(to) : Math.ceil(to)]);
  }
  flips.sort((p, q) => Math.abs(p[2] - p[1]) - Math.abs(q[2] - q[1]));
  return { win, gap, pro, con, flips };
}

class Ranker {
  constructor(pref, margin = 5, patience = .5, drop = 20) { Object.assign(this, { pref, margin, patience, drop, cur: null, since: null, scores: [], last: {} }); }
  update(states, t) {
    const D = states.map((d, i) => { if (d.judged) this.last[i] = d; else if (d.ready && this.last[i]) return { ...this.last[i], ready: true }; return d; });   // single frames dropped by the detector
    const S = this.scores = D.map(d => score(d, this.pref)), ok = S.map((s, i) => i).filter(i => !S[i].blocked);
    if (!ok.length) { this.cur = this.since = null; return null; }
    let best = ok[0]; for (const i of ok) if (S[i].raw > S[best].raw) best = i;
    if (this.cur === null || !ok.includes(this.cur)) { this.cur = best; this.since = null; }
    const gap = S[best].raw - S[this.cur].raw;
    if (gap <= this.margin) this.since = null;
    else { if (this.since === null) this.since = t; if (gap >= this.drop || t - this.since >= this.patience) { this.cur = best; this.since = null; } }
    return this.cur;
  }
}

function rng(seed) { let a = seed >>> 0; return () => { a = (a + 0x6D2B79F5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }

// Finds the points from "which of these two would you pick": many candidate settings, each answer makes the ones that agree more likely, and the next
// question is the pair the remaining candidates disagree about most.
class Quiz {
  constructor(items, seed = 1, n = 3000, temp = 7) {
    this.b = items.map(bads); this.items = items; this.T = temp; this.r = rng(seed); this.log = []; this.used = new Set(); this.seen = items.map(() => 0);
    const P = Object.values(CFG.presets), g = () => Math.sqrt(-2 * Math.log(1 - this.r())) * Math.cos(6.283185307 * this.r()); this.g = g;
    this.W = Array.from({ length: n }, () => { const p = P[Math.floor(this.r() * P.length)]; return MAIN.map(k => this.r() < .06 ? 0 : Math.min(100, (p[k] + 3) * Math.exp(.6 * g()))); });
    this.w = new Float64Array(n).fill(1 / n);
  }
  gap(i, j, W) { let s = 0; for (let m = 0; m < MAIN.length; m++) s += W[m] * (this.b[j][MAIN[m]] - this.b[i][MAIN[m]]); return s; }
  next() {
    const n = this.items.length, H = p => p <= 1e-9 || p >= 1 - 1e-9 ? 0 : -p * Math.log(p) - (1 - p) * Math.log(1 - p); let best = null, top = -1;
    const S = Array.from({ length: 300 }, () => this.draw());
    for (let c = 0; c < 250; c++) {
      const i = Math.floor(this.r() * n), j = Math.floor(this.r() * n), id = Math.min(i, j) + '_' + Math.max(i, j); if (i === j || this.used.has(id)) continue;
      let m = 0, h = 0; for (const q of S) { const p = 1 / (1 + Math.exp(-this.gap(i, j, this.W[q]) / this.T)); m += p; h += H(p); }
      const info = H(m / S.length) - h / S.length - .02 * (this.seen[i] + this.seen[j]); if (info > top) { top = info; best = [i, j]; }
    }
    return best;
  }
  draw() { let u = this.r(), i = 0; while (i < this.w.length - 1 && (u -= this.w[i]) > 0) i++; return i; }
  answer(i, j, a) {                                                                  // a: 1 = i, 0 = j, .5 = about the same
    this.used.add(Math.min(i, j) + '_' + Math.max(i, j)); this.seen[i]++; this.seen[j]++; this.log.push([i, j, a]); let s = 0;
    for (let q = 0; q < this.W.length; q++) { const p = 1 / (1 + Math.exp(-this.gap(i, j, this.W[q]) / this.T)); this.w[q] *= a === 1 ? p * .97 + .015 : a === 0 ? (1 - p) * .97 + .015 : 4 * p * (1 - p) + .02; s += this.w[q]; }
    let ess = 0; for (let q = 0; q < this.w.length; q++) { this.w[q] /= s; ess += this.w[q] ** 2; }
    if (1 / ess < this.W.length / 3) {                                                // fresh candidates around the likely ones
      const W = [], n = this.W.length; let c = 0, q = 0, u = this.r() / n; for (let k = 0; k < n; k++) { while (q < n - 1 && c + this.w[q] < u + k / n) c += this.w[q++]; W.push(this.W[q].map(x => Math.min(100, Math.max(0, x * Math.exp(.12 * this.g()) + .6 * this.g())))); }
      this.W = W; this.w.fill(1 / n);
    }
  }
  result() {
    const o = {}; for (const k of KEYS) o[k] = 0; for (let q = 0; q < this.W.length; q++) MAIN.forEach((k, m) => { o[k] += this.w[q] * this.W[q][m]; }); for (const k of KEYS) o[k] = Math.round(o[k]); return o;
  }
  agreement() { const p = { points: this.result(), veto: {} }; let n = 0, ok = 0; const odd = []; for (const [i, j, a] of this.log) { if (a === .5) continue; n++; const g = this.gap(i, j, MAIN.map(k => p.points[k])); if ((g > 0) === (a === 1)) ok++; else odd.push([i, j, a]); } return { n, ok, odd }; }
}
if (typeof module !== 'undefined') module.exports = { badness, bads, score, compare, Ranker, Quiz, KEYS, MAIN, rng };
