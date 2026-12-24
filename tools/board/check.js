// node tools/board/check.js data.json : the browser's scores against Python's, and how fast the quiz finds a customer's points (made-up customers)
const fs = require('fs'), D = JSON.parse(fs.readFileSync(process.argv[2])); global.CFG = D.cfg;
const src = fs.readFileSync(__dirname + '/core.js', 'utf8'), C = new Function('CFG', 'module', src + '\nreturn module.exports;')(D.cfg, { exports: {} });
let worst = 0; for (const c of D.cases) { const s = C.score(c.d, c.pref); worst = Math.max(worst, Math.abs(s.raw - c.raw)); if ((s.blocked || null) !== c.blocked) throw new Error('blocked differs ' + s.blocked + ' ' + c.blocked); }
console.log(D.cases.length, 'scores, largest difference to Python', worst);
for (const [k, c] of D.ranks.entries()) { const r = new C.Ranker(c.pref), g = c.states.map((s, i) => r.update(s, i / 6)); if (JSON.stringify(g) !== JSON.stringify(c.picks)) throw new Error('ranker differs in run ' + k); } console.log(D.ranks.length, 'ranker runs identical');
let F = 0, bad = 0; for (let k = 0; k < 400; k++) { const p = D.cases[k].pref, a = D.items[k % D.items.length], b = D.items[(k * 7 + 3) % D.items.length], q = { points: p.points, veto: {} }, r = C.compare(a, b, q); if (r.win === null || !r.flips.length) continue; const [key, , to] = r.flips[0], w = to > (p.points[key]) ? Math.min(100, to + 1) : Math.max(0, to - 1), r2 = C.compare(a, b, { points: { ...p.points, [key]: w }, veto: {} }); F++; if (r2.win === r.win) bad++; } console.log('turning points', F, 'wrong', bad);
const rnd = C.rng(5), N = 60, Q = [0, 5, 10, 15, 20, 30], ok = Q.map(() => 0), pre = Object.values(D.cfg.presets); let tot = 0, base = 0;
for (let u = 0; u < N; u++) {
  const pts = {}; for (const k of C.KEYS) pts[k] = C.MAIN.includes(k) ? Math.round(100 * rnd() ** 1.5) : 0; const gap = (i, j) => C.score(D.items[i], { points: pts, veto: {} }).raw - C.score(D.items[j], { points: pts, veto: {} }).raw;
  const quiz = new C.Quiz(D.items, u + 1), T = []; while (T.length < 300) { const i = Math.floor(rnd() * D.items.length), j = Math.floor(rnd() * D.items.length); if (i !== j && Math.abs(gap(i, j)) > 5) T.push([i, j]); } tot += T.length;
  for (const [i, j] of T) base += (gap(i, j) > 0) === (C.score(D.items[i], { points: pre[0], veto: {} }).raw > C.score(D.items[j], { points: pre[0], veto: {} }).raw);
  for (let n = 0; n <= 30; n++) {
    const z = Q.indexOf(n); if (z >= 0) { const w = { points: quiz.result(), veto: {} }; for (const [i, j] of T) ok[z] += (gap(i, j) > 0) === (C.score(D.items[i], w).raw > C.score(D.items[j], w).raw); }
    const [i, j] = quiz.next(), g = gap(i, j); quiz.answer(i, j, Math.abs(g) < 2 ? .5 : rnd() < 1 / (1 + Math.exp(-g / 4)) ? 1 : 0);
  }
}
console.log('same choice as the made-up customer on other pairs: default setting', (100 * base / tot).toFixed(1) + '%;', Q.map((n, z) => n + ' answers ' + (100 * ok[z] / tot).toFixed(1) + '%').join(', '));
