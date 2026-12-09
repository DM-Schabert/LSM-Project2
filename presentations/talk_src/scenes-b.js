/* Figures, part 2: scaling (block 4), waiting and balancing (block 5), clusters (block 6).
   Static, except that the ranks move once from the equal split to the balanced one. */
(() => {
'use strict';
const { clamp, lerp, ease, fmt, A } = U;

/* ---------- block 4: speed-up over the serial program, one line per N ---------- */
SCENES.scaling = {
  draw(g, s) {
    const { C } = g, D = s.D, x0 = 112, yB = 588, w = 456, h = 372, X = p => x0 + p / 24 * w, Y = v => yB - v / 24 * h;
    const ramp = C.dark ? ['#4f6fa3', '#7096cf', '#9bbcec', '#d6e5fb'] : ['#a9c3ea', '#739bd8', '#3d72c0', '#173f80'];
    for (let v = 0; v <= 24; v += 4) { g.line(x0, Y(v), x0 + w, Y(v), { color: C.line, lw: 1, cap: 'butt' }); g.text(String(v), x0 - 10, Y(v) + 4.5, { size: 13, color: C.ink2, align: 'right' }); }
    [1, 2, 4, 8, 12, 16, 24].forEach(p => { g.line(X(p), yB, X(p), yB + 5, { color: C.ink2, lw: 1, cap: 'butt' }); g.text(String(p), X(p), yB + 21, { size: 13, color: C.ink2, align: 'center' }); });
    g.line(x0, yB, x0 + w, yB, { color: C.ink2, lw: 1, cap: 'butt' });
    g.text('ranks on one node', x0 + w / 2, yB + 44, { size: 13.5, color: C.ink2, align: 'center' });
    g.text('speed-up over the serial program', x0 - 30, Y(24) - 20, { size: 13.5, color: C.ink2 });
    g.line(X(0), Y(0), X(24), Y(24), { color: C.ink3, lw: 1.5, dash: [5, 5] });
    g.text('ideal', X(19.2) - 8, Y(19.2) - 8, { size: 13, color: C.ink2, align: 'right' });
    const ns = ['50', '100', '1000', '5000'], cx = x0 + w + 20;
    ns.forEach((n, i) => {
      const pts = D.scal.lines[n].map(([p, v]) => [X(p), Y(v)]);
      g.poly(pts, { color: ramp[i], lw: 2.5 });
      pts.forEach(([x, y]) => g.circle(x, y, 3.4, { fill: ramp[i], stroke: C.bg, lw: 1.5 }));
    });
    // the table at the ends of the lines: N, speed-up on 24 ranks, efficiency
    LIB.head(g, 'N', cx + 14, Y(24) - 20); LIB.head(g, 'S(24)', cx + 96, Y(24) - 20); LIB.head(g, 'Efficiency', cx + 160, Y(24) - 20);
    const ys = ns.map(n => Y(D.scal.lines[n][6][1]) + 6);
    for (let i = ns.length - 2; i >= 0; i--) if (ys[i] - ys[i + 1] < 24) ys[i] = ys[i + 1] + 24;      // keep the two top rows apart
    ns.forEach((n, i) => {
      g.rect(cx - 6, ys[i] - 11, 12, 12, { fill: ramp[i], r: 2 });
      g.text(fmt(+n), cx + 14, ys[i], { size: 17, weight: 650 });
      g.text(D.scal.lines[n][6][1].toFixed(1), cx + 96, ys[i], { size: 17, weight: 500 });
      g.text(Math.round(D.scal.eff[n] * 100) + ' %', cx + 160, ys[i], { size: 17, weight: 650 });
    });
  },
};

/* ---------- block 5: force time per rank, equal split and balanced ---------- */
SCENES.waiting = {
  anim: 1.2,
  draw(g, s) {
    const { C } = g, W = s.D.wait, off = W.trace.off, dyn = W.trace.dynamic, bal = s.step >= 1, n = off.f.length, half = n / 2;
    const x0 = 116, w = 540, yT = 236, yB = 552, lo = 740, hi = 870, X = r => x0 + (r + .5) / n * w, Y = v => yB - (v - lo) / (hi - lo) * (yB - yT);
    for (let v = 760; v <= 860; v += 20) { g.line(x0, Y(v), x0 + w, Y(v), { color: C.line, lw: 1, cap: 'butt' }); g.text(String(v), x0 - 10, Y(v) + 4.5, { size: 13, color: C.ink2, align: 'right' }); }
    g.line(x0, yB, x0 + w, yB, { color: C.ink2, lw: 1, cap: 'butt' });
    g.line(x0 + w / 2, yT - 6, x0 + w / 2, yB + 30, { color: C.ink3, lw: 1, dash: [3, 4] });
    g.text('mean force time per rank, ms', x0 - 34, yT - 24, { size: 13.5, color: C.ink2 });
    const node = t => t ? 'node with Turbo Boost' : 'node without Turbo Boost';
    g.text(`ranks 0–${half - 1} · ${node(W.turbo[0])}`, x0 + w / 4, yB + 22, { size: 13.5, color: C.ink2, align: 'center' });
    g.text(`ranks ${half}–${n - 1} · ${node(W.turbo[n - 1])}`, x0 + 3 * w / 4, yB + 22, { size: 13.5, color: C.ink2, align: 'center' });
    const series = (f, col, strong) => {
      const mx = Math.max(...f);
      f.forEach((v, r) => { if (strong) g.line(X(r), Y(v) - 5, X(r), Y(mx), { color: C.yellow, lw: 4, alpha: .55, cap: 'butt' }); });
      g.line(x0, Y(mx), x0 + w, Y(mx), { color: col, lw: 1.5, dash: [6, 4], alpha: strong ? 1 : .45 });
      f.forEach((v, r) => g.circle(X(r), Y(v), 3.6, { fill: col, alpha: strong ? 1 : .4 }));
      return mx;
    };
    const mOff = series(off.f, C.ink2, !bal);
    if (bal) g.text('slowest rank, equal split', x0 + w - 4, Y(mOff) - 8, { size: 13.5, color: C.ink2, align: 'right' });
    if (!bal) {
      g.text('the step ends with the slowest rank', x0 + w - 4, Y(mOff) - 8, { size: 13.5, color: C.ink, align: 'right' });
      g.text('waiting', x0 + 3 * w / 4, Y((mOff + Math.min(...off.f)) / 2) - 4, { size: 15, weight: 650, color: C.ink, align: 'center', halo: 5 });
    } else {
      const e = s.step === 1 && (s.live || s.frozen) ? ease(clamp(s.t / 1.0)) : 1;
      const mDyn = series(dyn.f.map((v, r) => lerp(off.f[r], v, e)), C.blue, true);
      g.text('slowest rank, balanced', x0 + w - 4, Y(mDyn) - 8, { size: 13.5, color: C.ink, align: 'right', halo: 4 });
    }
    const rng = a => { const lo2 = Math.min(...a), hi2 = Math.max(...a); return lo2 === hi2 ? String(lo2) : lo2 + '–' + hi2; };
    let lx = x0; const ly = yB + 62;
    g.circle(lx + 5, ly - 4, 4, { fill: C.ink2 }); lx += 16 + g.text(`equal split: ${rng(off.stars)} stars per rank`, lx + 16, ly, { size: 13.5, color: C.ink2 }) + 22;
    g.rect(lx, ly - 10, 4, 12, { fill: C.yellow, alpha: .7 }); g.text('waiting', lx + 11, ly, { size: 13.5, color: C.ink2 });
    if (bal) { g.circle(x0 + 5, ly + 18, 4, { fill: C.blue });
      g.text(`balanced by measured speed: ${rng(dyn.stars.slice(0, half))} and ${rng(dyn.stars.slice(half))} stars per rank`, x0 + 16, ly + 22, { size: 13.5, color: C.ink2 }); }
  },
};

/* ---------- block 6: all pairs against pairs inside clusters ---------- */
SCENES.clusters = {
  draw(g) {
    const { C } = g, S = 232, xa = 64, xb = 392, y = 236, k = 4, b = S / k;
    g.text('Direct summation', xa, y - 16, { size: 16, weight: 650 });
    g.text('k clusters, monopole far field', xb, y - 16, { size: 16, weight: 650 });
    g.rect(xa, y, S, S, { fill: C.blue, alpha: .85 });
    g.rect(xb, y, S, S, { fill: A(C.ink3, .12) });
    for (let i = 0; i < k; i++) for (let j = 0; j < k; j++) {
      if (i === j) g.rect(xb + j * b + 1, y + i * b + 1, b - 2, b - 2, { fill: C.blue, alpha: .85 });
      else g.circle(xb + j * b + b / 2, y + i * b + b / 2, 3.5, { fill: C.ink2 });
    }
    for (let i = 1; i < k; i++) { g.line(xb + i * b, y, xb + i * b, y + S, { color: C.bg, lw: 2, cap: 'butt' }); g.line(xb, y + i * b, xb + S, y + i * b, { color: C.bg, lw: 2, cap: 'butt' }); }
    g.arrow(xa + S + 24, y + S / 2, xb - 24, y + S / 2, { color: C.ink2, lw: 2 });
    g.text('N² pairs', xa, y + S + 34, { size: 24, weight: 700 });
    g.text('N²/k pairs', xb, y + S + 34, { size: 24, weight: 700 });
    g.text('every star with every star', xa, y + S + 56, { size: 13.5, color: C.ink2 });
    g.text('exact inside a cluster', xb, y + S + 56, { size: 13.5, color: C.ink2 });
    let lx = xa; const ly = y + S + 100;
    lx += g.chip(lx, ly, 'pairs computed exactly', C.blue, { size: 13.5 }) + 22;
    g.circle(lx + 6, ly - 2, 3.5, { fill: C.ink2 }); g.text('one monopole per far cluster', lx + 18, ly + 3, { size: 13.5, color: C.ink2 });
    g.text('Pair matrix: rows and columns are stars.', xa, ly + 30, { size: 13.5, color: C.ink2 });
  },
};
})();
