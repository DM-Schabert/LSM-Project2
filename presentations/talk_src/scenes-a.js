/* Figures, part 1: shared helpers, title, problem (block 1), design (block 2).
   Figures are drawings of measured values. Movement is used only where it shows a process:
   the time step (here), the schemes round by round, the tile sweep and the cache (parts 3 and 4). */
(() => {
'use strict';
const { clamp, lerp, ease, fmt, A } = U;
const LIB = window.LIB = {};

/* ---------- stars: real positions, seen along z ---------- */
LIB.stars = D => {
  const n = D.stars.n, q = D.stars.xyz, u = D.stars.unit_pc, x = new Float32Array(n), y = new Float32Array(n);
  for (let i = 0; i < n; i++) { x[i] = q[3 * i] * u; y[i] = q[3 * i + 1] * u; }
  return { n, x, y, r: D.stars.r_pc };
};
LIB.drawStars = (g, st, i0, i1, cx, cy, sc, o = {}) => {
  const { ctx } = g, s = o.size || 1.6, h = s / 2;
  ctx.save(); ctx.fillStyle = o.color || g.C.ink; ctx.globalAlpha = o.alpha ?? 1; ctx.beginPath();
  for (let i = i0; i < i1; i++) ctx.rect(cx + st.x[i] * sc - h, cy - st.y[i] * sc - h, s, s);
  ctx.fill(); ctx.restore();
};

/* ---------- small chart parts ---------- */
LIB.head = (g, str, x, y) => g.text(str.toUpperCase(), x, y, { size: 12.5, weight: 600, color: g.C.ink2, ls: '1.2px' });
/* horizontal bars from a common baseline. rows: { label, sub, v, text, color } or { parts: [[v, color], ...] } */
LIB.hbars = (g, rows, o) => {
  const { x0, y0, w, max, h = 30, gap = 22, lx = 64 } = o, C = g.C;
  rows.forEach((r, i) => {
    const y = y0 + i * (h + gap), bw = Math.max(2, r.v / max * w);
    g.text(r.label, lx, y + h / 2 + (r.sub ? -2 : 6), { size: 16, weight: 600 });
    if (r.sub) g.text(r.sub, lx, y + h / 2 + 16, { size: 13, color: C.ink2 });
    if (r.parts) { let x = x0; r.parts.forEach(([v, col]) => { const pw = v / max * w; g.rect(x, y, Math.max(1, pw - 1.5), h, { fill: col }); x += pw; }); }
    else g.rect(x0, y, bw, h, { fill: r.color || C.blue });
    g.text(r.text, x0 + bw + 10, y + h / 2 + 6, { size: 17, weight: 650 });
    if (r.extra) g.text(r.extra, x0 + bw + 10 + g.tw(r.text, 17, 650) + 10, y + h / 2 + 6, { size: 15, color: C.ink2 });
  });
  g.line(x0 - .5, y0 - 7, x0 - .5, y0 + rows.length * (h + gap) - gap + 7, { color: C.ink2, lw: 1, cap: 'butt' });
};

/* ---------- title ---------- */
SCENES.title = {
  init: D => ({ st: LIB.stars(D) }),
  draw(g) {
    const { st } = this.state, { C } = g, cx = 930, cy = 348, R = 232, sc = R / st.r[5000];
    LIB.drawStars(g, st, 0, 5000, cx, cy, sc, { size: 1.8, color: C.ink, alpha: .62 });
    g.circle(cx, cy, R + 8, { stroke: C.line, lw: 1 });
    g.text('The 5,000 Gaia DR3 stars nearest the median position', cx, cy + R + 38, { size: 13.5, color: C.ink2, align: 'center' });
  },
};

/* ---------- block 1: the catalogue and its nested subsets ---------- */
SCENES.problem = {
  init: D => ({ st: LIB.stars(D) }),
  draw(g, s) {
    const { st } = this.state, { C } = g, D = s.D, cx = 300, cy = 392, R = 196, sc = R / st.r[20000];
    LIB.drawStars(g, st, 5000, st.n, cx, cy, sc, { size: 1.3, color: C.ink3, alpha: .7 });
    LIB.drawStars(g, st, 0, 5000, cx, cy, sc, { size: 1.5, color: C.ink, alpha: .8 });
    g.circle(cx, cy, R + 4, { stroke: C.line, lw: 1 });
    [[1000, C.ink2], [5000, C.blue]].forEach(([n, col]) => g.circle(cx, cy, st.r[n] * sc, { stroke: col, lw: 1.5 }));
    const lab = (n, rad, col) => g.text('N = ' + fmt(n), cx + rad * .7071 + 7, cy - rad * .7071 - 5, { size: 14, weight: 650, color: col, halo: 5 });
    lab(1000, st.r[1000] * sc, C.ink); lab(5000, st.r[5000] * sc, C.ink); lab(20000, R + 4, C.ink);
    g.text('Nested subsets around the median position', cx, cy + R + 34, { size: 13.5, color: C.ink2, align: 'center' });
    g.text(`${fmt(20000)} of the ${fmt(D.n_gaia)} usable stars shown, to scale`, cx, cy + R + 53, { size: 13.5, color: C.ink2, align: 'center' });
  },
};

/* ---------- block 2: one time step of the baseline, four ranks ----------
   Plays the three stages in a slow loop while the slide is on its first step; rests in the end state after. */
SCENES.design = {
  loop: step => step === 0,
  draw(g, s) {
    const { C } = g, P = 4, gx = 64, c0 = 252, cw = 108, cg = 12, sw = cw / 4;
    const y1 = 222, h1 = 42, y2 = 318, y3 = 442, bh = 26, PER = 9.5;
    const colX = r => c0 + r * (cw + cg), slot = (r, k, y) => ({ x: colX(r) + k * sw, y, w: sw - 2, h: bh });
    const run = s.step === 0 && (s.live || s.frozen), t = run ? s.t % PER : 8;       // at 8 s the step is complete
    const fA = clamp((t - .5) / 2.4), fB = clamp((t - 3.1) / .7), fC = clamp((t - 4.2) / 1.4);
    const act = !run ? 0 : t < .5 ? 0 : t < 2.9 ? 1 : t < 3.1 ? 0 : t < 3.9 ? 2 : t < 4.2 ? 0 : t < 5.7 ? 3 : 0;
    const stage = (n, name, sub, y) => {
      const on = act === n;
      g.circle(gx + 11, y - 5, 11, on ? { fill: C.ink } : { stroke: C.ink2, lw: 1.5 });
      g.text(String(n), gx + 11, y, { size: 14, weight: 700, align: 'center', color: on ? C.bg : C.ink });
      g.text(name, gx + 32, y, { size: 17, weight: 650 }); g.text(sub, gx + 32, y + 20, { size: 13.5, color: C.ink2 });
    };
    stage(1, 'Forces', 'own stars × all stars', y1 + 18);
    stage(2, 'Kick–drift', 'own stars move', y2 + 14);
    stage(3, 'Allgatherv', 'all positions to all ranks', y3 + 14);
    const yb = (y2 + bh + y3) / 2, bus = fC > 0 ? C.orange : C.line;
    for (let r = 0; r < P; r++) {
      const x = colX(r), xs = slot(r, r, y2).x + (sw - 2) / 2;
      g.text('rank ' + r, x + cw / 2 - 1, y1 - 16, { size: 14, weight: 600, color: C.ink2, align: 'center' });
      // 1: the part of the force matrix this rank computes (rows: own stars, columns: all stars), filled row by row
      for (let i = 0; i < 3; i++) for (let j = 0; j < 12; j++) {
        const on = i * 12 + j < fA * 36;
        g.rect(x + j * 9, y1 + i * 14, 7.5, 12.5, on ? { fill: C.blue, alpha: .85 } : { fill: A(C.ink3, .28) });
      }
      g.arrow(x + cw / 2 - 1, y1 + h1 + 8, x + cw / 2 - 1, y2 - 8, { color: C.ink3, lw: 1.5, head: 7 });
      // 2: only the own block gets new positions, the copies of the other ranks' stars are old
      for (let k = 0; k < P; k++) { const b = slot(r, k, y2);
        g.rect(b.x, b.y, b.w, b.h, { fill: A(C.ink3, .28), r: 3 });
        if (k === r) g.rect(b.x, b.y, b.w, b.h, { fill: C.ink, r: 3, alpha: fB }); }
      // the collective call: one bus, every rank sends its block and receives the others
      g.line(xs, y2 + bh + 4, xs, yb, { color: bus, lw: 2 });
      g.arrow(x + cw / 2 - 1, yb, x + cw / 2 - 1, y3 - 6, { color: bus, lw: 2, head: 8 });
      // 3: after Allgatherv every rank holds all blocks again
      for (let k = 0; k < P; k++) { const b = slot(r, k, y3);
        if (fC >= 1) g.rect(b.x, b.y, b.w, b.h, { fill: k === r ? C.ink : C.orange, r: 3 });
        else g.rect(b.x + .75, b.y + .75, b.w - 1.5, b.h - 1.5, { stroke: C.ink3, lw: 1, r: 3 }); }
    }
    g.line(colX(0) + sw / 2 - 1, yb, colX(P - 1) + cw - sw / 2 - 1, yb, { color: bus, lw: 2 });
    if (fC > 0 && fC < 1) for (let r = 0; r < P; r++) for (let q = 0; q < P; q++) {       // the blocks travel to every rank
      const a0 = slot(r, r, y2), b0 = slot(q, r, y3), e = ease(fC);
      g.rect(lerp(a0.x, b0.x, e), lerp(a0.y, b0.y, e), a0.w, a0.h, { fill: q === r ? C.ink : C.orange, r: 3 });
    }
    let lx = c0; lx += g.chip(lx, y3 + 62, 'own stars', C.ink, { size: 13.5 }) + 18; lx += g.chip(lx, y3 + 62, 'old copy', A(C.ink3, .45), { size: 13.5 }) + 18;
    g.chip(lx, y3 + 62, 'received', C.orange, { size: 13.5 });
    g.text('One collective call per step. The blocks can differ in size, hence the “v”.', c0, y3 + 96, { size: 13.5, color: C.ink2 });
  },
};
})();
