/* Figures, part 4: the cache (block 8): row loop against tiles (slow loop), one socket with its
   L3 cache and RAM (the tiles that do not fit keep moving between the two), the effect (static);
   the ladder of the result (block 9, static). */
(() => {
'use strict';
const { clamp, lerp, ease, fmt, A, mix } = U;

/* ---------- block 8a: row loop and tiled kernel sweep the force matrix of one rank ----------
   Two bands on the same clock, the row loop above, the tiled kernel below: the matrix being swept,
   the kernel as (simplified) code, and the shape of the NumPy temporary every line creates.
   The bars under the matrices share one time scale: the row loop takes 1.3 times as long (one rank). */
SCENES.tiling = {
  loop: step => step === 0,
  draw(g, s) {
    const { C } = g, rows = 12, cols = 24, cw = 11, ch = 9, K = 4, W = cols * cw, H = rows * ch, x0 = 64, xc = 392, xs = 760;
    const X = s.D.report.tiled_x, T = 3.6, PER = .6 + T * X + 2.6;
    const run = s.step === 0 && (s.live || s.frozen), t = run ? s.t % PER : PER - 1;
    const ta = clamp((t - .6) / (T * X)), tb = clamp((t - .6) / T);                 // progress of the row loop and of the tiles
    const ra = Math.min(rows - 1, Math.floor(ta * rows)), kb = Math.min(rows / K - 1, Math.floor(tb * rows / K));
    const band = (y, o) => {
      const my = y + 26, yy = my + H + 20;
      g.text(o.name, x0, y + 14, { size: 16, weight: 650 });
      g.text(o.sub, xc, y + 14, { size: 13.5, color: C.ink2 });
      g.text('temporary', xs, y + 14, { size: 13.5, color: C.ink2 });
      for (let i = 0; i < rows; i++) { const st = o.state(i), fill = st === 2 ? C.blue : st === 1 ? A(C.blue, .36) : A(C.ink3, .24);
        for (let j = 0; j < cols; j++) g.rect(x0 + j * cw, my + i * ch, cw - 1.5, ch - 1.5, { fill }); }
      if (o.tile != null) { const bx = x0 + W + 6, t0 = my + o.tile * K * ch, t1 = t0 + K * ch - 1.5;      // bracket around the current tile
        g.poly([[bx, t0], [bx + 6, t0], [bx + 6, t1], [bx, t1]], { color: C.ink2, lw: 1.5 }); g.text('tile', bx + 13, (t0 + t1) / 2 + 5, { size: 13.5, color: C.ink2 }); }
      o.code.forEach(([line, shape], n) => { const ly = my + 20 + n * 24;
        g.text(line, xc, ly, { size: 12.5, fam: 'mono' });
        if (shape) g.text(shape, xs, ly, { size: 12.5, fam: 'mono', weight: 700 }); });
      g.text(`${o.f >= 1 ? o.n : o.f <= 0 ? 0 : Math.floor(o.f * o.n) + 1} of ${o.n} iterations`, x0, yy, { size: 14, weight: 600 });
      g.text(o.lab, x0 + W, yy, { size: 13.5, color: C.ink2, align: 'right' });
      g.rect(x0, yy + 9, o.len, 7, { fill: A(C.ink3, .24) }); g.rect(x0, yy + 9, Math.max(0, o.len * o.f), 7, { fill: C.ink2 });
    };
    band(176, { name: 'Row loop', sub: 'one star per Python iteration', f: ta, n: rows, len: W, lab: `${X}× the time`,
      state: i => ta >= 1 ? 1 : ta <= 0 ? 0 : i < ra ? 1 : i === ra ? 2 : 0,
      code: [['for i in range(n_own):'], ['    d = pos_all - pos_own[i]', '(N, 3)'], ['    w = m / ((d*d).sum(1) + eps2)**1.5', '(N,)'], ['    acc[i] = G * (w[:, None] * d).sum(0)', '(N, 3)']] });
    band(366, { name: 'Tiled kernel', sub: 'a tile of T stars per Python iteration', f: tb, n: rows / K, len: W / X, lab: '1× the time', tile: kb,
      state: i => { const k = Math.floor(i / K); return tb >= 1 ? 1 : tb <= 0 ? 0 : k < kb ? 1 : k === kb ? 2 : 0; },
      code: [['for t in range(0, n_own, T):'], ['    d = pos_all[None] - pos_own[t:t+T, None]', '(T, N, 3)'], ['    w = m / ((d*d).sum(2) + eps2)**1.5', '(T, N)'], ["    acc[t:t+T] = G * einsum('tj,tjc->tc', w, d)"]] });
    g.text('Force matrix of one rank: own stars (rows) × all stars (columns), schematic. Code simplified: without the self-force and the search for close pairs.', x0, 566, { size: 13, color: C.ink2 });
  },
};

/* ---------- one socket, to scale: 12 cores, each above its share of the L3 cache, RAM below ----------
   Every busy core works on one piece (a tile): blue while it is in the cache, red while it is in RAM.
   If the pieces of all cores do not fit the cache together, they take turns: as many as fit are in the cache,
   the others wait in RAM. Returns the bottom edge. */
const SX = 46, SW = 284;                                    // label column; width of the L3 and of every bar aligned with it
function socket(g, x, y, o) {                               // o: { n, l3, cores, mb, t, hR }
  const { C } = g, n = o.n, x0 = x + SX, sc = SW / o.l3, slot = SW / n, cs = 18, yL = y + 30, hL = 40, yR = yL + hL + 12, pitch = (o.hR - 14) / n;
  const all = o.cores * o.mb <= o.l3, fit = Math.max(1, Math.floor(o.l3 / o.mb)), TAU = 1.5;
  const turn = Math.floor(o.t / TAU), ph = o.t / TAU % 1, out = ease(clamp(ph / .3)), up = ease(clamp((ph - .3) / .3));
  const mod = v => (v % n + n) % n, entering = mod(turn + fit - 1), leaving = mod(turn - 1);
  const inCache = c => all ? 1 : c === entering ? up : c === leaving ? 1 - out : mod(c - turn) < fit - 1 ? 1 : 0;   // 0 = in RAM, 1 = in the cache
  const lab = (str, yy, sub) => { g.text(str, x, yy, { size: 12.5, color: C.ink2 }); if (sub) g.text(sub, x, yy + 14, { size: 11, color: C.ink3 }); };
  lab('cores', y + 13); lab('L3', yL + 18, o.l3 + ' MB'); lab('RAM', yR + 18);
  for (let c = 0; c < n; c++) g.rect(x0 + c * slot + (slot - cs) / 2, y, cs, cs, { r: 3, fill: c >= o.cores ? A(C.ink3, .28) : inCache(c) > .5 ? C.blue : A(C.blue, .38) });
  g.rect(x0, yR, SW, o.hR, { fill: C.panel, stroke: C.line, lw: 1, r: 3 });
  g.rect(x0, yL, SW, hL, { fill: C.bg, stroke: C.ink, lw: 1.5, r: 3 });
  const w = Math.max(3, Math.min(o.mb * sc, SW) - 6);       // one piece, to scale
  for (let c = 0; c < o.cores; c++) {
    if (all && o.cores > 1) {                               // every core keeps its piece in its own share
      g.rect(x0 + c * slot + 1, yL + 6, Math.max(2, Math.min(o.mb * sc, slot) - 2), hL - 12, { fill: C.blue, r: 1 });
      continue;
    }
    // a piece that comes in takes the place of the one that just left: the places are handed on in the order of the turns
    const f = inCache(c), place = all ? 0 : ((turn - 1 + mod(c - turn + 1)) % fit + fit) % fit, xc = x0 + 3 + place * o.mb * sc;
    g.rect(lerp(x0 + 3, xc, f), lerp(yR + 7 + c * pitch, yL + 6, f), w, lerp(Math.max(2, pitch - 3), hL - 12, f),
      { fill: f > 0 ? mix(C.red, C.blue, f) : A(C.red, .5), alpha: f > 0 ? lerp(.5, 1, f) : 1, r: 2 });
  }
  if (o.cores > 1) for (let c = 1; c < n; c++) g.line(x0 + c * slot, yL + 2, x0 + c * slot, yL + hL - 2, { color: C.line, lw: 1 });   // the share of each core
  return yR + o.hR;
}
const legend = (g, x, y, what) => { const { C } = g; let lx = x;
  lx += g.chip(lx, y, what + ' in the cache', C.blue, { size: 13.5 }) + 20; lx += g.chip(lx, y, what + ' in RAM', A(C.red, .6), { size: 13.5 }) + 20;
  g.text('To scale: the L3 is cut into the shares of its 12 cores.', lx, y + 3, { size: 13.5, color: C.ink2 }); };

/* ---------- block 8b: one socket with 20 MB tiles and with small tiles ----------
   With 20 MB tiles on a full node only one tile fits at a time: the others wait in RAM and take turns. */
SCENES.cache = {
  loop: () => true,
  draw(g, s) {
    const { C } = g, D = s.D, K = D.cache, R = D.report, n = R.cores_per_socket;
    const big = K.rows[0].mb, small = K.rows[2].mb, t = s.live || s.frozen ? s.t : 0;
    const panels = [
      { x: 64, head: `1 rank · ${K.big_label} MB tile`, cores: 1, mb: big, ns: K.rows[0].b, ram: K.ram1.toFixed(1), fit: `1 × ${big.toFixed(1)} MB fits` },
      { x: 475, head: `${2 * n} ranks · ${K.big_label} MB tiles`, cores: n, mb: big, ns: K.rows[0].a, ram: R.ram24_range,
        fit: `${n} × ${big.toFixed(1)} MB = ${Math.round(n * big)} MB: ${Math.round(n * big / R.l3_mb)}× the cache` },
      { x: 886, head: `${2 * n} ranks · ${small.toFixed(1)} MB tiles`, cores: n, mb: small, ns: K.rows[2].a, ram: '≈ 0', fit: `${n} × ${small.toFixed(1)} MB = ${(n * small).toFixed(1)} MB fits` },
    ];
    legend(g, 64, 163, 'tile');
    panels.forEach((p, i) => {
      if (i === 2 && s.step < 1) return;
      const x = p.x;
      g.text(p.head, x, 212, { size: 16, weight: 650 });
      const yb = socket(g, x, 230, { n, l3: R.l3_mb, cores: p.cores, mb: p.mb, t, hR: 142 });
      const yn = yb + 42, wv = g.text(Math.round(p.ns) + ' ns', x, yn, { size: 26, weight: 700 }); g.text('per pair', x + wv + 8, yn, { size: 14, color: C.ink2 });
      g.text(`${p.ram} bytes per pair from RAM`, x, yn + 22, { size: 14, color: C.ink2 });
      g.text(p.fit, x, yn + 42, { size: 14, color: C.ink2 });
    });
  },
};

/* ---------- block 8c: the pieces of the three schemes ----------
   A piece of kernel work is rows × columns of the force matrix. The scheme sets the columns: all N stars
   (Allgather), one grid column (2D grid), one visiting block (ring). Narrow pieces can be cut to fit the cache.
   Step 0: 5,000 stars with automatic tiles. Step 1: 100,000 stars with the smallest pieces that were run. */
SCENES.pieces = {
  steps: 1,
  loop: () => true,
  draw(g, s) {
    const { C } = g, D = s.D, R = D.report, P = D.pieces, n = R.cores_per_socket, ranks = 4 * n, run = s.live || s.frozen, t = run ? s.t : 0;
    const st = P.states[Math.min(s.step, 1)], from = P.states[0], e = s.step >= 1 && run ? ease(clamp(s.t / .8)) : 1;   // the pieces change size with N
    const width = [['all N stars', 1], ['N / 6 stars: one grid column', 6], [`N / ${ranks} stars: one visiting block`, ranks]];
    LIB.head(g, `${fmt(st.n)} stars · ${ranks} ranks · ${s.step < 1 ? 'automatic tiles' : 'pieces as small as each scheme allows'}`, 64, 172);
    legend(g, 64, 606, 'piece');
    st.rows.forEach((p, i) => {
      const x = 64 + i * 411, x0 = x + SX, [wl, parts] = width[i], bw = SW / parts;
      g.text(p.name, x, 208, { size: 16, weight: 650 });
      // how wide a piece is: the stars a rank meets in one kernel call
      g.text('width', x, 232, { size: 12.5, color: C.ink2 });
      g.rect(x0, 222, SW, 12, { fill: A(C.ink3, .22) }); g.rect(x0, 222, Math.max(3, bw), 12, { fill: C.blue });
      for (let j = 1; j < parts; j++) g.line(x0 + j * bw, 222, x0 + j * bw, 234, { color: C.bg, lw: 1, cap: 'butt' });
      g.text(wl, x0, 252, { size: 13.5, color: C.ink2 });
      const mb = lerp(from.rows[i].mb, p.mb, e), yb = socket(g, x, 276, { n, l3: R.l3_mb, cores: n, mb, t, hR: 96 });
      g.text(`${fmt(p.rows)} ${p.rows === 1 ? 'row' : 'rows'} × ${fmt(p.cols)} stars = ${p.mb.toFixed(1)} MB`, x, yb + 30, { size: 14, color: C.ink2 });
      const over = n * p.mb / R.l3_mb;
      g.text(over <= 1 ? `${n} pieces fit the cache` : over <= 1.5 ? `${n} pieces need ${Math.round(n * p.mb)} MB: just above the cache` : `${n} pieces are ${Math.round(over)}× the cache`, x, yb + 50, { size: 14, color: C.ink2 });
      const wv = g.text(p.t, x, yb + 88, { size: 26, weight: 700 }); g.text('per step', x + wv + 8, yb + 88, { size: 14, color: C.ink2 });
      if (i === 2) g.text(st.gain + ' than Allgather', x, yb + 110, { size: 14, weight: 650 });
    });
    g.text(s.step < 1 ? `With ${D.cache.rows[2].mb.toFixed(1)} MB tiles Allgather is ahead again: ${P.ag_small_t} per step.`
      : `One row of Allgather is ${P.row_mb} MB and cannot be cut. The ring cuts its blocks to about 1 MB.`, 64, 650, { size: 17, weight: 600 });
  },
};

/* ---------- block 8d: what small tiles buy ---------- */
SCENES.effect = {
  draw(g, s) {
    const { C } = g, D = s.D, K = D.cache, L = D.result.ladder, o = { x0: 236, w: 330 }, pct = v => (v < 0 ? '−' : '+') + Math.round(Math.abs(v) * 100) + ' %';
    const big = `${K.big_label} MB tiles`, small = `${K.rows[2].mb.toFixed(1)} MB tiles`;
    LIB.head(g, 'Step time · 5,000 stars, 24 ranks', 64, 196);
    LIB.hbars(g, [{ label: big, sub: 'automatic', v: K.step_big, text: K.step_big.toFixed(1) + ' ms', color: C.grey },
      { label: small, sub: '2 rows', v: K.step_small, text: K.step_small.toFixed(1) + ' ms', extra: pct(-K.shorter), color: C.blue }], Object.assign({ y0: 216, max: K.step_big }, o));
    LIB.head(g, 'Steps in five minutes · 5,000 stars, 48 ranks', 64, 400);
    LIB.hbars(g, [{ label: big, sub: 'automatic', v: L[2].v, text: fmt(L[2].v), color: C.grey },
      { label: small, sub: '2 rows', v: L[3].v, text: fmt(L[3].v), extra: pct(K.more_steps), color: C.blue }], Object.assign({ y0: 420, max: L[3].v }, o));
  },
};

/* ---------- block 9: the ladder at N = 5,000 ---------- */
SCENES.result = {
  steps: 1,
  draw(g, s) {
    if (s.step < 1) return;
    const { C } = g, T = s.D.result.table, lx = 700, x0 = 880, w = 170, max = Math.max(...T.map(r => r.x || 0));
    LIB.head(g, 'More stars · best on 48 ranks, × serial', lx, 196);
    LIB.hbars(g, T.map(r => ({ label: fmt(r.n) + ' stars', sub: r.best, v: r.x || 0, color: C.blue,
      text: r.x ? r.x + '×' : '–', extra: fmt(r.steps) + ' steps' + (r.x ? '' : ', no serial run') })), { lx, x0, w, max, y0: 222, h: 30, gap: 34 });
  },
};
})();
