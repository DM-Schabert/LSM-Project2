/* Figures, part 5: the closing slide, the run with all stars (finished after the report).
   The picture follows the plot the run itself writes (AssembleFlow.py): the paths of a sample of stars,
   coloured by time. It fills the slide.
   Step 0: the 5,000 stars of the benchmarks (the subset of the title slide), alone. Nothing moves.
   Step 1: all the other stars of the dense core appear around them, then the run, 0 to 98 Myr: every
           star draws its path, which takes the colour of the time, and the strip below fills job by
           job. The end state stays for a moment, then the sequence starts again. Between two key
           frames (every 1,000 steps) the positions are interpolated.
   Step 2 (and without movement): the end state. The finished parts of the paths are kept on a second
   canvas, so a frame only draws the stars and the part of the paths that is under way. */
(() => {
'use strict';
const { clamp, lerp, ease, fmt, A, mix } = U;
const nth = n => n + (n % 100 > 10 && n % 100 < 14 ? 'th' : ['th', 'st', 'nd', 'rd'][n % 10] || 'th');

SCENES.fullrun = {
  steps: 2,
  loop: step => step === 1,
  init(D) {
    const bin = atob(D.flow.xy), bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    return { q: new Uint16Array(bytes.buffer), X: new Float32Array(D.flow.n), Y: new Float32Array(D.flow.n), off: null, key: '', bins: 0 };
  },
  draw(g, s) {
    const { ctx, C } = g, D = s.D, R = D.full, F = D.flow, st = SCENES.fullrun.state, { q, X, Y } = st, n = F.n, K = F.frames.length, nb = F.bench.n;
    const ALL = .3, RUN = 3.4, PLAY = 12, HOLD = 6, PER = RUN + PLAY + HOLD;
    const t = s.step === 0 ? 0 : s.step === 1 && (s.live || s.frozen) ? s.t % PER : PER;
    const reveal = ease((t - ALL) / 1.8), p = clamp((t - RUN) / PLAY), step = p * R.steps;       // the other stars appear; share of the run shown

    /* the dense core, seen along z, across the whole slide */
    const y0 = 112, H = 520, V = F.view, k = H / (2 * V.half_y), mx = U.W / 2, my = y0 + H / 2;
    const ax = 2 * V.range_x / 65535, ay = 2 * V.range_y / 65535;
    const px = v => mx + (v * ax - V.range_x) * k, py = v => my - (v * ay - V.range_y) * k;
    const f = p * (K - 1), full = Math.min(K - 1, Math.floor(f + 1e-9)), i0 = Math.min(K - 2, full), w = f - i0, a0 = i0 * n * 2, a1 = a0 + n * 2;
    const ramp = v => mix(mix(C.bg, C.blue, .38), mix(C.blue, C.ink, .4), clamp(v));              // the colour of time, 0 to 1
    for (let i = 0; i < n; i++) { const j = 2 * i; X[i] = px(lerp(q[a0 + j], q[a1 + j], w)); Y[i] = py(lerp(q[a0 + j + 1], q[a1 + j + 1], w)); }
    const paths = (c, b, live) => {                          // the part of every path that belongs to key frame b to b + 1
      const b0 = b * n * 2, b1 = b0 + n * 2;
      c.strokeStyle = ramp((b + .5) / (K - 1)); c.lineWidth = .8; c.lineCap = 'butt'; c.beginPath();
      for (let i = 0; i < n; i++) { const j = 2 * i;
        c.moveTo(px(q[b0 + j]), py(q[b0 + j + 1]));
        if (live) c.lineTo(X[i], Y[i]); else c.lineTo(px(q[b1 + j]), py(q[b1 + j + 1])); }
      c.stroke();
    };
    ctx.save(); ctx.beginPath(); ctx.rect(0, y0, U.W, H); ctx.clip();
    if (p > 0) {
      const cv = ctx.canvas, key = cv.width + 'x' + cv.height + (C.dark ? 'd' : 'l'), kk = cv.width / U.W;
      if (!st.off) st.off = document.createElement('canvas');
      if (st.key !== key || st.bins > full) { st.off.width = cv.width; st.off.height = cv.height; st.key = key; st.bins = 0; }
      const o = st.off.getContext('2d'); o.setTransform(kk, 0, 0, kk, 0, 0);
      for (; st.bins < full; st.bins++) paths(o, st.bins, false);
      ctx.drawImage(st.off, 0, 0, U.W, U.H);
      if (full < K - 1) paths(ctx, full, true);
    }
    const dots = (from, to, alpha, size) => { if (alpha <= 0) return; ctx.fillStyle = A(C.ink, alpha); ctx.beginPath();
      for (let i = from; i < to; i++) ctx.rect(X[i] - size / 2, Y[i] - size / 2, size, size); ctx.fill(); };
    dots(nb, n, .9 * reveal, 1.5); dots(0, nb, 1, lerp(1.9, 1.5, reveal));                       // the benchmark stars come first in the sample
    ctx.restore();
    g.line(0, y0 - .5, U.W, y0 - .5, { color: C.line, lw: 1, cap: 'butt' }); g.line(0, y0 + H + .5, U.W, y0 + H + .5, { color: C.line, lw: 1, cap: 'butt' });

    /* the benchmark subset, until the run starts */
    const ring = 1 - clamp((t - RUN + .8) / .8), bx = mx + (F.bench.x - V.cx) * k, by = my - (F.bench.y - V.cy) * k, br = F.bench.r * k;
    g.circle(bx, by, br + 4, { stroke: C.blue, lw: 1.5, alpha: ring });
    g.text('N = ' + fmt(F.bench.stars), bx + br * .7071 + 9, by - br * .7071 - 7, { size: 14, weight: 650, halo: 5, alpha: ring });

    /* what the picture shows now */
    let big, sub;
    if (t < ALL) { big = fmt(F.bench.stars) + ' stars'; sub = `our benchmark subset · a serial step takes ${D.scal.serial_5000} s`; }
    else if (t < RUN) { big = fmt(Math.round(lerp(F.bench.stars, F.n_total, reveal))) + ' stars'; sub = `all usable stars · a serial step would take ≈ ${D.scal.all_hours} h`; }
    else { const fi = Math.min(R.frame_step.length - 2, Math.floor(step / 100)), left = Math.round(lerp(R.frame_stars[fi], R.frame_stars[fi + 1], step / 100 - fi));
      big = Math.round(p * R.myr) + ' Myr'; sub = `step ${fmt(Math.round(step / 100) * 100)} · ${fmt(left)} stars · ${Math.round(R.step_s)} s per step`; }
    g.rect(52, y0 + 12, Math.max(g.tw(big, 30, 700), g.tw(sub, 14)) + 28, 74, { fill: A(C.bg, .9), r: 6 });
    g.text(big, 66, y0 + 48, { size: 30, weight: 700 });
    g.text(sub, 66, y0 + 72, { size: 14, color: C.ink2 });
    const note = `Every ${nth(F.every)} star of the dense core, seen along z` + (p > 0 ? ' · a path takes the colour of the time' : '');
    g.rect(52, y0 + H - 40, g.tw(note, 13.5) + 28, 28, { fill: A(C.bg, .9), r: 6 });
    g.text(note, 66, y0 + H - 21, { size: 13.5, color: C.ink2 });
    const bar = 200 * k, sx = U.W - 64;                      // scale
    g.rect(sx - bar - 14, y0 + H - 52, bar + 28, 40, { fill: A(C.bg, .9), r: 6 });
    g.line(sx - bar, y0 + H - 24, sx, y0 + H - 24, { color: C.ink, lw: 2, cap: 'butt' });
    g.text('200 pc', sx - bar / 2, y0 + H - 31, { size: 13, color: C.ink2, align: 'center' });

    /* the time axis: one block per job, in the colour its part of the paths has */
    const tx = 64, tw = 1152, ty = y0 + H + 14;
    ctx.save(); ctx.globalAlpha *= reveal;                       // the strip comes with the full set, not before
    let job = p > 0 ? R.seg.length : 0;
    R.seg.forEach(([from, to], i) => {
      const xa = tx + from / R.steps * tw, wb = (to - from) / R.steps * tw - 2, done = p > 0 ? clamp((step - from) / (to - from)) : 0;
      g.rect(xa, ty, wb, 8, { fill: mix(C.bg, C.ink3, .4) });
      if (done > 0) g.rect(xa, ty, wb * done, 8, { fill: ramp((from + to) / 2 / R.steps) });
      if (p > 0 && step >= from && step < to) job = i + 1;
    });
    g.text('0 Myr', tx, ty + 26, { size: 13, color: C.ink2 });
    g.text((job ? `job ${job} of ${R.jobs}` : `${R.jobs} jobs in a chain`) + ' · each job restarts from a snapshot', tx + tw / 2, ty + 26, { size: 13, color: C.ink2, align: 'center' });
    g.text(Math.round(R.myr) + ' Myr', tx + tw, ty + 26, { size: 13, color: C.ink2, align: 'right' });
    ctx.restore();
  },
};
})();
