/* Figures, part 3: communication (block 7): message latency (static) and the four schemes round by round
   (a slow loop: one round = messages, then one kernel call). */
(() => {
'use strict';
const { clamp, lerp, ease, fmt, A } = U;

/* ---------- block 7a: ping-pong latency, and what a larger message costs ---------- */
SCENES.latency = {
  draw(g, s) {
    const { C } = g, D = s.D, M = D.report.msg_big, o = { x0: 236, w: 430, max: M.big_us };
    LIB.head(g, 'Ping-pong, one way · 48-byte message', 64, 196);
    LIB.hbars(g, [['Within a socket', 0], ['Across sockets', 1], ['Across nodes', 2]].map(([label, i]) =>
      ({ label, v: D.msg.lat[i], text: D.msg.lat[i].toFixed(1) + ' µs', color: C.orange })), Object.assign({ y0: 216 }, o));
    if (s.step < 1) return;
    LIB.head(g, 'Across nodes, by message size', 64, 420);
    LIB.hbars(g, [{ label: '48 bytes', v: M.small_us, text: M.small_us.toFixed(1) + ' µs', color: C.orange },
      { label: '10 KB', sub: M.bytes_x + '× the bytes', v: M.big_us, text: '≈ ' + M.big_us + ' µs', color: C.orange }], Object.assign({ y0: 440 }, o));
  },
};

/* ---------- block 7b: four schemes on the same clock ----------
   Eight ranks on two nodes. Every round: messages (orange), then one kernel call on every rank (blue).
   Allgather and the 2D grid need 1 round per step, the ring over nodes 2, the ring one per rank.
   The 2D grid uses two collective calls among fewer ranks: positions are gathered inside each grid
   column before the kernel call, the partial forces are summed inside each grid row after it. */
SCENES.schemes = {
  loop: step => step === 0,
  draw(g, s) {
    const { C } = g, N = 8, DUR = 1.25, PER = N * DUR + 3, M1 = .34, K1 = .68;
    const y = 252, B = 112, GAP = 16, W = 2 * B + GAP, PITCH = (1152 - W) / 3, sq = 32, off = [31, 81], pad = 5;
    const run = s.step === 0 && (s.live || s.frozen), t = run ? s.t % PER : N * DUR + 1;
    const end = t >= N * DUR, k = end ? N : Math.floor(t / DUR), ph = end ? 0 : t / DUR - k;      // rounds done, phase of the current round
    const msg = !end && ph < M1 ? ease(ph / M1) : null;                                           // 1. messages
    const kv = !end && ph >= M1 && ph < K1 ? Math.sin(Math.PI * (ph - M1) / (K1 - M1)) : 0;       // 2. one kernel call on every rank
    const sum = !end && ph >= K1 ? (ph - K1) / (1 - K1) : null;                                   // 3. 2D grid only: its second collective
    const hop = end ? 0 : msg == null ? 1 : msg, pulse = v => Math.sin(Math.PI * v);
    const panels = [
      { id: 'ag', name: 'Allgather', sub: ['1 round per step'], per: 1 },
      { id: '2d', name: '2D grid', sub: ['1 round per step, 2 collective calls:', 'positions per column, forces per row'], per: 1 },
      { id: 'hier', name: 'Ring over nodes', sub: ['2 rounds per step'], per: 2 },
      { id: 'ring', name: 'Ring', sub: ['one round per rank (here 8)'], per: N },
    ];
    panels.forEach((p, i) => {
      const x = 64 + i * PITCH, nodes = [x, x + B + GAP], shared = p.id === 'hier';
      const xs = [nodes[0] + off[0], nodes[0] + off[1], nodes[1] + off[0], nodes[1] + off[1]], ys = [y + off[0], y + off[1]];
      // rank positions in ring order: along the top of both nodes, back along the bottom
      const pos = [[0, 0], [1, 0], [2, 0], [3, 0], [3, 1], [2, 1], [1, 1], [0, 1]].map(([c, r]) => [xs[c], ys[r]]);
      g.text(p.name, x, 192, { size: 16, weight: 650 });
      p.sub.forEach((line, j) => g.text(line, x, 212 + j * 18, { size: 13.5, color: C.ink2 }));
      nodes.forEach((nx, j) => { g.rect(nx, y, B, B, { fill: shared ? A(C.blue, .10) : A(C.ink3, .08), stroke: C.line, lw: 1, r: 6 });
        g.text('node ' + (j + 1) + (shared ? ' · shared' : ''), nx + B / 2, y + B + 17, { size: 12.5, color: C.ink2, align: 'center' }); });
      if (p.id === 'ring') g.poly(pos.concat([pos[0]]), { color: C.ink3, lw: 1 });                 // the ring
      if (p.id === '2d') {                                                                         // the grid: 2 rows of 4 ranks
        xs.forEach(cx => g.line(cx, ys[0], cx, ys[1], { color: C.ink3, lw: 1 }));
        ys.forEach(ry => g.line(xs[0], ry, xs[3], ry, { color: C.ink3, lw: 1 }));
      }
      pos.forEach(([px, py]) => { g.rect(px - sq / 2, py - sq / 2, sq, sq, { fill: C.bg, stroke: C.ink3, lw: 1.5, r: 4 }); g.rect(px - sq / 2, py - sq / 2, sq, sq, { fill: C.blue, r: 4, alpha: kv }); });
      if (p.id === 'ag' && msg != null) {                   // one collective call: everyone with everyone
        const a = pulse(msg), ym = y + B / 2;
        g.line(xs[0], ym, xs[3], ym, { color: C.orange, lw: 2.5, alpha: a });
        pos.forEach(([px, py]) => g.line(px, py < ym ? py + sq / 2 : py - sq / 2, px, ym, { color: C.orange, lw: 2.5, alpha: a }));
      }
      if (p.id === '2d' && msg != null) xs.forEach(cx =>    // first collective: the ranks of one grid column gather the positions they need
        g.rect(cx - sq / 2 - pad, ys[0] - sq / 2 - pad, sq + 2 * pad, ys[1] - ys[0] + sq + 2 * pad, { stroke: C.orange, lw: 2.5, r: 8, alpha: pulse(msg) }));
      if (p.id === '2d' && sum != null) ys.forEach(ry =>    // second collective: the ranks of one grid row add up their partial forces
        g.rect(xs[0] - sq / 2 - pad, ry - sq / 2 - pad, xs[3] - xs[0] + sq + 2 * pad, sq + 2 * pad, { stroke: C.orange, lw: 2.5, r: 8, alpha: pulse(sum) }));
      if (p.id === 'hier') {                                // one block per node goes to the other node
        const f = k % 2 === 0 ? hop : 1 - hop, ax = nodes[0] + B / 2, bx = nodes[1] + B / 2;
        g.circle(lerp(ax, bx, f), ys[0], 6, { fill: C.orange }); g.circle(lerp(bx, ax, f), ys[1], 6, { fill: C.orange });
      }
      if (p.id === 'ring') pos.forEach((a0, j) => {         // every rank passes its visiting block to the next rank
        const b0 = pos[(j + 1) % N];
        g.circle(lerp(a0[0], b0[0], hop), lerp(a0[1], b0[1], hop), 5, { fill: C.orange });
      });
      const steps = Math.floor(k / p.per), cy = y + B + 60;
      const wv = g.text(String(steps), x, cy, { size: 30, weight: 700 }); g.text(steps === 1 ? 'step done' : 'steps done', x + wv + 8, cy, { size: 14, color: C.ink2 });
      g.text(end ? `after ${N} rounds` : `round ${k % p.per + 1} of ${p.per}`, x, cy + 22, { size: 13.5, color: C.ink2 });
    });
    let lx = 64; const ly = 478;
    lx += g.chip(lx, ly, 'messages', C.orange, { size: 13.5 }) + 20; lx += g.chip(lx, ly, 'kernel call', C.blue, { size: 13.5 }) + 20;
    g.text('Schematic with 8 ranks: every round costs one kernel call on every rank.', lx, ly + 3, { size: 13.5, color: C.ink2 });
  },
};
})();
