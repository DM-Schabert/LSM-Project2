/* Figures, part 3: communication (block 7): size against number of messages, and the four schemes, one per step of the
   slide: each plays once, beat by beat (messages, then a kernel call), and rests in its end state. */
(() => {
'use strict';
const { clamp, lerp, ease, fmt, A, mix } = U;

/* ---------- block 7a: is it the size or the number of messages? ----------
   One µs axis for all bars. Step 0: what it costs to start one small message.
   Step 1: one message with 171 times the bytes. Step 2: 23 small messages, one after the other
   (one ring exchange on 24 ranks), drawn as 23 segments: every segment is one message. */
SCENES.latency = {
  steps: 2,
  draw(g, s) {
    const { C } = g, M = s.D.msg, x0 = 272, w = 380, max = M.comm_ring, o = { x0, w, max, h: 24 };
    const run = s.live || s.frozen, yA = 214, yB = 384, endA = yA + 3 * 24 + 2 * 16 + 7;
    const yAx = s.step < 1 ? endA : s.step < 2 ? yB + 66 : yB + 122;   // the axis sits under the last group shown
    for (let v = 0; v <= 40; v += 10) {                      // the shared axis
      const x = x0 + v / max * w;
      if (v) { g.line(x, yA - 7, x, endA, { color: C.line, lw: 1, cap: 'butt' }); if (s.step >= 1) g.line(x, yB - 7, x, yAx, { color: C.line, lw: 1, cap: 'butt' }); }
      g.text(v + (v === 40 ? ' µs' : ''), x, yAx + 18, { size: 12.5, color: C.ink2, align: 'center' });
    }
    LIB.head(g, `One message of ${M.small_bytes} bytes · ping-pong, one way`, 64, 196);
    LIB.hbars(g, ['Within a socket', 'Across sockets', 'Across nodes'].map((label, i) =>
      ({ label, v: M.lat[i], text: M.lat[i].toFixed(1) + ' µs', color: C.orange })), Object.assign({ y0: yA, gap: 16 }, o));
    if (s.step < 1) return;
    LIB.head(g, 'Size or number? · across sockets', 64, 366);
    const big = M.rows[1].big, n = M.ring_n, seg = M.comm_ring / n;
    const k = s.step === 2 && run ? Math.max(0, Math.min(n, Math.floor((s.t - .3) / .1) + 1)) : n;
    const rows = [{ label: `1 message · ${M.big_bytes / 1024} KB`, sub: M.bytes_x + '× the bytes', v: big, text: big.toFixed(1) + ' µs', color: C.orange }];
    if (s.step >= 2) rows.push({ label: `${n} messages · ${M.ring_bytes} bytes`, sub: 'one ring exchange on 24 ranks', v: k * seg,
      parts: Array.from({ length: k }, () => [seg, C.orange]), text: !k ? '' : k < n ? k + ' sent' : Math.round(M.comm_ring) + ' µs' });
    LIB.hbars(g, rows, Object.assign({ y0: yB, gap: 32 }, o));
  },
};

/* ---------- block 7b: the four schemes, one at a time ----------
   Six ranks on two nodes. Every rank has six slots, one per block of star positions (a block is the
   stars of one rank). A slot shows where the pull of that block on the rank's own stars stands:
   in memory, in the kernel, or added. Every step of the slide plays one scheme once, beat by beat,
   and then rests in its end state: an orange frame is one collective call among the framed ranks,
   an orange square a block on its way from one rank to another, blue a kernel call. Every beat leaves
   a bead under the name of the scheme, so the four rows of beads compare the schemes
   (a blue bead = one kernel call on every rank). */
SCENES.schemes = {
  steps: 3, anim: 10.5,
  draw(g, s) {
    const { C } = g, P = 6, LEAD = .6, FL = .78;
    const EMPTY = 0, MEM = 1, NEW = 2, RUN = 3, DONE = 4;
    const col = [mix(C.bg, C.ink3, .16), mix(C.bg, C.ink3, .55), C.orange, C.blue, mix(C.bg, C.blue, .36)];
    const all = [0, 1, 2, 3, 4, 5], node = i => i / 3 | 0;
    const mates = i => [0, 1, 2].map(l => 3 * node(i) + l), others = i => [0, 1, 2].map(l => 3 * (1 - node(i)) + l);
    const tile = i => [2 * (i % 3), 2 * (i % 3) + 1];                 // 2D grid: the column block of rank (row, column)
    const kern = (use, round, it, d = 1.6) => ({ k: 'kern', d, use, round, it });
    const SCH = [
      { name: 'Allgather', end: '1 round per step', sub: 'every rank holds all positions', own: i => [i],
        items: [['coll', 'Allgatherv over all ranks:', 'every rank gets all positions'], ['kern', 'One kernel call per rank']],
        beats: [{ k: 'coll', d: 1.9, round: 1, it: 0, frames: [all], get: i => all.filter(j => j !== i) }, kern(() => all, 1, 1, 1.9)] },
      { name: '2D grid', end: '1 round per step', sub: '2 collective calls, smaller messages', own: mates, topo: 'grid',
        items: [['coll', 'Allgatherv in each grid column:', 'a third of the positions'], ['kern', 'One kernel call per rank'],
                ['coll', 'Allreduce in each grid row:', 'the partial forces are added']],
        beats: [{ k: 'coll', d: 1.7, round: 1, it: 0, frames: [[0, 3], [1, 4], [2, 5]], get: tile }, kern(tile, 1, 1),
                { k: 'coll', d: 1.7, round: 1, it: 2, frames: [[0, 1, 2], [3, 4, 5]], get: i => all.filter(j => !tile(i).includes(j)), to: DONE }] },
      { name: 'Hierarchical ring', end: '2 rounds per step', sub: 'one round per node (here 2)', own: i => [i], topo: 'pairs',
        items: [['shm', 'The node’s block lies in shared memory'], ['kern', 'Kernel call on the own node’s block'],
                ['p2p', 'Each rank sends its block to its', 'partner on the other node'], ['kern', 'Kernel call on the visiting node block']],
        beats: [{ k: 'shm', d: 1.3, round: 1, it: 0, get: i => mates(i).filter(j => j !== i), to: MEM }, kern(mates, 1, 1),
                { k: 'p2p', d: 1.9, round: 2, it: 2, moves: all.map(i => [i, (i + 3) % P, i]), get: others }, kern(others, 2, 3)] },
      { name: 'Ring', end: '6 rounds per step', sub: 'one round per rank (here 6)', own: i => [i], topo: 'ring',
        items: [['kern', 'Round 1: kernel call on the own block'], ['p2p', 'Rounds 2–6: every block moves on', 'to the next rank'],
                ['kern', 'and a kernel call on the visiting block']],
        beats: [kern(i => [i], 1, 0, 1.1)].concat(...[1, 2, 3, 4, 5].map(q => [
          { k: 'p2p', d: .85, round: q + 1, it: 1, moves: all.map(i => [i, (i + 1) % P, (i - q + 1 + P) % P]), get: i => [(i - q + P) % P] },
          kern(i => [(i - q + P) % P], q + 1, 2, .75)])) },
    ];
    const k = clamp(s.step, 0, SCH.length - 1), sch = SCH[k];

    /* where the scheme stands: beat b at phase ph, or the end state */
    const T = s.live || s.frozen ? s.t - LEAD : 1e3;
    let b = 0, acc = 0;
    while (b < sch.beats.length && T >= acc + sch.beats[b].d) acc += sch.beats[b++].d;
    const end = b >= sch.beats.length, cur = end ? null : sch.beats[b], on = !!cur && T >= 0, ph = on ? clamp((T - acc) / cur.d) : 0;
    const calls = sch.beats.slice(0, end ? sch.beats.length : b + (on ? 1 : 0)).filter(bt => bt.k === 'kern').length;
    const run = on && cur.k === 'kern' ? Math.min(ease(ph / .2), 1 - ease((ph - .8) / .2)) : 0;

    /* the four schemes: name, a bead per beat, the number of kernel calls once the step is done */
    SCH.forEach((p, n) => {
      const x = 64 + n * 296, here = n === k, shown = n < k || (here && end) ? p.beats.length : here ? b + (on ? 1 : 0) : 0;
      g.text(p.name, x, 186, { size: 16, weight: here ? 700 : 600, color: n <= k ? C.ink : C.ink3 });
      p.beats.slice(0, shown).forEach((bt, m) => {
        const a = here && !end && m === b ? ease(ph * 6) : 1, cx = x + 5 + m * 15, cy = 204;
        if (bt.k === 'kern') g.rect(cx - 5, cy - 5, 10, 10, { fill: C.blue, r: 2.5, alpha: a });
        else g.circle(cx, cy, 4.5, { fill: bt.k === 'shm' ? col[MEM] : C.orange, alpha: a });
      });
      if (n < k || (here && end)) { const nk = p.beats.filter(bt => bt.k === 'kern').length;
        g.text(nk + (nk === 1 ? ' kernel call' : ' kernel calls'), x + 264, 208, { size: 13, color: C.ink2, align: 'right' }); }
      g.line(x, 223, x + 264, 223, { color: here ? C.ink : C.line, lw: here ? 2.5 : 1, cap: 'butt' });
    });

    /* the stage: two nodes, three ranks each (the ring is drawn as a loop: 0 1 2 above, 5 4 3 below) */
    const SX = 64, SW = 756, NY = [238, 382], NH = 128, BW = 216, BH = 82, GAP = 36, SL = 28, SP = 32;
    const colOf = i => sch.topo === 'ring' && i >= 3 ? 5 - i : i % 3;
    const bx = i => SX + 18 + colOf(i) * (BW + GAP), by = i => NY[node(i)] + (node(i) ? 12 : 34);     // node labels: above the upper row, below the lower one
    const sx = (i, j) => bx(i) + 14 + j * SP, sy = i => by(i) + 40;
    const shared = sch.topo === 'pairs';
    NY.forEach((y, m) => {
      g.rect(SX, y, SW, NH, { fill: A(C.ink3, shared ? .14 : .06), stroke: C.line, lw: 1, r: 10 });
      g.text('node ' + (m + 1) + (shared ? ' · one shared-memory window' : sch.topo === 'grid' ? ' · grid row ' + (m + 1) : ''), SX + 18, m ? y + NH - 11 : y + 20, { size: 12.5, color: C.ink2 });
    });
    const link = (a, c, arrow) => {                                    // between two neighbouring boxes
      const ax = bx(a) + BW / 2, ay = by(a) + BH / 2, cx = bx(c) + BW / 2, cy = by(c) + BH / 2, hx = Math.sign(cx - ax), hy = Math.sign(cy - ay);
      const x1 = ax + hx * (BW / 2 + 5), y1 = ay + hy * (BH / 2 + 5), x2 = cx - hx * (BW / 2 + 5), y2 = cy - hy * (BH / 2 + 5);
      if (arrow) g.arrow(x1, y1, x2, y2, { color: C.ink3, lw: 1.5, head: 8 }); else g.line(x1, y1, x2, y2, { color: C.ink3, lw: 1.5 });
    };
    if (sch.topo === 'ring') all.forEach(i => link(i, (i + 1) % P, true));
    if (sch.topo === 'grid') { [0, 1, 3, 4].forEach(i => link(i, i + 1)); [0, 1, 2].forEach(i => link(i, i + 3)); }
    if (sch.topo === 'pairs') [0, 1, 2].forEach(i => { link(i, i + 3, true); link(i + 3, i, true); });

    const state = all.map(i => { const a = Array(P).fill(EMPTY); sch.own(i).forEach(j => { a[j] = MEM; }); return a; });
    sch.beats.slice(0, b).forEach(bt => all.forEach(i => (bt.k === 'kern' ? bt.use(i) : bt.get(i)).forEach(j => { state[i][j] = bt.k === 'kern' ? DONE : bt.to ?? NEW; })));
    const slot = (i, j) => {                                           // the colour of slot j of rank i right now
      const c0 = col[state[i][j]];
      if (!on) return c0;
      if (cur.k === 'kern') return !cur.use(i).includes(j) ? c0 : ph < .8 ? mix(c0, col[RUN], ease(ph / .2)) : mix(col[RUN], col[DONE], ease((ph - .8) / .2));
      if (!cur.get(i).includes(j)) return c0;
      if (cur.k === 'p2p') return mix(c0, col[NEW], ease((ph - FL) / (1 - FL)));
      if (cur.to === DONE) return ph < .5 ? mix(c0, col[NEW], ease(ph / .45)) : mix(col[NEW], col[DONE], ease((ph - .55) / .45));
      return mix(c0, col[cur.to ?? NEW], ease((ph - .1) / .6));
    };
    all.forEach(i => {
      const x = bx(i), y = by(i), own = sch.own(i);
      g.rect(x, y, BW, BH, { fill: mix(C.bg, C.blue, .09 * run), stroke: mix(C.ink3, C.blue, run), lw: 1.5 + run, r: 8 });
      g.text('rank ' + i, x + 14, y + 25, { size: 14, weight: 650 });
      if (calls) g.text(calls + (calls === 1 ? ' kernel call' : ' kernel calls'), x + BW - 14, y + 25, { size: 13, color: C.ink2, align: 'right' });
      all.forEach(j => {
        g.rect(sx(i, j), sy(i), SL, SL, { fill: slot(i, j), r: 5 });
        if (own.includes(j)) g.rect(sx(i, j) + 1, sy(i) + 1, SL - 2, SL - 2, { stroke: C.ink, lw: 2, r: 4.5 });
      });
    });
    if (on && cur.frames) {                                            // one collective call among the framed ranks
      const a = Math.min(ease(ph / .15), 1 - ease((ph - .8) / .2));
      cur.frames.forEach(grp => {
        const xs = grp.map(bx), ys = grp.map(by), x0 = Math.min(...xs) - 7, y0 = Math.min(...ys) - 7;
        g.rect(x0, y0, Math.max(...xs) + BW + 7 - x0, Math.max(...ys) + BH + 7 - y0, { stroke: C.orange, lw: 3, r: 13, alpha: a });
      });
    }
    if (on && cur.moves) {                                             // blocks on their way from rank to rank
      const f = ease(ph / FL), a = ease(ph * 8);
      cur.moves.forEach(([from, to, j]) => g.rect(lerp(sx(from, j), sx(to, j), f), lerp(sy(from), sy(to), f), SL, SL, { fill: C.orange, stroke: C.bg, lw: 2, r: 5, alpha: a }));
    }

    /* what happens, beat by beat */
    const rx = 868, rounds = Math.max(...sch.beats.map(bt => bt.round));
    g.text(end ? sch.end : `Round ${cur.round} of ${rounds}`, rx, 262, { size: 24, weight: 700 });
    g.text(sch.sub, rx, 286, { size: 14.5, color: C.ink2 });
    let iy = 328;
    sch.items.forEach(([ic, ...lines], n) => {
      const now = on && cur.it === n;
      if (ic === 'coll') g.rect(rx + 1, iy - 12, 13, 13, { stroke: C.orange, lw: 2.2, r: 4 });
      else g.rect(rx, iy - 13, 15, 15, { fill: ic === 'kern' ? C.blue : ic === 'shm' ? col[MEM] : C.orange, r: 4 });
      lines.forEach((ln, m) => g.text(ln, rx + 26, iy + m * 19, { size: 14.5, weight: now ? 650 : 500, color: end || now ? C.ink : C.ink2 }));
      iy += lines.length * 19 + 13;
    });
    g.text('Slots: the blocks of star positions, one per rank', rx, 484, { size: 13, color: C.ink2 });
    g.rect(rx + 1, 495, 12, 12, { stroke: C.ink, lw: 2, r: 3.5 });
    const lw = g.text('the rank’s own stars', rx + 22, 506, { size: 13, color: C.ink2 });
    g.rect(rx + 22 + lw + 18, 494, 14, 14, { fill: col[DONE], r: 4 });
    g.text('their pull is added', rx + 22 + lw + 40, 506, { size: 13, color: C.ink2 });
  },
};
})();
