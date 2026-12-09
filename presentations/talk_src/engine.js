/* Deck engine: text is plain HTML (elements with data-b="k" appear on build step k); figures are drawn
   on one canvas, one scene per slide: SCENES[name] = { steps, anim, loop(step), init(D), draw(g, s) }.
   Most figures are static. Two kinds of movement, both only to show a process:
   - loop(step) returns true: the scene is redrawn every frame on that step (s.t = seconds since the
     step started, s.live = true); the scene repeats its sequence and rests in its end state otherwise.
   - anim: seconds: redrawn for that long after a step forward, then the end state stays.
   Without movement (other steps, reduced motion, key M) s.live is false and the end state is drawn.
   Hash: #N slide, #N.k step, #N.all, optional @seconds freezes the time (for checking a frame).
   Theme: light; ?theme=dark or the key T switches. */
(() => {
'use strict';
const W = 1280, H = 720;
const $ = (q, r = document) => r.querySelector(q), $$ = (q, r = document) => [...r.querySelectorAll(q)];
const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));
const lerp = (a, b, t) => a + (b - a) * t;
const ease = t => { t = clamp(t); return t < .5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2; };
const easeOut = t => 1 - Math.pow(1 - clamp(t), 3);
const fmt = (v, d = 0) => (+v).toLocaleString('en-US', { minimumFractionDigits: d, maximumFractionDigits: d });
function rng(seed) { let a = seed >>> 0; return () => { a |= 0; a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }
const hex = h => { h = h.trim().replace('#', ''); if (h.length === 3) h = [...h].map(c => c + c).join(''); return [0, 2, 4].map(i => parseInt(h.slice(i, i + 2), 16)); };
const A = (c, a) => { const [r, g, b] = Array.isArray(c) ? c : hex(c); return `rgba(${r},${g},${b},${a})`; };
const mix = (c1, c2, t) => { const a = hex(c1), b = hex(c2); return '#' + a.map((v, i) => Math.round(lerp(v, b[i], t)).toString(16).padStart(2, '0')).join(''); };
window.U = { clamp, lerp, ease, easeOut, fmt, rng, A, mix, W, H };
window.SCENES = {};

const stage = $('#stage'), cv = $('#cv'), ctx = cv.getContext('2d');
const slides = $$('section.slide');
const C = {}, F = {};
function readTheme() {
  const cs = getComputedStyle(document.documentElement);
  for (const k of ['bg', 'panel', 'line', 'ink', 'ink2', 'ink3', 'blue', 'orange', 'yellow', 'green', 'red', 'violet', 'grey']) C[k] = cs.getPropertyValue('--' + k).trim();
  F.sans = cs.getPropertyValue('--sans').trim(); F.mono = cs.getPropertyValue('--mono').trim();
  C.dark = document.documentElement.dataset.theme === 'dark';
}

/* ---------- drawing helpers (stage coordinates, 1280 x 720) ---------- */
const g = {
  ctx, C, F,
  font(size, weight = 500, fam = 'sans') { ctx.font = `${weight} ${size}px ${F[fam] || F.sans}`; },
  tw(str, size, weight = 500, fam = 'sans') { g.font(size, weight, fam); return ctx.measureText(str).width; },
  text(str, x, y, o = {}) {
    const { size = 16, weight = 500, color = C.ink, align = 'left', base = 'alphabetic', fam = 'sans', alpha = 1, halo = 0 } = o;
    if (alpha <= 0) return 0;
    ctx.save(); ctx.globalAlpha *= alpha; g.font(size, weight, fam); ctx.textAlign = align; ctx.textBaseline = base;
    if (o.ls) ctx.letterSpacing = o.ls;
    if (halo) { ctx.lineWidth = halo; ctx.strokeStyle = C.bg; ctx.lineJoin = 'round'; ctx.strokeText(str, x, y); }
    ctx.fillStyle = color; ctx.fillText(str, x, y); const w = ctx.measureText(str).width; ctx.restore(); return w;
  },
  /* big number + unit + small label underneath; x is the left edge (or centre / right edge with align) */
  stat(x, y, v, unit, label, o = {}) {
    const { size = 50, color = C.ink, align = 'left', alpha = 1, weight = 700 } = o;
    if (alpha <= 0) return;
    const us = o.usize || Math.max(15, size * .38), gap = unit ? size * .16 : 0;
    const wv = g.tw(String(v), size, weight), wu = unit ? g.tw(unit, us, 600) : 0, tot = wv + gap + wu;
    const x0 = align === 'center' ? x - tot / 2 : align === 'right' ? x - tot : x;
    g.text(String(v), x0, y, { size, weight, color, alpha });
    if (unit) g.text(unit, x0 + wv + gap, y, { size: us, weight: 600, color: C.ink2, alpha });
    if (label) g.text(label, align === 'center' ? x : align === 'right' ? x : x0, y + Math.max(22, size * .46), { size: o.lsize || 15, weight: 500, color: C.ink2, align, alpha });
  },
  rect(x, y, w, h, o = {}) {
    const { fill, stroke, r = 0, lw = 1.5, alpha = 1, dash } = o;
    if (alpha <= 0 || w <= 0 || h <= 0) return;
    ctx.save(); ctx.globalAlpha *= alpha; ctx.beginPath();
    if (r) ctx.roundRect(x, y, w, h, Math.min(r, w / 2, h / 2)); else ctx.rect(x, y, w, h);
    if (fill) { ctx.fillStyle = fill; ctx.fill(); }
    if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = lw; if (dash) ctx.setLineDash(dash); ctx.stroke(); }
    ctx.restore();
  },
  panel(x, y, w, h, o = {}) { g.rect(x, y, w, h, Object.assign({ fill: C.panel, stroke: C.line, r: 14, lw: 1 }, o)); },
  line(x1, y1, x2, y2, o = {}) {
    const { color = C.ink2, lw = 1.5, alpha = 1, dash, cap = 'round' } = o;
    if (alpha <= 0) return;
    ctx.save(); ctx.globalAlpha *= alpha; ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2);
    ctx.strokeStyle = color; ctx.lineWidth = lw; ctx.lineCap = cap; if (dash) ctx.setLineDash(dash); ctx.stroke(); ctx.restore();
  },
  poly(pts, o = {}) {
    const { color = C.ink2, lw = 2, alpha = 1, fill, close = false, dash } = o;
    if (alpha <= 0 || pts.length < 2) return;
    ctx.save(); ctx.globalAlpha *= alpha; ctx.beginPath(); pts.forEach(([x, y], i) => i ? ctx.lineTo(x, y) : ctx.moveTo(x, y));
    if (close) ctx.closePath(); if (fill) { ctx.fillStyle = fill; ctx.fill(); }
    if (lw) { ctx.strokeStyle = color; ctx.lineWidth = lw; ctx.lineJoin = 'round'; ctx.lineCap = 'round'; if (dash) ctx.setLineDash(dash); ctx.stroke(); }
    ctx.restore();
  },
  circle(x, y, r, o = {}) {
    const { fill, stroke, lw = 1.5, alpha = 1 } = o;
    if (alpha <= 0 || r <= 0) return;
    ctx.save(); ctx.globalAlpha *= alpha; ctx.beginPath(); ctx.arc(x, y, r, 0, 6.2832);
    if (fill) { ctx.fillStyle = fill; ctx.fill(); } if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = lw; if (o.dash) ctx.setLineDash(o.dash); ctx.stroke(); } ctx.restore();
  },
  arc(x, y, r, a0, a1, o = {}) {
    const { color = C.ink2, lw = 2, alpha = 1, cap = 'round' } = o;
    if (alpha <= 0 || a1 === a0) return;
    ctx.save(); ctx.globalAlpha *= alpha; ctx.beginPath(); ctx.arc(x, y, r, a0, a1, a1 < a0);
    ctx.strokeStyle = color; ctx.lineWidth = lw; ctx.lineCap = cap; ctx.stroke(); ctx.restore();
  },
  arrow(x1, y1, x2, y2, o = {}) {
    const { color = C.ink2, lw = 2, alpha = 1, head = 9 } = o;
    if (alpha <= 0) return;
    const a = Math.atan2(y2 - y1, x2 - x1);
    g.line(x1, y1, x2 - Math.cos(a) * head * .6, y2 - Math.sin(a) * head * .6, { color, lw, alpha, dash: o.dash });
    g.poly([[x2, y2], [x2 - head * Math.cos(a - .42), y2 - head * Math.sin(a - .42)], [x2 - head * Math.cos(a + .42), y2 - head * Math.sin(a + .42)]], { fill: color, lw: 0, close: true, alpha });
  },
  tick(x, y, s, color, p = 1) {            // check mark drawn progressively
    if (p <= 0) return; const a = [x - s * .5, y], b = [x - s * .12, y + s * .38], c = [x + s * .55, y - s * .42];
    const p1 = clamp(p * 2), p2 = clamp(p * 2 - 1), pts = [a, [lerp(a[0], b[0], p1), lerp(a[1], b[1], p1)]];
    if (p2 > 0) pts.push([lerp(b[0], c[0], p2), lerp(b[1], c[1], p2)]);
    g.poly(pts, { color, lw: Math.max(2.5, s * .2) });
  },
  cross(x, y, s, color, p = 1) {
    if (p <= 0) return; const h = s * .42, p1 = clamp(p * 2), p2 = clamp(p * 2 - 1), lw = Math.max(2.5, s * .2);
    g.line(x - h, y - h, lerp(x - h, x + h, p1), lerp(y - h, y + h, p1), { color, lw });
    if (p2 > 0) g.line(x + h, y - h, lerp(x + h, x - h, p2), lerp(y - h, y + h, p2), { color, lw });
  },
  chip(x, y, label, color, o = {}) {       // small legend mark + label
    const { alpha = 1, size = 15 } = o;
    g.rect(x, y - 9, 14, 14, { fill: color, r: 4, alpha }); return 22 + g.text(label, x + 22, y + 3, { size, color: o.ink || C.ink2, alpha, weight: o.weight || 500 });
  },
};

/* ---------- state ---------- */
const mq = matchMedia('(prefers-reduced-motion: reduce)');
let motion = !mq.matches, frozen = null;
let cur = 0, step = 0, stepStart = 0, slideStart = 0, clock = 0, dirty = true, scale = 1, back = false;
const nSteps = i => { const sc = SCENES[slides[i].dataset.scene]; return Math.max(sc && sc.steps || 0, ...$$('[data-b]', slides[i]).map(e => +e.dataset.b)); };

function fit() {
  scale = Math.min(innerWidth / W, innerHeight / H);
  stage.style.transform = `scale(${scale})`;
  const k = Math.min(3, scale * (devicePixelRatio || 1));
  cv.width = Math.round(W * k); cv.height = Math.round(H * k); cv._k = k; dirty = true;
}

function show(i, k, o = {}) {
  i = clamp(i, 0, slides.length - 1);
  const changed = i !== cur || o.force;
  cur = i; step = clamp(k === 'all' ? nSteps(i) : k, 0, nSteps(i));
  slides.forEach((s, j) => s.classList.toggle('on', j === cur));
  $$('[data-b]', slides[cur]).forEach(e => e.classList.toggle('in', +e.dataset.b <= step));
  const now = performance.now() / 1000;
  back = !!o.back; stepStart = now; if (changed) slideStart = now;
  frozen = o.frozen ?? null;
  const sc = SCENES[slides[cur].dataset.scene]; if (sc && sc.enter) sc.enter();
  ui(); dirty = true;
  if (!o.keepHash) history.replaceState(null, '', '#' + cur + (step ? '.' + step : ''));
}
const next = () => step < nSteps(cur) ? show(cur, step + 1) : cur < slides.length - 1 && show(cur + 1, 0);
const prev = () => step > 0 ? show(cur, step - 1, { back: true }) : cur > 0 && show(cur - 1, 'all', { back: true });

/* ---------- rail, counter, controls ---------- */
const rail = $('#rail'), blocks = (rail.dataset.blocks || '').split('|');
blocks.forEach((b, i) => { const el = document.createElement('button'); el.innerHTML = `<i></i><span>${b}</span>`; el.title = b;
  el.onclick = () => { const j = slides.findIndex(s => +s.dataset.block === i + 1); if (j >= 0) show(j, 0); }; rail.append(el); });
function ui() {
  const b = +slides[cur].dataset.block || 0;
  rail.classList.toggle('hide', slides[cur].classList.contains('title'));
  [...rail.children].forEach((el, i) => { el.classList.toggle('cur', i + 1 === b); el.classList.toggle('done', b > 0 && i + 1 < b); });
  $('#ctl .pos').textContent = `${cur + 1} / ${slides.length}`;
  const n = nSteps(cur); $('#ctl .dots').innerHTML = n ? Array.from({ length: n + 1 }, (_, i) => `<i class="${i <= step ? 'on' : ''}"></i>`).join('') : '';
}
function theme(t) { document.documentElement.dataset.theme = t; readTheme(); dirty = true; }
$('#b-prev').onclick = prev; $('#b-next').onclick = next;
$('#b-theme').onclick = () => theme(C.dark ? 'light' : 'dark');
$('#b-full').onclick = () => document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen?.();
addEventListener('keydown', e => {
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  const k = e.key;
  if (['ArrowRight', ' ', 'Enter', 'PageDown', 'ArrowDown'].includes(k)) next();
  else if (['ArrowLeft', 'PageUp', 'Backspace', 'ArrowUp'].includes(k)) prev();
  else if (k === 'Home') show(0, 0); else if (k === 'End') show(slides.length - 1, 0);
  else if (k === 't' || k === 'T') $('#b-theme').click(); else if (k === 'f' || k === 'F') $('#b-full').click();
  else if (k === 'a' || k === 'A') show(cur, 'all'); else if (k === 'r' || k === 'R') show(cur, step, { force: true });
  else if (k === 'm' || k === 'M') { motion = !motion; show(cur, step); }
  else return;
  e.preventDefault();
});
function fromHash() {
  const m = /^#(\d+)(?:\.(\d+|all))?(?:@([\d.]+))?$/.exec(location.hash);
  if (!m) return show(0, 0, { keepHash: true, force: true });
  show(+m[1], m[2] === 'all' ? 'all' : +(m[2] || 0), { keepHash: true, force: true, frozen: m[3] != null ? +m[3] : null, back: m[2] === 'all' && m[3] == null });
}
addEventListener('hashchange', fromHash); addEventListener('resize', fit);
mq.addEventListener?.('change', () => { motion = !mq.matches; dirty = true; });

/* ---------- frame loop ---------- */
const S = { D: null, C, W, H };
function frame(ms) {
  requestAnimationFrame(frame);
  const now = performance.now() / 1000, sc = SCENES[slides[cur].dataset.scene];      // same clock as show()
  const loop = !!sc && !!sc.loop && sc.loop(step);
  const live = motion && frozen == null && !!sc && (loop || (!back && !!sc.anim && now - stepStart < sc.anim));
  if (!live && !dirty) return;
  dirty = live;                               // one more frame after the movement ends, then idle
  const k = cv._k; ctx.setTransform(k, 0, 0, k, 0, 0); ctx.clearRect(0, 0, W, H);
  if (!sc) return;
  const t = frozen != null ? frozen : live ? now - stepStart : 1e3;
  S.t = t; S.step = step; S.live = live; S.frozen = frozen != null;
  S.p = (delay = 0, dur = .7) => ease((t - delay) / dur);
  ctx.save();
  try { sc.draw(g, S); } catch (err) { console.error('scene ' + slides[cur].dataset.scene + ': ' + err.message); }
  ctx.restore();
}
window.DECK = { start(D) {
  S.D = D;
  document.documentElement.dataset.theme = new URLSearchParams(location.search).get('theme') === 'dark' ? 'dark' : 'light';
  readTheme(); fit();
  for (const [name, sc] of Object.entries(SCENES)) if (sc.init) try { sc.state = sc.init(D); } catch (err) { console.error('init ' + name + ': ' + err.message); }
  slides.forEach(s => { if (s.dataset.scene && !SCENES[s.dataset.scene]) console.error('no scene: ' + s.dataset.scene); });
  fromHash(); requestAnimationFrame(frame);
} };
})();
