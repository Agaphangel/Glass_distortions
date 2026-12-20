/* =====================================================================
   GlassVision AI · script.js
   Методика — по пояснительной записке: ГОСТ 33003-2014 (п. 3.3),
   алгоритмы п. 3.5, маска локальных пороков п. 6.4.
   Поворот образца: перпендикулярно камере (90°) → θmin → перпендикулярно (90°).
   Sound removed entirely.
   ===================================================================== */
'use strict';

/* ================= Утилиты ================= */
function $(s, r) { return (r || document).querySelector(s); }
function $all(s, r) { return Array.prototype.slice.call((r || document).querySelectorAll(s)); }
function clamp(v, a, b) { return v < a ? a : (v > b ? b : v); }
function fmt(v, n) { return Number(v).toFixed(n === undefined ? 1 : n); }
function nf(v) { return Number(v).toLocaleString('ru-RU'); }
function esc(s) { return String(s).replace(/[&<>"']/g, function (c) {
  return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]; }); }
function stamp() { return new Date().toISOString().slice(0, 19).replace('T', ' '); }
function raf() { return new Promise(function (r) { requestAnimationFrame(function () { r(); }); }); }

var PROJECT = 'GlassVision AI';
var TOPIC = 'Автоматизированная система оценки оптических искажений стекла и стеклопакетов с использованием компьютерного зрения';
var AUTHOR = 'Юрий Чесноков, 10 «Сф»';
var REDUCED = false;
try { REDUCED = matchMedia('(prefers-reduced-motion:reduce)').matches; } catch (e) {}

function toast(msg, kind) {
  var box = $('#toasts');
  if (!box) { box = document.createElement('div'); box.id = 'toasts'; box.className = 'toasts'; document.body.appendChild(box); }
  var el = document.createElement('div');
  el.className = 'toast ' + (kind || ''); el.innerHTML = msg; box.appendChild(el);
  setTimeout(function () {
    el.style.transition = '.35s'; el.style.opacity = '0';
    setTimeout(function () { if (el.parentNode) el.parentNode.removeChild(el); }, 360);
  }, 4200);
}
function download(name, data, type) {
  var blob = (data instanceof Blob) ? data : new Blob([data], { type: type || 'text/plain;charset=utf-8' });
  var url = URL.createObjectURL(blob), a = document.createElement('a');
  a.href = url; a.download = name; document.body.appendChild(a); a.click();
  setTimeout(function () { URL.revokeObjectURL(url); if (a.parentNode) a.parentNode.removeChild(a); }, 1500);
}

/* ================= Константы методики ================= */
var REF_W = 720, PX_PER_MM = 0.72;
var FRAME_GRID = 36000;
var STREAM_W = 192, STREAM_H = 120;
var CHECK_W = 320, CHECK_H = 200, CHECK_SAMPLES = 24;
var LOCAL_LIMIT = 0.05;                 // п. 6.4: порок < 5 % кадра
var BIN_STEP = 0.5;                     // шаг агрегирования по углу, °

var NORMS = {
  m0thin:  { label: 'М0, М1 (толщ. < 3 мм)', screen: 'zebra', op: '>=', val: 45, gost: 'ГОСТ 111-2014', req: 'Угол отсутствия искажений ≥ 45°' },
  m0thick: { label: 'М0, М1 (толщ. ≥ 3 мм)', screen: 'zebra', op: '>=', val: 50, gost: 'ГОСТ 111-2014', req: 'Угол отсутствия искажений ≥ 50°' },
  m4:      { label: 'Листовое стекло М4', screen: 'brick', op: '>=', val: 45, gost: 'ГОСТ 111-2014', req: 'Угол отсутствия искажений ≥ 45°' },
  triplex: { label: 'Триплекс / стеклопакет', screen: 'brick', op: '<=', val: 30, gost: 'ГОСТ 30826 / 24866', req: 'Искажения не допускаются при угле ≤ 30°' }
};

/* Параметры образца и испытания — применяются сразу */
var P_DEFAULT = { thetaMin: 15, wedge: 18, wave: 15, lens: 22, freq: 3, lux: 1000, tau: 2,
  bubbleArea: 1.2, bubble: true, mask: true };
var P = {}; for (var _k in P_DEFAULT) P[_k] = P_DEFAULT[_k];
var BUBBLE = { u: -0.28, v: 0.16 };
var _d = [0, 0];

/* Профиль поворота: перпендикулярно камере → θmin → перпендикулярно камере */
function thetaAt(t, thetaMin) {
  var tri = 1 - Math.abs(2 * t - 1);            // 0 → 1 → 0
  return 90 - (90 - thetaMin) * tri;
}
function obliquity(t) { return Math.min(1 / Math.sin(Math.max(t, 6) * Math.PI / 180) - 1, 4); }
function bubbleR(p) { return Math.sqrt((p.bubbleArea / 100) / Math.PI); }

function displacement(u, v, theta, p, out) {
  var g = obliquity(theta), dx = 0, dy = 0;
  if (p.wedge > 0) dx += 0.30 * p.wedge * g * (0.30 + (u + 0.5));
  if (p.wave > 0) {
    var ph = 6.2831853 * p.freq * (u * 0.70710678 + v * 0.70710678);
    dy += 0.24 * p.wave * g * Math.sin(ph); dx += 0.09 * p.wave * g * Math.cos(ph * 0.7);
  }
  if (p.lens > 0) {
    var lu = u - 0.10, lv = v + 0.05, f = 3.0 * p.lens * g * Math.exp(-(lu * lu + lv * lv) / 0.045);
    dx -= lu * f; dy -= lv * f;
  }
  if (p.bubble) {
    var bu = u - BUBBLE.u, bv = v - BUBBLE.v, r = bubbleR(p), d2 = bu * bu + bv * bv;
    if (d2 < r * r) { var q = 1 - d2 / (r * r), f2 = 400 * q * q; dx -= bu * f2; dy -= bv * f2; }
  }
  out[0] = dx; out[1] = dy; return out;
}
function verdictFor(product, thetaStar) {
  var n = NORMS[product];
  var ok = n.op === '>=' ? thetaStar >= n.val : thetaStar <= n.val;
  var cmp = n.op === '>=' ? ('измерено ' + fmt(thetaStar) + '° при норме ≥ ' + n.val + '°')
    : ('рисунок должен быть чист при угле ≤ ' + n.val + '°; фактически чисто с ' + fmt(thetaStar) + '°');
  return { ok: ok, title: ok ? 'ГОДЕН · норматив выполнен' : 'БРАК · норматив не выполнен', sub: n.gost + ' · ' + n.label + ' · ' + cmp };
}

/* ================= Профиль поворота (живой SVG) ================= */
function drawProfile(el, thetaMin, markerT) {
  if (!el) return;
  var W = 600, H = 150, L = 40, R = 12, T = 12, B = 26, iw = W - L - R, ih = H - T - B;
  function X(t) { return L + t * iw; }
  function Y(a) { return T + ih - (a / 90) * ih; }
  var pts = [], i;
  for (i = 0; i <= 60; i++) { var t = i / 60; pts.push([X(t), Y(thetaAt(t, thetaMin))]); }
  var d = pts.map(function (p, k) { return (k ? 'L' : 'M') + p[0].toFixed(1) + ' ' + p[1].toFixed(1); }).join(' ');
  var s = '<svg viewBox="0 0 ' + W + ' ' + H + '" preserveAspectRatio="none">';
  [0, 30, 60, 90].forEach(function (a) {
    s += '<line x1="' + L + '" y1="' + Y(a) + '" x2="' + (W - R) + '" y2="' + Y(a) + '" stroke="rgba(46,230,166,.14)"/>' +
      '<text x="' + (L - 6) + '" y="' + (Y(a) + 4) + '" text-anchor="end" font-family="monospace" font-size="10" fill="#8fb6c2">' + a + '°</text>';
  });
  s += '<path d="' + d + ' L ' + X(1) + ' ' + Y(0) + ' L ' + X(0) + ' ' + Y(0) + ' Z" fill="rgba(46,230,166,.10)"/>';
  s += '<path d="' + d + '" fill="none" stroke="#2ee6a6" stroke-width="2.2" vector-effect="non-scaling-stroke"/>';
  s += '<line x1="' + L + '" y1="' + Y(thetaMin) + '" x2="' + (W - R) + '" y2="' + Y(thetaMin) + '" stroke="#ffb020" stroke-width="1.4" stroke-dasharray="6 4" vector-effect="non-scaling-stroke"/>' +
    '<text x="' + (W - R) + '" y="' + (Y(thetaMin) - 5) + '" text-anchor="end" font-family="monospace" font-size="10" fill="#ffb020">θmin ' + fmt(thetaMin, 0) + '°</text>';
  s += '<text x="' + L + '" y="' + (H - 8) + '" font-family="monospace" font-size="10" fill="#7fffd4">⊥ камере</text>' +
    '<text x="' + (L + iw / 2) + '" y="' + (H - 8) + '" text-anchor="middle" font-family="monospace" font-size="10" fill="#8fb6c2">максимальный наклон</text>' +
    '<text x="' + (W - R) + '" y="' + (H - 8) + '" text-anchor="end" font-family="monospace" font-size="10" fill="#7fffd4">⊥ камере</text>';
  if (markerT != null && markerT >= 0 && markerT <= 1) {
    var mx = X(markerT), my = Y(thetaAt(markerT, thetaMin));
    s += '<line x1="' + mx + '" y1="' + T + '" x2="' + mx + '" y2="' + (T + ih) + '" stroke="#ff3d8b" stroke-width="1.4" vector-effect="non-scaling-stroke"/>' +
      '<circle cx="' + mx + '" cy="' + my + '" r="5" fill="#04121a" stroke="#ff9dc4" stroke-width="2" vector-effect="non-scaling-stroke"/>';
  }
  s += '</svg>';
  el.innerHTML = s;
}

/* ================= Рендер модельной записи ================= */
function renderPattern(canvas, p, theta, screen, dim) {
  var W = dim[0], H = dim[1];
  if (canvas.width !== W || canvas.height !== H) { canvas.width = W; canvas.height = H; }
  var ctx = canvas.getContext('2d');
  var step = W <= 200 ? 6 : 4, gw = Math.ceil(W / step) + 1, gh = Math.ceil(H / step) + 1, n = gw * gh;
  var DX = new Float32Array(n), DY = new Float32Array(n), scale = W / REF_W, i, j;
  for (j = 0; j < gh; j++) {
    var v = j * step / H - .5;
    for (i = 0; i < gw; i++) {
      var k = j * gw + i, u = i * step / W - .5;
      displacement(u, v, theta, p, _d); DX[k] = _d[0] * scale; DY[k] = _d[1] * scale;
    }
  }
  var img = ctx.createImageData(W, H), buf = new Uint32Array(img.data.buffer);
  var kmm = W / 1000, period = 50 * kmm, C = Math.SQRT1_2;
  var BW = 260 * kmm, BH = 75 * kmm, LW = 3 * kmm;
  var contrast = clamp((p.lux - 150) / 900, .22, 1);
  var white = .94 * contrast + .05, black = .045 + .05 * (1 - contrast), mid = (white + black) / 2;
  var noiseAmp = (1 - contrast) * 46 + 3;
  var vx = new Float32Array(W), vy = new Float32Array(H), x, y;
  for (x = 0; x < W; x++) { var uu = x / W - .5; vx[x] = 1 - .30 * uu * uu; }
  for (y = 0; y < H; y++) { var vv = y / H - .5; vy[y] = 1 - .34 * vv * vv; }
  var zebra = screen === 'zebra';
  for (y = 0; y < H; y++) {
    var gy = y / step, j0 = Math.min(gh - 2, gy / step | 0), fy = gy - j0, vyy = vy[y];
    for (x = 0; x < W; x++) {
      var gx = x / step, i0 = Math.min(gw - 2, gx / step | 0), fx = gx - i0;
      var a = j0 * gw + i0, b = a + 1, c = a + gw, d = c + 1;
      var w00 = (1 - fx) * (1 - fy), w10 = fx * (1 - fy), w01 = (1 - fx) * fy, w11 = fx * fy;
      var sx = x - (DX[a] * w00 + DX[b] * w10 + DX[c] * w01 + DX[d] * w11);
      var sy = y - (DY[a] * w00 + DY[b] * w10 + DY[c] * w01 + DY[d] * w11);
      var L;
      if (zebra) {
        var ph2 = (sx * C + sy * C) / period, f = ph2 - Math.floor(ph2);
        var dist = Math.min(Math.abs(f - .5), Math.min(f, 1 - f));
        L = mid + (((f < .5) ? white : black) - mid) * Math.min(1, dist / .028);
      } else {
        var row = Math.floor(sy / BH), off = (row & 1) ? BW / 2 : 0;
        var mx = ((sx + off) % BW + BW) % BW, my = ((sy % BH) + BH) % BH;
        var dd = Math.min(Math.min(mx, BW - mx), Math.min(my, BH - my));
        L = black + (white - black) * clamp((dd - LW / 2 + .6) / 1.2, 0, 1);
      }
      var h = ((x * 73856093) ^ (y * 19349663)) >>> 0;
      L += (((h >>> 16) & 255) / 255 - .5) * noiseAmp / 255;
      L *= vx[x] * vyy;
      var r = L * 255, g = L * 255, bl = L * 255;
      r = r < 0 ? 0 : r > 255 ? 255 : r | 0;
      g = g < 0 ? 0 : g > 255 ? 255 : g | 0;
      bl = bl < 0 ? 0 : bl > 255 ? 255 : bl | 0;
      buf[y * W + x] = 0xff000000 | (bl << 16) | (g << 8) | r;
    }
  }
  ctx.putImageData(img, 0, 0);
}

/* ================= Кадровые операции ================= */
function grayscaleOf(canvas) {
  var d = canvas.getContext('2d').getImageData(0, 0, canvas.width, canvas.height).data;
  var g = new Uint8Array(canvas.width * canvas.height);
  for (var i = 0, j = 0; i < d.length; i += 4, j++) g[j] = (d[i] * 77 + d[i + 1] * 151 + d[i + 2] * 28) >> 8;
  return { w: canvas.width, h: canvas.height, data: g };
}
function halfSize(g) {
  var w = g.w >> 1, h = g.h >> 1, out = new Uint8Array(w * h);
  for (var y = 0; y < h; y++) for (var x = 0; x < w; x++) {
    var i = (y * 2) * g.w + x * 2;
    out[y * w + x] = (g.data[i] + g.data[i + 1] + g.data[i + g.w] + g.data[i + g.w + 1]) >> 2;
  }
  return { w: w, h: h, data: out };
}

var MAG_SCRATCH = new Float32Array(8192);
/* Блочное сопоставление + автоматическая маска локальных пороков (п. 6.4). */
function blockFlow(refHalf, curHalf, opts, scale, radius) {
  var BS = 8, R = radius || 3, w = refHalf.w, h = refHalf.h;
  var nx = Math.floor((w - BS) / BS), ny = Math.floor((h - BS) / BS);
  var mags = MAG_SCRATCH, n = 0, sum = 0, bx, by, x, y;
  for (by = 0; by < ny; by++) for (bx = 0; bx < nx; bx++) {
    var x0 = bx * BS, y0 = by * BS;
    var mean = 0;
    for (y = 0; y < BS; y++) for (x = 0; x < BS; x++) mean += refHalf.data[(y0 + y) * w + x0 + x];
    mean /= BS * BS;
    var variance = 0;
    for (y = 0; y < BS; y++) for (x = 0; x < BS; x++) { var dv = refHalf.data[(y0 + y) * w + x0 + x] - mean; variance += dv * dv; }
    if (variance / (BS * BS) < 110) continue;
    var best = Infinity, bdx = 0, bdy = 0, sad = [], dy, dx;
    for (dy = -R; dy <= R; dy++) {
      var row = [];
      for (dx = -R; dx <= R; dx++) {
        var sx = x0 + dx, sy = y0 + dy;
        if (sx < 0 || sy < 0 || sx + BS > w || sy + BS > h) { row.push(Infinity); continue; }
        var s = 0;
        for (y = 0; y < BS; y++) {
          var ri = (y0 + y) * w + x0, ci = (sy + y) * w + sx;
          for (x = 0; x < BS; x++) { var dd = refHalf.data[ri + x] - curHalf.data[ci + x]; s += dd < 0 ? -dd : dd; }
        }
        row.push(s); if (s < best) { best = s; bdx = dx; bdy = dy; }
      }
      sad.push(row);
    }
    var ix = bdx + R, iy = bdy + R, subx = 0, suby = 0;
    if (ix > 0 && ix < 2 * R) { var a1 = sad[iy][ix - 1], b1 = sad[iy][ix], c1 = sad[iy][ix + 1], den = a1 - 2 * b1 + c1; if (den > 0) subx = .5 * (a1 - c1) / den; }
    if (iy > 0 && iy < 2 * R) { var a2 = sad[iy - 1][ix], b2 = sad[iy][ix], c2 = sad[iy + 1][ix], den2 = a2 - 2 * b2 + c2; if (den2 > 0) suby = .5 * (a2 - c2) / den2; }
    var ddx = (bdx + subx) * 2 * scale, ddy = (bdy + suby) * 2 * scale;
    var m2 = ddx * ddx + ddy * ddy;
    if (n < mags.length) mags[n++] = m2;
    sum += m2;
  }
  if (!n) return { rms: 0, used: 0, excluded: 0 };
  if (opts.mask) {
    var sorted = mags.subarray(0, n).slice().sort();
    var med = Math.sqrt(sorted[n >> 1]);
    var thr = Math.max(3 * med, 3 * opts.tau), thr2 = thr * thr;
    var keepSum = 0, keepN = 0, excl = 0, q;
    for (q = 0; q < n; q++) { if (mags[q] > thr2) excl++; else { keepSum += mags[q]; keepN++; } }
    if (excl / n < LOCAL_LIMIT && keepN > 0) return { rms: Math.sqrt(keepSum / keepN), used: keepN, excluded: excl };
    return { rms: Math.sqrt(sum / n), used: n, excluded: 0 };
  }
  return { rms: Math.sqrt(sum / n), used: n, excluded: 0 };
}

/* ================= Ряд результатов ================= */
function createSeries(cap) {
  return { cap: cap, n: 0, theta: new Float32Array(cap), rms: new Float32Array(cap),
    used: new Uint16Array(cap), excl: new Uint16Array(cap),
    refIdx: 0, scale: 1, maxRms: 0, badCount: 0, exclTotal: 0 };
}
function pushRow(s, theta, rms, used, excl, tau) {
  if (s.n >= s.cap) return;
  s.theta[s.n] = theta; s.rms[s.n] = rms; s.used[s.n] = used; s.excl[s.n] = excl; s.n++;
  if (rms > s.maxRms) s.maxRms = rms;
  if (rms >= tau) s.badCount++;
  s.exclTotal += excl;
}
/* Агрегирование по углу: прямой и обратный ход отдельно. */
function buildBins(s, thetaMin) {
  var n = Math.max(2, Math.round((90 - thetaMin) / BIN_STEP) + 1);
  var sf = new Float64Array(n), cf = new Uint32Array(n), sr = new Float64Array(n), cr = new Uint32Array(n);
  var half = s.n / 2, i;
  for (i = 0; i < s.n; i++) {
    var b = Math.round((90 - s.theta[i]) / BIN_STEP);
    if (b < 0) b = 0; if (b >= n) b = n - 1;
    if (i < half) { sf[b] += s.rms[i]; cf[b]++; } else { sr[b] += s.rms[i]; cr[b]++; }
  }
  var bins = [];
  for (var k = 0; k < n; k++) {
    var f = cf[k] ? sf[k] / cf[k] : null, r = cr[k] ? sr[k] / cr[k] : null;
    var tot = 0, c = 0;
    if (f != null) { tot += f; c++; }
    if (r != null) { tot += r; c++; }
    bins.push({ theta: 90 - k * BIN_STEP, f: f, r: r, mean: c ? tot / c : null });
  }
  return bins;
}
function binsThetaStar(bins, tau) {
  var run = 0, H = 2;
  for (var i = 0; i < bins.length; i++) {
    var m = bins[i].mean;
    if (m == null) { run = 0; continue; }
    run = m >= tau ? run + 1 : 0;
    if (run >= H && i >= H) {
      var a = bins[i - H + 1], b = bins[i - H];
      if (a.mean == null || b.mean == null) return { thetaStar: a.theta, found: true };
      var dr = a.mean - b.mean;
      var t = Math.abs(dr) < 1e-9 ? b.theta : b.theta + (tau - b.mean) * (a.theta - b.theta) / dr;
      return { thetaStar: Math.round(t * 10) / 10, found: true };
    }
  }
  return { thetaStar: bins.length ? bins[bins.length - 1].theta : null, found: false };
}
function binsRepeatability(bins) {
  var sum = 0, c = 0;
  for (var i = 0; i < bins.length; i++) {
    if (bins[i].f != null && bins[i].r != null) { sum += Math.abs(bins[i].f - bins[i].r); c++; }
  }
  return c ? sum / c : null;
}
function binsSeries(bins, key, maxPts) {
  var pts = [], i;
  for (i = 0; i < bins.length; i++) if (bins[i][key] != null) pts.push([bins[i].theta, bins[i][key]]);
  if (pts.length <= maxPts) return pts;
  var out = [], size = pts.length / maxPts;
  for (var b = 0; b < maxPts; b++) {
    var a = Math.floor(b * size), e = Math.min(pts.length, Math.floor((b + 1) * size));
    if (e <= a) e = a + 1;
    var st = 0, sv = 0, c = 0;
    for (i = a; i < e; i++) { st += pts[i][0]; sv += pts[i][1]; c++; }
    out.push([st / c, sv / c]);
  }
  return out;
}

/* ================= График RMS(θ) ================= */
function buildChart(el, o) {
  if (!el) return;
  var W = 680, H = 250, L = 48, R = 14, T = 14, B = 34, iw = W - L - R, ih = H - T - B;
  var ymax = o.ymax || 6, uid = 'g' + Math.random().toString(36).slice(2, 7);
  function X(t) { return L + t / 90 * iw; }
  function Y(v) { return T + ih - clamp(v / ymax, 0, 1) * ih; }
  var s = '<svg viewBox="0 0 ' + W + ' ' + H + '" preserveAspectRatio="none">' +
    '<defs><linearGradient id="' + uid + '" x1="0" y1="0" x2="0" y2="1">' +
    '<stop offset="0" stop-color="#2ee6a6" stop-opacity=".32"/><stop offset="1" stop-color="#2ee6a6" stop-opacity="0"/></linearGradient></defs>';
  var yStep = Math.max(1, Math.round(ymax / 5)), v, t;
  for (v = 0; v <= ymax; v += yStep)
    s += '<line x1="' + L + '" y1="' + Y(v) + '" x2="' + (W - R) + '" y2="' + Y(v) + '" stroke="rgba(46,230,166,.16)"/>' +
      '<text x="' + (L - 7) + '" y="' + (Y(v) + 4) + '" text-anchor="end" font-family="monospace" font-size="10" fill="#8fb6c2">' + v + '</text>';
  for (t = 0; t <= 90; t += 15)
    s += '<line x1="' + X(t) + '" y1="' + T + '" x2="' + X(t) + '" y2="' + (T + ih) + '" stroke="rgba(46,230,166,.09)"/>' +
      '<text x="' + X(t) + '" y="' + (H - 12) + '" text-anchor="middle" font-family="monospace" font-size="10" fill="#8fb6c2">' + t + '°</text>';
  (o.curves || []).forEach(function (c) {
    if (!c.pts.length) return;
    var d = c.pts.map(function (p, i) { return (i ? 'L' : 'M') + X(p[0]).toFixed(1) + ' ' + Y(p[1]).toFixed(1); }).join(' ');
    if (c.fill) s += '<path d="' + d + ' L ' + X(c.pts[c.pts.length - 1][0]) + ' ' + Y(0) + ' L ' + X(c.pts[0][0]) + ' ' + Y(0) + ' Z" fill="url(#' + uid + ')"/>';
    s += '<path d="' + d + '" fill="none" stroke="' + c.c + '" stroke-width="' + (c.w || 2) + '" ' +
      (c.d ? 'stroke-dasharray="' + c.d + '" ' : '') + 'opacity="' + (c.o || 1) + '" vector-effect="non-scaling-stroke"/>';
    if (c.label) {
      var lp = c.pts[Math.max(0, Math.floor(c.pts.length * .62))];
      s += '<text x="' + (X(lp[0]) + 4) + '" y="' + (Y(lp[1]) - 6) + '" font-family="monospace" font-size="9.5" fill="' + c.c + '">' + c.label + '</text>';
    }
  });
  s += '<line x1="' + L + '" y1="' + Y(o.tau) + '" x2="' + (W - R) + '" y2="' + Y(o.tau) + '" stroke="#ffb020" stroke-width="1.6" stroke-dasharray="7 4" vector-effect="non-scaling-stroke"/>' +
    '<text x="' + (W - R) + '" y="' + (Y(o.tau) - 6) + '" text-anchor="end" font-family="monospace" font-size="10" fill="#ffb020">τ = ' + fmt(o.tau) + ' px</text>';
  if (o.norm != null) s += '<line x1="' + X(o.norm) + '" y1="' + T + '" x2="' + X(o.norm) + '" y2="' + (T + ih) + '" stroke="#a8e63a" stroke-width="1.6" stroke-dasharray="3 4" vector-effect="non-scaling-stroke"/>' +
    '<text x="' + (X(o.norm) + 5) + '" y="' + (T + 12) + '" font-family="monospace" font-size="10" fill="#a8e63a">норматив ' + o.norm + '°</text>';
  if (o.thetaStar != null) s += '<line x1="' + X(o.thetaStar) + '" y1="' + T + '" x2="' + X(o.thetaStar) + '" y2="' + (T + ih) + '" stroke="#ff3d8b" stroke-width="1.8" vector-effect="non-scaling-stroke"/>' +
    '<text x="' + (X(o.thetaStar) - 5) + '" y="' + (T + ih - 6) + '" text-anchor="end" font-family="monospace" font-size="11" fill="#ff9dc4">θ* ' + fmt(o.thetaStar) + '°</text>';
  s += '<line x1="' + L + '" y1="' + (T + ih) + '" x2="' + (W - R) + '" y2="' + (T + ih) + '" stroke="rgba(46,230,166,.45)" stroke-width="1.4" vector-effect="non-scaling-stroke"/></svg>';
  el.innerHTML = s;
}

/* ================= Связь с сервером моделей ================= */
var ModelAPI = {
  base: (function () { try { return localStorage.getItem('gvai-api-url') || 'http://127.0.0.1:8000'; } catch (e) { return 'http://127.0.0.1:8000'; } })(),
  mode: (function () { try { return localStorage.getItem('gvai-api-mode') || 'local'; } catch (e) { return 'local'; } })(),
  online: null,
  setBase: function (u) { this.base = String(u).replace(/\/+$/, ''); try { localStorage.setItem('gvai-api-url', this.base); } catch (e) {} },
  setMode: function (m) { this.mode = m; try { localStorage.setItem('gvai-api-mode', m); } catch (e) {} },
  request: function (path, options, timeout) {
    var ctrl = new AbortController();
    var timer = setTimeout(function () { ctrl.abort(); }, timeout || 4000);
    return fetch(this.base + path, Object.assign({ signal: ctrl.signal, mode: 'cors' }, options || {}))
      .then(function (res) { clearTimeout(timer); if (!res.ok) throw new Error('HTTP ' + res.status); return res.json(); })
      .catch(function (e) { clearTimeout(timer); throw e; });
  },
  status: function (kind, text) { var el = $('#apiStatus'); if (el) { el.className = 'api-status ' + (kind || ''); el.textContent = text; } },
  health: function () {
    var self = this; this.status('wait', 'проверка…');
    return this.request('/health', { method: 'GET' }, 2500).then(function (data) {
      self.online = true;
      var det = (data.models && data.models.detector) || 'detector';
      var reg = (data.models && data.models.regressor) || 'regressor';
      self.status('on', 'онлайн · ' + det + ' + ' + reg);
      toast('Сервер моделей доступен: <b>' + esc(det) + '</b> + <b>' + esc(reg) + '</b>.', 'ok');
      return true;
    }).catch(function (e) {
      self.online = false; self.status('off', 'недоступен');
      toast('Сервер моделей недоступен (' + esc(e.message) + '). Анализ пойдёт локально по геометрической метрике.', 'warn');
      return false;
    });
  },
  analyze: function (file, o, onProgress) {
    var form = new FormData();
    form.append('file', file, file.name);
    form.append('rotation_profile', 'perpendicular_to_perpendicular');
    form.append('theta_start', '90');
    form.append('theta_min', String(o.thetaMin));
    form.append('theta_end', '90');
    form.append('frames', String(FRAME_GRID));
    form.append('product', o.product);
    form.append('tau', String(o.tau));
    form.append('mask_local_defects', String(o.mask));
    form.append('screen', NORMS[o.product].screen);
    onProgress(.4, 'Отправка записи на сервер моделей…');
    return this.request('/api/v1/analyze', { method: 'POST', body: form }, 180000).then(function (data) {
      var arr = data.frames || [];
      if (!arr.length) throw new Error('сервер не вернул покадровых данных');
      var s = createSeries(Math.max(arr.length, 1));
      s.scale = REF_W / STREAM_W;
      arr.forEach(function (f, i) {
        var th = f.theta != null ? Number(f.theta) : thetaAt(i / Math.max(1, arr.length - 1), o.thetaMin);
        pushRow(s, th, Number(f.rms), f.blocks != null ? Number(f.blocks) : 0,
          f.excluded != null ? Number(f.excluded) : 0, o.tau);
      });
      return { series: s, source: 'server', model: data.model || { detector: 'yolov8n', regressor: 'resnet50' } };
    });
  }
};

/* ================= Состояние анализа ================= */
var Analysis = { file: null, previewUrl: null, label: '', busy: false, cancelled: false,
  result: null, series: null, bins: null, thumbs: 0, filter: 'all', index: null };
var VT_ROW = 30, VT_VISIBLE = 22;

function productKey() { var el = $('#analysisProduct'); return (el && el.value) || 'm0thin'; }
function flowOpts() { return { mask: P.mask, tau: P.tau }; }

function progress(p, text) {
  var wrap = $('#progressWrap'), fill = $('#progressFill'), label = $('#progressText');
  if (wrap) wrap.style.display = 'block';
  if (fill) fill.style.width = (clamp(p, 0, 1) * 100).toFixed(2) + '%';
  if (label && text) label.textContent = text;
}
function progressStats(done, total, elapsed) {
  var f = $('#pFrames'), sp = $('#pSpeed'), eta = $('#pEta');
  var rate = elapsed > 0 ? done / (elapsed / 1000) : 0;
  if (f) f.textContent = nf(done) + ' / ' + nf(total);
  if (sp) sp.textContent = rate > 0 ? nf(Math.round(rate)) + ' кадр/с' : '— кадр/с';
  if (eta) {
    if (rate > 0 && done < total) {
      var sec = Math.round((total - done) / rate);
      eta.textContent = sec >= 60 ? ('осталось ~' + Math.floor(sec / 60) + ' мин ' + (sec % 60) + ' с') : ('осталось ~' + sec + ' с');
    } else eta.textContent = done >= total ? 'завершено' : '—';
  }
}
function setBusy(b) {
  Analysis.busy = b;
  var a = $('#analyzeBtn'), s = $('#synthBtn'), r = $('#resetBtn'), c = $('#cancelBtn');
  if (a) a.disabled = b || !Analysis.file;
  if (s) s.disabled = b;
  if (r) r.disabled = b || (!Analysis.file && !Analysis.series);
  if (c) c.hidden = !b;
  $all('#page-analysis input, #page-analysis select, #page-analysis .switch, #page-analysis .mini-btn').forEach(function (el) {
    if (el.id === 'apiUrl' || el.id === 'apiMode' || el.id === 'tableFilter') return;
    if (el.tagName === 'BUTTON') el.disabled = b; else el.disabled = b;
  });
}
function addThumb(dataUrl, theta, rms) {
  if (Analysis.thumbs >= 12) return;
  Analysis.thumbs++;
  var strip = $('#frameStrip'); if (!strip) return;
  var el = document.createElement('div');
  el.className = 'thumb';
  el.innerHTML = '<img src="' + dataUrl + '" alt="Кадр θ ' + fmt(theta) + '"><div><span>θ ' + fmt(theta) + '°</span><b>' + fmt(rms, 1) + '</b></div>';
  strip.appendChild(el);
}

/* ================= Виртуальная таблица ================= */
function buildIndex() {
  var s = Analysis.series; if (!s) { Analysis.index = null; return; }
  var mode = Analysis.filter, tau = P.tau, out, k;
  if (mode === 'all') { out = new Uint32Array(s.n); for (k = 0; k < s.n; k++) out[k] = k; }
  else { var tmp = []; for (k = 0; k < s.n; k++) { var bad = s.rms[k] >= tau; if ((mode === 'bad') === bad) tmp.push(k); } out = new Uint32Array(tmp); }
  Analysis.index = out;
  var spacer = $('#vtSpacer'), body = $('#vtBody'), info = $('#vtInfo');
  if (spacer) spacer.style.height = (out.length * VT_ROW) + 'px';
  if (body) body.scrollTop = 0;
  if (info) info.textContent = nf(out.length) + ' строк из ' + nf(s.n) + ' · окно ' + VT_VISIBLE + ' строк';
  renderVRows(true);
}
function renderVRows(force) {
  var body = $('#vtBody'), rowsEl = $('#vtRows'), s = Analysis.series, idx = Analysis.index;
  if (!body || !rowsEl || !s || !idx) return;
  var start = Math.max(0, Math.floor(body.scrollTop / VT_ROW) - 3);
  if (!force && rowsEl._start === start) return;
  rowsEl._start = start;
  var tau = P.tau, html = '', end = Math.min(idx.length, start + VT_VISIBLE);
  for (var i = start; i < end; i++) {
    var k = idx[i], bad = s.rms[k] >= tau;
    html += '<div class="vt-row' + (bad ? ' bad' : '') + (k === s.refIdx ? ' ref' : '') + '">' +
      '<span>' + nf(k + 1) + (k === s.refIdx ? ' ★' : '') + '</span>' +
      '<span>' + fmt(s.theta[k]) + '</span><span>' + fmt(s.rms[k], 2) + '</span>' +
      '<span>' + fmt(s.rms[k] / PX_PER_MM, 2) + '</span><span>' + s.used[k] + '</span>' +
      '<span>' + s.excl[k] + '</span>' +
      '<span>' + (bad ? '<span class="pill bad">искажения</span>' : '<span class="pill ok">чист</span>') + '</span></div>';
  }
  rowsEl.innerHTML = html;
  rowsEl.style.transform = 'translateY(' + (start * VT_ROW) + 'px)';
}

/* ================= Результаты ================= */
function computeResult() {
  var s = Analysis.series; if (!s || !s.n) return null;
  var bins = buildBins(s, P.thetaMin);
  var ts = binsThetaStar(bins, P.tau);
  var rep = binsRepeatability(bins);
  var back = s.rms[s.n - 1];
  return { bins: bins, thetaStar: ts.thetaStar, found: ts.found, repeat: rep, returnRms: back };
}
function renderResults(live) {
  var s = Analysis.series, box = $('#results');
  if (!s || !box || !s.n) return;
  var calc = computeResult(); if (!calc) return;
  Analysis.bins = calc.bins;
  var product = productKey(), res = Analysis.result || {};
  var v = calc.thetaStar != null ? verdictFor(product, calc.thetaStar)
    : { ok: true, title: 'Обработка идёт', sub: 'Угол ещё не определён.' };
  if (!calc.found && !live) v = { ok: true, title: 'Искажения рисунка не обнаружены в диапазоне поворота',
    sub: 'RMS не превысила порог τ ни при одном угле. Уменьшите θmin или порог τ.' };

  var avgUsed = 0, i;
  for (i = 0; i < s.n; i++) avgUsed += s.used[i];
  avgUsed = Math.round(avgUsed / s.n);
  var coverage = Math.round(s.badCount / s.n * 100);
  var method = res.source === 'server'
    ? ('Сервер моделей · ' + esc(res.model.detector) + ' + ' + esc(res.model.regressor))
    : 'Локально · поле смещений и RMS';

  box.innerHTML =
    '<div class="result-item">' +
      '<div class="row"><span class="label">Метод обработки</span><span class="value" title="' + method + '">' + method + '</span></div>' +
      '<div class="row"><span class="label">Источник</span><span class="value" title="' + esc(Analysis.label) + '">' + esc(Analysis.label) + '</span></div>' +
      '<div class="row"><span class="label">Профиль поворота</span><span class="value">⊥ 90° → ' + fmt(P.thetaMin, 0) + '° → ⊥ 90°</span></div>' +
      '<div class="row"><span class="label">Обработано кадров</span><span class="value">' + nf(s.n) + (live ? ' …' : '') + '</span></div>' +
    '</div>' +
    '<div class="result-item">' +
      '<div class="row"><span class="label">Максимальная RMS</span><span class="value big">' + fmt(s.maxRms, 2) + ' px</span></div>' +
      '<div class="row"><span class="label">В миллиметрах растра</span><span class="value">' + fmt(s.maxRms / PX_PER_MM, 2) + ' мм</span></div>' +
      '<div class="row"><span class="label">Порог видимости τ</span><span class="value">' + fmt(P.tau) + ' px</span></div>' +
      '<div class="confidence"><div class="confidence-fill" style="width:' + clamp(s.maxRms / (P.tau * 3) * 100, 3, 100) + '%"></div></div>' +
    '</div>' +
    '<div class="result-item ' + (coverage > 50 ? 'warn' : '') + '">' +
      '<div class="row"><span class="label">Кадров с искажениями</span><span class="value">' + coverage + ' % (' + nf(s.badCount) + ')</span></div>' +
      '<div class="row"><span class="label">Реперных блоков на кадр</span><span class="value">' + avgUsed + '</span></div>' +
      '<div class="row"><span class="label">Исключено блоков (п. 6.4)</span><span class="value">' + nf(s.exclTotal) + '</span></div>' +
      '<div class="row"><span class="label">Возврат ⊥: RMS в конце</span><span class="value">' + fmt(calc.returnRms, 2) + ' px</span></div>' +
      '<div class="row"><span class="label">Повторяемость хода</span><span class="value">' + (calc.repeat != null ? 'Δ ' + fmt(calc.repeat, 2) + ' px' : '—') + '</span></div>' +
      (res.check != null ? '<div class="row"><span class="label">Контрольный проход 320×200</span><span class="value">Δ RMS = ' + fmt(res.check, 2) + ' px</span></div>' : '') +
    '</div>' +
    '<div class="summary ' + (v.ok ? '' : 'bad') + '">' +
      '<div class="caption">Угол отсутствия искажений</div>' +
      '<div class="angle">' + (calc.thetaStar != null ? fmt(calc.thetaStar) + '°' : '—') + '</div>' +
      '<div class="caption">' + NORMS[product].gost + ' · ' + NORMS[product].label + '</div>' +
      '<div class="caption">' + NORMS[product].req + '</div>' +
      '<div class="caption" style="margin-top:8px;font-weight:700;color:' + (v.ok ? '#d8f8a6' : '#ffc2c2') + '">' + (v.ok ? '✓ ' : '✕ ') + v.title + '</div>' +
      '<div class="caption">' + v.sub + '</div>' +
    '</div>';

  var chartBox = $('#analysisChartBox'); if (chartBox) chartBox.hidden = false;
  buildChart($('#analysisChart'), {
    curves: [
      { pts: binsSeries(calc.bins, 'mean', 360), c: '#2ee6a6', w: 2.6, fill: true },
      { pts: binsSeries(calc.bins, 'f', 240), c: '#22a7f0', w: 1.6, d: '6 4', o: .9, label: 'туда' },
      { pts: binsSeries(calc.bins, 'r', 240), c: '#ff3d8b', w: 1.6, d: '2 4', o: .9, label: 'обратно' }
    ],
    tau: P.tau, norm: NORMS[product].val, thetaStar: calc.thetaStar,
    ymax: Math.min(40, Math.max(6, Math.ceil(Math.max(s.maxRms, P.tau * 2) * 1.12)))
  });

  if (!live) {
    var er = $('#exportRow'); if (er) er.hidden = false;
    var vt = $('#vtable'); if (vt) vt.hidden = false;
    buildIndex();
  }
}

/* ================= Экспорт ================= */
function exportJson() {
  var s = Analysis.series; if (!s) return;
  var calc = computeResult(), product = productKey(), res = Analysis.result || {};
  var p = {
    проект: PROJECT, тема: TOPIC, автор: AUTHOR,
    протокол: 'Покадровый анализ видеозаписи поворота образца', дата: stamp(),
    методика: 'ГОСТ 33003-2014, п. 3.3 и п. 3.5 пояснительной записки',
    источник: Analysis.label,
    профиль_поворота: {
      тип: 'перпендикулярно камере → наклон → перпендикулярно камере',
      theta_start_deg: 90, theta_min_deg: P.thetaMin, theta_end_deg: 90,
      эталон: 'первый перпендикулярный кадр'
    },
    статус: res.source === 'server' ? 'Серверный инференс моделей' : 'Локальная геометрическая обработка',
    метод: res.source === 'server' ? (res.model.detector + ' + ' + res.model.regressor)
      : 'блочное сопоставление 8×8 на полуразрешении, субпиксельное уточнение параболой, отбор блоков по дисперсии',
    метод_прототипа: 'cv2.calcOpticalFlowFarneback — плотная карта векторов смещения (Python + OpenCV)',
    сетка_разбиения: FRAME_GRID, обработано_кадров: s.n,
    растр_потока: STREAM_W + '×' + STREAM_H, растр_контроля: CHECK_W + '×' + CHECK_H,
    параметры_образца: { клиновидность: P.wedge, волнистость: P.wave, линзообразование: P.lens,
      частота_волнистости: P.freq, локальный_порок: P.bubble, площадь_порока_проц: P.bubbleArea,
      освещённость_лк: P.lux, маска_пороков: P.mask },
    вид_продукции: NORMS[product].label, норматив: NORMS[product].gost, требование: NORMS[product].req,
    метрология: {
      растр_px_per_mm: PX_PER_MM, порог_tau_px: P.tau, порог_tau_mm: +(P.tau / PX_PER_MM).toFixed(2),
      угол_отсутствия_искажений_deg: calc.thetaStar, искажения_обнаружены: calc.found,
      RMS_max_px: +s.maxRms.toFixed(3), RMS_max_mm: +(s.maxRms / PX_PER_MM).toFixed(3),
      RMS_при_возврате_px: +calc.returnRms.toFixed(3),
      повторяемость_хода_px: calc.repeat != null ? +calc.repeat.toFixed(3) : null,
      исключено_блоков_всего: s.exclTotal,
      эталонный_кадр: s.refIdx + 1,
      контрольный_проход_delta_px: res.check != null ? +res.check.toFixed(3) : null
    },
    допущения: ['τ = 2.0 px эталонного растра — принято в проекте, подлежит калибровке по эталонным образцам',
      'порок площадью < 5 % кадра считается локальным и исключается из RMS — п. 6.4 ГОСТ 33003'],
    кадры_с_искажениями: s.badCount,
    заключение: calc.thetaStar != null ? verdictFor(product, calc.thetaStar).title : 'НЕ ОПРЕДЕЛЕНО'
  };
  download('glassvision-ai_protocol.json', JSON.stringify(p, null, 2), 'application/json');
  toast('Протокол испытания выгружен (JSON).', 'ok');
}
function exportCsv() {
  var s = Analysis.series; if (!s) return;
  var parts = ['кадр;theta_deg;RMS_px;RMS_mm;блоков;исключено;состояние\n'], buf = [];
  for (var i = 0; i < s.n; i++) {
    buf.push((i + 1) + ';' + s.theta[i].toFixed(2) + ';' + s.rms[i].toFixed(3) + ';' +
      (s.rms[i] / PX_PER_MM).toFixed(3) + ';' + s.used[i] + ';' + s.excl[i] + ';' +
      (s.rms[i] >= P.tau ? 'искажения' : 'чист'));
    if (buf.length >= 4000) { parts.push(buf.join('\n') + '\n'); buf = []; }
  }
  if (buf.length) parts.push(buf.join('\n') + '\n');
  download('glassvision-ai_frames.csv', '\ufeff' + parts.join(''), 'text/csv');
  toast('Таблица на ' + nf(s.n) + ' строк выгружена (CSV).', 'ok');
}

/* ================= Потоковые проходы ================= */
function streamSynthetic(o) {
  var total = FRAME_GRID;
  var cv = document.createElement('canvas');
  var screen = NORMS[o.product].screen;
  renderPattern(cv, P, 90, screen, [STREAM_W, STREAM_H]);   // эталон: перпендикулярно камере
  var refHalf = halfSize(grayscaleOf(cv));
  var s = createSeries(total);
  s.scale = REF_W / STREAM_W; s.refIdx = 0;
  var thumbEvery = Math.floor(total / 12), t0 = performance.now(), i = 0;
  var gr = $('#grActual'); if (gr) gr.textContent = nf(total);
  var opts = flowOpts();

  function tick() {
    Analysis.series = s; Analysis.result = { source: 'local', check: null };
    renderResults(true);
    progress(i / total, 'Потоковое сопоставление с эталоном · кадр ' + nf(i));
    progressStats(i, total, performance.now() - t0);
    drawProfile($('#profileChart'), P.thetaMin, i / total);
  }
  return (async function () {
    while (i < total) {
      if (Analysis.cancelled) break;
      var chunkEnd = performance.now() + 14;
      while (i < total && performance.now() < chunkEnd) {
        var t = i / (total - 1), theta = thetaAt(t, P.thetaMin);
        renderPattern(cv, P, theta, screen, [STREAM_W, STREAM_H]);
        var r = blockFlow(refHalf, halfSize(grayscaleOf(cv)), opts, s.scale, 3);
        pushRow(s, theta, r.rms, r.used, r.excluded, P.tau);
        if (i % thumbEvery === 0) addThumb(cv.toDataURL('image/jpeg', .55), theta, r.rms);
        i++;
      }
      tick();
      await raf();
    }
    return { series: s, source: 'local',
      renderAt: function (theta) { renderPattern(cv, P, theta, screen, [CHECK_W, CHECK_H]); return cv; },
      refCanvas: function () { renderPattern(cv, P, 90, screen, [CHECK_W, CHECK_H]); return cv; } };
  })();
}
function decodeVideoFrame(video, ctx, t, W, H) {
  return new Promise(function (resolve) {
    var done = false;
    var to = setTimeout(function () { if (!done) { done = true; try { ctx.drawImage(video, 0, 0, W, H); } catch (e) {} resolve(); } }, 220);
    video.onseeked = function () {
      if (done) return; done = true; clearTimeout(to);
      try { ctx.drawImage(video, 0, 0, W, H); } catch (e) {}
      resolve();
    };
    try { video.currentTime = t; } catch (e) { clearTimeout(to); done = true; resolve(); }
  });
}
function streamVideo(file, o) {
  var v = document.createElement('video');
  v.muted = true; v.playsInline = true; v.preload = 'auto';
  var url = URL.createObjectURL(file); v.src = url;
  return new Promise(function (res, rej) {
    v.onloadedmetadata = res;
    v.onerror = function () { rej(new Error('кодек не поддерживается браузером')); };
    setTimeout(function () { rej(new Error('таймаут чтения видео')); }, 15000);
  }).then(async function () {
    var duration = v.duration || 1;
    var aspect = (v.videoWidth || 16) / (v.videoHeight || 9);
    var W = STREAM_W, H = Math.max(60, Math.round(W / aspect));
    var cv = document.createElement('canvas'); cv.width = W; cv.height = H;
    var ctx = cv.getContext('2d', { willReadFrequently: true });
    var estTotal = Math.max(2, Math.round(duration * 30));
    var total = Math.min(FRAME_GRID, estTotal);
    var gr = $('#grActual'); if (gr) gr.textContent = nf(total);
    await decodeVideoFrame(v, ctx, 0, W, H);                 // первый кадр — перпендикулярно камере
    var refHalf = halfSize(grayscaleOf(cv));
    var s = createSeries(total);
    s.scale = REF_W / W; s.refIdx = 0;
    var thumbEvery = Math.max(1, Math.floor(total / 12)), t0 = performance.now();
    var opts = flowOpts();

    for (var i = 0; i < total; i++) {
      if (Analysis.cancelled) break;
      var t = i / (total - 1);
      var time = Math.min(duration - .03, t * duration * .998);
      await decodeVideoFrame(v, ctx, time, W, H);
      var r = blockFlow(refHalf, halfSize(grayscaleOf(cv)), opts, s.scale, 3);
      var theta = thetaAt(t, P.thetaMin);
      pushRow(s, theta, r.rms, r.used, r.excluded, P.tau);
      if (i % thumbEvery === 0) addThumb(cv.toDataURL('image/jpeg', .55), theta, r.rms);
      if (i % 4 === 0 || i === total - 1) {
        Analysis.series = s; Analysis.result = { source: 'local', check: null };
        renderResults(true);
        progress((i + 1) / total, 'Декодирование и сопоставление · кадр ' + nf(i + 1));
        progressStats(i + 1, total, performance.now() - t0);
        drawProfile($('#profileChart'), P.thetaMin, t);
        await raf();
      }
    }
    return { series: s, source: 'local', video: v, url: url, duration: duration,
      decodeAt: function (time, w, h) { cv.width = w; cv.height = h; return decodeVideoFrame(v, ctx, time, w, h).then(function () { return cv; }); } };
  }).catch(function (e) { URL.revokeObjectURL(url); throw e; });
}
async function controlPass(handle, o) {
  var s = handle.series; if (!s || s.n < 8) return null;
  var diffs = [], k, opts = flowOpts();
  if (handle.refCanvas) {
    var refHalf = halfSize(grayscaleOf(handle.refCanvas())), scale = REF_W / CHECK_W;
    for (k = 0; k < CHECK_SAMPLES; k++) {
      if (Analysis.cancelled) break;
      var i = Math.round(k * (s.n - 1) / (CHECK_SAMPLES - 1));
      var r = blockFlow(refHalf, halfSize(grayscaleOf(handle.renderAt(s.theta[i]))), opts, scale, 5);
      diffs.push(Math.abs(r.rms - s.rms[i]));
      if (k % 6 === 0) { progress(1, 'Контрольный проход · ' + (k + 1) + '/' + CHECK_SAMPLES); await raf(); }
    }
  } else if (handle.decodeAt) {
    var refCv = await handle.decodeAt(0, CHECK_W, CHECK_H);
    var refHalf2 = halfSize(grayscaleOf(refCv)), scale2 = REF_W / CHECK_W;
    for (k = 0; k < 16; k++) {
      if (Analysis.cancelled) break;
      var idx = Math.round(k * (s.n - 1) / 15);
      var time = Math.min(handle.duration - .03, (idx / (s.n - 1)) * handle.duration * .998);
      var cv2 = await handle.decodeAt(time, CHECK_W, CHECK_H);
      var r2 = blockFlow(refHalf2, halfSize(grayscaleOf(cv2)), opts, scale2, 5);
      diffs.push(Math.abs(r2.rms - s.rms[idx]));
      progress(1, 'Контрольный проход · ' + (k + 1) + '/16');
      await raf();
    }
  }
  if (!diffs.length) return null;
  return diffs.reduce(function (a, b) { return a + b; }, 0) / diffs.length;
}
function cleanupHandle(h) {
  if (h && h.url) { try { URL.revokeObjectURL(h.url); } catch (e) {} }
  if (h && h.video) { try { h.video.removeAttribute('src'); h.video.load(); } catch (e) {} }
}

/* ================= Параметры: привязка ================= */
function syncParams() {
  $all('[data-bind]').forEach(function (el) { el.value = P[el.dataset.bind]; });
  $all('[data-toggle]').forEach(function (b) { b.setAttribute('aria-pressed', String(!!P[b.dataset.toggle])); });
  var out = { thetaMin: fmt(P.thetaMin, 0) + '°', wedge: P.wedge + ' %', wave: P.wave + ' %',
    lens: P.lens + ' %', freq: fmt(P.freq), lux: P.lux + ' лк', tau: fmt(P.tau) + ' px',
    bubbleArea: fmt(P.bubbleArea) + ' %' };
  $all('[data-out]').forEach(function (el) { if (out[el.dataset.out] != null) el.textContent = out[el.dataset.out]; });
  var lbl = $('#profileLabel'); if (lbl) lbl.textContent = '90° → ' + fmt(P.thetaMin, 0) + '° → 90°';
  drawProfile($('#profileChart'), P.thetaMin, Analysis.series ? null : null);
}
function initParams() {
  $all('[data-bind]').forEach(function (el) {
    el.addEventListener('input', function () {
      P[el.dataset.bind] = parseFloat(el.value);
      syncParams();
      if (Analysis.series && !Analysis.busy) renderResults(false);
    });
  });
  $all('[data-toggle]').forEach(function (b) {
    b.addEventListener('click', function () {
      if (Analysis.busy) return;
      P[b.dataset.toggle] = !P[b.dataset.toggle];
      syncParams();
      if (Analysis.series) renderResults(false);
    });
  });
  var rnd = $('#btnRandom'), def = $('#btnDefaults');
  if (rnd) rnd.addEventListener('click', function () {
    if (Analysis.busy) return;
    P.wedge = Math.round(Math.random() * 48); P.wave = Math.round(Math.random() * 42);
    P.lens = Math.round(Math.random() * 48); P.freq = Math.round((.8 + Math.random() * 6) * 10) / 10;
    P.bubble = Math.random() > .3; P.bubbleArea = Math.round((.3 + Math.random() * 3.4) * 10) / 10;
    P.thetaMin = Math.round(8 + Math.random() * 30);
    syncParams(); if (Analysis.series) renderResults(false);
    toast('Случайный образец сгенерирован — запустите модельную запись.', '');
  });
  if (def) def.addEventListener('click', function () {
    if (Analysis.busy) return;
    for (var k in P_DEFAULT) P[k] = P_DEFAULT[k];
    syncParams(); if (Analysis.series) renderResults(false);
    toast('Параметры образца сброшены к исходным.', '');
  });
  syncParams();
}

/* ================= Страница анализа ================= */
function initAnalysis() {
  var zone = $('#uploadZone'), input = $('#fileInput'), analyzeBtn = $('#analyzeBtn'), results = $('#results');
  if (!zone || !analyzeBtn || !results) return;
  var preview = $('#videoPreview'), previewBox = $('#previewBox'), resetBtn = $('#resetBtn'), cancelBtn = $('#cancelBtn');
  var gr = $('#grActual'); if (gr) gr.textContent = nf(FRAME_GRID);

  function openPicker() { if (input && !Analysis.busy) input.click(); }
  zone.addEventListener('click', openPicker);
  zone.addEventListener('keydown', function (e) { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); openPicker(); } });
  ['dragenter', 'dragover'].forEach(function (ev) { zone.addEventListener(ev, function (e) { e.preventDefault(); zone.classList.add('drag'); }); });
  ['dragleave', 'drop'].forEach(function (ev) { zone.addEventListener(ev, function (e) { e.preventDefault(); zone.classList.remove('drag'); }); });
  zone.addEventListener('drop', function (e) { var f = e.dataTransfer.files[0]; if (f) acceptFile(f); });
  if (input) input.addEventListener('change', function () { if (input.files[0]) acceptFile(input.files[0]); });

  function acceptFile(file) {
    if (!file.type.startsWith('video/')) { toast('Пожалуйста, выберите видеофайл: MP4, WebM или MOV.', 'bad'); return; }
    Analysis.file = file; Analysis.label = file.name; Analysis.series = null; Analysis.result = null; Analysis.thumbs = 0;
    if (preview) {
      if (Analysis.previewUrl) URL.revokeObjectURL(Analysis.previewUrl);
      Analysis.previewUrl = URL.createObjectURL(file);
      preview.src = Analysis.previewUrl; preview.style.display = 'block';
      if (previewBox) previewBox.classList.add('has-video');
    }
    zone.style.display = 'none';
    var strip = $('#frameStrip'); if (strip) strip.innerHTML = '';
    ['#analysisChartBox', '#exportRow', '#vtable'].forEach(function (s) { var el = $(s); if (el) el.hidden = true; });
    results.innerHTML = '<div class="result-empty">Видео загружено. Проверьте θ<sub>min</sub> и вид продукции, затем нажмите «Запустить анализ». Запись будет разбита на сетку ' + nf(FRAME_GRID) + ' кадров.</div>';
    if (gr) gr.textContent = 'по длительности';
    setBusy(false);
    toast('Видео принято: <b>' + esc(file.name) + '</b> (' + (file.size / 1048576).toFixed(1) + ' МБ)', 'ok');
  }

  async function runPipeline(kind) {
    if (Analysis.busy) return;
    Analysis.cancelled = false; Analysis.thumbs = 0; Analysis.series = null; Analysis.result = null; Analysis.index = null;
    var strip = $('#frameStrip'); if (strip) strip.innerHTML = '';
    var vt = $('#vtable'); if (vt) vt.hidden = true;
    var er = $('#exportRow'); if (er) er.hidden = true;
    results.innerHTML = '<div class="result-empty">Идёт потоковая обработка…</div>';
    setBusy(true);
    progress(0, 'Подготовка эталонного кадра: образец перпендикулярно камере…');
    drawProfile($('#profileChart'), P.thetaMin, 0);
    var t0 = performance.now();
    var o = { product: productKey(), thetaMin: P.thetaMin, tau: P.tau, mask: P.mask };
    var handle = null;
    try {
      if (kind === 'file' && ModelAPI.mode === 'server') {
        if (ModelAPI.online !== true) await ModelAPI.health();
        if (ModelAPI.online) {
          var r = await ModelAPI.analyze(Analysis.file, o, progress);
          Analysis.series = r.series; Analysis.result = r; Analysis.label = Analysis.file.name;
          renderResults(false);
          progress(1, 'Серверный инференс завершён · ' + nf(r.series.n) + ' кадров');
          progressStats(r.series.n, r.series.n, performance.now() - t0);
          drawProfile($('#profileChart'), P.thetaMin, 1);
          toast('Результаты получены от сервера моделей.', 'ok'); setBusy(false); return;
        }
        toast('Переключаюсь на локальную обработку по геометрической метрике.', 'warn');
      }
      handle = kind === 'synth' ? await streamSynthetic(o) : await streamVideo(Analysis.file, o);
      Analysis.series = handle.series;
      Analysis.label = kind === 'synth' ? 'модельная запись поворота' : Analysis.file.name;
      var delta = null;
      if (!Analysis.cancelled && handle.series.n > 8) delta = await controlPass(handle, o);
      Analysis.result = { source: 'local', check: delta };
      renderResults(false);
      var n = handle.series.n, elapsed = performance.now() - t0;
      progress(1, Analysis.cancelled ? ('Остановлено · обработано ' + nf(n) + ' кадров')
        : ('✓ Анализ завершён · ' + nf(n) + ' кадров · эталон — кадр 1 (⊥ камере)'));
      progressStats(n, n, elapsed);
      drawProfile($('#profileChart'), P.thetaMin, Analysis.cancelled ? null : 1);
      var calc = computeResult();
      var v = calc && calc.thetaStar != null ? verdictFor(productKey(), calc.thetaStar) : { ok: true };
      toast('Угол отсутствия искажений: <b>' + (calc && calc.thetaStar != null ? fmt(calc.thetaStar) + '°' : 'не найден') + '</b> · обработано ' + nf(n) + ' кадров',
        calc && calc.found ? 'ok' : 'warn');
    } catch (e) {
      toast('Не удалось обработать запись: ' + esc(e.message) + '. Попробуйте модельную запись.', 'bad');
      progress(0, 'Ошибка обработки.');
      results.innerHTML = '<div class="result-empty">Обработка не удалась: ' + esc(e.message) + '.<br>Проверьте формат файла или запустите модельную запись.</div>';
      drawProfile($('#profileChart'), P.thetaMin, null);
    }
    cleanupHandle(handle);
    setBusy(false);
  }

  analyzeBtn.addEventListener('click', function () { if (Analysis.file) runPipeline('file'); });
  var synthBtn = $('#synthBtn');
  if (synthBtn) synthBtn.addEventListener('click', function () { runPipeline('synth'); });
  if (cancelBtn) cancelBtn.addEventListener('click', function () {
    Analysis.cancelled = true; toast('Останавливаю проход после текущего кадра…', 'warn');
  });
  if (resetBtn) resetBtn.addEventListener('click', function () {
    Analysis.file = null; Analysis.series = null; Analysis.result = null; Analysis.label = ''; Analysis.thumbs = 0;
    Analysis.cancelled = false; Analysis.index = null;
    if (preview) { preview.pause(); preview.removeAttribute('src'); preview.load(); preview.style.display = 'none'; }
    if (previewBox) previewBox.classList.remove('has-video');
    if (Analysis.previewUrl) { URL.revokeObjectURL(Analysis.previewUrl); Analysis.previewUrl = null; }
    zone.style.display = 'block';
    if (input) input.value = '';
    var strip = $('#frameStrip'); if (strip) strip.innerHTML = '';
    ['#analysisChartBox', '#exportRow', '#vtable'].forEach(function (s) { var el = $(s); if (el) el.hidden = true; });
    var wrap = $('#progressWrap'); if (wrap) wrap.style.display = 'none';
    var fill = $('#progressFill'); if (fill) fill.style.width = '0%';
    if (gr) gr.textContent = nf(FRAME_GRID);
    results.innerHTML = '<div class="result-empty">Загрузите видео и нажмите «Запустить анализ».<br>Система построит RMS(θ) для прямого и обратного хода поворота и определит <b>угол отсутствия искажений</b>.</div>';
    drawProfile($('#profileChart'), P.thetaMin, null);
    setBusy(false);
  });

  var ej = $('#exportJson'), ec = $('#exportCsv'), tf = $('#tableFilter'), vtBody = $('#vtBody');
  if (ej) ej.addEventListener('click', exportJson);
  if (ec) ec.addEventListener('click', exportCsv);
  if (tf) tf.addEventListener('change', function () { Analysis.filter = tf.value; buildIndex(); });
  if (vtBody) vtBody.addEventListener('scroll', function () { renderVRows(false); }, { passive: true });

  var prod = $('#analysisProduct');
  if (prod) prod.addEventListener('change', function () {
    if (Analysis.series && !Analysis.busy) renderResults(false);
  });

  var urlInput = $('#apiUrl'), modeSelect = $('#apiMode'), checkBtn = $('#apiCheck');
  if (urlInput) { urlInput.value = ModelAPI.base;
    urlInput.addEventListener('change', function () { ModelAPI.setBase(urlInput.value.trim()); ModelAPI.online = null; ModelAPI.status('', 'не проверено'); }); }
  if (modeSelect) { modeSelect.value = ModelAPI.mode;
    modeSelect.addEventListener('change', function () {
      ModelAPI.setMode(modeSelect.value);
      if (modeSelect.value === 'server') ModelAPI.health();
      else { ModelAPI.status('', 'локальный режим'); toast('Локальная обработка по геометрической метрике — сервер моделей не требуется.', ''); }
    }); }
  if (checkBtn) checkBtn.addEventListener('click', function () { if (urlInput) ModelAPI.setBase(urlInput.value.trim()); ModelAPI.health(); });
  ModelAPI.status('', ModelAPI.mode === 'server' ? 'серверный режим' : 'локальный режим');
  setBusy(false);
}

/* ================= Навигация ================= */
function showPage(name) {
  var target = document.getElementById('page-' + name);
  if (!target) return;
  $all('.page').forEach(function (p) { p.classList.remove('active'); });
  target.classList.add('active');
  $all('.nav-links button[data-page]').forEach(function (b) { b.classList.toggle('active', b.dataset.page === name); });
  var links = $('#navLinks'); if (links) links.classList.remove('open');
  try { if (location.hash !== '#' + name) history.replaceState(null, '', '#' + name); } catch (e) {}
  window.scrollTo({ top: 0, behavior: REDUCED ? 'auto' : 'smooth' });
  if (name === 'analysis') { drawProfile($('#profileChart'), P.thetaMin, null); if (Analysis.series) renderVRows(true); }
  revealInit();
}
window.showPage = showPage;

function revealInit() {
  var items = $all('.page.active .reveal:not(.in)');
  if (!('IntersectionObserver' in window)) { items.forEach(function (e) { e.classList.add('in'); }); return; }
  var io = new IntersectionObserver(function (entries) {
    entries.forEach(function (e, i) {
      if (e.isIntersecting) { setTimeout(function () { e.target.classList.add('in'); }, i * 60); io.unobserve(e.target); }
    });
  }, { threshold: .1 });
  items.forEach(function (e) { io.observe(e); });
}

/* ================= Старт ================= */
document.addEventListener('DOMContentLoaded', function () {
  try {
    $all('[data-page]').forEach(function (b) { b.addEventListener('click', function () { showPage(b.dataset.page); }); });
    var burger = $('#navToggle');
    if (burger) burger.addEventListener('click', function () { var l = $('#navLinks'); if (l) l.classList.toggle('open'); });
  } catch (e) { console.warn('nav', e); }

  try { initParams(); } catch (e) { console.warn('params', e); }
  try { initAnalysis(); } catch (e) { console.warn('analysis', e); }

  try {
    var rt = null;
    addEventListener('resize', function () {
      clearTimeout(rt);
      rt = setTimeout(function () { renderVRows(true); drawProfile($('#profileChart'), P.thetaMin, null); }, 140);
    });
    var initial = (location.hash || '').slice(1);
    if (initial && document.getElementById('page-' + initial)) showPage(initial);
    revealInit();
    drawProfile($('#profileChart'), P.thetaMin, null);
  } catch (e) { console.warn('misc', e); }
});