// Pure maths for gaze estimation. No DOM, no camera: runs in the browser and in Node tests.
// This is a port of the Python version's "GAZE CORE".

// 5 columns x 3 rows = 15 calibration points, as fractions of the browser viewport.
export const TARGETS = [];
for (const y of [0.08, 0.5, 0.92]) for (const x of [0.08, 0.29, 0.5, 0.71, 0.92]) TARGETS.push([x, y]);

export const CAL = {
  settleSeconds: 0.8,        // time for the eyes to land on the target before sampling
  sampleTargetFrames: 24,    // clean frames wanted per point (independent of frame rate)
  sampleMinSeconds: 0.8,     // ...gathered over at least this long, so noise averages out
  sampleTimeoutSeconds: 6.0, // give up on a point after this long and say why
  minPointSamples: 8,        // accept a timed-out point only if it has at least this many
};

export const RIDGE_ALPHAS = [0.01, 0.1, 1.0, 10.0]; // chosen by leave-one-point-out validation
// Smallest allowed spread per feature: ix, iy_corner, iy_lid, yaw, pitch, eye-look h, eye-look v.
export const FEATURE_STD_FLOOR = [0.02, 0.02, 0.02, 0.01, 0.01, 0.03, 0.03];

// Smoothing of the gaze estimate (One Euro filter). Raise both for a snappier but jumpier marker.
export const FILTER = { minCutoff: 1.2, beta: 12.0 };

// ---------- small helpers ----------
export function median(values) {
  const a = [...values].sort((p, q) => p - q);
  const n = a.length;
  if (n === 0) return NaN;
  return n % 2 ? a[(n - 1) / 2] : (a[n / 2 - 1] + a[n / 2]) / 2;
}

export function percentile(values, p) { // linear interpolation, like numpy.percentile
  const a = [...values].sort((x, y) => x - y);
  if (a.length === 0) return NaN;
  const k = (a.length - 1) * (p / 100);
  const lo = Math.floor(k), hi = Math.ceil(k);
  return a[lo] + (a[hi] - a[lo]) * (k - lo);
}

export const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

/** Smooths hard when the signal is still, follows quickly when it moves. */
export class OneEuroFilter {
  constructor(minCutoff = FILTER.minCutoff, beta = FILTER.beta, dCutoff = 1.0) {
    this.minCutoff = minCutoff; this.beta = beta; this.dCutoff = dCutoff;
    this.reset();
  }
  reset(x = null, t = null) { this.xPrev = x; this.tPrev = t; this.dxPrev = 0; }
  static alpha(cutoff, dt) {
    const tau = 1 / (2 * Math.PI * cutoff);
    return 1 / (1 + tau / dt);
  }
  filter(x, t) {
    if (this.xPrev === null) { this.xPrev = x; this.tPrev = t; this.dxPrev = 0; return x; }
    const dt = Math.max(t - this.tPrev, 1e-3);
    const dx = (x - this.xPrev) / dt;
    const aD = OneEuroFilter.alpha(this.dCutoff, dt);
    const dxHat = aD * dx + (1 - aD) * this.dxPrev;
    const a = OneEuroFilter.alpha(this.minCutoff + this.beta * Math.abs(dxHat), dt);
    const xHat = a * x + (1 - a) * this.xPrev;
    this.xPrev = xHat; this.tPrev = t; this.dxPrev = dxHat;
    return xHat;
  }
}

/**
 * 7 numbers describing where the eyes point, robust to face distance/position.
 *  ix      iris x inside the eye (0 = one corner, 1 = other), averaged over both eyes
 *  iy_c    iris y relative to the eye-corner line, divided by eye width
 *  iy_l    iris y between upper and lower eyelid (helps vertical gaze)
 *  yaw/pitch  head-turn proxies from the nose position
 *  h, v    MediaPipe's eye-look blendshapes (left/right, up/down): a network's estimate of where
 *          the eyes point inside the head. Smoother than raw iris positions and not fooled by head turns.
 * `lm` is MediaPipe's landmark array (478 points with iris), each {x, y, z} in 0..1.
 * `scores` is {blendshape name: score}.
 */
export function extractGazeFeatures(lm, scores = {}) {
  if (!lm || lm.length < 478) return null;
  const li = lm[468], ri = lm[473];
  const lOuter = lm[33], lInner = lm[133], rInner = lm[362], rOuter = lm[263];
  const lTop = lm[159], lBottom = lm[145], rTop = lm[386], rBottom = lm[374];
  const lmin = Math.min(lOuter.x, lInner.x), lmax = Math.max(lOuter.x, lInner.x);
  const rmin = Math.min(rOuter.x, rInner.x), rmax = Math.max(rOuter.x, rInner.x);
  const lw = lmax - lmin, rw = rmax - rmin;
  const lden = lBottom.y - lTop.y, rden = rBottom.y - rTop.y;
  if (Math.min(lw, rw, Math.abs(lden), Math.abs(rden)) < 1e-4) return null;

  const nose = lm[1], chin = lm[152];
  const eyeMidX = (lOuter.x + rOuter.x) / 2, eyeMidY = (lOuter.y + rOuter.y) / 2;
  const faceW = Math.abs(rOuter.x - lOuter.x);
  const faceH = Math.abs(chin.y - eyeMidY);
  if (Math.min(faceW, faceH) < 1e-4) return null;

  // eyeLookIn = towards the nose, eyeLookOut = away from it: "in" on the left eye and "out" on the
  // right eye mean the same direction, so they add up.
  const g = (k) => scores[k] ?? 0;
  const lookH = ((g("eyeLookInLeft") + g("eyeLookOutRight")) - (g("eyeLookOutLeft") + g("eyeLookInRight"))) / 2;
  const lookV = ((g("eyeLookUpLeft") + g("eyeLookUpRight")) - (g("eyeLookDownLeft") + g("eyeLookDownRight"))) / 2;

  const lcy = (lOuter.y + lInner.y) / 2, rcy = (rOuter.y + rInner.y) / 2;
  return [
    ((li.x - lmin) / lw + (ri.x - rmin) / rw) / 2,
    ((li.y - lcy) / lw + (ri.y - rcy) / rw) / 2,
    ((li.y - lTop.y) / lden + (ri.y - rTop.y) / rden) / 2,
    (nose.x - eyeMidX) / faceW,
    (nose.y - eyeMidY) / faceH,
    lookH,
    lookV,
  ];
}

/** Drop frames far from the median (a late saccade, a half blink, a tracking glitch). */
export function rejectOutliers(samples, minKeep = CAL.minPointSamples) {
  const cols = samples[0].length;
  const med = [], limit = [];
  for (let c = 0; c < cols; c++) {
    const col = samples.map((s) => s[c]);
    const m = median(col);
    const mad = median(col.map((v) => Math.abs(v - m))) * 1.4826;
    med.push(m); limit.push(3.0 * Math.max(mad, 0.005));
  }
  const kept = samples.filter((s) => s.every((v, c) => Math.abs(v - med[c]) <= limit[c]));
  return kept.length >= minKeep ? kept : samples;
}

/** Solve A x = B (A is n x n, B is n x m) by Gauss-Jordan elimination with pivoting. */
export function solveLinear(A, B) {
  const n = A.length, m = B[0].length;
  const M = A.map((row, i) => [...row, ...B[i]]);
  for (let c = 0; c < n; c++) {
    let p = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
    if (Math.abs(M[p][c]) < 1e-12) throw new Error("singular matrix");
    [M[c], M[p]] = [M[p], M[c]];
    for (let r = 0; r < n; r++) {
      if (r === c) continue;
      const f = M[r][c] / M[c][c];
      if (f === 0) continue;
      for (let k = c; k < n + m; k++) M[r][k] -= f * M[c][k];
    }
  }
  return M.map((row, i) => row.slice(n).map((v) => v / row[i]));
}

/**
 * Ridge regression from eye features to viewport coordinates (0..1).
 * Trained on every clean frame of every calibration point (equal weight per point), with
 * quadratic terms for the eye features. The ridge strength is picked by leave-one-point-out
 * validation, which also gives an honest accuracy estimate.
 */
export class GazeModel {
  constructor() { this.mean = null; this.std = null; this.beta = null; this.alpha = null; this.looErrorPx = null; this.pointErrors = []; }

  static designRow(z) { return [1, ...z, z[0] * z[0], z[1] * z[1], z[0] * z[1]]; }

  standardize(f) { // clipping stops a one-off glitch from extrapolating to a wild position
    return f.map((v, i) => clamp((v - this.mean[i]) / this.std[i], -4, 4));
  }

  predictRaw(features) {
    const row = GazeModel.designRow(this.standardize(features));
    let x = 0, y = 0;
    for (let i = 0; i < row.length; i++) { x += row[i] * this.beta[i][0]; y += row[i] * this.beta[i][1]; }
    return [x, y];
  }

  fit(pointSamples, targets, width, height) {
    const all = pointSamples.flat();
    const cols = all[0].length;
    this.mean = Array.from({ length: cols }, (_, c) => all.reduce((s, r) => s + r[c], 0) / all.length);
    this.std = Array.from({ length: cols }, (_, c) => {
      const v = all.reduce((s, r) => s + (r[c] - this.mean[c]) ** 2, 0) / all.length;
      return Math.max(Math.sqrt(v), FEATURE_STD_FLOOR[c]);
    });
    const designs = pointSamples.map((smp) => smp.map((f) => GazeModel.designRow(this.standardize(f))));
    const P = designs.length, D = designs[0][0].length;

    const solve = (idx, alpha) => {
      const XtX = Array.from({ length: D }, () => new Array(D).fill(0));
      const XtT = Array.from({ length: D }, () => [0, 0]);
      for (const i of idx) {
        const w = 1 / designs[i].length;
        for (const row of designs[i]) {
          for (let a = 0; a < D; a++) {
            const wa = w * row[a];
            XtT[a][0] += wa * targets[i][0]; XtT[a][1] += wa * targets[i][1];
            for (let b = 0; b < D; b++) XtX[a][b] += wa * row[b];
          }
        }
      }
      for (let a = 1; a < D; a++) XtX[a][a] += alpha; // don't shrink the intercept
      return solveLinear(XtX, XtT);
    };

    let best = null;
    for (const alpha of RIDGE_ALPHAS) {
      const errs = [];
      for (let p = 0; p < P; p++) {
        const beta = solve([...Array(P).keys()].filter((i) => i !== p), alpha);
        let px = 0, py = 0;
        for (const row of designs[p]) for (let a = 0; a < D; a++) { px += row[a] * beta[a][0]; py += row[a] * beta[a][1]; }
        px /= designs[p].length; py /= designs[p].length;
        errs.push(Math.hypot((px - targets[p][0]) * width, (py - targets[p][1]) * height));
      }
      const mean = errs.reduce((s, e) => s + e, 0) / errs.length;
      if (best === null || mean < best.mean) best = { mean, alpha, errs };
    }
    this.looErrorPx = best.mean; this.alpha = best.alpha; this.pointErrors = best.errs;
    this.beta = solve([...Array(P).keys()], this.alpha);
    return this;
  }
}
