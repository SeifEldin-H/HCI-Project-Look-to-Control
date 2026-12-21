import assert from "node:assert/strict";
import { TARGETS, GazeModel, OneEuroFilter, extractGazeFeatures, rejectOutliers, solveLinear, median, percentile } from "../docs/js/gaze-core.js";
import { GazeTracker, DwellSelector, BlinkClicker, CONFIRM, UNDO, CLICK, CORRECTION } from "../docs/js/tracker.js";
import { CalibrationSession } from "../docs/js/controller.js";

let passed = 0;
const test = (name, fn) => { fn(); passed++; console.log("ok -", name); };

// deterministic RNG + gaussian
let seed = 12345;
const rand = () => { seed = (seed * 1664525 + 1013904223) % 4294967296; return seed / 4294967296; };
const gauss = (sd) => sd * Math.sqrt(-2 * Math.log(rand() + 1e-12)) * Math.cos(2 * Math.PI * rand());

// 7 features: ix, iy_c, iy_l, yaw, pitch, eye-look h, eye-look v
const trueFeatures = (nx, ny) => [
  0.30 + 0.40 * nx + 0.03 * (nx - 0.5) ** 2,
  -0.02 + 0.10 * ny,
  0.35 + 0.30 * ny - 0.04 * (ny - 0.5) * (nx - 0.5),
  0.02, 0.03,
  (nx - 0.5) * 1.2, (0.5 - ny) * 1.0,
];
const noisy = (f, sd = 0.012) => f.map((v, i) => v + gauss(sd) * (i === 3 || i === 4 ? 0.3 : 1));

test("solveLinear solves a known system", () => {
  const x = solveLinear([[2, 1], [1, 3]], [[3, 1], [5, 0]]);
  assert.ok(Math.abs(x[0][0] - 0.8) < 1e-9 && Math.abs(x[1][0] - 1.4) < 1e-9);
});

test("median / percentile match numpy", () => {
  assert.equal(median([3, 1, 2]), 2);
  assert.equal(median([1, 2, 3, 4]), 2.5);
  assert.ok(Math.abs(percentile([1, 2, 3, 4, 5], 20) - 1.8) < 1e-9);
});

test("rejectOutliers removes a glitch frame", () => {
  const s = Array.from({ length: 20 }, () => noisy([0.5, 0.1, 0.5, 0.02, 0.03, 0.1, 0.0], 0.003));
  s.push([0.9, 0.5, 0.1, 0.3, 0.3, 0.9, 0.9]);
  assert.equal(rejectOutliers(s).length, 20);
});

test("GazeModel learns the mapping from 7 features; held-out error is small", () => {
  const pts = TARGETS.map(([x, y]) => rejectOutliers(Array.from({ length: 28 }, () => noisy(trueFeatures(x, y)))));
  const W = 1130, H = 820;
  const m = new GazeModel().fit(pts, TARGETS, W, H);
  assert.equal(m.beta.length, 1 + 7 + 3, "intercept + 7 features + 3 quadratic terms");
  assert.ok(m.looErrorPx < 40, `LOO error ${m.looErrorPx}`);
  let sum = 0; const N = 300;
  for (let i = 0; i < N; i++) {
    const nx = 0.1 + 0.8 * rand(), ny = 0.1 + 0.8 * rand();
    const [px, py] = m.predictRaw(noisy(trueFeatures(nx, ny)));
    sum += Math.hypot((px - nx) * W, (py - ny) * H);
  }
  console.log(`   LOO ${m.looErrorPx.toFixed(1)}px alpha=${m.alpha}; held-out raw mean ${(sum / N).toFixed(1)}px`);
  assert.ok(sum / N < 60);
});

test("OneEuroFilter: calms jitter, follows a jump quickly (new defaults)", () => {
  const f = new OneEuroFilter(); const out = []; let t = 0;
  for (let i = 0; i < 120; i++) { out.push(f.filter((i < 60 ? 0.3 : 0.7) + gauss(0.01), t)); t += 1 / 30; }
  const still = out.slice(30, 60); const mean = still.reduce((a, b) => a + b) / still.length;
  const sd = Math.sqrt(still.reduce((a, b) => a + (b - mean) ** 2, 0) / still.length);
  assert.ok(sd < 0.006, `jitter ${sd}`);
  const reach = out.slice(60).findIndex((v) => Math.abs(v - 0.7) < 0.04);
  assert.ok(reach >= 0 && reach <= 4, `reach ${reach}`);
});

test("extractGazeFeatures: 7 values; the eye-look blendshapes add up as left/right and up/down", () => {
  assert.equal(extractGazeFeatures(new Array(400).fill({ x: 0, y: 0 })), null);
  const lm = Array.from({ length: 478 }, () => ({ x: 0.5, y: 0.5, z: 0 }));
  Object.assign(lm, {
    33: { x: 0.35, y: 0.45 }, 133: { x: 0.45, y: 0.45 }, 362: { x: 0.55, y: 0.45 }, 263: { x: 0.65, y: 0.45 },
    159: { x: 0.40, y: 0.43 }, 145: { x: 0.40, y: 0.47 }, 386: { x: 0.60, y: 0.43 }, 374: { x: 0.60, y: 0.47 },
    468: { x: 0.40, y: 0.45 }, 473: { x: 0.60, y: 0.45 }, 1: { x: 0.5, y: 0.55 }, 152: { x: 0.5, y: 0.75 },
  });
  const f = extractGazeFeatures(lm, {});
  assert.equal(f.length, 7);
  assert.ok(Math.abs(f[0] - 0.5) < 1e-9, "iris centred in the eye => ix 0.5");
  assert.deepEqual([f[5], f[6]], [0, 0], "no scores => h = v = 0");
  const right = extractGazeFeatures(lm, { eyeLookInLeft: 0.6, eyeLookOutRight: 0.4, eyeLookOutLeft: 0.1, eyeLookInRight: 0.1, eyeLookUpLeft: 0.2, eyeLookUpRight: 0.2, eyeLookDownLeft: 0.0, eyeLookDownRight: 0.0 });
  assert.ok(Math.abs(right[5] - 0.4) < 1e-9 && Math.abs(right[6] - 0.2) < 1e-9, `${right[5]} ${right[6]}`);
});

// ---- blink freeze ----
const makeTracker = () => {
  const t = new GazeTracker();
  t.setModel({ predictRaw: (f) => [f[0], f[1]] });
  return t;
};

test("marker stays put during a blink with corrupted landmarks", () => {
  const tr = makeTracker(); let now = 100; const out = [];
  const profile = [...Array(20).fill(0.02), 0.1, 0.3, 0.6, 0.9, 0.95, 0.95, 0.9, 0.7, 0.4, 0.2, 0.1, ...Array(15).fill(0.02)];
  for (const b of profile) {
    now += 0.035;
    let f = [0.4 + gauss(0.004), 0.6 + gauss(0.004)];
    if (b > 0.08) f = [f[0] + 0.05 * b, f[1] - 0.35 * b];
    const { open } = tr.eyesOpenState(b);
    out.push(tr.predict(f, open, now));
  }
  const dev = Math.max(...out.map((g) => Math.max(Math.abs(g[0] - 0.4), Math.abs(g[1] - 0.6))));
  assert.ok(dev < 0.01, `deviation ${dev}`);
});

test("a high resting blink score (squint/glasses) is not treated as closed", () => {
  const tr = makeTracker(); let closed = 0;
  for (let i = 0; i < 100; i++) if (!tr.eyesOpenState(0.5 + gauss(0.02)).open) closed++;
  assert.ok(closed < 5, `closed frames ${closed}`);
});

test("click fine-tuning: a drifting estimate converges; far-away or stale clicks are ignored", () => {
  const tr = makeTracker(); let now = 10;
  const run = (n, bias) => { for (let i = 0; i < n; i++) { now += 0.035; tr.predict([0.5 + bias, 0.5], true, now); } };
  run(30, 0);
  run(30, 0.08);                                           // posture drift: the estimate is now 0.08 off
  const err = () => Math.abs(tr.lastGaze[0] - 0.5);
  const before = err();
  for (let i = 0; i < 8; i++) { assert.ok(tr.learnFromClick(0.5, 0.5, now)); run(4, 0.08); }
  assert.ok(before > 0.05 && err() < 0.02, `${before} -> ${err()}`);
  assert.equal(tr.correctionCount, 8);
  assert.ok(Math.abs(tr.gazeOffset[0]) <= CORRECTION.max + 1e-9);
  assert.equal(tr.learnFromClick(0.95, 0.95, now), false, "click far from the gaze");
  assert.equal(tr.learnFromClick(0.5, 0.5, now + 1.0), false, "stale estimate");
  assert.equal(tr.learnFromClick(1.4, 0.5, now), false, "click outside the window");
});

// ---- dwell + blink click ----
test("dwell highlights after 0.7 s, never selects Confirm, and is quiet after a click", () => {
  const d = new DwellSelector();
  assert.equal(d.update(2, 0.0, null), null);
  assert.equal(d.update(2, 0.5, null), null);
  assert.equal(d.update(2, 0.8, null), 2);
  d.markClicked(2);
  assert.equal(d.update(2, 5.0, null), null, "no re-select while still on the clicked button");
  assert.equal(d.update(3, 5.1, null), null);
  assert.equal(d.update(3, 6.0, null), 3);
  const c = new DwellSelector();
  c.update(CONFIRM, 0.0, 1); assert.equal(c.update(CONFIRM, 2.0, 1), null, "Confirm is a target, not a device to highlight");
});

const lookFor = (c, hit, from, to, step = 0.035) => { for (let t = from; t < to; t += step) c.recordHit(hit, t); };

test("blink clicks the button looked at BEFORE the eyes closed", () => {
  const c = new BlinkClicker();
  lookFor(c, 1, 0, 2);
  assert.equal(c.process(0.1, 0.1, 2000), null);
  c.process(0.9, 0.9, 2050);                              // eyes close (gaze estimate drifts to 4...)
  c.recordHit(4, 2.1);
  assert.equal(c.process(0.9, 0.9, 2300), null);
  assert.deepEqual(c.process(0.1, 0.1, 2700), { type: "click", target: 1, durationMs: 650 });
});

test("a marker that only brushes a neighbouring button does not decide the click", () => {
  const c = new BlinkClicker();
  lookFor(c, CONFIRM, 0, 1.05);
  lookFor(c, 4, 1.05, 1.15);                              // brushes Fan for ~0.1 s...
  lookFor(c, CONFIRM, 1.15, 1.9);                         // ...then back on Confirm
  c.process(0.9, 0.9, 2000);
  assert.equal(c.blinkTarget, CONFIRM);
  // but if the gaze genuinely moved to Fan for most of the window, Fan wins
  const d = new BlinkClicker();
  lookFor(d, CONFIRM, 0, 1.4); lookFor(d, 4, 1.4, 1.9);
  d.process(0.9, 0.9, 2000);
  assert.equal(d.blinkTarget, 4);
  // and a gaze flicking around with no clear winner picks nothing
  const e = new BlinkClicker();
  for (let t = 1.5, k = 0; t < 1.9; t += 0.035, k++) e.recordHit([1, 4, CONFIRM][k % 3], t);
  e.process(0.9, 0.9, 2000);
  assert.equal(e.blinkTarget, null);
});

test("Confirm fires at the short hold time with the eyes still closed, once, and not on reopen", () => {
  const c = new BlinkClicker();
  lookFor(c, CONFIRM, 0, 1.9);
  assert.equal(c.process(0.9, 0.9, 2000), null);
  assert.equal(c.process(0.9, 0.9, 2150), null, "too early");
  const ev = c.process(0.9, 0.9, 2000 + CLICK.confirmMs + 10);
  assert.equal(ev.type, "early"); assert.equal(ev.target, CONFIRM);
  assert.equal(c.process(0.9, 0.9, 2500), null, "no second press while still closed");
  assert.equal(c.process(0.1, 0.1, 2900), null, "reopening does nothing more");
});

test("a device click still needs the long blink; ordinary short blinks are silent, near-misses explained", () => {
  const c = new BlinkClicker();
  lookFor(c, 2, 0, 1.9);
  c.process(0.9, 0.9, 2000); assert.equal(c.process(0.1, 0.1, 2150), null, "0.15 s: an ordinary blink");
  lookFor(c, 2, 2.2, 3.9);
  c.process(0.9, 0.9, 4000); assert.equal(c.process(0.1, 0.1, 4400).type, "short", "0.4 s on a device");
  lookFor(c, 2, 4.5, 5.9);
  c.process(0.9, 0.9, 6000); assert.equal(c.process(0.1, 0.1, 8000).type, "long");
  lookFor(c, 2, 8.2, 9.9);
  c.process(0.9, 0.9, 10000); assert.equal(c.process(0.1, 0.1, 10700).type, "click");
  lookFor(c, 2, 10.0, 10.7);
  c.process(0.9, 0.9, 10750); assert.equal(c.process(0.1, 0.1, 11300).type, "cooldown", "0.55 s blink ending 0.6 s after a click");
});

test("canFire=false (door dialog) blocks the early Confirm press; faceLost reports an interrupted blink", () => {
  const c = new BlinkClicker();
  lookFor(c, CONFIRM, 0, 1.9);
  c.process(0.9, 0.9, 2000);
  assert.equal(c.process(0.9, 0.9, 2400, false), null);
  assert.deepEqual(c.faceLost(), { type: "facelost" });
  assert.equal(c.faceLost(), null);
});


test("Undo is a fast gaze target like Confirm: never highlighted by dwell, fires at 0.3 s with eyes shut", () => {
  const d = new DwellSelector(); d.update(UNDO, 0, 1);
  assert.equal(d.update(UNDO, 2.0, 1), null, "Undo is a button, not a device to highlight");
  const c = new BlinkClicker();
  lookFor(c, UNDO, 0, 1.9);
  c.process(0.9, 0.9, 2000);
  const ev = c.process(0.9, 0.9, 2000 + CLICK.confirmMs + 10);
  assert.deepEqual([ev.type, ev.target], ["early", UNDO]);
  assert.equal(c.process(0.1, 0.1, 2900), null, "reopening does nothing more");
});

// ---- calibration session ----
function runCalibration(fps) {
  const tr = new GazeTracker();
  const W = 1130, H = 820;
  let now = 0;
  const sess = new CalibrationSession(W, H, now);
  let retries = 0, status = "";
  while (status !== "done" && now < 600) {
    now += 1 / fps;
    const [nx, ny] = sess.target;
    const f = noisy(trueFeatures(nx, ny), 0.01);
    const { open } = tr.eyesOpenState(0.03 + gauss(0.02));
    const info = sess.advance(open ? f : null, now);
    status = info.status; if (status === "retry") retries++;
  }
  return { done: status === "done", now, retries, sess };
}
for (const fps of [30, 8, 5]) {
  test(`calibration completes at ${fps} fps`, () => {
    const r = runCalibration(fps);
    assert.ok(r.done, "did not finish");
    assert.equal(r.retries, 0);
    assert.ok(r.sess.model.looErrorPx < 60);
  });
}

test("calibration retries a point when no clean frames arrive, then recovers", () => {
  const W = 1000, H = 800; let now = 0;
  const sess = new CalibrationSession(W, H, now);
  let sawRetry = false;
  for (let i = 0; i < 400 && !sawRetry; i++) { now += 0.03; if (sess.advance(null, now).status === "retry") sawRetry = true; }
  assert.ok(sawRetry);
  const info = (() => { let r; for (let i = 0; i < 200; i++) { now += 0.03; r = sess.advance(noisy(trueFeatures(...sess.target)), now); if (r.status === "next") return r; } })();
  assert.equal(info.status, "next");
});

console.log(`\n${passed} tests passed`);
