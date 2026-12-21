// Runs the real app.js against a tiny fake DOM and feeds it synthetic MediaPipe results.
// Covers: boot, calibration, gaze -> dwell, blink clicks (devices and the Confirm button), blink
// explanations, click fine-tuning, the 60 Hz marker, voice control, and the door-lock safety rule.
// (MediaPipe, the camera, the microphone and Unity themselves need a real browser.)
import assert from "node:assert/strict";

let clock = 1000; // fake performance.now() in ms
Object.defineProperty(globalThis, "performance", { value: { now: () => clock }, configurable: true });

const registry = [];
class FakeEl {
  constructor(tag = "div") {
    this.tag = tag; this.hidden = false; this.textContent = ""; this.className = ""; this.dataset = {};
    this.style = {}; this.children = []; this._q = {}; this._listeners = {}; this.disabled = false;
    this.classes = new Set(); this._rect = { left: 0, top: 0, right: 0, bottom: 0, width: 0, height: 0 };
    this.classList = {
      toggle: (c, on) => { (on === undefined ? !this.classes.has(c) : on) ? this.classes.add(c) : this.classes.delete(c); },
      add: (c) => this.classes.add(c), remove: (c) => this.classes.delete(c), contains: (c) => this.classes.has(c),
    };
    this.width = 0; this.height = 0; this.readyState = 4; this.currentTime = 0;
  }
  set innerHTML(v) { this._html = v; }
  addEventListener(type, fn) { (this._listeners[type] ??= []).push(fn); }
  setAttribute(k, v) { (this.attrs ??= {})[k] = v; }
  click() { (this._listeners.click ?? []).forEach((f) => f()); }
  appendChild(c) { this.children.push(c); if (c.tag === "script") setTimeout(() => c.onerror?.(), 0); return c; }
  querySelector(sel) { return (this._q[sel] ??= new FakeEl()); }
  querySelectorAll() { return []; }
  getBoundingClientRect() { return this._rect; }
  focus() {} play() { return Promise.resolve(); }
  getContext() {
    return new Proxy({}, {
      get: (_, k) => (k === "measureText" ? () => ({ width: 10 }) : () => {}),
      set: (_, k, v) => { if (k === "fillStyle" || k === "strokeStyle") (globalThis.__ctxColors ??= []).push(v); return true; },
    });
  }
  requestVideoFrameCallback() {}
}
const byId = {};
globalThis.document = {
  getElementById: (id) => (byId[id] ??= new FakeEl()),
  createElement: (tag) => { const e = new FakeEl(tag); registry.push(e); return e; },
  querySelector: () => new FakeEl(),
  querySelectorAll: (sel) => (sel === "#device-grid [data-device]" ? registry.filter((e) => e.dataset.device) : []),
  head: new FakeEl("head"),
  documentElement: { dataset: {} },   // <html data-contrast="...">
};
const storage = new Map();
globalThis.localStorage = { getItem: (k) => (storage.has(k) ? storage.get(k) : null), setItem: (k, v) => storage.set(k, String(v)) };
globalThis.matchMedia = () => ({ matches: false, addEventListener() {} });
const windowHandlers = {};
globalThis.window = globalThis;
globalThis.innerWidth = 1130; globalThis.innerHeight = 820; globalThis.devicePixelRatio = 1;
globalThis.HTMLVideoElement = class { };
globalThis.addEventListener = (type, fn) => { (windowHandlers[type] ??= []).push(fn); };
let rafQueue = [];
globalThis.requestAnimationFrame = (fn) => { rafQueue.push(fn); return rafQueue.length; };
const raf = () => { const q = rafQueue; rafQueue = []; q.forEach((fn) => fn(clock)); };

// fake speech engine (the real one needs a microphone and a browser)
class FakeEngine {
  static instances = [];
  constructor() { FakeEngine.instances.push(this); }
  start() { queueMicrotask(() => this.onstart?.()); }
  abort() {}
  say(...alts) { this.onresult?.({ resultIndex: 0, results: [Object.assign(alts.map((t) => ({ transcript: t })), { isFinal: true })] }); }
}
globalThis.SpeechRecognition = FakeEngine;
byId["voice-btn"] = new FakeEl("button"); byId["voice-btn"].textContent = "Voice: Off";   // as in index.html
byId["contrast-btn"] = new FakeEl("button");

await import("../docs/js/app.js");
await new Promise((r) => setTimeout(r, 20)); // let the missing Unity build fail over to the 2D plan
const app = window.__lookToControl, { home, tracker } = app;

let passed = 0;
// Tests run one after another (they share the page's state) and each one is AWAITED, so a failing
// async test really fails the run instead of being reported as passed.
let chain = Promise.resolve();
const test = (name, fn) => { chain = chain.then(async () => { await fn(); passed++; console.log("ok -", name); }); };

// layout like the real page: 2 x 3 device buttons, then Confirm ~75 px below them
const cards = registry.filter((e) => e.dataset.device);
const box = (l, t, w, h) => ({ left: l, top: t, right: l + w, bottom: t + h, width: w, height: h });
cards.forEach((c, i) => { c._rect = box(29 + (i % 2) * 265, 120 + Math.floor(i / 2) * 95, 255, 85); });
byId["confirm-btn"]._rect = box(29, 470, 360, 56);
byId["undo-btn"]._rect = box(399, 470, 150, 56);   // Undo sits right of Confirm, like the page
const center = (i) => { const r = cards[i]._rect; return [(r.left + r.right) / 2 / innerWidth, (r.top + r.bottom) / 2 / innerHeight]; };
const confirmCenter = [(29 + 180) / innerWidth, (470 + 28) / innerHeight];
const undoCenter = [(399 + 75) / innerWidth, (470 + 28) / innerHeight];
const undoBtn = byId["undo-btn"];
// the door dialog's two buttons (centre of the screen): Cancel on the left, Confirm on the right
byId["door-cancel"]._rect = box(430, 430, 120, 50); byId["door-confirm"]._rect = box(560, 430, 180, 50);
const doorCancelCenter = [490 / innerWidth, 455 / innerHeight], doorOkCenter = [650 / innerWidth, 455 / innerHeight];
const confirmBtn = byId["confirm-btn"];

// ---- synthetic MediaPipe result for a gaze point (nx, ny) and blink score ----
function fakeResult(nx, ny, blink = 0.03, noise = 0.0025) {
  const g = () => (Math.random() - 0.5) * 2 * noise;
  if (nx === null) return { faceLandmarks: [], faceBlendshapes: [] };
  if (blink > 0.08) { nx += 0.2 * blink; ny -= 0.3 * blink; }       // lids moving: iris landmarks go wild
  const lm = Array.from({ length: 478 }, () => ({ x: 0.5, y: 0.5, z: 0 }));
  const ix = 0.30 + 0.40 * nx, iy = 0.45 + (ny - 0.5) * 0.03;
  Object.assign(lm, {
    33: { x: 0.35, y: 0.45 }, 133: { x: 0.45, y: 0.45 }, 362: { x: 0.55, y: 0.45 }, 263: { x: 0.65, y: 0.45 },
    159: { x: 0.40, y: 0.43 }, 145: { x: 0.40, y: 0.47 }, 386: { x: 0.60, y: 0.43 }, 374: { x: 0.60, y: 0.47 },
    468: { x: 0.35 + ix * 0.1 + g() * 0.1, y: iy + g() * 0.01 }, 473: { x: 0.55 + ix * 0.1 + g() * 0.1, y: iy + g() * 0.01 },
    1: { x: 0.5, y: 0.55 }, 152: { x: 0.5, y: 0.75 },
  });
  const h = (nx - 0.5) * 1.2, v = (0.5 - ny) * 1.0;
  const cats = { eyeBlinkLeft: blink, eyeBlinkRight: blink,
    eyeLookInLeft: Math.max(0, h), eyeLookOutRight: Math.max(0, h), eyeLookOutLeft: Math.max(0, -h), eyeLookInRight: Math.max(0, -h),
    eyeLookUpLeft: Math.max(0, v), eyeLookUpRight: Math.max(0, v), eyeLookDownLeft: Math.max(0, -v), eyeLookDownRight: Math.max(0, -v) };
  return { faceLandmarks: [lm], faceBlendshapes: [{ categories: Object.entries(cats).map(([categoryName, score]) => ({ categoryName, score: score + g() * 0.2 })) }] };
}
// one camera frame (35 ms) with a display frame in between, like the real page
const frame = (nx, ny, blink) => { clock += 17; raf(); clock += 18; app.handleResult(fakeResult(nx, ny, blink), clock); };
const run = (secs, nx, ny, blink) => { for (let t = 0; t < secs * 1000; t += 35) frame(nx, ny, blink); };
const status = () => byId["status"].textContent;
const ring = () => byId["gaze-ring"];
const blinkAt = (nx, ny, secs = 0.75) => { run(secs, nx, ny, 0.95); run(0.5, nx, ny, 0.03); };
const highlight = (i) => { home.selectedIndex = null; const [nx, ny] = center(i); for (let k = 0; k < 120 && home.selectedIndex !== i; k++) frame(nx, ny, 0.03); assert.equal(home.selectedIndex, i, "dwell failed"); };
const settleOff = () => run(1.2, 0.5, 0.04);
const events = []; // what the page sends to Unity
const sent = () => byId["log"].textContent.split("\n").filter((l) => /->|\(no Unity/.test(l) || /\(/.test(l));

test("boots: six device cards, the 2D plan as fallback, voice button ready", () => {
  assert.equal(cards.length, 6);
  assert.match(byId["stage-caption"].textContent, /No Unity build found/);
  assert.equal(confirmBtn.disabled, true);
  assert.equal(byId["voice-btn"].textContent, "Voice: Off"); assert.equal(byId["voice-btn"].disabled, false);
});

test("mouse: clicking a card selects it, Confirm toggles it", () => {
  cards[0].click(); assert.equal(home.selectedIndex, 0); assert.ok(cards[0].classes.has("selected"));
  confirmBtn.click(); assert.equal(home.states.lights, true);
  assert.match(byId["log"].textContent, /lights\/turn_on \(mouse\)/); home.clearFlash();
});

test("calibration produces a model from 7 features per frame", () => {
  app._forceGazeMode(); app.startCalibration();
  let guard = 0;
  while (app.calibration && guard++ < 6000) { const [nx, ny] = app.calibration.target; frame(nx, ny, 0.03); }
  assert.ok(!app.calibration, "calibration finished"); assert.ok(tracker.model);
  assert.equal(tracker.model.beta.length, 1 + 7 + 3);
  assert.match(status(), /Gaze tracking active - estimated error/);
});

test("the ring follows the estimate, is redrawn every display frame, and glides without overshoot", () => {
  const a = center(0), b = center(4); run(1.0, ...a);
  const seen = new Set(); let maxX = 0, frames = 0;
  for (let t = 0; t < 600; t += 17) { // display frames only: the camera keeps delivering the new gaze point at 35 ms
    clock += 17; if (frames % 2 === 0) app.handleResult(fakeResult(...b), clock); raf(); frames++;
    seen.add(ring().style.transform); maxX = Math.max(maxX, app.markerDisp[0]);
  }
  console.log(`   ${seen.size} distinct ring positions while it travelled ~190 px (one per display frame, not one per camera frame)`);
  assert.ok(!ring().hidden && seen.size >= 8, `only ${seen.size} distinct ring positions`);
  assert.ok(maxX - Math.max(a[0], b[0]) < 0.03, "ring overshoots");
  const [tx, ty] = app.markerTarget; assert.ok(Math.hypot(tx - b[0], ty - b[1]) < 0.03);
});

test("gaze highlight is OFF by default: resting the gaze on a device changes nothing, but a blink still clicks it", () => {
  assert.equal(app.gazeHighlight, false); assert.equal(byId["highlight-btn"].textContent, "Gaze highlight: Off");
  assert.equal(byId["highlight-btn"].attrs["aria-pressed"], "false");
  home.selectedIndex = null; home.onChange(); const [nx, ny] = center(3);
  run(2.5, nx, ny);                                                   // resting on Thermostat for 2.5 s (the old dwell was 0.7 s)
  assert.equal(home.selectedIndex, null, "nothing may be highlighted just because the gaze rests on it");
  assert.ok([...cards, confirmBtn, undoBtn].every((c) => !c.classes.has("selected") && !c.classes.has("gaze-hover")), "nothing lights up");
  run(1.0, ...confirmCenter); run(1.0, ...undoCenter);                // ...nor Confirm / Undo under the ring
  assert.ok(!confirmBtn.classes.has("gaze-hover") && !undoBtn.classes.has("gaze-hover"));
  run(1.0, nx, ny); const before = home.states.thermostat; blinkAt(nx, ny);   // a deliberate blink still clicks what you look at
  assert.notEqual(home.states.thermostat, before); assert.match(app.blinkNote, /clicked Thermostat/);
  home.undo(); home.clearFlash();
});

test("the Gaze highlight button switches it on: it says so, is remembered, and the old behaviour returns", () => {
  byId["highlight-btn"].click();
  assert.equal(app.gazeHighlight, true); assert.equal(byId["highlight-btn"].textContent, "Gaze highlight: On");
  assert.equal(byId["highlight-btn"].attrs["aria-pressed"], "true"); assert.equal(storage.get("ltc-gaze-highlight"), "1");
});

test("dwell highlights the looked-at card (when gaze highlight is on)", () => { highlight(1); assert.ok(cards[1].classes.has("selected")); });

test("a 0.75 s blink on a device clicks it, and the marker does not jump", () => {
  const [nx, ny] = center(1), start = app.markerTarget.slice(); let dev = 0;
  for (const b of [0.1, 0.3, 0.6, 0.9, ...Array(18).fill(0.95), 0.7, 0.4, 0.2, 0.05]) {
    frame(nx, ny, b); dev = Math.max(dev, Math.hypot(app.markerTarget[0] - start[0], app.markerTarget[1] - start[1]));
  }
  run(0.4, nx, ny, 0.03);
  assert.ok(dev < 0.03, `marker moved ${dev}`); assert.equal(home.states.tv, true);
  assert.match(byId["log"].textContent, /tv\/turn_on \(blink\)/); assert.match(app.blinkNote, /clicked TV/);
});

test("Confirm is a gaze target: it lights up, then a blink on it confirms the highlighted device", () => {
  highlight(3); const before = home.states.thermostat;
  run(1.0, ...confirmCenter);
  assert.equal(home.selectedIndex, 3, "looking at Confirm must not change the highlight");
  assert.ok(confirmBtn.classes.has("gaze-hover"), "Confirm should light up under the gaze");
  blinkAt(...confirmCenter);
  assert.notEqual(home.states.thermostat, before, "blink on Confirm did not confirm");
  assert.equal(home.selectedIndex, null); assert.match(app.blinkNote, /pressed Confirm/);
  run(0.6, ...center(0)); assert.ok(!confirmBtn.classes.has("gaze-hover"), "un-lights when you look away");
});

test("Confirm fires ~0.3 s into the blink with the eyes still shut, and only once", () => {
  highlight(3); run(1.0, ...confirmCenter);
  const before = home.states.thermostat, n = byId["log"].textContent.split("\n").length; const t0 = clock;
  let firedAt = null;
  for (let t = 0; t < 1400; t += 35) { frame(...confirmCenter, 0.95); if (firedAt === null && home.states.thermostat !== before) firedAt = clock - t0; }
  console.log(`   Confirm pressed ${firedAt} ms after the eyes closed (hold time 300 ms), eyes still shut`);
  assert.ok(firedAt !== null && firedAt < 500, `fired at ${firedAt}`);
  run(0.7, ...confirmCenter, 0.03);
  assert.equal(byId["log"].textContent.split("\n").length, n + 1, "exactly one event");
});

test("ordinary quick blinks on Confirm do nothing", () => {
  highlight(3); run(1.0, ...confirmCenter); const before = home.states.thermostat;
  for (let i = 0; i < 3; i++) blinkAt(...confirmCenter, 0.18);
  assert.equal(home.states.thermostat, before); assert.equal(home.selectedIndex, 3);
});

test("a marker that briefly brushes a neighbour does not steal the Confirm blink", () => {
  highlight(2); settleOff(); const fan = home.states.fan, spk = home.states.speaker;
  run(0.7, ...confirmCenter); run(0.1, ...center(4)); run(0.25, ...confirmCenter);
  blinkAt(...confirmCenter);
  assert.equal(home.states.fan, fan, "a stray frame on Fan stole the click"); assert.notEqual(home.states.speaker, spk);
});

test("a steady look at a device + long blink clicks it in one step; 0.4 s is too short and says so", () => {
  highlight(2); settleOff(); const fan = home.states.fan;
  run(0.45, ...center(4)); blinkAt(...center(4), 0.4);
  assert.equal(home.states.fan, fan); assert.match(app.blinkNote, /too short/);
  run(1.0, ...center(4)); // lingering highlights Fan: that's fine, now a proper blink clicks it
  highlight(4); settleOff(); run(0.45, ...center(4)); blinkAt(...center(4), 0.75);
  assert.notEqual(home.states.fan, fan);
});

test("blink explanations: too long, face lost, nothing highlighted", () => {
  highlight(0); settleOff(); run(0.45, ...center(4)); blinkAt(...center(4), 1.9); assert.match(app.blinkNote, /too long/);
  highlight(0); run(0.8, ...confirmCenter); run(0.15, ...confirmCenter, 0.95);
  for (let i = 0; i < 14; i++) frame(null, null);                       // face disappears while the eyes are shut
  run(0.6, ...confirmCenter, 0.03); assert.match(app.blinkNote, /face was lost/);
  home.selectedIndex = null; home.onChange(); settleOff(); run(0.8, ...confirmCenter); blinkAt(...confirmCenter);
  assert.match(home.feedback, /Nothing to confirm/); assert.match(app.blinkNote, /no device is highlighted/);
  assert.match(status(), /Last blink: /);
});

test("mouse clicks fine-tune a drifting estimate; clicks far from the gaze are ignored", () => {
  const [nx, ny] = center(5 - 3); // some card
  run(1.0, nx, ny);
  const drift = 0.07; // posture drift shifts every iris reading
  const shifted = (secs) => { for (let t = 0; t < secs * 1000; t += 35) { clock += 17; raf(); clock += 18; app.handleResult(fakeResult(nx + drift, ny), clock); } };
  shifted(1.0);
  const err = () => Math.hypot(app.markerTarget[0] - nx, app.markerTarget[1] - ny);
  const before = err();
  const click = (x, y) => windowHandlers.pointerdown.forEach((fn) => fn({ clientX: x * innerWidth, clientY: y * innerHeight }));
  for (let i = 0; i < 8; i++) { click(nx, ny); shifted(0.12); }
  shifted(0.5); const after = err();
  console.log(`   error ${before.toFixed(3)} -> ${after.toFixed(3)} after ${tracker.correctionCount} clicks`);
  assert.ok(before > 0.04 && after < 0.02 && tracker.correctionCount === 8, `${before} -> ${after}`);
  click(0.05, 0.95); assert.equal(tracker.correctionCount, 8, "far click ignored");
  assert.match(status(), /fine-tuned by 8 clicks/);
});

test("DOOR SAFETY: gaze + blink on the door lock only opens the dialog; a real click confirms", () => {
  tracker.gazeOffset = [0, 0];
  highlight(5); const [nx, ny] = center(5); home.selectedIndex = null;
  run(1.2, nx, ny); blinkAt(nx, ny);
  assert.equal(home.states.door_lock, true); assert.equal(home.doorPending, "unlock"); assert.equal(byId["door-modal"].hidden, false);
  run(1.0, nx, ny); blinkAt(nx, ny);                                  // more looking/blinking while it is open
  assert.equal(home.states.door_lock, true);
  byId["door-confirm"].click();
  assert.equal(home.states.door_lock, false); assert.equal(byId["door-modal"].hidden, true);
  assert.match(byId["log"].textContent, /door_lock\/unlock \(mouse_safety_confirmation\)/);
});


test("Undo button: disabled until something has happened; a click reverses the last action", () => {
  home.history.length = 0; home.onChange(); home.states.lights = false;
  assert.equal(undoBtn.disabled, true); assert.match(undoBtn.title, /Nothing to undo/);
  cards[0].click(); confirmBtn.click();                       // lights on
  assert.equal(home.states.lights, true); assert.equal(undoBtn.disabled, false);
  assert.equal(undoBtn.title, "Undo: Lights back to Off");
  undoBtn.click();
  assert.equal(home.states.lights, false); assert.equal(undoBtn.disabled, true);
  assert.match(byId["log"].textContent, /lights\/turn_off \(undo\)/); assert.match(byId["feedback"].textContent, /Undone/);
  home.clearFlash();
});

test("Undo by gaze: it lights up under the gaze and a 0.3 s blink on it undoes the last action", () => {
  settleOff(); home.history.length = 0; home.selectedIndex = null; home.states.fan = false;
  cards[4].click(); confirmBtn.click(); assert.equal(home.states.fan, true);       // fan on (mouse)
  home.clearFlash(); run(1.0, ...undoCenter);
  assert.ok(undoBtn.classes.has("gaze-hover"), "Undo should light up under the gaze");
  assert.ok(!confirmBtn.classes.has("gaze-hover"));
  const t0 = clock; let firedAt = null;
  for (let t = 0; t < 1200; t += 35) { frame(...undoCenter, 0.95); if (firedAt === null && home.states.fan === false) firedAt = clock - t0; }
  console.log(`   Undo pressed ${firedAt} ms after the eyes closed`);
  assert.ok(firedAt !== null && firedAt < 500); assert.match(app.blinkNote, /pressed Undo/);
  run(0.6, ...undoCenter, 0.03);
  assert.equal(home.states.fan, false); assert.equal(undoBtn.disabled, true, "only one action was undone");
  run(0.6, ...center(0)); assert.ok(!undoBtn.classes.has("gaze-hover"));
});

test("blinking on Undo with nothing to undo says so; Undo never gets highlighted as a device", () => {
  home.history.length = 0; home.selectedIndex = null; home.onChange(); run(1.0, ...undoCenter);
  assert.ok(!undoBtn.classes.has("gaze-hover"), "nothing to undo: no highlight");
  assert.equal(home.selectedIndex, null);
  blinkAt(...undoCenter);
  assert.match(home.feedback, /Nothing to undo/);
});

test("the camera preview is gone: no preview box in the page, only an invisible element for the tracker", () => {
  assert.equal(byId["camera-off"], undefined, "no 'camera preview off' box");
});


// ---------------------------------------------------------------- door dialog by gaze + blink
const openDoorDialog = () => {
  home.cancelDoor(); home.states.door_lock = true; home.history.length = 0; tracker.gazeOffset = [0, 0];
  home.select(5, "mouse"); home.confirm("mouse");                       // Door Lock -> Confirm opens the dialog
  assert.equal(home.doorPending, "unlock"); assert.equal(byId["door-modal"].hidden, false);
};

test("door dialog by gaze: a blink on Confirm is ignored until the gaze has been HELD there for a second", () => {
  settleOff(); openDoorDialog(); events.length = 0;
  run(0.5, ...doorOkCenter);                                          // looking at "Confirm unlock" for only half a second
  assert.ok(byId["door-confirm"].classes.has("gaze-hover")); assert.ok(!byId["door-confirm"].classes.has("armed"));
  assert.match(byId["door-hint"].textContent, /Keep looking at "Confirm unlock"/);
  blinkAt(...doorOkCenter);                                           // ...and blinks
  assert.equal(home.states.door_lock, true, "must not unlock on a quick look + blink"); assert.equal(home.doorPending, "unlock");
  assert.match(app.blinkNote, /hold your gaze on it for 1 second first/);
  run(1.4, ...doorOkCenter);                                          // now hold the gaze
  assert.ok(byId["door-confirm"].classes.has("armed"), "armed after a second of steady gaze");
  assert.match(byId["door-hint"].textContent, /Ready - blink for about 0\.5 s to unlock the door/);
  blinkAt(...doorOkCenter);                                           // a deliberate blink now confirms
  assert.equal(home.states.door_lock, false, "unlocked by gaze + blink"); assert.equal(home.doorPending, null);
  assert.equal(byId["door-modal"].hidden, true);
  assert.match(byId["log"].textContent, /door_lock\/unlock \(blink_safety_confirmation\)/);
  assert.match(app.blinkNote, /confirmed: unlock the door/);
});

test("door dialog by gaze: the same blink does not click whatever is behind the dialog once it closes", () => {
  const before = JSON.stringify(home.states);
  run(1.0, ...center(0)); blinkAt(...center(0), 0.3);                 // a quick blink right after: nothing happens
  assert.equal(JSON.stringify(home.states), before);
});

test("door dialog by gaze: Cancel needs only a quick 0.3 s blink and leaves the door as it was", () => {
  settleOff(); openDoorDialog();                                      // locked again, dialog open
  run(0.6, ...doorCancelCenter);
  assert.ok(byId["door-cancel"].classes.has("gaze-hover")); assert.match(byId["door-hint"].textContent, /Looking at Cancel/);
  const t0 = clock; let closedAt = null;
  for (let t = 0; t < 1200; t += 35) { frame(...doorCancelCenter, 0.95); if (closedAt === null && home.doorPending === null) closedAt = clock - t0; }
  console.log(`   dialog cancelled ${closedAt} ms after the eyes closed`);
  assert.ok(closedAt !== null && closedAt < 500); assert.equal(home.states.door_lock, true);
  assert.match(home.feedback, /Unlock cancelled - Door remains locked/);
  run(0.6, ...doorCancelCenter, 0.03);
});

test("door dialog by gaze: blinking while looking elsewhere does nothing; the devices behind the dialog can't be clicked", () => {
  settleOff(); openDoorDialog(); const before = JSON.stringify(home.states);
  run(1.2, ...center(0)); blinkAt(...center(0));                      // looking at the Lights card, behind the dialog
  run(1.2, ...confirmCenter); blinkAt(...confirmCenter);              // ...and at the main Confirm button
  assert.equal(JSON.stringify(home.states), before); assert.equal(home.doorPending, "unlock");
  assert.match(app.blinkNote, /not looking at Cancel or Confirm/);
  home.cancelDoor();
});

test("door dialog by gaze: a flicker off Confirm keeps the hold; looking away for good restarts it", () => {
  settleOff(); openDoorDialog();
  run(0.7, ...doorOkCenter); run(0.1, ...doorCancelCenter); run(0.5, ...doorOkCenter);   // a 0.1 s flicker is forgiven
  assert.ok(byId["door-confirm"].classes.has("armed"), "the hold survives a short flicker");
  run(0.8, ...center(0));                                                                 // really looking away
  run(0.6, ...doorOkCenter);                                                               // back, but only 0.6 s
  assert.ok(!byId["door-confirm"].classes.has("armed"), "the hold restarted");
  home.cancelDoor();
});

test("DOOR SAFETY: voice still cannot confirm or cancel the dialog, and a mouse click still works", async () => {
  settleOff(); openDoorDialog();
  byId["voice-btn"].click(); await new Promise((r) => setTimeout(r, 5));      // voice on
  const eng = FakeEngine.instances.at(-1);
  for (const phrase of ["confirm", "yes", "OK.", "unlock the door", "cancel"]) { clock += 1500; eng.say(phrase); }
  assert.equal(home.doorPending, "unlock"); assert.equal(home.states.door_lock, true);
  byId["voice-btn"].click();                                                   // voice off again for the next test
  byId["door-confirm"].click();
  assert.equal(home.states.door_lock, false); assert.match(byId["log"].textContent, /door_lock\/unlock \(mouse_safety_confirmation\)/);
});

// ---------------------------------------------------------------- voice
test("voice: the button shows the STATE (Voice: Off -> On), the panel shows what is heard, and spoken commands drive the devices", async () => {
  const btn = byId["voice-btn"], panel = byId["voice-panel"];
  assert.equal(btn.textContent, "Voice: Off"); assert.equal(btn.attrs?.["aria-pressed"] ?? "false", "false");
  btn.click(); assert.equal(btn.textContent, "Voice: On", "pressing it turns voice on and says so");
  assert.equal(panel.dataset.state, "starting"); assert.equal(btn.attrs["aria-pressed"], "true");
  await new Promise((r) => setTimeout(r, 5));
  const eng = FakeEngine.instances.at(-1);
  assert.equal(panel.dataset.state, "listening"); assert.match(byId["voice-status"].textContent, /Listening/);
  const interim = (t) => eng.onresult({ resultIndex: 0, results: [Object.assign([{ transcript: t }], { isFinal: false })] });
  interim("turn on the"); assert.equal(byId["voice-heard"].textContent, "Hearing: \u201cturn on the\u201d");
  home.states.lights = false; home.states.fan = false; home.selectedIndex = null;
  eng.say("Turn on the lights.");                                     // browsers capitalise and add full stops
  assert.equal(home.states.lights, true); assert.match(byId["log"].textContent, /lights\/turn_on \(voice\)/);
  assert.equal(byId["voice-heard"].textContent, "", "the live text clears once the phrase is final");
  eng.say("Fan"); assert.equal(home.selectedIndex, 4); assert.equal(home.states.fan, false);
  eng.say("OK."); assert.equal(home.states.fan, true);
  eng.say("hello world"); assert.match(byId["voice-status"].textContent, /not a command I know/);
});

test("VOICE SAFETY: 'unlock the door' only opens the mouse-only dialog; voice cannot confirm it", async () => {
  home.states.door_lock = true; home.doorPending = null; home.cancelDoor?.();
  const eng = FakeEngine.instances.at(-1);
  eng.say("unlock the door");
  assert.equal(home.states.door_lock, true); assert.equal(home.doorPending, "unlock"); assert.equal(byId["door-modal"].hidden, false);
  await new Promise((r) => setTimeout(r, 5)); clock += 2000;
  eng.say("confirm"); eng.say("yes"); eng.say("okay");
  assert.equal(home.states.door_lock, true, "voice must never unlock the door");
  home.cancelDoor();
});

test("voice: pressing it again turns it off and the button says Voice: Off", async () => {
  byId["voice-btn"].click();
  assert.equal(byId["voice-btn"].textContent, "Voice: Off"); assert.equal(byId["voice-btn"].attrs["aria-pressed"], "false");
  assert.equal(byId["voice-panel"].dataset.state, "off"); assert.match(byId["voice-status"].textContent, /off/);
});

test("losing the face does not crash the loop or click anything", () => {
  const before = JSON.stringify(home.states);
  for (let i = 0; i < 20; i++) frame(null, null);
  assert.equal(JSON.stringify(home.states), before);
  assert.match(status(), /no face detected|Gaze tracking active/);
});



// ---------------------------------------------------------------- highlight off again, window changes, accuracy check
test("switching gaze highlight off again lights nothing, even for Confirm/Undo with something to confirm", () => {
  home.selectedIndex = 3; home.onChange(); run(1.0, ...confirmCenter);
  assert.ok(confirmBtn.classes.has("gaze-hover"), "on: Confirm lights up");
  byId["highlight-btn"].click();
  assert.equal(app.gazeHighlight, false); assert.equal(storage.get("ltc-gaze-highlight"), "0");
  assert.ok(!confirmBtn.classes.has("gaze-hover"), "off: it un-lights at once");
  home.selectedIndex = null; home.onChange(); run(2.0, ...center(1));
  assert.equal(home.selectedIndex, null); byId["highlight-btn"].click();           // on again for the next tests
});

test("viewport size comes from the page WITHOUT the scrollbar, so ring, targets and calibration agree", () => {
  const html = document.documentElement; html.clientWidth = 1000; html.clientHeight = 700; app.renderMarker(clock);
  run(1.0, 0.5, 0.5);
  const m = /translate\((-?\d+)px, (-?\d+)px\)/.exec(byId["gaze-ring"].style.transform);
  assert.ok(Math.abs(+m[1] - (Math.round(app.markerDisp[0] * 1000 - 26))) <= 1, `x ${m[1]} vs ${app.markerDisp[0] * 1000 - 26}`);
  assert.ok(Math.abs(+m[2] - (Math.round(app.markerDisp[1] * 700 - 26))) <= 1);
  delete html.clientWidth; delete html.clientHeight; run(0.5, 0.5, 0.5);
});

test("a window moved, resized or zoomed after calibration is reported instead of silently giving a wrong ring", () => {
  const warn = /moved, resized or zoomed since the gaze was calibrated.*Calibrate gaze/;
  run(0.4, 0.5, 0.5); assert.doesNotMatch(status(), warn);
  globalThis.screenX = 300; run(0.4, 0.5, 0.5); assert.match(status(), warn, "moved");
  globalThis.screenX = 0; run(0.4, 0.5, 0.5); assert.doesNotMatch(status(), warn);
  document.documentElement.clientWidth = 1000; run(0.4, 0.5, 0.5); assert.match(status(), warn, "resized/zoomed");
  delete document.documentElement.clientWidth; run(0.4, 0.5, 0.5); assert.doesNotMatch(status(), warn);
});

test("accuracy check: measures the real error, corrects a drift, and the button follows the state", () => {
  tracker.gazeOffset = [0, 0]; const drift = 0.07, checkBtn = byId["check-btn"];
  assert.equal(checkBtn.disabled, false, "enabled once calibrated");
  const miss = () => { run(1.2, 0.5, 0.5); return 0; };
  const drifted = (nx, ny) => { clock += 17; raf(); clock += 18; app.handleResult(fakeResult(nx + drift, ny), clock); };
  for (let i = 0; i < 40; i++) drifted(0.5, 0.5);                       // posture has drifted: the ring is now off
  const errBefore = Math.hypot(app.markerTarget[0] - 0.5, app.markerTarget[1] - 0.5);
  app.startCheck();
  assert.ok(app.checkSession); assert.equal(checkBtn.disabled, true); assert.equal(byId["calibration"].hidden, false);
  let guard = 0; while (app.checkSession && guard++ < 4000) { const [nx, ny] = app.checkSession.target; drifted(nx, ny); }
  assert.ok(!app.checkSession, "the check finished"); assert.equal(checkBtn.disabled, false); assert.equal(byId["calibration"].hidden, true);
  assert.ok(Math.abs(tracker.gazeOffset[0] + drift) < 0.03, `offset ${tracker.gazeOffset}`);
  for (let i = 0; i < 40; i++) drifted(0.5, 0.5);
  const errAfter = Math.hypot(app.markerTarget[0] - 0.5, app.markerTarget[1] - 0.5);
  console.log(`   drift ${errBefore.toFixed(3)} of the window before the check, ${errAfter.toFixed(3)} after`);
  assert.ok(errBefore > 0.04 && errAfter < 0.02, `${errBefore} -> ${errAfter}`);
  assert.match(status(), /Gaze tracking active - measured error .* after correcting a drift of \d+ px/);
});

test("accuracy check can be cancelled with Esc and leaves the estimate alone", () => {
  const offset = tracker.gazeOffset.slice(); app.startCheck(); assert.ok(app.checkSession);
  windowHandlers.keydown.forEach((fn) => fn({ key: "Escape" }));
  assert.ok(!app.checkSession); assert.equal(byId["calibration"].hidden, true); assert.deepEqual(tracker.gazeOffset, offset);
  assert.match(status(), /Accuracy check cancelled/);
});

// ---------------------------------------------------------------- high contrast
test("high contrast: the toggle flips <html data-contrast>, aria-pressed and the label, and the choice is saved", () => {
  const html = document.documentElement, btn = byId["contrast-btn"];
  assert.equal(html.dataset.contrast, "normal"); assert.equal(btn.attrs["aria-pressed"], "false"); assert.equal(btn.textContent, "High contrast: Off");
  btn.click();
  assert.equal(html.dataset.contrast, "high"); assert.equal(btn.attrs["aria-pressed"], "true"); assert.equal(btn.textContent, "High contrast: On");
  assert.equal(storage.get("ltc-high-contrast"), "1"); assert.equal(app.highContrast, true);
  btn.click(); assert.equal(html.dataset.contrast, "normal"); assert.equal(storage.get("ltc-high-contrast"), "0");
});

test("high contrast: the calibration screen (drawn on a canvas) switches to the high-contrast colours", () => {
  const colours = (hc) => {
    if (hc !== app.highContrast) byId["contrast-btn"].click();
    globalThis.__ctxColors = []; app._forceGazeMode(); app.startCalibration(); frame(0.5, 0.5, 0.03);
    const used = new Set(globalThis.__ctxColors); windowHandlers.keydown.forEach((fn) => fn({ key: "Escape" }));
    return used;
  };
  const normal = colours(false), high = colours(true);
  assert.ok(normal.has("#ffeb3b") && !normal.has("#ffff00"), "normal palette");
  assert.ok(high.has("#ffff00") && high.has("#00ff66") && high.has("#ffffff") && !high.has("#ffeb3b") && !high.has("#9aa7b5"), [...high].join(" "));
  byId["contrast-btn"].click();               // leave it off
  assert.equal(app.highContrast, false);
});

try { await chain; } catch (err) { console.error("\nFAILED:", err); process.exit(1); }
console.log(`\n${passed} tests passed`);
process.exit(0);
