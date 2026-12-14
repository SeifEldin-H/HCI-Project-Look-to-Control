// Gaze tracking state machine: blink-freeze, smoothing, click-based fine-tuning, dwell
// highlighting and blink-click. Pure logic (time is passed in), so it is testable without a camera.
import { OneEuroFilter, median, percentile, clamp } from "./gaze-core.js";

/** Hit values for the two action buttons (device buttons are hit as their index 0..5). */
export const CONFIRM = "confirm";
export const UNDO = "undo";
// The two buttons of the door safety dialog (only targets while that dialog is open).
export const DOOR_CONFIRM = "door-confirm";
export const DOOR_CANCEL = "door-cancel";
// These act on a short blink, the moment the hold time is reached, because they only do something
// when the gaze is steadily on them. Cancel is always safe, so it is fast too. DOOR_CONFIRM is
// deliberately NOT here: it needs the longer 0.5-1.2 s blink (and a held gaze, see app.js).
const FAST_TARGETS = new Set([CONFIRM, UNDO, DOOR_CANCEL]);

export const EYE = {
  openMax: 0.40,        // blink score above this: eyelids are moving, freeze the marker
  blinkRise: 0.15,      // ...or the score jumped this much in a few frames (blink starting)
  reopenHold: 0.15,     // keep holding while the lids rise again after a blink (s)
  freezeLookback: 0.15, // hold the position from just BEFORE the blink began (s)
  medianWindow: 3,      // median of the last N predictions removes single-frame spikes
};

export const CLICK = {
  blinkThreshold: 0.45, // both eyes must be at least this closed (same as the Python app)
  minMs: 500,           // clicking a device needs a deliberate blink, not a natural one
  maxMs: 1200,
  cooldownMs: 900,
  confirmMs: 300,       // pressing Confirm is quicker: it fires at this hold time, eyes still shut
  minNoteMs: 300,       // only explain blinks at least this long (ordinary blinks are shorter)
  gazeLookback: 0.15,   // the target is what you looked at just BEFORE the eyes started closing (s)
  stableSeconds: 0.30,  // ...and one button must hold most of the gaze for this long
  stableFraction: 0.6,
  hitHistory: 1.0,
  dwellSeconds: 0.7,    // looking this long highlights a device button
};

// Every mouse click is also a hint: people look where they click. Clicks near the estimate
// nudge a small correction so the marker follows you as your posture drifts after calibration.
export const CORRECTION = { rate: 0.3, gate: 0.15, max: 0.10 };

export class GazeTracker {
  constructor() {
    this.model = null;
    this.blinkBaseline = []; // ~3 s of blink scores: learns the user's resting eyelid level
    this.resetFilters();
  }

  setModel(model) { this.model = model; this.resetFilters(); }

  resetFilters() {
    this.filterX = new OneEuroFilter();
    this.filterY = new OneEuroFilter();
    this.rawBuffer = [];
    this.history = [];      // [time, [x, y]] of recent stable gaze output
    this.blinkHistory = [];
    this.frozenGaze = null;
    this.holdUntil = 0;
    this.lastGaze = null;
    this.lastGazeTime = 0;
    this.gazeOffset = [0, 0]; // learned from mouse clicks
    this.correctionCount = 0;
  }

  /** false while the eyelids are closing, closed, or a blink is starting. */
  eyesOpenState(blink) {
    const recentMin = this.blinkHistory.length ? Math.min(...this.blinkHistory) : blink;
    this.blinkHistory.push(blink); if (this.blinkHistory.length > 4) this.blinkHistory.shift();
    this.blinkBaseline.push(blink); if (this.blinkBaseline.length > 90) this.blinkBaseline.shift();
    // Glasses, narrow eyes or squinting at a bright screen can rest above a fixed limit;
    // follow the resting level so such eyes are never treated as permanently closed.
    const baseline = percentile(this.blinkBaseline, 20);
    const limit = Math.min(0.70, Math.max(EYE.openMax, baseline + 0.25));
    const rising = blink - recentMin > EYE.blinkRise;
    if (blink >= limit || rising) {
      return { open: false, note: `eyes look closed/squinting (blink score ${blink.toFixed(2)}) - open them wider` };
    }
    return { open: true, note: "" };
  }

  gazeBefore(t) {
    let found = null;
    for (const [ts, g] of this.history) if (ts <= t) found = g;
    if (found) return found;
    return this.history.length ? this.history[0][1] : null;
  }

  /** features: from extractGazeFeatures (or null); returns [x, y] in 0..1 or null. */
  predict(features, eyesOpen, now) {
    if (!this.model) return null;

    // Blink: iris landmarks are unreliable while the eyelids move, so FREEZE the marker at
    // where it was just before the blink instead of letting it fly around.
    if (!eyesOpen) {
      if (this.frozenGaze === null) this.frozenGaze = this.gazeBefore(now - EYE.freezeLookback);
      this.holdUntil = now + EYE.reopenHold;
      return this.frozenGaze;
    }
    if (this.frozenGaze !== null) {
      if (now < this.holdUntil) return this.frozenGaze;
      // Resume smoothly from the held position (no jump).
      this.rawBuffer = [];
      this.filterX.reset(this.frozenGaze[0], now);
      this.filterY.reset(this.frozenGaze[1], now);
      this.frozenGaze = null;
    }
    if (!features) return null;

    let [x0, y0] = this.model.predictRaw(features);
    x0 += this.gazeOffset[0]; y0 += this.gazeOffset[1]; // learned from mouse clicks
    this.rawBuffer.push([x0, y0]);
    if (this.rawBuffer.length > EYE.medianWindow) this.rawBuffer.shift();
    const mx = median(this.rawBuffer.map((p) => p[0]));
    const my = median(this.rawBuffer.map((p) => p[1]));
    const x = clamp(this.filterX.filter(mx, now), 0.01, 0.99);
    const y = clamp(this.filterY.filter(my, now), 0.01, 0.99);
    this.lastGaze = [x, y]; this.lastGazeTime = now;
    this.history.push([now, this.lastGaze]);
    while (this.history.length && now - this.history[0][0] > 1.0) this.history.shift();
    return this.lastGaze;
  }

  /** A mouse click is a free calibration sample. (cx, cy) = the click as a fraction of the viewport. */
  learnFromClick(cx, cy, now) {
    if (!this.model || this.lastGaze === null || this.frozenGaze !== null) return false;
    if (now - this.lastGazeTime > 0.5) return false;                  // the estimate must be fresh
    if (!(cx >= 0 && cx <= 1 && cy >= 0 && cy <= 1)) return false;
    const ex = cx - this.lastGaze[0], ey = cy - this.lastGaze[1];
    if (Math.hypot(ex, ey) > CORRECTION.gate) return false;            // looking elsewhere: don't learn
    this.gazeOffset[0] = clamp(this.gazeOffset[0] + CORRECTION.rate * ex, -CORRECTION.max, CORRECTION.max);
    this.gazeOffset[1] = clamp(this.gazeOffset[1] + CORRECTION.rate * ey, -CORRECTION.max, CORRECTION.max);
    this.correctionCount += 1;
    return true;
  }
}

/** Looking at a device button for a moment highlights it (a preview; the blink does the click). */
export class DwellSelector {
  constructor(dwellSeconds = CLICK.dwellSeconds) {
    this.dwell = dwellSeconds;
    this.candidate = null; this.since = 0; this.clickedHit = null;
  }
  reset() { this.candidate = null; }
  /** After a click, stay quiet on that button until the user looks away. */
  markClicked(hit) { this.clickedHit = hit; }
  /** Returns the device index to highlight, or null. Action buttons (Confirm, Undo, the door dialog) are never "selected". */
  update(hit, now, selectedIndex) {
    if (hit !== null && hit === this.clickedHit) { this.candidate = null; return null; }
    this.clickedHit = null;
    if (hit !== this.candidate) { this.candidate = hit; this.since = now; return null; }
    if (Number.isInteger(hit) && now - this.since > this.dwell && hit !== selectedIndex) return hit;
    return null;
  }
}

/**
 * Blink detection. Returns events from process():
 *   {type:"click", target, durationMs}   a deliberate blink (0.5-1.2 s) ended; target = button looked at
 *   {type:"early", target, ...}          the Confirm/Undo hold time (0.3 s) was reached with the eyes still shut
 *   {type:"short"|"long"|"cooldown"}     a blink that did NOT count (so the UI can say why)
 */
export class BlinkClicker {
  constructor() { this.lastBlinkMs = -Infinity; this.reset(); }
  reset() { this.closedSince = null; this.blinkTarget = null; this.fired = false; this.hitHistory = []; }
  get isClosed() { return this.closedSince !== null; }

  /** Call every frame the eyes are open. `hit` is a device index, CONFIRM, or null. */
  recordHit(hit, nowS) {
    this.hitHistory.push([nowS, hit]);
    while (this.hitHistory.length && nowS - this.hitHistory[0][0] > CLICK.hitHistory) this.hitHistory.shift();
  }

  /**
   * The button that held the gaze in the moments before the eyes started closing. Uses a short
   * window ending `gazeLookback` before the closure (the first closing frames are distorted) and
   * requires one button to hold most of it, so a stray frame on a neighbouring button can't steal
   * the click. null = not clearly on any button.
   */
  pickTarget(closureStartS) {
    const end = closureStartS - CLICK.gazeLookback;
    const win = this.hitHistory.filter(([t]) => t >= end - CLICK.stableSeconds && t <= end).map(([, h]) => h);
    if (!win.length) return null;
    const counts = new Map();
    for (const h of win) counts.set(h, (counts.get(h) ?? 0) + 1);
    let best = null, n = 0;
    for (const [h, c] of counts) if (c > n) { best = h; n = c; }
    return best === null || n / win.length < CLICK.stableFraction ? null : best;
  }

  /** The face disappeared. Returns {type:"facelost"} if that interrupted a blink in progress. */
  faceLost() {
    const was = this.closedSince !== null;
    this.closedSince = null; this.blinkTarget = null; this.fired = false;
    return was ? { type: "facelost" } : null;
  }

  /** canFire: false while something else (the door dialog, mouse mode) should swallow clicks. */
  process(blinkLeft, blinkRight, nowMs, canFire = true) {
    const bothClosed = blinkLeft > CLICK.blinkThreshold && blinkRight > CLICK.blinkThreshold;
    if (bothClosed) {
      if (this.closedSince === null) {
        this.closedSince = nowMs; this.fired = false;
        this.blinkTarget = this.pickTarget(nowMs / 1000); // what was looked at BEFORE the eyes closed
      } else if (!this.fired && FAST_TARGETS.has(this.blinkTarget) && canFire
                 && nowMs - this.closedSince >= CLICK.confirmMs && nowMs - this.lastBlinkMs > CLICK.cooldownMs) {
        // Fast path for Confirm/Undo: act at the hold time, instead of waiting for the eyes to reopen.
        this.fired = true; this.lastBlinkMs = nowMs;
        return { type: "early", target: this.blinkTarget, durationMs: nowMs - this.closedSince };
      }
      return null;
    }
    if (this.closedSince === null) return null;

    const durationMs = nowMs - this.closedSince;
    this.closedSince = null;
    const target = this.blinkTarget; this.blinkTarget = null;
    const wasFired = this.fired; this.fired = false;
    if (wasFired) return null; // the Confirm press already happened at the hold time
    if (durationMs < CLICK.minMs) return durationMs >= CLICK.minNoteMs ? { type: "short", durationMs } : null;
    if (durationMs > CLICK.maxMs) return { type: "long", durationMs };
    if (nowMs - this.lastBlinkMs <= CLICK.cooldownMs) return { type: "cooldown", durationMs };
    this.lastBlinkMs = nowMs;
    return { type: "click", target, durationMs };
  }
}
