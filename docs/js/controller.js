// Smart-home device logic (a port of the Python app's behaviour) and the calibration session.
// No DOM here: the UI calls these methods and re-renders from their state.
import { TARGETS, CAL, GazeModel, rejectOutliers } from "./gaze-core.js";

// Stable device ids, mapped to Unity objects in config.js.
export const DEVICES = [
  ["lights", "Lights"], ["tv", "TV"],
  ["speaker", "Speaker"], ["thermostat", "Thermostat"],
  ["fan", "Fan"], ["door_lock", "Door Lock"],
];

export class SmartHome {
  constructor({ onEvent = () => {}, onChange = () => {}, setTimer = null, clearTimer = null } = {}) {
    this.onEvent = onEvent; this.onChange = onChange;
    // Browsers throw "Illegal invocation" if setTimeout/clearTimeout are called as methods of another
    // object (this.setTimer(...)), so always wrap them in plain functions.
    this.setTimer = (fn, ms) => (setTimer ?? setTimeout)(fn, ms);
    this.clearTimer = (id) => (clearTimer ?? clearTimeout)(id);
    this.states = { lights: false, tv: false, speaker: false, thermostat: 20, fan: false, door_lock: true };
    this.selectedIndex = null;
    this.flashDevice = null;
    this.flashTimer = null;
    this.doorPending = null; // "lock" | "unlock" while the safety dialog is open
    this.history = [];       // completed actions, newest last: [{ id, before, after }]
    this.undoingDoor = false; // the safety dialog is open because the user pressed Undo
    this.feedback = "No device selected\nChoose a device, then confirm the action.";
  }

  nameOf(i) { return DEVICES[i][1]; }

  valueText(id, v) {
    if (id === "door_lock") return v ? "Locked" : "Unlocked";
    if (id === "thermostat") return `${v}°C`;
    return v ? "On" : "Off";
  }

  stateText(id) { return this.valueText(id, this.states[id]); }

  nextActionLabel(id) {
    if (id === "door_lock") return this.states[id] ? "Unlock" : "Lock";
    if (id === "thermostat") return this.states[id] === 20 ? "Set temperature to 22°C" : "Set temperature to 20°C";
    return this.states[id] ? "Turn off" : "Turn on";
  }

  select(index, source = "mouse") {
    if (this.doorPending) return;
    this.selectedIndex = index;
    const [id, name] = DEVICES[index];
    this.flashDevice = null;
    this.feedback = `${name} selected\nBlink or press Confirm to ${this.nextActionLabel(id).toLowerCase()}.`;
    this.onChange();
  }

  /** Select and activate in one step (what a blink "click" does). */
  click(index, source) { this.select(index, source); this.confirm(source); }

  confirm(source = "mouse") {
    if (this.selectedIndex === null || this.doorPending) return;
    const [id, name] = DEVICES[this.selectedIndex];
    if (id === "door_lock") { this.requestDoorConfirmation(); return; }
    let action;
    const before = this.states[id];
    if (id === "thermostat") { this.states[id] = this.states[id] === 20 ? 22 : 20; action = "set_temperature"; }
    else { this.states[id] = !this.states[id]; action = this.states[id] ? "turn_on" : "turn_off"; }
    this.record(id, before, this.states[id]);
    this.emit(id, action, source);
    this.complete(id, `${name}: ${this.stateText(id)}\nAction completed successfully`);
  }

  /** Blink on the Confirm button. */
  confirmFromBlink() {
    if (this.selectedIndex === null) {
      this.feedback = "Nothing to confirm\nLook at a device until it is highlighted, then blink on Confirm.";
      this.onChange();
    } else {
      this.confirm("blink");
    }
  }

  cancelSelection() {
    this.selectedIndex = null;
    this.feedback = "Selection cancelled";
    this.onChange();
  }

  /**
   * A recognised voice command: say a device to select it, then act or say "confirm".
   * The door safety dialog is mouse-only, so voice can never unlock the door.
   */
  handleVoice(deviceId, action, text = "") {
    if (this.doorPending) return;
    if (action === "cancel") { this.cancelSelection(); return; }
    if (action === "confirm") {
      if (this.selectedIndex === null) {
        this.feedback = "Nothing to confirm\nSay a device name first, e.g. 'lights'.";
        this.onChange();
      } else {
        this.confirm("voice");
      }
      return;
    }
    const index = DEVICES.findIndex(([id]) => id === deviceId);
    if (index < 0) return;
    this.select(index, "voice");
    if (action === "select") return;

    const name = DEVICES[index][1], state = this.states[deviceId];
    let wanted, already;
    if (deviceId === "door_lock") {
      wanted = { lock: true, unlock: false }[action];
      if (wanted === undefined) return;
      already = state === wanted;
    } else if (deviceId === "thermostat") {
      wanted = { turn_on: 22, turn_off: 20 }[action];
      already = wanted !== undefined && state === wanted;
    } else {
      if (action === "lock" || action === "unlock") return;
      wanted = { turn_on: true, turn_off: false }[action];
      already = wanted !== undefined && Boolean(state) === wanted;
    }
    if (already) {
      this.feedback = `${name} is already ${this.stateText(deviceId)}`;
      this.onChange();
      return;
    }
    this.confirm("voice"); // the door still opens its mouse-only safety dialog
  }

  // Gaze or blink alone must NOT unlock the door: a mouse click in the dialog is required.
  requestDoorConfirmation() {
    this.doorPending = this.states.door_lock ? "unlock" : "lock";
    this.feedback = "Door Lock selected\nExtra confirmation is required";
    this.onChange();
  }

  cancelDoor() {
    if (!this.doorPending) return;
    const wasUndo = this.undoingDoor;
    this.doorPending = null; this.undoingDoor = false;
    this.selectedIndex = null;
    const what = wasUndo ? "Undo" : this.states.door_lock ? "Unlock" : "Lock";
    this.feedback = `${what} cancelled - Door remains ${this.states.door_lock ? "locked" : "unlocked"}`;
    this.onChange();
  }

  /** source: "mouse" (a click) or "blink" (held gaze + blink). Voice can never confirm the door. */
  confirmDoor(source = "mouse") {
    const action = this.doorPending;
    if (!action) return;
    const wasUndo = this.undoingDoor, before = this.states.door_lock;
    this.doorPending = null; this.undoingDoor = false;
    this.states.door_lock = action === "lock";
    this.emit("door_lock", action, `${source}_safety_confirmation`);
    if (wasUndo) {
      this.history.pop(); // the action being undone
      this.complete("door_lock", `Undone\nDoor Lock: ${this.stateText("door_lock")}`);
    } else {
      this.record("door_lock", before, this.states.door_lock);
      this.complete("door_lock", `Door Lock: ${this.stateText("door_lock")}\nAction completed successfully`);
    }
  }

  // ---------------------------------------------------------------- undo
  record(id, before, after) {
    if (before === after) return;
    this.history.push({ id, before, after });
    if (this.history.length > 20) this.history.shift();
  }

  get canUndo() { return this.history.length > 0 && !this.doorPending; }

  /** What the Undo button would do, e.g. "Undo: Lights back to Off" ("" when there is nothing to undo). */
  get undoLabel() {
    const top = this.history.at(-1);
    if (!top) return "";
    return `Undo: ${DEVICES.find(([id]) => id === top.id)[1]} back to ${this.valueText(top.id, top.before)}`;
  }

  /**
   * Reverse the last completed action (repeat for earlier ones). Re-locking the door is safe and
   * immediate; undoing a LOCK means unlocking, which needs the same mouse-only safety dialog.
   */
  undo() {
    if (this.doorPending) return false;
    const top = this.history.at(-1);
    if (!top) {
      this.feedback = "Nothing to undo";
      this.onChange();
      return false;
    }
    const name = DEVICES.find(([id]) => id === top.id)[1];
    if (top.id === "door_lock" && top.before === false) {
      this.undoingDoor = true;
      this.doorPending = "unlock";
      this.selectedIndex = null;
      this.feedback = "Undo: unlocking the door\nExtra confirmation is required";
      this.onChange();
      return true;
    }
    this.history.pop();
    this.states[top.id] = top.before;
    const action = top.id === "door_lock" ? (top.before ? "lock" : "unlock")
      : top.id === "thermostat" ? "set_temperature"
      : top.before ? "turn_on" : "turn_off";
    this.emit(top.id, action, "undo");
    this.complete(top.id, `Undone\n${name}: ${this.stateText(top.id)}`);
    return true;
  }

  complete(id, message) {
    this.selectedIndex = null; // prevents an extra blink from reversing the action
    this.flashDevice = id;
    this.feedback = message;
    this.onChange();
    if (this.flashTimer !== null) this.clearTimer(this.flashTimer);
    this.flashTimer = this.setTimer(() => this.clearFlash(), 2200);
  }

  clearFlash() { this.flashTimer = null; this.flashDevice = null; this.onChange(); }

  /** State reported by Unity (e.g. changed with a debug key). Updates the UI without re-emitting. */
  applyExternalState(id, on) {
    if (!(id in this.states)) return;
    const value = id === "thermostat" ? (on ? 22 : 20) : on; // Unity's thermostat: on = 22°C, off = 20°C
    if (this.states[id] === value) return;
    this.states[id] = value;
    this.onChange();
  }

  emit(id, action, source) {
    this.onEvent({
      event: "device_action", device_id: id, action, state: this.stateText(id),
      source, timestamp_utc: new Date().toISOString(),
    });
  }
}

/** One calibration run: show a target, collect clean frames, move on, fit the model at the end. */
export class CalibrationSession {
  constructor(width, height, now) {
    this.width = width; this.height = height;
    this.index = 0; this.phaseStart = now;
    this.samples = []; this.pointSamples = []; this.targets = [];
    this.model = null;
  }

  get target() { return TARGETS[Math.min(this.index, TARGETS.length - 1)]; }

  /** features is null for blink / half-closed / no-face frames. */
  advance(features, now) {
    const elapsed = now - this.phaseStart;
    if (elapsed >= CAL.settleSeconds && features) this.samples.push(features);
    const count = this.samples.length;
    const info = { status: "sampling", elapsed, count };

    const done = count >= CAL.sampleTargetFrames && elapsed >= CAL.settleSeconds + CAL.sampleMinSeconds;
    const timedOut = elapsed >= CAL.settleSeconds + CAL.sampleTimeoutSeconds;
    if (!done && !timedOut) return info;

    if (count < CAL.minPointSamples) { // too few clean frames: try this point again
      this.samples = []; this.phaseStart = now;
      info.status = "retry";
      return info;
    }
    this.pointSamples.push(rejectOutliers(this.samples));
    this.targets.push(TARGETS[this.index]);
    this.index += 1; this.samples = []; this.phaseStart = now;
    if (this.index < TARGETS.length) { info.status = "next"; return info; }

    this.model = new GazeModel().fit(this.pointSamples, this.targets, this.width, this.height);
    info.status = "done"; info.model = this.model;
    return info;
  }
}

export function qualityText(model, width, height) {
  const frac = model.looErrorPx / Math.hypot(width, height);
  const label = frac < 0.06 ? "good" : frac < 0.12 ? "fair" : "poor - press Calibrate gaze again";
  return `estimated error ~${Math.round(model.looErrorPx)}px (${label})`;
}
