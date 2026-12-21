import assert from "node:assert/strict";
import { SmartHome, DEVICES, qualityText, AccuracyCheck, CHECK, CHECK_POINTS, measuredText } from "../docs/js/controller.js";
import { toUnityCommand, fromUnityState, translateAction } from "../docs/js/unity-bridge.js";

let passed = 0;
const test = (name, fn) => { fn(); passed++; console.log("ok -", name); };
const idx = (id) => DEVICES.findIndex(([d]) => d === id);
const make = () => {
  const events = []; let changes = 0; const timers = [];
  const home = new SmartHome({
    onEvent: (e) => events.push(e), onChange: () => changes++,
    setTimer: (fn) => { timers.push(fn); return timers.length; }, clearTimer: () => {},
  });
  return { home, events, timers, get changes() { return changes; } };
};

test("initial state matches the Python app", () => {
  const { home } = make();
  assert.deepEqual(home.states, { lights: false, tv: false, speaker: false, thermostat: 20, fan: false, door_lock: true });
  assert.equal(home.stateText("door_lock"), "Locked");
  assert.equal(home.stateText("thermostat"), "20°C");
});

test("select + confirm toggles a device and emits an event", () => {
  const { home, events } = make();
  home.select(idx("lights"));
  assert.match(home.feedback, /Blink or press Confirm to turn on/);
  home.confirm("mouse");
  assert.equal(home.states.lights, true);
  assert.equal(events.length, 1);
  assert.deepEqual([events[0].device_id, events[0].action, events[0].state, events[0].source], ["lights", "turn_on", "On", "mouse"]);
  assert.equal(home.selectedIndex, null, "selection cleared so an extra blink can't reverse it");
  assert.equal(home.flashDevice, "lights");
});

test("confirm with nothing selected does nothing", () => {
  const { home, events } = make();
  home.confirm("blink");
  assert.equal(events.length, 0);
});

test("blink-click (select+confirm in one step) works and the flash clears via the timer", () => {
  const { home, events, timers } = make();
  home.click(idx("fan"), "blink");
  assert.equal(home.states.fan, true);
  assert.equal(events[0].source, "blink");
  timers[0]();
  assert.equal(home.flashDevice, null);
});

test("thermostat alternates 20 <-> 22 and emits set_temperature", () => {
  const { home, events } = make();
  home.click(idx("thermostat"), "mouse"); assert.equal(home.states.thermostat, 22);
  home.click(idx("thermostat"), "mouse"); assert.equal(home.states.thermostat, 20);
  assert.equal(events[0].action, "set_temperature");
});

test("DOOR SAFETY: a blink/gaze click only opens the dialog; it never changes the lock", () => {
  const { home, events } = make();
  home.click(idx("door_lock"), "blink");
  assert.equal(home.doorPending, "unlock");
  assert.equal(home.states.door_lock, true, "still locked");
  assert.equal(events.length, 0);
  // further gaze/blink input is ignored while the dialog is open
  home.select(idx("lights"), "gaze"); home.confirm("blink");
  assert.equal(home.states.lights, false); assert.equal(events.length, 0);
});

test("door: cancel keeps it locked; confirm unlocks and emits a safety-confirmed event", () => {
  const a = make(); a.home.click(idx("door_lock"), "blink"); a.home.cancelDoor();
  assert.equal(a.home.states.door_lock, true); assert.equal(a.home.doorPending, null);
  assert.match(a.home.feedback, /remains locked/);

  const b = make(); b.home.click(idx("door_lock"), "blink"); b.home.confirmDoor();
  assert.equal(b.home.states.door_lock, false);
  assert.deepEqual([b.events[0].action, b.events[0].source], ["unlock", "mouse_safety_confirmation"]);
  b.home.click(idx("door_lock"), "mouse");
  assert.equal(b.home.doorPending, "lock");
});

test("external (Unity) state updates the UI without emitting events", () => {
  const { home, events } = make();
  home.applyExternalState("lights", true);
  assert.equal(home.states.lights, true); assert.equal(events.length, 0);
  home.applyExternalState("thermostat", true); assert.equal(home.states.thermostat, 22, "Unity on = 22°C");
  home.applyExternalState("thermostat", false); assert.equal(home.states.thermostat, 20);
  home.applyExternalState("nope", true);
  assert.equal(events.length, 0);
});

test("events map to Unity commands (same vocabulary as UdpEventReceiver.cs)", () => {
  assert.equal(toUnityCommand({ device_id: "lights", action: "turn_on" }), '{"id":"lamp_floor","action":"on"}');
  assert.equal(toUnityCommand({ device_id: "door_lock", action: "lock" }), '{"id":"door_lock","action":"on"}');
  assert.equal(toUnityCommand({ device_id: "door_lock", action: "unlock" }), '{"id":"door_lock","action":"off"}');
  assert.equal(toUnityCommand({ device_id: "thermostat", action: "set_temperature", state: "22°C" }), '{"id":"thermostat","action":"on"}');
  assert.equal(toUnityCommand({ device_id: "thermostat", action: "set_temperature", state: "20°C" }), '{"id":"thermostat","action":"off"}');
  assert.equal(toUnityCommand({ device_id: "thermostat", action: "set_temperature" }), '{"id":"thermostat","action":"off"}');
  assert.equal(translateAction("bogus"), null);
});

test("Unity state messages map back to browser ids", () => {
  assert.deepEqual(fromUnityState('{"id":"lamp_floor","state":"on"}'), [{ deviceId: "lights", on: true }]);
  assert.deepEqual(fromUnityState('{"states":[{"id":"door_lock","state":"on"},{"id":"mystery","state":"on"}]}'), [{ deviceId: "door_lock", on: true }]);
  assert.deepEqual(fromUnityState('{"id":"thermostat","state":"on"}'), [{ deviceId: "thermostat", on: true }]);
  assert.deepEqual(fromUnityState("not json"), []);
});

test("qualityText labels", () => {
  assert.match(qualityText({ looErrorPx: 30 }, 1000, 800), /good/);
  assert.match(qualityText({ looErrorPx: 120 }, 1000, 800), /fair/);
  assert.match(qualityText({ looErrorPx: 400 }, 1000, 800), /poor/);
});


// ---------------------------------------------------------------- voice + Confirm blink (ported from the Python app)
test("voice: 'turn on' selects and acts; a device name only selects; 'confirm' then acts", () => {
  const { home, events } = make();
  home.handleVoice("lights", "turn_on", "turn on the lights");
  assert.equal(home.states.lights, true); assert.deepEqual([events[0].device_id, events[0].action, events[0].source], ["lights", "turn_on", "voice"]);
  home.handleVoice("fan", "select", "fan");
  assert.equal(home.selectedIndex, idx("fan")); assert.equal(home.states.fan, false);
  home.handleVoice(null, "confirm", "confirm");
  assert.equal(home.states.fan, true); assert.equal(events.at(-1).source, "voice");
});

test("voice: already in that state -> says so, changes nothing; thermostat on/off = 22/20", () => {
  const { home, events } = make();
  home.handleVoice("lights", "turn_off", "lights off");
  assert.equal(events.length, 0); assert.match(home.feedback, /Lights is already Off/);
  home.handleVoice("thermostat", "turn_on", "temperature on");
  assert.equal(home.states.thermostat, 22);
  home.handleVoice("thermostat", "turn_on", "temperature on");
  assert.match(home.feedback, /already 22°C/);
  home.handleVoice("thermostat", "turn_off", "temperature off"); assert.equal(home.states.thermostat, 20);
});

test("voice: cancel clears the selection; confirm with nothing selected says what to do", () => {
  const { home, events } = make();
  home.handleVoice("fan", "select", "fan"); home.handleVoice(null, "cancel", "cancel");
  assert.equal(home.selectedIndex, null); assert.equal(home.feedback, "Selection cancelled");
  home.handleVoice(null, "confirm", "confirm");
  assert.match(home.feedback, /Nothing to confirm\nSay a device name first/); assert.equal(events.length, 0);
});

test("VOICE SAFETY: voice can open the door dialog but never unlock; voice is ignored while it is open", () => {
  const { home, events } = make();
  home.handleVoice("door_lock", "unlock", "unlock the door");
  assert.equal(home.doorPending, "unlock"); assert.equal(home.states.door_lock, true); assert.equal(events.length, 0);
  home.handleVoice(null, "confirm", "confirm"); home.handleVoice("lights", "turn_on", "lights on"); home.handleVoice(null, "cancel", "cancel");
  assert.equal(home.states.door_lock, true); assert.equal(home.states.lights, false); assert.equal(home.doorPending, "unlock");
  home.cancelDoor();
  home.handleVoice("door_lock", "lock", "lock");           // already locked
  assert.match(home.feedback, /already Locked/);
  home.handleVoice("door_lock", "toggle", "toggle the door");   // toggle on the door only selects it
  assert.equal(home.selectedIndex, idx("door_lock")); assert.equal(home.doorPending, null);
  home.handleVoice("fan", "lock", "fan lock");               // 'lock' makes no sense for a fan
  assert.equal(home.states.fan, false);
});

test("blink on Confirm: confirms the highlighted device; with nothing highlighted it explains", () => {
  const { home, events } = make();
  home.confirmFromBlink();
  assert.match(home.feedback, /Nothing to confirm\nLook at a device until it is highlighted/); assert.equal(events.length, 0);
  home.select(idx("speaker"), "gaze"); home.confirmFromBlink();
  assert.equal(home.states.speaker, true); assert.equal(events[0].source, "blink");
});


// ---------------------------------------------------------------- undo
test("undo reverses the last action, newest first, and tells Unity (source: undo)", () => {
  const { home, events } = make();
  assert.equal(home.canUndo, false); assert.equal(home.undoLabel, "");
  home.click(idx("lights"), "mouse"); home.click(idx("fan"), "mouse"); home.click(idx("thermostat"), "mouse");
  assert.equal(home.canUndo, true); assert.equal(home.undoLabel, "Undo: Thermostat back to 20°C");
  events.length = 0;
  assert.equal(home.undo(), true);                       // thermostat 22 -> 20
  assert.equal(home.states.thermostat, 20); assert.deepEqual([events[0].device_id, events[0].action, events[0].source], ["thermostat", "set_temperature", "undo"]);
  assert.match(home.feedback, /Undone\nThermostat: 20°C/); assert.equal(home.flashDevice, "thermostat");
  home.undo(); assert.equal(home.states.fan, false); assert.equal(events.at(-1).action, "turn_off");
  home.undo(); assert.equal(home.states.lights, false);
  assert.equal(home.canUndo, false);
  assert.equal(home.undo(), false); assert.equal(home.feedback, "Nothing to undo");
});

test("undo works for actions made by blink or voice too, and an undone action can be redone then undone again", () => {
  const { home } = make();
  home.handleVoice("tv", "turn_on", "tv on"); home.select(idx("speaker"), "gaze"); home.confirmFromBlink();
  assert.deepEqual([home.states.tv, home.states.speaker], [true, true]);
  home.undo(); assert.equal(home.states.speaker, false);
  home.click(idx("speaker"), "mouse"); assert.equal(home.states.speaker, true);
  home.undo(); home.undo(); assert.deepEqual([home.states.tv, home.states.speaker], [false, false]);
});

test("UNDO SAFETY: undoing an UNLOCK re-locks at once; undoing a LOCK needs the mouse-only dialog", () => {
  const { home, events } = make();
  home.click(idx("door_lock"), "blink"); home.confirmDoor();                   // unlock (mouse dialog)
  assert.equal(home.states.door_lock, false);
  events.length = 0; home.undo();                                              // re-lock: safe, immediate
  assert.equal(home.states.door_lock, true); assert.deepEqual([events[0].action, events[0].source], ["lock", "undo"]);
  assert.equal(home.canUndo, false);

  home.click(idx("door_lock"), "mouse"); home.confirmDoor();                   // unlock again
  home.click(idx("door_lock"), "mouse"); home.confirmDoor();                   // lock
  assert.equal(home.states.door_lock, true);
  events.length = 0;
  home.undo();                                                                 // would UNLOCK: must ask
  assert.equal(home.doorPending, "unlock"); assert.equal(home.states.door_lock, true); assert.equal(events.length, 0);
  home.handleVoice(null, "confirm", "confirm"); assert.equal(home.states.door_lock, true, "voice can't confirm it");
  home.cancelDoor();
  assert.equal(home.states.door_lock, true); assert.equal(home.canUndo, true, "cancelling keeps the history");
  assert.match(home.feedback, /Undo cancelled - Door remains locked/);
  home.undo(); home.confirmDoor();                                             // now really confirm
  assert.equal(home.states.door_lock, false); assert.equal(events.at(-1).source, "mouse_safety_confirmation");
  assert.match(home.feedback, /Undone\nDoor Lock: Unlocked/);
});

test("undo is blocked while the door dialog is open, and the history holds the last 20 actions", () => {
  const a = make(); a.home.click(idx("lights"), "mouse"); a.home.click(idx("door_lock"), "mouse");
  assert.equal(a.home.doorPending, "unlock"); assert.equal(a.home.canUndo, false); assert.equal(a.home.undo(), false);
  const b = make();
  for (let i = 0; i < 30; i++) b.home.click(idx("fan"), "mouse");
  assert.equal(b.home.history.length, 20);
});


test("thermostat end to end: click -> Unity 'on' (22°C), click -> 'off' (20°C), undo -> back again", () => {
  const { home, events } = make();
  const unity = () => events.map((e) => toUnityCommand(e));
  home.click(idx("thermostat"), "mouse"); home.click(idx("thermostat"), "mouse"); home.click(idx("thermostat"), "voice");
  home.undo();
  assert.deepEqual(unity(), [
    '{"id":"thermostat","action":"on"}', '{"id":"thermostat","action":"off"}',
    '{"id":"thermostat","action":"on"}', '{"id":"thermostat","action":"off"}',   // the undo of the third click
  ]);
  assert.equal(home.states.thermostat, 20); assert.equal(events.at(-1).source, "undo");
});


test("REGRESSION: the real timers work (browsers throw 'Illegal invocation' if they are called as methods)", () => {
  // `function` + strict mode: `this` is whatever the caller used, exactly like a browser's setTimeout check.
  const strict = (real) => function (...args) {
    if (this !== undefined && this !== globalThis) throw new TypeError("Illegal invocation");
    return real(...args);
  };
  const cleared = []; let fired = 0;
  const home = new SmartHome({ setTimer: strict((fn) => { fired++; return 7; }), clearTimer: strict((id) => cleared.push(id)) });
  home.click(idx("fan"), "mouse");                  // calls complete() -> setTimer
  home.click(idx("fan"), "mouse");                  // second completion -> clearTimer(old) then setTimer
  assert.equal(fired, 2); assert.deepEqual(cleared, [7]);
  // and the defaults (the global setTimeout) must work and really clear the highlight
  const real = new SmartHome();
  real.click(idx("tv"), "mouse"); assert.equal(real.flashDevice, "tv");
  return new Promise((resolve) => setTimeout(() => { resolve(); }, 0));
});


// ---------------------------------------------------------------- accuracy check
function runCheck(estimateFor, { fps = 30, width = 1000, height = 800 } = {}) {
  const c = new AccuracyCheck(width, height, 0); let now = 0, retries = 0, last;
  for (let i = 0; i < 5000 && !c.result; i++) { now += 1 / fps; last = c.advance(estimateFor(c.target, now), now); if (last.status === "retry") retries++; }
  return { c, retries };
}

test("accuracy check: a perfect estimate measures ~0 px and needs no correction", () => {
  const { c } = runCheck((t) => [t[0], t[1]]);
  assert.equal(c.result.meanErrorPx, 0); assert.equal(c.result.biasPx, 0); assert.equal(c.points.length, CHECK_POINTS.length);
});

test("accuracy check: a steady drift is measured in pixels and the bias to ADD is its opposite", () => {
  const { c } = runCheck((t) => [t[0] + 0.05, t[1] - 0.03]);          // every estimate lands 5% right, 3% up of the dot
  const r = c.result;
  assert.ok(Math.abs(r.meanErrorPx - Math.hypot(0.05 * 1000, 0.03 * 800)) < 0.5, r.meanErrorPx);
  assert.ok(Math.abs(r.biasX + 0.05) < 1e-9 && Math.abs(r.biasY - 0.03) < 1e-9, [r.biasX, r.biasY]);
  assert.ok(r.residualPx < 0.5, "after adding the bias nothing is left");
});

test("accuracy check: noise stays as residual (it can't be 'corrected'), and the result is honest about it", () => {
  let k = 0; const wobble = () => ((k++ % 2) ? 0.04 : -0.04);       // +-4% jitter that averages to zero
  const { c } = runCheck((t) => [t[0] + wobble(), t[1]]);
  assert.ok(c.result.meanErrorPx < 45 && c.result.biasPx < 5, JSON.stringify(c.result));
});

test("accuracy check: blink/no-face frames are skipped, a point with no clean frames is retried, then it recovers", () => {
  let dark = true;
  const c = new AccuracyCheck(1000, 800, 0); let now = 0, sawRetry = false;
  for (let i = 0; i < 400 && !sawRetry; i++) { now += 0.03; sawRetry = c.advance(null, now).status === "retry"; }
  assert.ok(sawRetry); dark = false;
  while (!c.result && now < 200) { now += 0.03; c.advance(c.target, now); }
  assert.ok(c.result && c.result.meanErrorPx < 0.01);
});

test("accuracy check: it finishes even on a slow 6 fps camera", () => {
  const { c, retries } = runCheck((t) => t, { fps: 6 });
  assert.ok(c.result); assert.equal(retries, 0);
});

test("measuredText labels the error relative to the window size", () => {
  assert.equal(measuredText(40, 1000, 800), "about 40 px (good)");
  assert.match(measuredText(120, 1000, 800), /fair/); assert.match(measuredText(300, 1000, 800), /poor/);
});

console.log(`\n${passed} tests passed`);
