import assert from "node:assert/strict";
import { SmartHome, DEVICES, qualityText } from "../docs/js/controller.js";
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
  home.applyExternalState("thermostat", true); assert.equal(home.states.thermostat, 20);
  home.applyExternalState("nope", true);
});

test("events map to Unity commands (same vocabulary as UdpEventReceiver.cs)", () => {
  assert.equal(toUnityCommand({ device_id: "lights", action: "turn_on" }), '{"id":"lamp_floor","action":"on"}');
  assert.equal(toUnityCommand({ device_id: "door_lock", action: "lock" }), '{"id":"door_lock","action":"on"}');
  assert.equal(toUnityCommand({ device_id: "door_lock", action: "unlock" }), '{"id":"door_lock","action":"off"}');
  assert.equal(toUnityCommand({ device_id: "thermostat", action: "set_temperature" }), null);
  assert.equal(translateAction("bogus"), null);
});

test("Unity state messages map back to browser ids", () => {
  assert.deepEqual(fromUnityState('{"id":"lamp_floor","state":"on"}'), [{ deviceId: "lights", on: true }]);
  assert.deepEqual(fromUnityState('{"states":[{"id":"door_lock","state":"on"},{"id":"mystery","state":"on"}]}'), [{ deviceId: "door_lock", on: true }]);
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

console.log(`\n${passed} tests passed`);
