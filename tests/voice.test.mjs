import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { parseVoiceCommand, VoiceListener, VOICE_COOLDOWN_SECONDS } from "../docs/js/voice.js";

let passed = 0;
const test = async (name, fn) => { await fn(); passed++; console.log("ok -", name); };
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// ---------------------------------------------------------------- parser == the Python parser
const { cases } = JSON.parse(readFileSync(new URL("./voice_cases.json", import.meta.url), "utf8"));

await test(`parser gives exactly the Python app's answer for all ${cases.length} recorded phrases`, () => {
  const wrong = [];
  for (const c of cases) {
    const got = parseVoiceCommand(c.text);
    const want = c.expected;
    const same = (got === null && want === null) || (got && want && got.device === want.device && got.action === want.action);
    if (!same) wrong.push(`${JSON.stringify(c.text)}: got ${JSON.stringify(got)}, Python said ${JSON.stringify(want)}`);
  }
  assert.deepEqual(wrong, []);
});

await test("parser examples and edge cases (including words that exist on every JS object)", () => {
  assert.deepEqual(parseVoiceCommand("turn on the lights"), { device: "lights", action: "turn_on" });
  assert.deepEqual(parseVoiceCommand("unlock"), { device: "door_lock", action: "unlock" });
  assert.deepEqual(parseVoiceCommand("confirm"), { device: null, action: "confirm" });
  assert.equal(parseVoiceCommand("constructor"), null);
  assert.equal(parseVoiceCommand("toString hasOwnProperty"), null);
  assert.equal(parseVoiceCommand(undefined), null);
  assert.equal(parseVoiceCommand("on"), null, "an action that needs a device, with no device");
});

// ---------------------------------------------------------------- listener with a fake speech engine
class FakeEngine {
  static instances = [];
  constructor() { FakeEngine.instances.push(this); this.started = false; this.aborted = false; }
  start() { this.started = true; queueMicrotask(() => this.onstart?.()); }
  abort() { this.aborted = true; }
  say(...alternatives) { // one final result with several alternatives
    const result = Object.assign(alternatives.map((t) => ({ transcript: t })), { isFinal: true });
    this.onresult?.({ resultIndex: 0, results: [result] });
  }
}
const make = (extra = {}) => {
  FakeEngine.instances.length = 0;
  const log = { commands: [], statuses: [] }; let clock = 100;
  const v = new VoiceListener({
    Engine: FakeEngine, now: () => clock,
    onCommand: (d, a, t) => log.commands.push([d, a, t]),
    onStatus: (s, d) => log.statuses.push([s, d]), ...extra,
  });
  return { v, log, eng: () => FakeEngine.instances.at(-1), tick: (s) => { clock += s; } };
};

await test("start -> listening; a final result becomes a command", async () => {
  const { v, log, eng } = make(); v.start();
  assert.equal(log.statuses[0][0], "starting"); await sleep(5);
  assert.equal(log.statuses.at(-1)[0], "listening");
  eng().say("turn on the lights");
  assert.deepEqual(log.commands, [["lights", "turn_on", "turn on the lights"]]);
  const e = eng(); assert.ok(e.continuous && e.maxAlternatives === 3 && e.lang === "en-US" && e.interimResults === true, "interim text is shown while speaking; only final results act");
  v.stop();
});

await test("the first alternative that is a command wins; unknown phrases are reported, not acted on", async () => {
  const { v, log, eng } = make(); v.start(); await sleep(5);
  eng().say("turn on the flights", "turn on the lights", "turn on the lice");
  assert.deepEqual(log.commands, [["lights", "turn_on", "turn on the lights"]]);
  eng().say("hello there", "hallo there");
  assert.equal(log.commands.length, 1);
  assert.match(log.statuses.at(-1)[1], /Heard \u201chello there\u201d - not a command I know/);
  v.stop();
});

await test("interim (non-final) results are ignored", async () => {
  const { v, log, eng } = make(); v.start(); await sleep(5);
  const r = Object.assign([{ transcript: "turn on the lights" }], { isFinal: false });
  eng().onresult({ resultIndex: 0, results: [r] });
  assert.equal(log.commands.length, 0); v.stop();
});

await test("the same command repeated within the cooldown is ignored; after it, it works again", async () => {
  const { v, log, eng, tick } = make(); v.start(); await sleep(5);
  eng().say("fan on"); tick(0.4); eng().say("fan on");
  assert.equal(log.commands.length, 1, "repeat inside the cooldown");
  eng().say("fan off"); assert.equal(log.commands.length, 2, "a different command is fine");
  tick(VOICE_COOLDOWN_SECONDS + 0.1); eng().say("fan off");
  assert.equal(log.commands.length, 3); v.stop();
});

await test("errors: silence is normal; a blocked microphone / no mic / no network stop with a clear message", async () => {
  let t = make(); t.v.start(); await sleep(5);
  t.eng().onerror({ error: "no-speech" }); t.eng().onerror({ error: "aborted" });
  assert.equal(t.v.alive, true, "silence must not stop listening");
  t.eng().onerror({ error: "not-allowed" });
  assert.equal(t.v.alive, false); assert.equal(t.log.statuses.at(-1)[0], "error");
  assert.match(t.log.statuses.at(-1)[1], /microphone is blocked/);
  for (const [code, re] of [["audio-capture", /No microphone/], ["network", /internet connection/], ["bad-grammar", /bad-grammar/]]) {
    t = make(); t.v.start(); await sleep(5); t.eng().onerror({ error: code });
    assert.match(t.log.statuses.at(-1)[1], re);
  }
});

await test("browsers end continuous sessions: it restarts by itself; stop() really stops", async () => {
  const { v, log, eng, tick } = make(); v.start(); await sleep(5);
  tick(30);                                              // the session ran for a while, then the browser ended it
  const first = eng(); first.onend(); await sleep(150);
  assert.ok(FakeEngine.instances.length === 2 && eng() !== first && eng().started, "a new session was opened");
  eng().say("tv on"); assert.equal(log.commands.length, 1);
  const last = eng(); v.stop();
  assert.ok(last.aborted); assert.equal(log.statuses.at(-1)[0], "off");
  last.onend?.(); await sleep(150);
  assert.equal(FakeEngine.instances.length, 2, "no restart after stop()");
});

await test("a microphone that keeps stopping immediately gives up with a message instead of looping", async () => {
  const { v, log, eng } = make(); v.start(); await sleep(5);
  for (let i = 0; i < 8 && v.alive; i++) { eng().onstart?.(); eng().onend(); await sleep(450); }
  assert.equal(v.alive, false); assert.match(log.statuses.at(-1)[1], /keeps stopping/);
});


await test("browser-style transcripts (capitals, full stops, T.V., OK) are understood, and the status shows one tidy sentence", async () => {
  const { v, log, eng, tick } = make(); v.start(); await sleep(5);
  eng().say("Turn on the lights.");
  assert.equal(log.statuses.at(-1)[1], "Heard \u201cTurn on the lights\u201d.", "no doubled full stop");
  for (const [spoken, device, action] of [["T.V. on!", "tv", "turn_on"], ["Fan, off", "fan", "turn_off"], ["OK.", null, "confirm"], ["Cancel.", null, "cancel"], ["Unlocked the door", "door_lock", "unlock"]]) {
    tick(2); log.commands.length = 0; eng().say(spoken);
    assert.deepEqual(log.commands.map((c) => [c[0], c[1]]), [[device, action]], spoken);
  }
  v.stop();
});

await test("interim text is reported while speaking and cleared when the phrase is final", async () => {
  const seen = []; const { v, eng } = make({ onInterim: (t) => seen.push(t) }); v.start(); await sleep(5);
  const part = (t) => eng().onresult({ resultIndex: 0, results: [Object.assign([{ transcript: t }], { isFinal: false })] });
  part("turn on"); part("turn on the lights"); eng().say("turn on the lights");
  assert.deepEqual(seen, ["turn on", "turn on the lights", ""]); v.stop();
});

await test("no speech engine in this browser: clear error, nothing breaks", () => {
  const log = []; const v = new VoiceListener({ Engine: null, onStatus: (s, d) => log.push([s, d]) });
  v.Engine = null; v.start();
  assert.equal(log[0][0], "error"); assert.match(log[0][1], /Chrome, Edge or Safari/); assert.equal(v.alive, false);
});

console.log(`\n${passed} tests passed`);
