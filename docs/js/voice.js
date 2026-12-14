// Voice control for the browser. The words, the parser and the rules are the same as the
// Python app's offline (Vosk) version; only the recogniser differs: here it is the browser's
// built-in speech recognition (Web Speech API).
//
// PRIVACY: in Chrome and Edge the browser sends the microphone audio to its vendor's servers to
// be recognised (Safari uses Apple's). This site never records or stores audio, and voice is off
// until the user turns it on. A fully offline recogniser is possible (see the README) but needs a
// ~40 MB model download.

// Spoken words -> stable device ids (same ids as DEVICES in controller.js).
const DEVICE_WORDS = new Map(Object.entries({
  lights: "lights", light: "lights", lamp: "lights",
  tv: "tv", television: "tv",
  speaker: "speaker", music: "speaker",
  thermostat: "thermostat", temperature: "thermostat", heating: "thermostat",
  fan: "fan",
  door: "door_lock", lock: "door_lock",
}));
// Spoken words -> action. "confirm"/"cancel" act on the currently highlighted device.
const ACTION_WORDS = new Map(Object.entries({
  select: "select", choose: "select",
  on: "turn_on", off: "turn_off",
  toggle: "toggle", switch: "toggle",
  lock: "lock", unlock: "unlock",
  confirm: "confirm", yes: "confirm", okay: "confirm",
  cancel: "cancel", stop: "cancel", no: "cancel",
}));
const NEEDS_DEVICE = new Set(["select", "turn_on", "turn_off", "toggle", "lock", "unlock"]);

export const VOICE_COOLDOWN_SECONDS = 1.0; // ignore the same command repeated within this time

// Browsers write speech down differently from the Python app's Vosk recogniser: capital letters,
// full stops ("Turn on the lights."), "T.V." or "T V", "OK", "unlocked". Tidy that up first so a
// correctly-heard command isn't rejected over punctuation.
const WORD_FORMS = new Map(Object.entries({
  ok: "okay", locked: "lock", locks: "lock", unlocked: "unlock", unlocks: "unlock",
  lamps: "lamp", fans: "fan", doors: "door", speakers: "speaker", televisions: "television", tvs: "tv", thermostats: "thermostat",
}));
export function normalizeSpeech(text) {
  return (text ?? "").toLowerCase()
    .replace(/\[unk\]/g, " ")
    .replace(/\bt\.?\s*v\.?(?=[\s.,!?]|$)/g, "tv")   // "T V", "T.V.", "t. v."
    .replace(/\bun\s+lock/g, "unlock")                   // "un lock"
    .replace(/[^a-z0-9\s]/g, " ")                         // punctuation
    .split(/\s+/).filter(Boolean).map((w) => WORD_FORMS.get(w) ?? w);
}

/**
 * Recognised words -> {device, action} or null if nothing usable.
 *   'turn on the lights' -> {lights, turn_on}   'unlock the door' -> {door_lock, unlock}
 *   'confirm' -> {null, confirm}                'fan' -> {fan, select}
 * Same vocabulary and rules as parse_voice_command in the Python app (tests/voice_cases.json checks 51
 * recorded phrases), plus the tidying above, so it is a little more forgiving than the Python one.
 */
export function parseVoiceCommand(text) {
  const words = normalizeSpeech(text);
  if (!words.length) return null;
  let device = null;
  for (const w of words) if (DEVICE_WORDS.has(w)) { device = DEVICE_WORDS.get(w); break; }
  let action = null;
  for (const w of words) {
    if (!ACTION_WORDS.has(w)) continue;
    action = ACTION_WORDS.get(w);
    // "door"/"lock" are device words too: a bare "lock"/"unlock" still means the door.
    if ((w === "lock" || w === "unlock") && device === null) device = "door_lock";
    if (w === "on" || w === "off") break; // "turn on ..." / "... off" is decisive
  }
  if (device === null && action === null) return null;
  if (action === null) action = "select";
  if (NEEDS_DEVICE.has(action) && device === null) return null;
  return { device, action };
}

/**
 * Listens on the microphone and reports recognised commands.
 *   onCommand(device, action, text)     a usable command was heard
 *   onInterim(text)                     what is being heard right now, before it is final ("" to clear)
 *   onStatus(state, detail)             state: off | starting | listening | error
 * `Engine` can be injected for tests; by default the browser's SpeechRecognition is used.
 */
const LISTENING_HINT = "Listening. Say \u201cturn on the lights\u201d, or a device name (\u201cfan\u201d) and then \u201cconfirm\u201d, or \u201ccancel\u201d.";

export class VoiceListener {
  static get supported() {
    return typeof window !== "undefined" && !!(window.SpeechRecognition || window.webkitSpeechRecognition);
  }

  constructor({ onCommand = () => {}, onStatus = () => {}, onInterim = () => {}, Engine = null, now = () => performance.now() / 1000 } = {}) {
    this.onCommand = onCommand; this.onStatus = onStatus; this.onInterim = onInterim; this.now = now;
    this.Engine = Engine ?? (typeof window !== "undefined" ? (window.SpeechRecognition || window.webkitSpeechRecognition) : null);
    this.alive = false; this.rec = null;
    this.lastKey = null; this.lastTime = -Infinity;
    this.quickEnds = 0; this.restartTimer = null;
  }

  start() {
    if (this.alive) return;
    if (!this.Engine) { this.onStatus("error", "Voice control needs a browser with speech recognition (Chrome, Edge or Safari)."); return; }
    this.alive = true; this.quickEnds = 0;
    this.onStatus("starting", "Starting the microphone... if the browser asks, choose Allow.");
    this._open();
  }

  stop() {
    this.alive = false;
    clearTimeout(this.restartTimer);
    if (this.rec) { const r = this.rec; this.rec = null; r.onend = r.onresult = r.onerror = r.onstart = null; try { r.abort(); } catch { /* already stopped */ } }
    this.onInterim("");
    this.onStatus("off", "Voice control is off.");
  }

  _open() {
    const rec = new this.Engine();
    // interimResults: show what is being heard as you speak (proof the microphone works); only FINAL results act.
    rec.lang = "en-US"; rec.continuous = true; rec.interimResults = true; rec.maxAlternatives = 3;
    rec.onstart = () => { this.startedAt = this.now(); this.onStatus("listening", LISTENING_HINT); };
    rec.onresult = (e) => this._onResult(e);
    rec.onerror = (e) => this._onError(e);
    rec.onend = () => this._onEnd();
    this.rec = rec;
    try { rec.start(); } catch (err) { this._fail(`Could not start the microphone: ${err.message || err}`); }
  }

  _onResult(event) {
    for (let i = event.resultIndex; i < event.results.length; i++) {
      const result = event.results[i];
      if (!result.isFinal) { this.onInterim((result[0]?.transcript ?? "").trim()); continue; }
      this.onInterim("");
      // Take the first alternative that is a command: several guesses per phrase improve accuracy.
      let spoken = (result[0]?.transcript ?? "").trim(), parsed = null;
      for (let j = 0; j < result.length && !parsed; j++) {
        const text = (result[j].transcript ?? "").trim();
        parsed = parseVoiceCommand(text);
        if (parsed) spoken = text;
      }
      if (!spoken) continue;
      const shown = spoken.replace(/[\s.,!?]+$/, ""); // drop the browser's own full stop so we don't print two
      if (!parsed) {
        this.onStatus("listening", `Heard \u201c${shown}\u201d - not a command I know. Try \u201cturn on the lights\u201d, \u201cfan\u201d, \u201cconfirm\u201d or \u201ccancel\u201d.`);
        continue;
      }
      const key = `${parsed.device}/${parsed.action}`, t = this.now();
      if (key === this.lastKey && t - this.lastTime < VOICE_COOLDOWN_SECONDS) continue; // repeated
      this.lastKey = key; this.lastTime = t;
      this.onStatus("listening", `Heard \u201c${shown}\u201d.`);
      this.onCommand(parsed.device, parsed.action, spoken);
    }
  }

  _onError(event) {
    switch (event.error) {
      case "no-speech": case "aborted": return; // normal: silence, or we stopped it
      case "not-allowed": case "service-not-allowed":
        return this._fail("The microphone is blocked. Allow it in the browser's site settings (the icon next to the address), then press Voice On again.");
      case "audio-capture": return this._fail("No microphone was found.");
      case "network": return this._fail("The browser's speech service could not be reached. Voice control needs an internet connection.");
      default: return this._fail(`Speech recognition error: ${event.error}`);
    }
  }

  _fail(detail) {
    this.alive = false;
    if (this.rec) { const r = this.rec; this.rec = null; r.onend = r.onresult = r.onerror = r.onstart = null; try { r.abort(); } catch { /* ignore */ } }
    this.onStatus("error", detail);
  }

  // Browsers end a continuous session after a while or after silence: keep listening.
  _onEnd() {
    if (!this.alive) return;
    this.quickEnds = this.now() - (this.startedAt ?? 0) < 1.0 ? this.quickEnds + 1 : 0;
    if (this.quickEnds >= 5) return this._fail("The microphone keeps stopping. Check that another app isn't using it.");
    this.restartTimer = setTimeout(() => { if (this.alive) this._open(); }, this.quickEnds ? 400 : 50);
  }
}
