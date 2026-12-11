// Connects the page to the Unity WebGL build (and translates between the two vocabularies).
import { UNITY, UNITY_ID_MAP } from "./config.js";

/** Browser action name -> the on/off/toggle actions Unity's SmartObject understands.
 *  For the door lock, "on" means locked and "off" means unlocked. */
export function translateAction(action, state = "") {
  switch (action) {
    case "turn_on": case "lock": return "on";
    case "turn_off": case "unlock": return "off";
    case "toggle": return "toggle";
    // The thermostat is "on" at 22°C and "off" at 20°C. `state` is the text after the change, e.g. "22°C".
    case "set_temperature": return parseFloat(state) >= 21 ? "on" : "off";
    default: return null;
  }
}

/** A device_action event -> the JSON string for CommandRouter.HandleJson, or null if not mappable. */
export function toUnityCommand(event, idMap = UNITY_ID_MAP) {
  const id = idMap[event.device_id] ?? null;
  const action = translateAction(event.action, event.state);
  if (!id || !action) return null;
  return JSON.stringify({ id, action });
}

/** Message from Unity ({id,state} or {states:[...]}) -> [{ deviceId, on }] in browser ids. */
export function fromUnityState(json, idMap = UNITY_ID_MAP) {
  const reverse = Object.fromEntries(Object.entries(idMap).map(([k, v]) => [v, k]));
  let msg;
  try { msg = JSON.parse(json); } catch { return []; }
  const list = Array.isArray(msg.states) ? msg.states : [msg];
  return list
    .filter((s) => s && reverse[s.id] && (s.state === "on" || s.state === "off"))
    .map((s) => ({ deviceId: reverse[s.id], on: s.state === "on" }));
}

function loadScript(src) {
  return new Promise((resolve, reject) => {
    const el = document.createElement("script");
    el.src = src; el.async = true;
    el.onload = resolve;
    el.onerror = () => reject(new Error(`Could not load ${src}`));
    document.head.appendChild(el);
  });
}

export class UnityBridge {
  constructor({ canvas, onProgress = () => {}, onState = () => {}, onReady = () => {} }) {
    this.canvas = canvas; this.onProgress = onProgress; this.onReady = onReady;
    this.instance = null;
    this.unityStarted = false; // Unity's WebBridge.Start() has run
    this.announced = false;
    // Called from Unity through WebBridge.jslib.
    window.onUnityState = (json) => onState(fromUnityState(json));
    window.onUnityReady = () => { this.unityStarted = true; this._maybeReady(); };
  }

  get ready() { return !!this.instance && this.unityStarted; }

  // Unity may finish starting before or after createUnityInstance() resolves; wait for both.
  _maybeReady() {
    if (this.ready && !this.announced) { this.announced = true; this.onReady(); }
  }

  async load() {
    const base = `${UNITY.dir}/${UNITY.name}`;
    await loadScript(`${base}.loader.js`);
    if (typeof window.createUnityInstance !== "function") throw new Error("Unity loader did not initialise");
    this.instance = await window.createUnityInstance(this.canvas, {
      dataUrl: `${base}.data${UNITY.suffix}`,
      frameworkUrl: `${base}.framework.js${UNITY.suffix}`,
      codeUrl: `${base}.wasm${UNITY.suffix}`,
      streamingAssetsUrl: "StreamingAssets",
      companyName: "LookToControl",
      productName: "LivingRoom",
      productVersion: "1.0",
      matchWebGLToCanvasSize: true,
    }, (p) => this.onProgress(p));
    this._maybeReady();
  }

  /** Send a command JSON string, e.g. {"id":"lamp_floor","action":"on"}. */
  send(json) {
    if (!this.instance || !this.ready) return false;
    this.instance.SendMessage(UNITY.gameObject, "ReceiveCommand", json);
    return true;
  }

  /** Make Unity match the page's current device states (e.g. the door starts locked). */
  syncAll(states) {
    for (const [deviceId, value] of Object.entries(states)) {
      // The thermostat is a number (20 or 22): 22 means "on" in Unity.
      const on = deviceId === "thermostat" ? value >= 21 : Boolean(value);
      const action = deviceId === "door_lock" ? (on ? "lock" : "unlock") : (on ? "turn_on" : "turn_off");
      const cmd = toUnityCommand({ device_id: deviceId, action });
      if (cmd) this.send(cmd);
    }
  }
}
