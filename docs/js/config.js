// Everything you might want to tweak lives here.

// --- MediaPipe (loaded from a CDN; the video never leaves the browser) ---
export const MEDIAPIPE = {
  version: "0.10.14",
  // To self-host (works offline / avoids CDN outages), download the wasm folder and
  // the .task model into docs/vendor/ and point these URLs at them.
  modelUrl:
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
  get bundleUrl() { return `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${this.version}/vision_bundle.mjs`; },
  get wasmUrl()   { return `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${this.version}/wasm`; },
};

// --- Unity WebGL build (put the build's "Build" folder at docs/unity/Build) ---
export const UNITY = {
  enabled: true,
  dir: "unity/Build",
  name: "LivingRoom",       // = the build's file prefix: LivingRoom.loader.js, LivingRoom.wasm ...
  suffix: "",               // "" for Compression Format = Disabled; ".unityweb" for Decompression Fallback
  gameObject: "WebBridge",  // GameObject in the Unity scene that has WebBridge.cs
};

// Browser app device id -> Unity SmartObject "Object Id" (same table as UdpEventReceiver in Unity).
// The thermostat is a SmartThermostat in Unity: "on" shows 22°C and "off" shows 20°C.
export const UNITY_ID_MAP = {
  lights: "lamp_floor",
  tv: "tv_wall",
  speaker: "speaker",
  fan: "fan_ceiling",
  door_lock: "door_lock",
  thermostat: "thermostat",
};
