// Look to Control (browser): wires the webcam, MediaPipe, the gaze/blink logic, the device UI
// and the Unity WebGL scene together. All video processing stays in the browser.
import { MEDIAPIPE, UNITY } from "./config.js";
import { TARGETS, CAL, extractGazeFeatures } from "./gaze-core.js";
import { GazeTracker, DwellSelector, BlinkClicker, CONFIRM, UNDO, DOOR_CONFIRM, DOOR_CANCEL, CLICK } from "./tracker.js";
import { SmartHome, DEVICES, CalibrationSession, qualityText } from "./controller.js";
import { UnityBridge, toUnityCommand } from "./unity-bridge.js";
import { CALIBRATION_COLORS } from "./contrast.js";

const $ = (id) => document.getElementById(id);
const el = {
  grid: $("device-grid"), feedback: $("feedback"), confirm: $("confirm-btn"),
  stage: $("stage"), caption: $("stage-caption"), unityCanvas: $("unity-canvas"),
  loading: $("unity-loading"), barFill: $("unity-bar-fill"), loadMsg: $("unity-msg"),
  video: $("preview"), undo: $("undo-btn"),
  status: $("status"), label: $("tracking-label"),
  trackBtn: $("tracking-btn"), calBtn: $("calibrate-btn"), mouseBtn: $("mouse-btn"),
  ring: $("gaze-ring"), cal: $("calibration"), calCanvas: $("cal-canvas"), calCancel: $("cal-cancel"),
  modal: $("door-modal"), doorTitle: $("door-title"), doorConfirm: $("door-confirm"), doorCancel: $("door-cancel"),
  log: $("log"), voiceBtn: $("voice-btn"), voiceStatus: $("voice-status"), voicePanel: $("voice-panel"), voiceHeard: $("voice-heard"),
  contrastBtn: $("contrast-btn"), doorHint: $("door-hint"),
};
const RING = 52;
const ACTION_MARGIN = 30;            // px: Confirm's and Undo's gaze targets are bigger than the buttons
const MARKER_SMOOTHING_S = 0.012;    // the ring is redrawn every frame and eased toward the newest estimate
const CAPTION_PLAN = "Room layout: click a device to select it. This is a 2D reference for the 3D scene.";
const CAPTION_UNITY = "Live 3D scene. Use the device buttons (or gaze + blink) to control it.";

// ------------------------------------------------------------------ state
let mode = "mouse";            // "mouse" | "gaze"
let running = false;
let landmarker = null, stream = null;
let calibration = null;
let calibrationQuality = "";
let frameNote = "";
let lastVideoTime = -1, lastTs = 0;
let markerTarget = null, markerDisp = null, markerTimeMs = 0, markerPos = null;
let fpsCount = 0, fpsStart = 0;
let blinkNote = "", blinkNoteUntil = 0;   // what the app made of the last deliberate-looking blink
let confirmHover = false;
let voiceOn = false;
// Door safety dialog by gaze: the gaze must be HELD on "Confirm" this long before a blink can confirm it.
const DOOR_ARM_SECONDS = 1.0;
const DOOR_GRACE_SECONDS = 0.3;   // a flicker off the button shorter than this doesn't restart the hold
let doorSince = null, doorLastOn = 0, doorArmed = false, doorWasPending = false;
const tracker = new GazeTracker();
const dwell = new DwellSelector();
const clicker = new BlinkClicker();

// ------------------------------------------------------------------ devices + Unity
let unity = null;

const home = new SmartHome({ onEvent: handleEvent, onChange: render });

function handleEvent(evt) {
  const cmd = toUnityCommand(evt);
  const sent = cmd && unity ? unity.send(cmd) : false;
  const where = !cmd ? "  (no Unity object for this device)" : !unity ? "  (no Unity build on this site)"
    : sent ? "  -> Unity" : "  (Unity still loading)";
  const line = `${evt.timestamp_utc.slice(11, 19)}  ${evt.device_id}/${evt.action} (${evt.source})${where}`;
  const lines = el.log.textContent === "No events yet." ? [] : el.log.textContent.split("\n");
  lines.push(line);
  el.log.textContent = lines.slice(-30).join("\n");
}

function setStatus(msg) { if (el.status.textContent !== msg) el.status.textContent = msg; }

// ------------------------------------------------------------------ rendering
const cards = DEVICES.map(([id, name], i) => {
  const b = document.createElement("button");
  b.className = "device-card"; b.dataset.device = id; b.type = "button";
  b.innerHTML = '<span class="dc-name"></span><span class="dc-state"></span>';
  b.querySelector(".dc-name").textContent = name;
  b.addEventListener("click", () => home.select(i, "mouse"));
  el.grid.appendChild(b);
  return b;
});
const planItems = [...document.querySelectorAll("#room-plan [data-device]")];
planItems.forEach((n) => n.addEventListener("click", () => {
  home.select(DEVICES.findIndex(([d]) => d === n.dataset.device), "mouse");
}));

function render() {
  DEVICES.forEach(([id], i) => {
    const active = home.selectedIndex === i, success = home.flashDevice === id;
    const b = cards[i];
    b.classList.toggle("selected", active);
    b.classList.toggle("success", success);
    b.classList.toggle("danger", id === "door_lock" && active && !success);
    b.querySelector(".dc-state").textContent = home.stateText(id) + (active ? "  ·  Selected" : "");
  });
  const chosenId = home.selectedIndex === null ? null : DEVICES[home.selectedIndex][0];
  planItems.forEach((n) => {
    const chosen = n.dataset.device === chosenId;
    n.classList.toggle("chosen", chosen);
    n.classList.toggle("danger", chosen && chosenId === "door_lock");
  });
  el.confirm.disabled = home.selectedIndex === null;
  el.undo.disabled = !home.canUndo;
  el.undo.title = home.undoLabel || "Nothing to undo yet";
  el.feedback.textContent = home.feedback;

  const pending = home.doorPending;
  if (pending && el.modal.hidden) {
    el.doorTitle.textContent = `${pending[0].toUpperCase()}${pending.slice(1)} the door?`;
    el.doorConfirm.textContent = `Confirm ${pending}`;
    el.modal.hidden = false;
    el.doorCancel.focus();
  } else if (!pending && !el.modal.hidden) {
    el.modal.hidden = true;
  }
  if (!!pending !== doorWasPending) { // the dialog just opened or closed: start from a clean slate
    doorWasPending = !!pending;
    resetDoorGaze();
    clicker.hitHistory = []; dwell.reset(); setConfirmHover(false); setUndoHover(false);
    if (pending) el.doorHint.textContent = doorHintText(null, 0);
  }
  targetsStamp = 0; // layout may have changed: refresh gaze targets
}

el.confirm.addEventListener("click", () => home.confirm("mouse"));
el.undo.addEventListener("click", () => home.undo());
el.doorCancel.addEventListener("click", () => home.cancelDoor());
el.doorConfirm.addEventListener("click", () => home.confirmDoor()); // only a real click/tap can do this
window.addEventListener("keydown", (e) => {
  if (e.key !== "Escape") return;
  if (calibration) cancelCalibration("Calibration cancelled.");
  else if (home.doorPending) home.cancelDoor();
});

// ------------------------------------------------------------------ gaze hit-testing (cached rects)
let targetRects = [], targetsStamp = 0;
function refreshTargets() {
  targetRects = [];
  const add = (n, hit, m = { l: 0, t: 0, r: 0, b: 0 }) => {
    const r = n.getBoundingClientRect();
    if (r.width === 0 || r.height === 0) return; // hidden (e.g. the plan while Unity is showing)
    targetRects.push({ i: hit, l: r.left - m.l, t: r.top - m.t, r: r.right + m.r, b: r.bottom + m.b });
  };
  const idx = (n) => DEVICES.findIndex(([d]) => d === n.dataset.device);
  if (home.doorPending) { // the dialog covers everything else: only its two buttons can be looked at
    const M = ACTION_MARGIN;
    add(el.doorCancel, DOOR_CANCEL, { l: M, t: M, r: 0, b: M });
    add(el.doorConfirm, DOOR_CONFIRM, { l: 0, t: M, r: M, b: M });
    targetsStamp = performance.now();
    return;
  }
  document.querySelectorAll("#device-grid [data-device]").forEach((n) => add(n, idx(n)));
  // Webcam gaze is coarse, so Confirm and Undo get generous targets. They sit side by side, so
  // their facing edges are not enlarged (otherwise one would swallow the other).
  const M = ACTION_MARGIN;
  add(el.confirm, CONFIRM, { l: M, t: M, r: 0, b: M });
  add(el.undo, UNDO, { l: 0, t: M, r: M, b: M });
  document.querySelectorAll("#room-plan [data-device]").forEach((n) => add(n, idx(n)));
  targetsStamp = performance.now();
}
function findHit(x, y) {
  if (performance.now() - targetsStamp > 400) refreshTargets();
  for (const t of targetRects) if (x >= t.l && x <= t.r && y >= t.t && y <= t.b) return t.i;
  return null;
}
window.addEventListener("resize", () => { targetsStamp = 0; });
window.addEventListener("scroll", () => { targetsStamp = 0; }, { passive: true });

// ------------------------------------------------------------------ gaze ring
function showRing(x, y) {
  const px = Math.round(Math.max(0, Math.min(innerWidth - RING, x * innerWidth - RING / 2)));
  const py = Math.round(Math.max(0, Math.min(innerHeight - RING, y * innerHeight - RING / 2)));
  if (el.ring.hidden) el.ring.hidden = false;
  if (!markerPos || markerPos[0] !== px || markerPos[1] !== py) { // skip redundant style writes
    el.ring.style.transform = `translate(${px}px, ${py}px)`;
    markerPos = [px, py];
  }
}
const hideRing = () => { el.ring.hidden = true; markerPos = null; };

/** Redraw the ring every display frame, easing toward the newest estimate (the camera gives ~30/s). */
function renderMarker(tsMs) {
  const now = tsMs ?? performance.now();
  if (markerTarget === null || !running || calibration) {
    if (markerDisp !== null) { markerDisp = null; hideRing(); }
  } else {
    if (markerDisp === null) markerDisp = [markerTarget[0], markerTarget[1]];
    else {
      const a = 1 - Math.exp(-Math.max((now - markerTimeMs) / 1000, 0.001) / MARKER_SMOOTHING_S);
      markerDisp[0] += (markerTarget[0] - markerDisp[0]) * a;
      markerDisp[1] += (markerTarget[1] - markerDisp[1]) * a;
    }
    showRing(markerDisp[0], markerDisp[1]);
  }
  markerTimeMs = now;
  requestAnimationFrame(renderMarker);
}

/** Light up the Confirm button while the gaze is on it, so you can see a blink will press it. */
function setConfirmHover(on) {
  on = on && home.selectedIndex !== null;
  if (on !== confirmHover) { confirmHover = on; el.confirm.classList.toggle("gaze-hover", on); }
}
/** Same for Undo (lit only when there is something to undo). */
let undoHover = false;
function setUndoHover(on) {
  on = on && home.canUndo;
  if (on !== undoHover) { undoHover = on; el.undo.classList.toggle("gaze-hover", on); }
}

function noteBlink(text, nowMs) {
  blinkNote = text; blinkNoteUntil = nowMs + 4000;
  console.log(`[Blink] ${text}`);
}

// ------------------------------------------------------------------ MediaPipe + camera
async function createLandmarker() {
  const mod = await import(MEDIAPIPE.bundleUrl);
  const api = mod.FaceLandmarker ? mod : mod.default;
  const fileset = await api.FilesetResolver.forVisionTasks(MEDIAPIPE.wasmUrl);
  const options = (delegate) => ({
    baseOptions: { modelAssetPath: MEDIAPIPE.modelUrl, delegate },
    runningMode: "VIDEO", numFaces: 1, outputFaceBlendshapes: true,
  });
  try { return await api.FaceLandmarker.createFromOptions(fileset, options("GPU")); }
  catch (err) {
    console.warn("GPU delegate unavailable, falling back to CPU:", err);
    return await api.FaceLandmarker.createFromOptions(fileset, options("CPU"));
  }
}

async function startTracking() {
  if (running) return;
  try {
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error("camera access needs HTTPS (or localhost) in a modern browser");
    }
    el.trackBtn.disabled = true;
    setStatus("Loading face tracking model…");
    landmarker ??= await createLandmarker();
    setStatus("Waiting for camera permission…");
    stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 30 }, facingMode: "user" },
      audio: false,
    });
    el.video.srcObject = stream;
    await el.video.play();
    running = true; mode = "gaze"; lastVideoTime = -1;
    el.label.textContent = "Camera On  |  Gaze Mode";
    el.trackBtn.textContent = "Pause Tracking / Camera Off";
    el.calBtn.disabled = false;
    setStatus("Camera ready. Select 'Calibrate gaze' to start eye tracking.");
    scheduleFrame();
  } catch (err) {
    console.error(err);
    stopTracking();
    setStatus(`Camera unavailable: ${err.message || err}. Mouse Mode still works.`);
  } finally {
    el.trackBtn.disabled = false;
  }
}

function stopTracking() {
  running = false; mode = "mouse";
  if (calibration) cancelCalibration();
  stream?.getTracks().forEach((t) => t.stop());
  stream = null; el.video.srcObject = null;
  markerTarget = null; hideRing(); setConfirmHover(false); setUndoHover(false);
  tracker.resetFilters(); dwell.reset(); clicker.reset();
  el.label.textContent = "Camera Off  |  Mouse Mode";
  el.trackBtn.textContent = "Start Eye Tracking";
  el.calBtn.disabled = true;
  setStatus("Camera is off. Mouse mode is ready.");
}

el.trackBtn.addEventListener("click", () => (running ? stopTracking() : startTracking()));
el.mouseBtn.addEventListener("click", () => { if (running) stopTracking(); else setStatus("Mouse mode is already active."); });

// ------------------------------------------------------------------ frame loop
function scheduleFrame() {
  if (!running) return;
  if ("requestVideoFrameCallback" in HTMLVideoElement.prototype) el.video.requestVideoFrameCallback(onFrame);
  else requestAnimationFrame(onFrame);
}

function onFrame() {
  if (!running) return;
  try {
    if (el.video.readyState >= 2 && el.video.currentTime !== lastVideoTime) {
      lastVideoTime = el.video.currentTime;
      processFrame();
    }
  } catch (err) { // a bad frame must never stop the loop
    console.error(err);
    setStatus(`Tracking error: ${err.message || err} (see the browser console)`);
  }
  scheduleFrame();
}

function processFrame() {
  const nowMs = performance.now();
  let ts = Math.round(nowMs); if (ts <= lastTs) ts = lastTs + 1; lastTs = ts; // must strictly increase
  handleResult(landmarker.detectForVideo(el.video, ts), nowMs);
}

/** Everything that happens with one MediaPipe result (separate from the camera so it can be tested). */
function handleResult(result, nowMs) {
  const now = nowMs / 1000;
  const lm = result.faceLandmarks?.[0] ?? null;
  const cats = result.faceBlendshapes?.[0]?.categories ?? null;
  const scores = {};
  for (const c of cats ?? []) scores[c.categoryName] = c.score;
  const bl = scores.eyeBlinkLeft ?? 0, br = scores.eyeBlinkRight ?? 0;

  // measured processing rate, shown in the top bar (a low number = slow camera or PC)
  fpsCount += 1;
  if (nowMs - fpsStart >= 1000) {
    if (running && mode === "gaze") el.label.textContent = `Camera On  |  Gaze Mode  |  ${Math.round((fpsCount * 1000) / (nowMs - fpsStart))} fps`;
    fpsCount = 0; fpsStart = nowMs;
  }

  const { open: eyesOpen, note } = tracker.eyesOpenState((bl + br) / 2);
  const features = lm ? extractGazeFeatures(lm, scores) : null;
  frameNote = !lm ? "no face detected - move into the camera view"
    : !features ? "eyes not clearly visible - face the camera"
    : !eyesOpen ? note : "";

  if (calibration) stepCalibration(features && eyesOpen ? features : null, now);

  const gaze = !calibration && tracker.model ? tracker.predict(features, eyesOpen, now) : null;
  if (calibration) markerTarget = null;          // renderMarker hides the ring
  else if (gaze) markerTarget = gaze;            // renderMarker eases the ring toward it

  if (!calibration && mode === "gaze") interact(gaze, !!(lm && cats), bl, br, nowMs, now);

  if (!calibration) {
    if (!tracker.model) setStatus(lm ? "Face found. Select 'Calibrate gaze' to start eye tracking." : "Camera ready - no face detected yet.");
    else {
      const adjusted = tracker.correctionCount ? ` (fine-tuned by ${tracker.correctionCount} clicks)` : "";
      const last = nowMs < blinkNoteUntil ? `   Last blink: ${blinkNote}` : "";
      setStatus(`Gaze tracking active - ${calibrationQuality}${adjusted}. Blink ${CLICK.confirmMs / 1000} s on Confirm, ` +
        `or ${CLICK.minMs / 1000}-${CLICK.maxMs / 1000} s on a device, to click.${last}` +
        (frameNote && !eyesOpen ? "" : frameNote ? `  (${frameNote})` : ""));
    }
  }
}

/** Dwell highlights a device; a deliberate blink clicks the button you were steadily looking at. */
function interact(gaze, faceOk, bl, br, nowMs, now) {
  if (!faceOk) {
    if (clicker.faceLost()) {
      noteBlink("the face was lost while your eyes were closed, so the blink was not counted (more light on your face usually helps)", nowMs);
    }
    setConfirmHover(false); setUndoHover(false); if (home.doorPending) resetDoorGaze();
    return;
  }
  if (gaze) {
    if (!clicker.isClosed) { // while the eyes are closed the gaze estimate is unreliable
      const hit = findHit(gaze[0] * innerWidth, gaze[1] * innerHeight);
      clicker.recordHit(hit, now);
      if (home.doorPending) {
        updateDoorGaze(hit, now);
      } else {
        setConfirmHover(hit === CONFIRM); setUndoHover(hit === UNDO);
        const pick = dwell.update(hit, now, home.selectedIndex);
        if (pick !== null) home.select(pick, "gaze");
      }
    }
  } else {
    dwell.reset(); setConfirmHover(false); setUndoHover(false);
  }

  const ev = clicker.process(bl, br, nowMs, true);
  if (ev) onBlinkEvent(ev, nowMs);
}

// ---------------------------------------------------------------- door dialog by gaze + blink
function resetDoorGaze() {
  doorSince = null; doorLastOn = 0; doorArmed = false;
  el.doorConfirm.classList.remove("gaze-hover", "armed"); el.doorCancel.classList.remove("gaze-hover");
}

function doorHintText(hit, heldSeconds) {
  const verb = home.doorPending ?? "unlock";
  if (hit === DOOR_CANCEL) return `Looking at Cancel - blink for ${CLICK.confirmMs / 1000} s to cancel.`;
  if (hit === DOOR_CONFIRM) {
    return doorArmed ? `Ready - blink for about ${CLICK.minMs / 1000} s to ${verb} the door.`
      : `Keep looking at "Confirm ${verb}"... ${Math.max(0, DOOR_ARM_SECONDS - heldSeconds).toFixed(1)} s`;
  }
  return `Look at a button, then blink. To ${verb}: hold your gaze on "Confirm ${verb}" for ${DOOR_ARM_SECONDS} second, ` +
         `then blink for about ${CLICK.minMs / 1000} s. Clicking a button works too.`;
}

/** Highlight the dialog button being looked at, and "arm" Confirm once the gaze has been held on it. */
function updateDoorGaze(hit, now) {
  if (hit === DOOR_CONFIRM) { if (doorSince === null) doorSince = now; doorLastOn = now; }
  else if (doorSince !== null && now - doorLastOn > DOOR_GRACE_SECONDS) doorSince = null;
  const held = doorSince === null ? 0 : now - doorSince;
  doorArmed = doorSince !== null && held >= DOOR_ARM_SECONDS;
  el.doorConfirm.classList.toggle("gaze-hover", hit === DOOR_CONFIRM);
  el.doorConfirm.classList.toggle("armed", doorArmed);
  el.doorCancel.classList.toggle("gaze-hover", hit === DOOR_CANCEL);
  const text = doorHintText(hit, held);
  if (el.doorHint.textContent !== text) el.doorHint.textContent = text;
}

function onDoorBlink(ev, nowMs) {
  const secs = (ev.durationMs / 1000).toFixed(2), verb = home.doorPending;
  if (ev.type === "short") return noteBlink(`${secs} s is too short - hold the blink for ${CLICK.minMs / 1000}-${CLICK.maxMs / 1000} s`, nowMs);
  if (ev.type === "long") return noteBlink(`${secs} s is too long - keep it under ${CLICK.maxMs / 1000} s`, nowMs);
  if (ev.type === "cooldown") return noteBlink(`${secs} s ignored: too soon after the previous click`, nowMs);
  if (ev.target === DOOR_CANCEL) { noteBlink(`${secs} s -> cancelled`, nowMs); home.cancelDoor(); return; }
  if (ev.type !== "click") return; // an early press on something that isn't a dialog button
  if (ev.target === DOOR_CONFIRM) {
    if (!doorArmed) {
      noteBlink(`${secs} s on Confirm ignored: hold your gaze on it for ${DOOR_ARM_SECONDS} second first, then blink`, nowMs);
      return;
    }
    noteBlink(`${secs} s -> confirmed: ${verb} the door`, nowMs);
    home.confirmDoor("blink");
    return;
  }
  noteBlink(`${secs} s counted, but you were not looking at Cancel or Confirm`, nowMs);
}

function onBlinkEvent(ev, nowMs) {
  if (home.doorPending) return onDoorBlink(ev, nowMs);
  const secs = (ev.durationMs / 1000).toFixed(2);
  const range = `${CLICK.minMs / 1000}-${CLICK.maxMs / 1000} s`;
  switch (ev.type) {
    case "short": return noteBlink(`${secs} s is too short - hold the blink for ${range}`, nowMs);
    case "long": return noteBlink(`${secs} s is too long - keep it under ${CLICK.maxMs / 1000} s`, nowMs);
    case "cooldown": return noteBlink(`${secs} s ignored: too soon after the previous click`, nowMs);
    case "early": return ev.target === UNDO ? pressUndo(secs, nowMs) : pressConfirm(secs, nowMs);
    case "click": {
      if (home.doorPending) return;
      // The button you were steadily looking at; if the gaze wasn't clearly on any button, fall
      // back to the device that is already highlighted.
      const index = ev.target ?? home.selectedIndex;
      if (index === CONFIRM) return pressConfirm(secs, nowMs);
      if (index === UNDO) return pressUndo(secs, nowMs);
      if (index !== null) {
        noteBlink(`${secs} s -> clicked ${DEVICES[index][1]}`, nowMs);
        home.click(index, "blink"); dwell.markClicked(index);
      } else {
        noteBlink(`${secs} s counted, but you were not looking at a button and no device is highlighted`, nowMs);
      }
    }
  }
}

function pressUndo(secs, nowMs) {
  noteBlink(home.canUndo ? `${secs} s -> pressed Undo` : `${secs} s -> Undo, but there is nothing to undo`, nowMs);
  home.undo();
  dwell.markClicked(UNDO); // stay quiet on the button until the user looks away
}

function pressConfirm(secs, nowMs) {
  noteBlink(home.selectedIndex !== null ? `${secs} s -> pressed Confirm` : `${secs} s -> Confirm, but no device is highlighted`, nowMs);
  home.confirmFromBlink();
  dwell.markClicked(CONFIRM); // stay quiet on the button until the user looks away
}

// A mouse click is a free calibration sample: the user was (almost always) looking at it.
window.addEventListener("pointerdown", (e) => {
  if (!running || mode !== "gaze" || calibration) return;
  tracker.learnFromClick(e.clientX / innerWidth, e.clientY / innerHeight, performance.now() / 1000);
}, true);

// ------------------------------------------------------------------ calibration
const ctx = el.calCanvas.getContext("2d");
function sizeCalCanvas() {
  const dpr = window.devicePixelRatio || 1;
  el.calCanvas.width = Math.round(innerWidth * dpr);
  el.calCanvas.height = Math.round(innerHeight * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
}

function startCalibration() {
  if (!running) return;
  home.cancelDoor();
  tracker.setModel(null); dwell.reset(); clicker.reset();
  calibrationQuality = "";
  calibration = new CalibrationSession(innerWidth, innerHeight, performance.now() / 1000);
  el.cal.hidden = false; sizeCalCanvas(); hideRing();
  setStatus(`Calibration point 1/${TARGETS.length}: look at the yellow target.`);
}

function cancelCalibration(message) {
  calibration = null; el.cal.hidden = true;
  if (message) setStatus(message);
}

function stepCalibration(features, now) {
  const info = calibration.advance(features, now);
  drawCalibration(info);
  if (info.status === "retry") {
    setStatus(`Point not captured. Problem: ${frameNote || "keep your eyes open and look at the target"}. Trying again.`);
  } else if (info.status === "next") {
    setStatus(`Calibration point ${calibration.index + 1}/${TARGETS.length}: look at the next target.`);
  } else if (info.status === "done") {
    const model = info.model;
    tracker.setModel(model);
    calibrationQuality = qualityText(model, innerWidth, innerHeight);
    console.log("Calibration per-point error (px):", model.pointErrors.map(Math.round), "ridge alpha", model.alpha);
    cancelCalibration();
    setStatus(`Calibration complete: ${calibrationQuality}.`);
    dwell.reset(); clicker.reset();
  }
}

function drawCalibration(info) {
  const w = innerWidth, h = innerHeight, C = CALIBRATION_COLORS[highContrast ? "high" : "normal"];
  ctx.clearRect(0, 0, w, h);
  ctx.textAlign = "center"; ctx.fillStyle = C.title; ctx.font = `bold ${highContrast ? 24 : 20}px system-ui, sans-serif`;
  ctx.fillText(`CALIBRATION - Point ${Math.min(calibration.index + 1, TARGETS.length)}/${TARGETS.length}`, w / 2, 44);
  ctx.fillStyle = C.hint; ctx.font = `${highContrast ? 18 : 15}px system-ui, sans-serif`;
  ctx.fillText("Keep your head still and relaxed - move only your eyes. Try not to blink.", w / 2, 78);

  const [nx, ny] = calibration.target, x = nx * w, y = ny * h;
  ctx.beginPath(); ctx.arc(x, y, 22, 0, Math.PI * 2); ctx.fillStyle = C.target; ctx.fill();
  ctx.lineWidth = highContrast ? 4 : 3; ctx.strokeStyle = C.targetEdge; ctx.stroke();
  ctx.beginPath(); ctx.arc(x, y, 5, 0, Math.PI * 2); ctx.fillStyle = C.targetDot; ctx.fill();

  ctx.lineWidth = info.elapsed < CAL.settleSeconds ? 3 : 5;
  if (info.elapsed < CAL.settleSeconds) { // outline ring: eyes are still travelling to the target
    ctx.strokeStyle = C.ringWait; ctx.beginPath(); ctx.arc(x, y, 34, 0, Math.PI * 2); ctx.stroke();
  } else {                                 // bright ring fills with CLEAN frames collected
    const frac = Math.min(1, info.count / CAL.sampleTargetFrames);
    if (frac > 0) { ctx.strokeStyle = C.ringFill; ctx.beginPath(); ctx.arc(x, y, 34, -Math.PI / 2, -Math.PI / 2 + frac * Math.PI * 2); ctx.stroke(); }
  }
  ctx.font = `${highContrast ? 17 : 13}px system-ui, sans-serif`; ctx.fillStyle = frameNote ? C.warn : C.ok;
  ctx.fillText(`Clean frames ${info.count}/${CAL.sampleTargetFrames}` + (frameNote ? `   -   ${frameNote}` : ""), w / 2, h - 56);
  ctx.fillStyle = C.note; ctx.fillText("Follow the yellow target - the ring fills while it is being measured - Esc cancels", w / 2, h - 28);
}

el.calBtn.addEventListener("click", startCalibration);
el.calCancel.addEventListener("click", () => cancelCalibration("Calibration cancelled."));
window.addEventListener("resize", () => { if (calibration) cancelCalibration("Window resized - calibration cancelled. Calibrate again."); });

// ------------------------------------------------------------------ Unity WebGL
function startUnity() {
  if (!UNITY.enabled) { el.caption.textContent = CAPTION_PLAN; return; }
  el.caption.textContent = CAPTION_PLAN;
  el.loading.hidden = false;
  unity = new UnityBridge({
    canvas: el.unityCanvas,
    onProgress: (p) => { el.barFill.style.width = `${Math.round(p * 100)}%`; el.loadMsg.textContent = `Loading 3D scene… ${Math.round(p * 100)}%`; },
    onState: (changes) => changes.forEach(({ deviceId, on }) => home.applyExternalState(deviceId, on)),
    onReady: () => unity.syncAll(home.states), // e.g. the door starts locked in both places
  });
  unity.load().then(() => {
    el.stage.dataset.mode = "unity"; el.loading.hidden = true; el.caption.textContent = CAPTION_UNITY;
    targetsStamp = 0; // the 2D plan is hidden now: its gaze targets disappear
  }).catch((err) => {
    console.info("No Unity build loaded (showing the 2D plan instead):", err.message);
    unity = null; el.loading.hidden = true;
    el.caption.textContent = CAPTION_PLAN + " (No Unity build found in docs/unity/Build.)";
  });
}

// ------------------------------------------------------------------ high contrast
// The mode is set on <html data-contrast="high"> (an inline script in index.html applies the saved
// choice, or the system's "more contrast" setting, before the first paint, so there is no flash).
const CONTRAST_KEY = "ltc-high-contrast";
let highContrast = document.documentElement.dataset.contrast === "high";
function setHighContrast(on, save = true) {
  highContrast = on;
  document.documentElement.dataset.contrast = on ? "high" : "normal";
  el.contrastBtn.setAttribute("aria-pressed", String(on));
  el.contrastBtn.textContent = `High contrast: ${on ? "On" : "Off"}`;
  if (save) { try { localStorage.setItem(CONTRAST_KEY, on ? "1" : "0"); } catch { /* private mode: just don't remember */ } }
  targetsStamp = 0; // sizes can change slightly: refresh the gaze targets
}
el.contrastBtn.addEventListener("click", () => setHighContrast(!highContrast));
setHighContrast(highContrast, false); // sync the button with what the page started with
// Follow the system setting live, unless the user has chosen explicitly.
try {
  window.matchMedia("(prefers-contrast: more)").addEventListener("change", (e) => {
    let chosen = null; try { chosen = localStorage.getItem(CONTRAST_KEY); } catch { /* ignore */ }
    if (chosen === null) setHighContrast(e.matches, false);
  });
} catch { /* old browsers */ }

// ------------------------------------------------------------------ voice control
// Loaded separately: if js/voice.js is missing or the browser has no speech recognition, only the
// voice button is affected, never the gaze, blink or mouse controls.
let voice = null;
/** The button shows the CURRENT state ("Voice: On" = the microphone is listening), like the contrast button. */
function showVoiceState(state, detail) {
  const on = state === "starting" || state === "listening";
  el.voiceBtn.textContent = `Voice: ${on ? "On" : "Off"}`;
  el.voiceBtn.setAttribute("aria-pressed", String(on));
  el.voicePanel.dataset.state = state;
  el.voiceStatus.textContent = detail;
  if (state !== "listening") el.voiceHeard.textContent = "";
}
async function setupVoice() {
  try {
    const { VoiceListener } = await import("./voice.js");
    voice = new VoiceListener({
      onCommand: (device, action, text) => home.handleVoice(device, action, text),
      onStatus: (state, detail) => {
        voiceOn = state === "starting" || state === "listening";
        showVoiceState(state, detail);
      },
      onInterim: (text) => { el.voiceHeard.textContent = text ? `Hearing: \u201c${text}\u201d` : ""; },
    });
    if (!VoiceListener.supported) {
      el.voiceBtn.disabled = true;
      showVoiceState("error", "Voice control needs Chrome, Edge or Safari.");
    }
  } catch (err) {
    console.warn("Voice control unavailable:", err);
    el.voiceBtn.disabled = true;
    showVoiceState("error", "Voice control could not load (is js/voice.js uploaded?). Everything else works.");
  }
}
el.voiceBtn.addEventListener("click", () => { if (voice) (voiceOn ? voice.stop() : voice.start()); });

// ------------------------------------------------------------------ boot
render();
startUnity();
setupVoice();
requestAnimationFrame(renderMarker);
window.__ltcBooted = true; // the page's load-error banner stays hidden
window.addEventListener("beforeunload", () => stream?.getTracks().forEach((t) => t.stop()));

// Handy for debugging in the browser console (and used by the automated smoke test).
window.__lookToControl = {
  home, tracker, handleResult, renderMarker, get voice() { return voice; }, get highContrast() { return highContrast; },
  get markerDisp() { return markerDisp; }, get markerTarget() { return markerTarget; },
  get blinkNote() { return blinkNote; },
  startCalibration, // needs the camera running; see _forceGazeMode for tests
  _forceGazeMode() { running = true; mode = "gaze"; },
  get calibration() { return calibration; },
};
