# Look to Control — UI implementation from Yuxing's FigJam designs.
# Based on Seif's existing Python/MediaPipe gaze and blink prototype.
# The 2D floor plan is a visual reference, not a Unity scene or direct integration.
# Privacy: camera begins OFF. No gaze positions or video are written to disk.
# this file was made with chatgpt
"""
Blink Detection and Gaze Tracking
Python translation of the supplied HTML + JavaScript application.


Run:
    python3 -m venv test_venv
    source test_venv/bin/activate  # Linux/macOS
    test_venv\\Scripts\\activate  # Windows
    pip install opencv-python mediapipe pillow numpy
    python3 blink_detection.py


On first run, the MediaPipe face-landmarker model is downloaded automatically.
A working webcam and a graphical desktop session are required.

The gaze dot is mapped to positions within the webcam preview. Click
'Calibrate gaze' and follow the five targets while keeping your head fairly still.
"""
import os
import sys
import math
import threading
import json
import socket
import struct
from collections import deque
from datetime import datetime, timezone
import time
import urllib.request
import tkinter as tk
from tkinter import messagebox

import cv2
import mediapipe as mp
import numpy as np
from PIL import Image, ImageTk

BLINK_THRESHOLD = 0.45
MIN_BLINK_DURATION_MS = 500
MAX_BLINK_DURATION_MS = 1200
CLICK_COOLDOWN_MS = 900
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "face_landmarker.task")
PREVIEW_W, PREVIEW_H = 640, 480
# ===== GAZE CORE START (pure numpy, no Tk / camera) =====
# Smoothing of the gaze estimate (the One Euro filter). Raise min_cutoff/beta for a snappier but
# slightly jumpier marker; lower them for a steadier but slower one.
FILTER_MIN_CUTOFF = 1.2
FILTER_BETA = 12.0
# 5 columns x 3 rows = 15 calibration points (was 9).
TARGETS = [(x, y) for y in (0.08, 0.50, 0.92) for x in (0.08, 0.29, 0.50, 0.71, 0.92)]
SETTLE_SECONDS = 0.8        # time for the eyes to land on the target before sampling
SAMPLE_TARGET_FRAMES = 24  # clean frames wanted per point (independent of the camera frame rate)
SAMPLE_MIN_SECONDS = 0.8    # ...gathered over at least this long, so noise averages out
SAMPLE_TIMEOUT_SECONDS = 6.0  # give up on a point after this long and say why
MIN_POINT_SAMPLES = 8       # accept a timed-out point only if it has at least this many
RIDGE_ALPHAS = (0.01, 0.1, 1.0, 10.0)  # picked automatically by leave-one-point-out validation
# Smallest allowed spread per feature: ix, iy_corner, iy_lid, yaw, pitch, eyelook_h, eyelook_v.
FEATURE_STD_FLOOR = np.array([0.02, 0.02, 0.02, 0.01, 0.01, 0.03, 0.03])  # ...then eye-look h, v

# Blink handling for the gaze marker (separate from the long-blink *click* thresholds).
EYE_OPEN_MAX = 0.40         # blink score above this: eyelids are moving, freeze the marker
BLINK_RISE = 0.15           # ...or the score jumped this much in a few frames (blink starting)
REOPEN_HOLD_SECONDS = 0.15  # keep holding while the lids rise again after a blink
FREEZE_LOOKBACK_SECONDS = 0.15  # hold the position from just BEFORE the blink began
MEDIAN_WINDOW = 3           # median of the last N predictions removes single-frame spikes (lower = less lag)


class OneEuroFilter:
    """Smooths hard when the signal is still, follows quickly when it moves."""

    def __init__(self, min_cutoff=FILTER_MIN_CUTOFF, beta=FILTER_BETA, d_cutoff=1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.reset()

    def reset(self, x=None, t=None):
        self.x_prev, self.t_prev, self.dx_prev = x, t, 0.0

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x, t):
        if self.x_prev is None:
            self.x_prev, self.t_prev, self.dx_prev = x, t, 0.0
            return x
        dt = max(t - self.t_prev, 1e-3)
        dx = (x - self.x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self.dx_prev
        a = self._alpha(self.min_cutoff + self.beta * abs(dx_hat), dt)
        x_hat = a * x + (1.0 - a) * self.x_prev
        self.x_prev, self.t_prev, self.dx_prev = x_hat, t, dx_hat
        return x_hat


def extract_gaze_features(landmarks, scores=None):
    """7 numbers describing where the eyes point, robust to face distance/position.

    ix       iris x inside the eye (0 = one corner, 1 = other), averaged over both eyes
    iy_c     iris y relative to the eye-corner line, divided by eye width
    iy_l     iris y between upper and lower eyelid (helps vertical gaze)
    yaw/pitch  head-turn proxies from the nose position (the eye features alone can't
               tell 'eyes moved' from 'head turned')
    h, v     MediaPipe's eye-look blendshapes (left/right, up/down). A network's estimate of where
             the eyes point inside the head: smoother than raw iris positions and not fooled by
             head turns. `scores` is {blendshape name: score}.
    """
    if len(landmarks) < 478:
        return None
    li, ri = landmarks[468], landmarks[473]
    l_outer, l_inner = landmarks[33], landmarks[133]
    r_inner, r_outer = landmarks[362], landmarks[263]
    l_top, l_bottom = landmarks[159], landmarks[145]
    r_top, r_bottom = landmarks[386], landmarks[374]
    lmin, lmax = min(l_outer.x, l_inner.x), max(l_outer.x, l_inner.x)
    rmin, rmax = min(r_outer.x, r_inner.x), max(r_outer.x, r_inner.x)
    lw, rw = lmax - lmin, rmax - rmin
    lden, rden = l_bottom.y - l_top.y, r_bottom.y - r_top.y
    if min(lw, rw, abs(lden), abs(rden)) < 1e-4:
        return None

    nose, chin = landmarks[1], landmarks[152]
    eye_mid_x = (l_outer.x + r_outer.x) / 2.0
    eye_mid_y = (l_outer.y + r_outer.y) / 2.0
    face_w = abs(r_outer.x - l_outer.x)
    face_h = abs(chin.y - eye_mid_y)
    if min(face_w, face_h) < 1e-4:
        return None

    g = (scores or {}).get
    # eyeLookIn = towards the nose, eyeLookOut = away from it; "in" on the left eye and "out" on
    # the right eye both mean the same direction, so they add up.
    look_h = ((g("eyeLookInLeft", 0.0) + g("eyeLookOutRight", 0.0))
              - (g("eyeLookOutLeft", 0.0) + g("eyeLookInRight", 0.0))) / 2.0
    look_v = ((g("eyeLookUpLeft", 0.0) + g("eyeLookUpRight", 0.0))
              - (g("eyeLookDownLeft", 0.0) + g("eyeLookDownRight", 0.0))) / 2.0

    l_cy = (l_outer.y + l_inner.y) / 2.0
    r_cy = (r_outer.y + r_inner.y) / 2.0
    return np.array([
        ((li.x - lmin) / lw + (ri.x - rmin) / rw) / 2.0,
        ((li.y - l_cy) / lw + (ri.y - r_cy) / rw) / 2.0,
        ((li.y - l_top.y) / lden + (ri.y - r_top.y) / rden) / 2.0,
        (nose.x - eye_mid_x) / face_w,
        (nose.y - eye_mid_y) / face_h,
        look_h,
        look_v,
    ], dtype=np.float64)


def reject_outliers(samples):
    """Drop frames far from the median (a late saccade, a half blink, a tracking glitch)."""
    med = np.median(samples, axis=0)
    mad = np.median(np.abs(samples - med), axis=0) * 1.4826
    limit = 3.0 * np.maximum(mad, 0.005)
    keep = np.all(np.abs(samples - med) <= limit, axis=1)
    return samples[keep] if keep.sum() >= MIN_POINT_SAMPLES else samples


class GazeModel:
    """Ridge regression from eye features to window coordinates.

    Trained on every clean frame of every calibration point (equal weight per point),
    with quadratic terms for the eye features. The ridge strength is chosen by
    leave-one-point-out validation, which also gives an honest accuracy estimate.
    """

    def __init__(self):
        self.mean = self.std = self.beta = None
        self.alpha = None
        self.loo_error_px = None
        self.point_errors = []

    @staticmethod
    def design_row(z):
        return np.array([1.0, *z, z[0] * z[0], z[1] * z[1], z[0] * z[1]], dtype=np.float64)

    def standardize(self, f):
        # Clipping stops a one-off glitch from extrapolating to a wild position.
        return np.clip((f - self.mean) / self.std, -4.0, 4.0)

    def predict_raw(self, features):
        row = self.design_row(self.standardize(features))
        return float(row @ self.beta[:, 0]), float(row @ self.beta[:, 1])

    def fit(self, point_samples, targets, width, height):
        allf = np.concatenate(point_samples)
        self.mean = allf.mean(axis=0)
        self.std = np.maximum(allf.std(axis=0), FEATURE_STD_FLOOR)
        designs = [np.stack([self.design_row(self.standardize(f)) for f in smp])
                   for smp in point_samples]
        Y = np.asarray(targets, dtype=np.float64)
        P = len(designs)
        scale = np.array([width, height], dtype=np.float64)

        def solve(idx, alpha):
            X = np.concatenate([designs[i] for i in idx])
            T = np.concatenate([np.tile(Y[i], (len(designs[i]), 1)) for i in idx])
            w = np.concatenate([np.full(len(designs[i]), 1.0 / len(designs[i])) for i in idx])
            sw = np.sqrt(w)[:, None]
            Xw, Tw = X * sw, T * sw
            reg = alpha * np.eye(X.shape[1])
            reg[0, 0] = 0.0  # don't shrink the intercept
            return np.linalg.solve(Xw.T @ Xw + reg, Xw.T @ Tw)

        best = None
        for alpha in RIDGE_ALPHAS:
            errs = []
            for p in range(P):
                beta = solve([i for i in range(P) if i != p], alpha)
                pred = (designs[p] @ beta).mean(axis=0)
                errs.append(float(np.hypot(*((pred - Y[p]) * scale))))
            mean_err = float(np.mean(errs))
            if best is None or mean_err < best[0]:
                best = (mean_err, alpha, errs)
        self.loo_error_px, self.alpha, self.point_errors = best
        self.beta = solve(list(range(P)), self.alpha)
# ===== GAZE CORE END =====
# Blink-to-click: while the eyes are closing the gaze estimate is unreliable, so the
# button that gets clicked is the one the user was looking at just BEFORE the blink began.
GAZE_LOOKBACK_SECONDS = 0.15
# A blink acts on what you were *steadily* looking at: the button must hold the majority of the
# gaze for this long (ending just before the eyes closed). A marker that merely brushes a
# neighbouring button for a frame or two can no longer steal the click.
BLINK_TARGET_STABLE_SECONDS = 0.30
BLINK_TARGET_MIN_FRACTION = 0.6
# The "Confirm selected action" button is a gaze target too. Its hit area is enlarged by this
# many pixels all round, because webcam gaze is coarse and the button sits just below the others.
CONFIRM_HIT = "confirm"
CONFIRM_HIT_MARGIN = 30
CONFIRM_BG, CONFIRM_BG_HOVER = "#c7d9ee", "#8fb8e8"
HIT_HISTORY_SECONDS = 1.0


MARKER_SIZE = 52  # on-screen gaze ring (pixels)

# --- performance / accuracy settings -------------------------------------------------------
CAMERA_INDEX = int(os.environ.get("CAMERA_INDEX", "0"))
CAMERA_WIDTH, CAMERA_HEIGHT, CAMERA_FPS = 1280, 720, 30   # try 640x480 if your PC struggles
# The marker is redrawn ~60x/s and eased toward the newest estimate. Tiny values keep it
# responsive; larger values look smoother but lag more.
MARKER_SMOOTHING_SECONDS = 0.012
# Every mouse click is also a hint: people look where they click. Clicks near the estimate nudge a
# small correction so the marker follows you as your posture drifts after calibration.
IMPLICIT_CORRECTION = True
CORRECTION_RATE = 0.3     # how much of the error each click corrects
CORRECTION_GATE = 0.15    # ignore clicks farther than this (fraction of the window) from the estimate
CORRECTION_MAX = 0.10     # never shift the estimate by more than this

# Live view of the Unity scene (sent by FrameStreamer.cs). Set UNITY_VIEW_PORT=0 to disable.
UNITY_VIEW_HOST = os.environ.get("UNITY_VIEW_HOST", "127.0.0.1")
UNITY_VIEW_PORT = int(os.environ.get("UNITY_VIEW_PORT", "8788") or "0")
UNITY_VIEW_SIZE = (445, 332)   # same as the room canvas it covers
UNITY_FLIP_VERTICAL = False    # set True if the Unity image appears upside down


class UnityFrameClient:
    """Connects to Unity's FrameStreamer and keeps the newest decoded frame.

    Reconnects automatically, so it doesn't matter whether Unity or this app starts first.
    Frames arrive as [4-byte big-endian length][JPEG bytes].
    It also keeps a human-readable `state`/`detail` explaining why no picture is showing.
    """

    def __init__(self, host, port, size, recv_timeout=3.0):
        self.host, self.port, self.size = host, port, size
        self.recv_timeout = recv_timeout
        self.lock = threading.Lock()
        self.frame = None
        self.seq = 0
        self.last_time = None
        self.alive = True
        self.state = "connecting"
        self.detail = f"Looking for Unity at {host}:{port}..."
        threading.Thread(target=self._loop, name="UnityFrameClient", daemon=True).start()

    def _set(self, state, detail):
        with self.lock:
            changed = (state, detail) != (self.state, self.detail)
            self.state, self.detail = state, detail
        if changed:
            print(f"[Unity view] {detail}", flush=True)  # also visible in the terminal

    def status(self):
        with self.lock:
            return self.state, self.detail

    @staticmethod
    def _recv_exact(sock, n):
        buf = bytearray()
        while len(buf) < n:
            chunk = sock.recv(n - len(buf))
            if not chunk:
                raise ConnectionError("Unity closed the connection")
            buf.extend(chunk)
        return bytes(buf)

    def _loop(self):
        while self.alive:
            connected = False
            try:
                with socket.create_connection((self.host, self.port), timeout=1.0) as sock:
                    connected = True
                    sock.settimeout(self.recv_timeout)
                    # Keep an earlier explanation ("no frames", "bad JPEG") on screen until frames
                    # really arrive, instead of flipping back to "connected" on every reconnect.
                    if self.state in ("connecting", "refused", "unreachable"):
                        self._set("connected", "Connected to Unity, waiting for the first frame...")
                    while self.alive:
                        (length,) = struct.unpack(">I", self._recv_exact(sock, 4))
                        if length <= 0 or length > 8_000_000:
                            raise ValueError(f"bad frame length {length} (is something else using port {self.port}?)")
                        data = self._recv_exact(sock, length)
                        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                        if img is None:
                            self._set("error", "Unity sent a frame that is not a valid JPEG image.")
                            continue
                        if UNITY_FLIP_VERTICAL:
                            img = cv2.flip(img, 0)
                        img = cv2.resize(img, self.size, interpolation=cv2.INTER_AREA)
                        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                        with self.lock:
                            self.frame, self.last_time = rgb, time.perf_counter()
                            self.seq += 1
                        self._set("receiving", "Receiving frames from Unity.")
            except ConnectionRefusedError:
                self._set("refused", f"Nothing is listening on {self.host}:{self.port}. In Unity: add the "
                                     "FrameStreamer component to the scene, enable it, and press Play.")
            except socket.timeout:
                # Keep a more specific earlier explanation (bad JPEG, no frames) instead of replacing it.
                if connected and self.state in ("connected", "receiving"):
                    self._set("silent", "Connected, but Unity sent no frames for a few seconds. Check "
                                        "FrameStreamer's Source Camera and that Play mode is running (not paused).")
                elif not connected and self.state not in ("silent", "error"):
                    self._set("unreachable", f"Could not reach Unity at {self.host}:{self.port} (timed out).")
            except Exception as exc:  # never let this thread die silently
                self._set("error", f"{type(exc).__name__}: {exc}")
            if self.alive:
                time.sleep(1.0)

    def get(self, last_seq):
        """(frame or None if nothing new, seq, seconds since the last frame or None if never)."""
        with self.lock:
            age = None if self.last_time is None else time.perf_counter() - self.last_time
            if self.frame is None or self.seq == last_seq:
                return None, last_seq, age
            return self.frame, self.seq, age

    def stop(self):
        self.alive = False


class LatestFrameGrabber:
    """Reads the camera on a background thread and keeps only the NEWEST frame.

    cap.read() on the UI thread returns frames from the driver's buffer, which on many
    webcams/backends is several frames old, and a slow UI loop makes the queue worse.
    Always processing the newest frame removes that built-in delay.
    """

    def __init__(self, cap):
        self.cap = cap
        self.lock = threading.Lock()
        self.frame = None
        self.seq = 0
        self.alive = True
        self.thread = threading.Thread(target=self._loop, name="LatestFrameGrabber", daemon=True)
        self.thread.start()

    def _loop(self):
        while self.alive:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            with self.lock:
                self.frame = frame  # read() returns a new array each call, so no copy needed
                self.seq += 1

    def get(self, last_seq):
        """(frame, seq) if there is a frame newer than last_seq, else (None, last_seq)."""
        with self.lock:
            if self.frame is None or self.seq == last_seq:
                return None, last_seq
            return self.frame, self.seq

    def stop(self):
        self.alive = False
        self.thread.join(timeout=1.0)


class DetectionWorker:
    """Runs MediaPipe on its own thread and keeps only the newest result.

    Inference takes tens of milliseconds. Done on the Tk thread it froze the marker, the Unity
    picture and the buttons every frame. Here the UI thread only ever collects finished results.
    """

    def __init__(self, grabber, landmarker):
        self.grabber, self.landmarker = grabber, landmarker
        self.lock = threading.Lock()
        self.item = None
        self.seq = 0
        self.alive = True
        self.error = None
        self.last_ts = 0
        self.thread = threading.Thread(target=self._loop, name="DetectionWorker", daemon=True)
        self.thread.start()

    def _loop(self):
        last = 0
        while self.alive:
            frame, last = self.grabber.get(last)
            if frame is None:
                time.sleep(0.002)
                continue
            try:
                # Detect on the raw camera frame. The preview is mirrored only for display.
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                ts = int(time.perf_counter() * 1000)
                if ts <= self.last_ts:  # MediaPipe needs strictly increasing timestamps
                    ts = self.last_ts + 1
                self.last_ts = ts
                result = self.landmarker.detect_for_video(image, ts)
            except Exception as exc:  # report it, keep going
                self.error = f"{type(exc).__name__}: {exc}"
                time.sleep(0.05)
                continue
            with self.lock:
                self.item = (frame, result, time.perf_counter())
                self.seq += 1

    def get(self, last_seq):
        """((frame, result, time finished), seq) if there is a newer result, else (None, last_seq)."""
        with self.lock:
            if self.item is None or self.seq == last_seq:
                return None, last_seq
            return self.item, self.seq

    def stop(self):
        self.alive = False
        if self.thread.is_alive() and self.thread is not threading.current_thread():
            self.thread.join(timeout=2.0)


def ensure_model():
    if not os.path.exists(MODEL_PATH):
        print("Downloading MediaPipe face model...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    return MODEL_PATH


# ===== VOICE RECOGNITION BACKEND START (no Tk, no UI; offline, nothing is written to disk) =====
# Needs:  pip install vosk sounddevice
# The small English model is downloaded automatically on first use (like the face model).
# Audio is processed in memory only and is never saved. Only the recognised command is kept.
VOICE_MODEL_URL = "https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip"
VOICE_MODEL_NAME = "vosk-model-small-en-us-0.15"
VOICE_MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), VOICE_MODEL_NAME)
VOICE_SAMPLE_RATE = 16000
VOICE_BLOCK_SECONDS = 0.1       # audio chunk size handed to the recogniser
VOICE_DEVICE = os.environ.get("VOICE_DEVICE") or None  # microphone name/index, None = system default
VOICE_COOLDOWN_SECONDS = 1.0    # ignore the same command repeated within this time

# Spoken words -> stable device ids (same ids as BlinkDetectionApp.DEVICES).
VOICE_DEVICE_WORDS = {
    "lights": "lights", "light": "lights", "lamp": "lights",
    "tv": "tv", "television": "tv",
    "speaker": "speaker", "music": "speaker",
    "thermostat": "thermostat", "temperature": "thermostat", "heating": "thermostat",
    "fan": "fan",
    "door": "door_lock", "lock": "door_lock",
}
# Spoken words -> action. "confirm"/"cancel" act on the currently highlighted device.
VOICE_ACTION_WORDS = {
    "select": "select", "choose": "select",
    "on": "turn_on", "off": "turn_off",
    "toggle": "toggle", "switch": "toggle",
    "lock": "lock", "unlock": "unlock",
    "confirm": "confirm", "yes": "confirm", "okay": "confirm",
    "cancel": "cancel", "stop": "cancel", "no": "cancel",
}
# Limiting the recogniser to these words makes it far more accurate than free dictation.
VOICE_VOCABULARY = sorted(set(VOICE_DEVICE_WORDS) | set(VOICE_ACTION_WORDS) |
                          {"turn", "the", "please", "set", "to", "[unk]"})


def parse_voice_command(text):
    """Turn recognised words into (device_id or None, action) or None if nothing usable.

    'turn on the lights' -> ('lights', 'turn_on')   'unlock the door' -> ('door_lock', 'unlock')
    'confirm'            -> (None, 'confirm')       'fan' -> ('fan', 'select')
    """
    words = [w for w in (text or "").lower().split() if w != "[unk]"]
    if not words:
        return None
    device = next((VOICE_DEVICE_WORDS[w] for w in words if w in VOICE_DEVICE_WORDS), None)
    action = None
    for w in words:
        if w in VOICE_ACTION_WORDS:
            action = VOICE_ACTION_WORDS[w]
            # "door"/"lock" are device words too: a bare "lock"/"unlock" still means the door.
            if w in ("lock", "unlock") and device is None:
                device = "door_lock"
            if w in ("on", "off"):
                break  # "turn on ..." / "... off" is decisive
    if device is None and action is None:
        return None
    if action is None:
        action = "select"
    if action in ("select", "turn_on", "turn_off", "toggle", "lock", "unlock") and device is None:
        return None
    return device, action


def ensure_voice_model():
    if not os.path.isdir(VOICE_MODEL_DIR):
        import zipfile
        import tempfile
        print("Downloading offline voice model (about 40 MB)...", flush=True)
        with tempfile.TemporaryDirectory() as tmp:
            zip_path = os.path.join(tmp, "voice_model.zip")
            urllib.request.urlretrieve(VOICE_MODEL_URL, zip_path)
            with zipfile.ZipFile(zip_path) as z:
                z.extractall(os.path.dirname(VOICE_MODEL_DIR))
    return VOICE_MODEL_DIR


class VoiceCommandListener:
    """Listens to the microphone on a background thread and queues recognised commands.

    The UI thread never blocks: call poll() from the Tk loop to collect finished commands as
    (device_id or None, action, spoken_text) tuples. It also keeps a human-readable
    `state`/`detail` explaining why nothing is being heard.
    """

    def __init__(self):
        self.lock = threading.Lock()
        self.commands = deque(maxlen=16)
        self.alive = False
        self.thread = None
        self.state = "off"
        self.detail = "Voice control is off."
        self.last_text = ""
        self.last_command = None
        self.last_command_time = 0.0

    def _set(self, state, detail):
        with self.lock:
            changed = (state, detail) != (self.state, self.detail)
            self.state, self.detail = state, detail
        if changed:
            print(f"[Voice] {detail}", flush=True)

    def status(self):
        with self.lock:
            return self.state, self.detail

    def start(self):
        if self.alive:
            return
        self.alive = True
        self._set("loading", "Loading voice model...")
        self.thread = threading.Thread(target=self._loop, name="VoiceCommandListener", daemon=True)
        self.thread.start()

    def stop(self):
        self.alive = False
        if self.thread is not None and self.thread.is_alive() and self.thread is not threading.current_thread():
            self.thread.join(timeout=2.0)
        self.thread = None
        with self.lock:
            self.commands.clear()
        self._set("off", "Voice control is off.")

    def poll(self):
        """All commands recognised since the last call: [(device_id, action, text), ...]."""
        with self.lock:
            items = list(self.commands)
            self.commands.clear()
        return items

    def _handle_text(self, text):
        text = (text or "").strip()
        if not text:
            return
        self.last_text = text
        parsed = parse_voice_command(text)
        if parsed is None:
            self._set("listening", f'Heard "{text}" - not a known command.')
            return
        now = time.perf_counter()
        if parsed == self.last_command and now - self.last_command_time < VOICE_COOLDOWN_SECONDS:
            return
        self.last_command, self.last_command_time = parsed, now
        with self.lock:
            self.commands.append((parsed[0], parsed[1], text))
        self._set("listening", f'Heard "{text}".')

    def _loop(self):
        try:
            import queue
            import sounddevice as sd
            from vosk import Model, KaldiRecognizer, SetLogLevel
        except ImportError as exc:
            self._set("error", f"Voice packages missing ({exc.name}). Run: pip install vosk sounddevice")
            self.alive = False
            return
        try:
            SetLogLevel(-1)
            model = Model(ensure_voice_model())
            recognizer = KaldiRecognizer(model, VOICE_SAMPLE_RATE, json.dumps(VOICE_VOCABULARY))
            audio_q = queue.Queue(maxsize=50)

            def on_audio(indata, frames, time_info, status):
                try:
                    audio_q.put_nowait(bytes(indata))  # copied in memory, never saved
                except queue.Full:
                    pass  # drop audio rather than lag behind

            with sd.RawInputStream(samplerate=VOICE_SAMPLE_RATE, dtype="int16", channels=1,
                                   blocksize=int(VOICE_SAMPLE_RATE * VOICE_BLOCK_SECONDS),
                                   device=VOICE_DEVICE, callback=on_audio):
                self._set("listening", "Listening for voice commands...")
                while self.alive:
                    try:
                        data = audio_q.get(timeout=0.5)
                    except queue.Empty:
                        continue
                    if recognizer.AcceptWaveform(data):
                        self._handle_text(json.loads(recognizer.Result()).get("text", ""))
        except Exception as exc:  # never let this thread die silently
            self._set("error", f"{type(exc).__name__}: {exc}")
        finally:
            self.alive = False
# ===== VOICE RECOGNITION BACKEND END =====


class BlinkDetectionApp:
    # Stable device identifiers to be mapped to Unity GameObjects by the team.
    DEVICES = (
        ("lights", "Lights"), ("tv", "TV"),
        ("speaker", "Speaker"), ("thermostat", "Thermostat"),
        ("fan", "Fan"), ("door_lock", "Door Lock"),
    )
    BG = "#f5f7fb"
    NAVY = "#182b43"
    BLUE = "#c2e0ff"
    GREEN = "#b8e9c2"
    YELLOW = "#ffe1a0"

    def __init__(self, root):
        self.root = root
        self.root.title("Look to Control — Smart Home Prototype")
        self.root.configure(bg=self.BG)
        self.root.geometry("1130x820")
        self.root.minsize(1000, 750)
        self.root.protocol("WM_DELETE_WINDOW", self.close)

        # Keep Seif's eye tracking, camera and calibration state intact.
        self.cap = None
        self.landmarker = None
        self.running = False
        self.closed_since = None
        self.last_blink_time = 0.0
        self.selected_index = None
        self.calibrating = False
        self.calibration_index = 0
        self.calibration_phase_start = 0.0
        self.calibration_samples = []
        self.calibration_features = []
        self.calibration_targets = []
        self.gaze_model = None
        self.last_gaze = None
        self.calibration_quality = ""
        self.cal_xy = None
        self.grabber = None
        self.worker = None
        self.gaze_offset = [0.0, 0.0]   # learned from mouse clicks (see IMPLICIT_CORRECTION)
        self.correction_count = 0
        self.last_gaze_time = 0.0
        self.marker_target = None       # newest estimate; the render loop eases the ring toward it
        self.marker_disp = None
        self.marker_time = 0.0
        self.render_count = 0
        self.fps_count = 0
        self.fps_time = time.perf_counter()
        self.frame_seq = 0
        self.frame_count = 0
        self.last_frame_time = 0.0
        self.last_ts = 0
        self.marker_pos = None
        self.geom = None             # cached window geometry / button rectangles
        self.geom_dirty = True
        self.geom_time = 0.0
        self.button_rects = []
        self.confirm_rect = None
        self.confirm_hover = False
        self.blink_note = ""          # what the app made of the last deliberate-looking blink
        self.blink_note_until = 0.0
        self.canvas_origin = (0, 0)
        self.root.bind("<Configure>", lambda e: setattr(self, "geom_dirty", True), add="+")
        self.raw_buffer = deque(maxlen=MEDIAN_WINDOW)
        self.gaze_history = deque()      # (time, (x, y)) of recent stable gaze output
        self.blink_history = deque(maxlen=4)
        self.blink_baseline = deque(maxlen=90)  # ~3 s of blink scores: learns your resting eyelid level
        self.frame_note = ""          # why the current frame is unusable (shown during calibration)
        self.frozen_gaze = None
        self.hold_until = 0.0
        self.filter_x = OneEuroFilter()
        self.filter_y = OneEuroFilter()
        self.app_x = 0
        self.app_y = 0
        self.app_w = 1130
        self.app_h = 820
        self.calibration_window = None
        self.calibration_canvas = None
        self.gaze_window = None
        self.gaze_canvas = None
        self.gaze_candidate = None
        self.gaze_candidate_since = 0.0
        self.hit_history = deque()   # (time, button index or None) while the eyes were open
        self.blink_target = None     # button gazed at when the current blink started
        self.clicked_hit = None      # button just clicked; look away before it can re-select
        self.mode = "mouse"  # Camera starts OFF until the user opts in.
        self.pending_door_action = None
        self.door_dialog = None
        self.room_hits = {}
        self.device_states = {
            "lights": False, "tv": False, "speaker": False,
            "thermostat": 20, "fan": False, "door_lock": True,
        }
        self.flash_device = None
        self.flash_timer = None
        self.unity_port = int(os.environ.get("UNITY_UDP_PORT", "0") or "0")
        self.events_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "unity_events.jsonl")
        self.voice = VoiceCommandListener()   # voice control starts OFF until the user opts in
        self.voice_on = False
        self._voice_detail = ""

        header = tk.Frame(root, bg=self.BG)
        header.pack(fill="x", padx=24, pady=(16, 8))
        tk.Label(header, text="Look to Control", bg=self.BG, fg=self.NAVY,
                 font=("Arial", 25, "bold")).pack(side="left")
        self.tracking_label = tk.Label(header, text="Camera Off  |  Mouse Mode",
                 bg=self.BG, fg="#53677d", font=("Arial", 12, "bold"))
        self.tracking_label.pack(side="right")

        main = tk.Frame(root, bg=self.BG)
        main.pack(fill="both", expand=True, padx=24, pady=4)
        left = tk.Frame(main, bg=self.BG)
        left.pack(side="left", fill="both", expand=True, padx=(0, 15))
        right = tk.Frame(main, bg=self.BG)
        right.pack(side="right", fill="both", expand=True)

        tk.Label(left, text="Smart-home devices", bg=self.BG, fg=self.NAVY,
                 font=("Arial", 15, "bold")).pack(anchor="w", pady=(0, 8))
        grid = tk.Frame(left, bg=self.BG)
        grid.pack(fill="x")
        self.option_buttons = []
        for i, (device_id, _label) in enumerate(self.DEVICES):
            b = tk.Button(grid, font=("Arial", 15, "bold"), width=18, height=3,
                          wraplength=170, relief="solid", bd=1,
                          command=lambda n=i: self.select_option(n, source="mouse"))
            b.grid(row=i // 2, column=i % 2, padx=5, pady=5, sticky="nsew")
            self.option_buttons.append(b)
        grid.grid_columnconfigure(0, weight=1)
        grid.grid_columnconfigure(1, weight=1)

        self.feedback = tk.StringVar(value="No device selected\nChoose a device, then confirm the action.")
        tk.Label(left, textvariable=self.feedback, font=("Arial", 13),
                 bg="#e7edf5", fg=self.NAVY, relief="flat", height=3,
                 justify="center", wraplength=440).pack(fill="x", padx=5, pady=(10, 7))
        self.confirm_button = tk.Button(left, text="Confirm selected action", state="disabled",
                                       font=("Arial", 15, "bold"), bg="#c7d9ee",
                                       command=lambda: self.confirm_selected("mouse"))
        self.confirm_button.pack(fill="x", padx=5, pady=(0, 8), ipady=12)

        tk.Label(right, text="Virtual living room — Unity view", bg=self.BG,
                 fg=self.NAVY, font=("Arial", 15, "bold")).pack(anchor="w", pady=(0, 8))
        self.room_canvas = tk.Canvas(right, width=445, height=332, bg="#fff4d9",
                                     highlightthickness=1, highlightbackground="#d8c8a9")
        self.room_canvas.pack(anchor="w", pady=(0, 8))
        self.room_caption = tk.Label(right, text=self.CAPTION_2D,
                 bg=self.BG, fg="#53677d", font=("Arial", 10), wraplength=440,
                 height=4, justify="left", anchor="nw")
        self.room_caption.pack(anchor="w", fill="x")
        # Live Unity picture: placed over the 2D plan only while frames are arriving.
        self.unity_label = tk.Label(right, bg="black", bd=0)

        preview_row = tk.Frame(right, bg=self.BG)
        preview_row.pack(fill="x", pady=(12, 0))
        camera_holder = tk.Frame(preview_row, width=260, height=165, bg="#243547")
        camera_holder.pack(side="left", anchor="nw")
        camera_holder.pack_propagate(False)
        self.video_label = tk.Label(camera_holder, bg="#243547",
                                    text="Camera preview off", fg="white", font=("Arial", 12))
        self.video_label.pack(fill="both", expand=True)
        self.status = tk.StringVar(value="Camera is off. Mouse mode is ready.")
        tk.Label(preview_row, textvariable=self.status, bg=self.BG, fg="#52657a",
                 wraplength=175, justify="left", font=("Arial", 10)).pack(side="left", padx=10)

        controls = tk.Frame(root, bg=self.BG)
        controls.pack(fill="x", padx=24, pady=(5, 14))
        self.tracking_button = tk.Button(controls, text="Start Eye Tracking", font=("Arial", 11),
                                         command=self.toggle_tracking)
        self.tracking_button.pack(side="left", padx=5)
        self.calibrate_button = tk.Button(controls, text="Calibrate gaze", font=("Arial", 11),
                                          state="disabled", command=self.start_calibration)
        self.calibrate_button.pack(side="left", padx=5)
        tk.Button(controls, text="Mouse Mode", font=("Arial", 11),
                  command=self.enable_mouse_mode).pack(side="left", padx=5)
        self.voice_button = tk.Button(controls, text="Voice On", font=("Arial", 11),
                                      command=self.toggle_voice)
        self.voice_button.pack(side="left", padx=5)
        tk.Label(controls, text="Gaze selects · deliberate blink confirms · door requires extra click",
                 bg=self.BG, fg="#52657a", font=("Arial", 10)).pack(side="right")
        self.refresh_cards()

        self.unity_visible = False
        self.unity_seq = 0
        self._caption_text = None
        self.unity_client = (UnityFrameClient(UNITY_VIEW_HOST, UNITY_VIEW_PORT, UNITY_VIEW_SIZE)
                             if UNITY_VIEW_PORT > 0 else None)
        if self.unity_client is not None:
            self.update_unity_view()

        self.root.bind("<Button-1>", self.learn_from_click, add="+")
        self.render_marker()  # 60 Hz marker drawing, independent of the camera/inference rate
        self.poll_voice()     # collects spoken commands (does nothing while voice is off)

    CAPTION_2D = "Room layout: click a device to select it. This is a 2D reference for Unity."
    CAPTION_LIVE = "Live view from Unity. Use the device buttons (or gaze + blink) to control it."

    def set_room_caption(self, text):
        if text != self._caption_text:
            self._caption_text = text
            self.room_caption.configure(text=text)

    def update_unity_view(self):
        """Show Unity's frames while they arrive; otherwise show the 2D plan and say why."""
        try:
            frame, seq, age = self.unity_client.get(self.unity_seq)
            live = age is not None and age < 2.0
            if live and not self.unity_visible:
                self.unity_label.place(in_=self.room_canvas, x=0, y=0, relwidth=1, relheight=1)
                self.unity_label.lift()  # make sure it sits above the 2D plan
                self.unity_visible = True
            elif not live and self.unity_visible:
                self.unity_label.place_forget()
                self.unity_visible = False
            if frame is not None:
                photo = ImageTk.PhotoImage(Image.fromarray(frame))
                self.unity_label.configure(image=photo)
                self.unity_label.image = photo  # keep a reference or Tk drops it
                self.unity_seq = seq
            if live:
                self.set_room_caption(self.CAPTION_LIVE)
            else:
                _, detail = self.unity_client.status()
                self.set_room_caption(f"{self.CAPTION_2D}\nUnity view: {detail}")
        except Exception:
            import traceback
            traceback.print_exc()
        self.root.after(33, self.update_unity_view)

    def state_text(self, device_id):
        val = self.device_states[device_id]
        if device_id == "door_lock":
            return "Locked" if val else "Unlocked"
        if device_id == "thermostat":
            return f"{val}°C"
        return "On" if val else "Off"

    def set_status(self, msg):
        if self.status.get() != msg:
            self.status.set(msg)

    def refresh_cards(self):
        for i, (device_id, name) in enumerate(self.DEVICES):
            active = (i == self.selected_index)
            success = self.flash_device == device_id
            bg = self.GREEN if success else self.BLUE if active else "#ffffff"
            if device_id == "door_lock" and active and not success:
                bg = "#ffcecb"
            self.option_buttons[i].configure(
                text=f"{name}\n{self.state_text(device_id)}" + ("  · Selected" if active else ""),
                bg=bg, fg=self.NAVY, activebackground=bg,
                highlightbackground="#4d90d9" if active else "#d8e0e8",
            )
        self.confirm_button.configure(state="normal" if self.selected_index is not None else "disabled")
        self.draw_room()

    def draw_room(self):
        # Matches Yuxing's FigJam top-down room plan: window+TV at top,
        # speaker upper-left, ceiling lights centre, fan right,
        # thermostat left wall, sofa below, door lock bottom-right.
        c = self.room_canvas
        c.delete("all")
        c.create_rectangle(8, 8, 435, 322, fill="#fff2d6", outline="#917f6d", width=3)
        c.create_rectangle(168, 8, 295, 18, fill="#a5e5e5", outline="#4f99a5")
        c.create_text(231, 29, text="WINDOW", fill="#346473", font=("Arial", 9, "bold"))
        c.create_rectangle(161, 41, 301, 65, fill="#344856", outline="#28343c")
        c.create_text(231, 53, text="TV", fill="white", font=("Arial", 11, "bold"))
        c.create_rectangle(90, 233, 294, 286, fill="#aeb5bd", outline="#667581", width=2)
        c.create_text(191, 260, text="SOFA", fill="#283643", font=("Arial", 13, "bold"))
        c.create_line(349, 322, 349, 263, fill="#a68150", width=4)
        c.create_arc(289, 261, 411, 383, start=90, extent=90,
                     outline="#aa946c", style="arc", dash=(4, 4), width=2)
        self.room_hits = {
            "tv": (161, 41, 301, 65),
            "speaker": (31, 74, 124, 112),
            "lights": (172, 125, 284, 174),
            "fan": (324, 122, 412, 169),
            "thermostat": (16, 171, 120, 209),
            "door_lock": (307, 271, 432, 315),
        }
        for device_id, (x1, y1, x2, y2) in self.room_hits.items():
            if device_id == "tv":
                continue
            chosen = (self.selected_index is not None and
                      self.DEVICES[self.selected_index][0] == device_id)
            fill = "#ffc4c4" if chosen and device_id == "door_lock" else "#b9dfff" if chosen else (
                   "#ffe08f" if device_id == "lights" else "#d8e7ed")
            c.create_rectangle(x1, y1, x2, y2, fill=fill, outline="#708c99", width=2)
            c.create_text((x1+x2)//2, (y1+y2)//2, text=dict(self.DEVICES)[device_id],
                          fill=self.NAVY, font=("Arial", 10, "bold"))
        c.tag_bind("all", "<Button-1>", self.room_click)

    def room_click(self, event):
        for device_id, (x1, y1, x2, y2) in self.room_hits.items():
            if x1 <= event.x <= x2 and y1 <= event.y <= y2:
                i = next(i for i, (did, _) in enumerate(self.DEVICES) if did == device_id)
                self.select_option(i, source="mouse")
                break

    def select_option(self, index, source="mouse"):
        if self.door_dialog is not None:
            return
        self.selected_index = index
        device_id, name = self.DEVICES[index]
        self.flash_device = None
        action = self.next_action_label(device_id)
        self.feedback.set(f"{name} selected\nBlink or press Confirm to {action.lower()}.")
        self.refresh_cards()

    def next_action_label(self, device_id):
        if device_id == "door_lock":
            return "Unlock" if self.device_states[device_id] else "Lock"
        if device_id == "thermostat":
            return "Set temperature to 22°C" if self.device_states[device_id] == 20 else "Set temperature to 20°C"
        return "Turn off" if self.device_states[device_id] else "Turn on"

    def option_clicked(self, index):
        # Original Seif callback is preserved for compatibility with blink detection.
        # For safety, selecting a device and activating it are separate operations.
        self.select_option(index)

    def confirm_selected(self, source="mouse"):
        if self.selected_index is None or self.door_dialog is not None:
            return
        device_id, name = self.DEVICES[self.selected_index]
        if device_id == "door_lock":
            self.request_door_confirmation(source)
            return
        if device_id == "thermostat":
            self.device_states[device_id] = 22 if self.device_states[device_id] == 20 else 20
            action = "set_temperature"
        else:
            self.device_states[device_id] = not self.device_states[device_id]
            action = "turn_on" if self.device_states[device_id] else "turn_off"
        self.emit_unity_event(device_id, action, source)
        self.complete_action(device_id, f"{name}: {self.state_text(device_id)}\nAction completed successfully")

    def complete_action(self, device_id, message):
        self.selected_index = None  # Prevent an extra blink from reversing an action.
        self.flash_device = device_id
        self.feedback.set(message)
        self.refresh_cards()
        if self.flash_timer is not None:
            self.root.after_cancel(self.flash_timer)
        self.flash_timer = self.root.after(2200, self.clear_success)

    def clear_success(self):
        self.flash_timer = None
        self.flash_device = None
        self.refresh_cards()

    def request_door_confirmation(self, source):
        # Gaze or blink alone MUST NOT unlock the door.
        self.pending_door_action = "unlock" if self.device_states["door_lock"] else "lock"
        self.door_dialog = tk.Toplevel(self.root)
        dlg = self.door_dialog
        dlg.title("Door Lock — Safety Confirmation")
        dlg.configure(bg="#fff5f1")
        dlg.transient(self.root)
        dlg.grab_set()
        dlg.geometry("430x230")
        dlg.protocol("WM_DELETE_WINDOW", self.cancel_door_action)
        tk.Label(dlg, text=f"{self.pending_door_action.title()} the door?",
                 bg="#fff5f1", fg="#9d302c", font=("Arial", 19, "bold")).pack(pady=(26, 10))
        tk.Label(dlg, text="Extra safety step: use the mouse to choose below.\n"
                 "Looking or blinking again will not unlock the door.",
                 bg="#fff5f1", fg="#334456", font=("Arial", 11), justify="center").pack(pady=5)
        buttons = tk.Frame(dlg, bg="#fff5f1")
        buttons.pack(pady=12)
        tk.Button(buttons, text="Cancel", font=("Arial", 12), width=12,
                  command=self.cancel_door_action).pack(side="left", padx=8)
        tk.Button(buttons, text=f"Confirm {self.pending_door_action}",
                  bg="#ffc4bd", font=("Arial", 12, "bold"), width=15,
                  command=self.confirm_door_action).pack(side="left", padx=8)
        self.feedback.set("Door Lock selected\nExtra confirmation is required")

    def close_door_dialog(self):
        if self.door_dialog is not None:
            self.door_dialog.grab_release()
            self.door_dialog.destroy()
            self.door_dialog = None
        self.pending_door_action = None

    def cancel_door_action(self):
        self.close_door_dialog()
        self.selected_index = None
        self.feedback.set("Unlock cancelled — Door remains locked" if self.device_states["door_lock"]
                          else "Lock cancelled — Door remains unlocked")
        self.refresh_cards()

    def confirm_door_action(self):
        action = self.pending_door_action
        self.close_door_dialog()
        self.device_states["door_lock"] = (action == "lock")
        self.emit_unity_event("door_lock", action, "mouse_safety_confirmation")
        self.complete_action("door_lock", f"Door Lock: {self.state_text('door_lock')}\nAction completed successfully")

    def emit_unity_event(self, device_id, action, source):
        """Unity-ready control events. No face images or gaze coordinates are logged.

        Unity is NOT automatically integrated. Seif must map device IDs and either
        read unity_events.jsonl or listen on 127.0.0.1:UNITY_UDP_PORT.
        """
        event = {
            "event": "device_action", "device_id": device_id,
            "action": action, "state": self.state_text(device_id),
            "source": source, "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }
        try:
            with open(self.events_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(event, ensure_ascii=False) + "\n")
        except OSError as exc:
            self.set_status(f"Could not write Unity event log: {exc}")
        if self.unity_port:
            try:
                with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
                    sock.sendto(json.dumps(event).encode("utf-8"), ("127.0.0.1", self.unity_port))
            except OSError as exc:
                self.set_status(f"Unity UDP send failed: {exc}")

    def toggle_voice(self):
        if self.voice_on:
            self.voice.stop()
            self.voice_on = False
            self.voice_button.configure(text="Voice On")
            self.set_status("Voice control off.")
        else:
            self.voice.start()
            self.voice_on = True
            self._voice_detail = ""
            self.voice_button.configure(text="Voice Off")
            self.set_status("Voice control starting... say e.g. 'turn on the lights', then 'confirm'.")

    def poll_voice(self):
        """Runs ~10x/s on the Tk thread: shows voice status and carries out finished commands."""
        try:
            if self.voice_on:
                state, detail = self.voice.status()
                if state == "error":
                    self.voice.stop()
                    self.voice_on = False
                    self.voice_button.configure(text="Voice On")
                    self.set_status(f"Voice error: {detail}")
                    messagebox.showwarning("Voice control unavailable", detail)
                else:
                    for device_id, action, text in self.voice.poll():
                        self.handle_voice_command(device_id, action, text)
                    if detail != self._voice_detail:
                        self._voice_detail = detail
                        self.set_status(f"Voice: {detail}")
        except Exception:
            import traceback
            traceback.print_exc()
        self.root.after(100, self.poll_voice)

    def handle_voice_command(self, device_id, action, text):
        """Same steps as the mouse: say a device to select it, then act or say 'confirm'."""
        if self.door_dialog is not None:
            return  # the door safety dialog is mouse-only, voice can never unlock the door
        if action == "cancel":
            self.selected_index = None
            self.feedback.set("Selection cancelled")
            self.refresh_cards()
            return
        if action == "confirm":
            if self.selected_index is None:
                self.feedback.set("Nothing to confirm\nSay a device name first, e.g. 'lights'.")
            else:
                self.confirm_selected("voice")
            return
        index = next((i for i, (did, _) in enumerate(self.DEVICES) if did == device_id), None)
        if index is None:
            return
        self.select_option(index, source="voice")
        if action == "select":
            return
        name = self.DEVICES[index][1]
        state = self.device_states[device_id]
        if device_id == "door_lock":
            wanted = {"lock": True, "unlock": False}.get(action)
            if wanted is None:
                return
            already = (state == wanted)
        elif device_id == "thermostat":
            wanted = {"turn_on": 22, "turn_off": 20}.get(action)
            already = wanted is not None and state == wanted
        else:
            wanted = {"turn_on": True, "turn_off": False}.get(action)
            already = wanted is not None and bool(state) == wanted
            if action in ("lock", "unlock"):
                return
        if already:
            self.feedback.set(f"{name} is already {self.state_text(device_id)}")
            return
        self.confirm_selected("voice")  # the door still opens its mouse-only safety dialog

    def toggle_tracking(self):
        if self.running:
            self.enable_mouse_mode()
        else:
            self.start_app()

    def enable_mouse_mode(self):
        self.set_confirm_hover(False)
        self.running = False
        self.mode = "mouse"
        self.closed_since = None
        self.hit_history.clear()
        self.blink_target = None
        self.clicked_hit = None
        self.reset_gaze_filters()
        self.stop_capture()
        self.marker_target = None
        self.hide_gaze_marker()
        if self.calibrating:
            self.cancel_calibration()
        self.tracking_label.configure(text="Camera Off  |  Mouse Mode")
        self.tracking_button.configure(text="Start Eye Tracking")
        self.calibrate_button.configure(state="disabled")
        self.video_label.configure(image="", text="Camera preview off")
        self.video_label.image = None
        self.set_status("Camera off. Use the mouse to select and confirm devices.")

    def layout(self):
        """Window geometry and button rectangles, cached.

        Asking Tk for these every frame (update_idletasks + many winfo calls) was a big
        part of the lag. They are refreshed when the window changes, and once a second.
        """
        now = time.perf_counter()
        if self.geom_dirty or self.geom is None or now - self.geom_time > 1.0:
            self.root.update_idletasks()
            self.geom = (self.root.winfo_rootx(), self.root.winfo_rooty(),
                         max(1, self.root.winfo_width()), max(1, self.root.winfo_height()))
            self.button_rects = [(b.winfo_rootx(), b.winfo_rooty(),
                                  b.winfo_rootx() + b.winfo_width(),
                                  b.winfo_rooty() + b.winfo_height())
                                 for b in self.option_buttons]
            self.canvas_origin = (self.room_canvas.winfo_rootx(), self.room_canvas.winfo_rooty())
            cx, cy = self.confirm_button.winfo_rootx(), self.confirm_button.winfo_rooty()
            m = CONFIRM_HIT_MARGIN
            self.confirm_rect = (cx - m, cy - m, cx + self.confirm_button.winfo_width() + m,
                                 cy + self.confirm_button.winfo_height() + m)
            self.geom_dirty = False
            self.geom_time = now
        return self.geom

    def find_gaze_hit(self, gaze):
        """Index of the device button/room item the gaze point is over, or None."""
        gx, gy, gw, gh = self.layout()
        abs_x = gx + gaze[0] * gw
        abs_y = gy + gaze[1] * gh
        for i, (x1, y1, x2, y2) in enumerate(self.button_rects):
            if x1 <= abs_x <= x2 and y1 <= abs_y <= y2:
                return i
        if self.confirm_rect is not None:
            x1, y1, x2, y2 = self.confirm_rect
            if x1 <= abs_x <= x2 and y1 <= abs_y <= y2:
                return CONFIRM_HIT
        if self.unity_visible:
            return None  # the 2D room items are covered by the Unity picture
        cx = abs_x - self.canvas_origin[0]
        cy = abs_y - self.canvas_origin[1]
        for i, (device_id, _) in enumerate(self.DEVICES):
            x1, y1, x2, y2 = self.room_hits[device_id]
            if x1 <= cx <= x2 and y1 <= cy <= y2:
                return i
        return None

    def record_gaze_hit(self, hit, now):
        self.hit_history.append((now, hit))
        while self.hit_history and now - self.hit_history[0][0] > HIT_HISTORY_SECONDS:
            self.hit_history.popleft()

    def pick_blink_target(self, closure_start):
        """The button that held the gaze for the moments before the eyes started closing.

        Uses a short window ending GAZE_LOOKBACK_SECONDS before the closure (the first closing
        frames are distorted) and requires one button to hold most of it, so a stray frame on a
        neighbouring button doesn't decide the click. None = not clearly on any button.
        """
        end = closure_start - GAZE_LOOKBACK_SECONDS
        window = [hit for t, hit in self.hit_history if end - BLINK_TARGET_STABLE_SECONDS <= t <= end]
        if not window:
            return None
        best = max(set(window), key=window.count)
        if best is None or window.count(best) / len(window) < BLINK_TARGET_MIN_FRACTION:
            return None
        return best

    def set_confirm_hover(self, on):
        """Light up the Confirm button while the gaze is on it, so you can see a blink will press it."""
        on = bool(on) and self.selected_index is not None
        if on != self.confirm_hover:
            self.confirm_hover = on
            self.confirm_button.configure(bg=CONFIRM_BG_HOVER if on else CONFIRM_BG,
                                          relief="sunken" if on else "raised")

    def confirm_from_blink(self):
        if self.selected_index is None:
            self.feedback.set("Nothing to confirm\nLook at a device until it is highlighted, then blink on Confirm.")
        else:
            self.confirm_selected("blink")
        self.clicked_hit = CONFIRM_HIT  # stay quiet here until the user looks away

    def click_option(self, index, source):
        """Select a device and activate it in one step (what a blink 'click' does)."""
        self.select_option(index, source=source)
        self.confirm_selected(source)
        # Stay quiet on this button until the user looks away, otherwise the dwell
        # logic re-selects it immediately and wipes the green success flash.
        self.clicked_hit = index

    def update_gaze_selection(self, gaze):
        if gaze is None or self.mode != "gaze" or self.door_dialog is not None:
            self.gaze_candidate = None
            self.set_confirm_hover(False)
            return
        if self.closed_since is not None:
            return  # eyes are closed: the gaze estimate is garbage, don't let it move the selection
        hit = self.find_gaze_hit(gaze)
        now = time.perf_counter()
        self.record_gaze_hit(hit, now)
        self.set_confirm_hover(hit == CONFIRM_HIT)

        if hit is not None and hit == self.clicked_hit:
            self.gaze_candidate = None
            return
        self.clicked_hit = None

        if hit != self.gaze_candidate:
            self.gaze_candidate = hit
            self.gaze_candidate_since = now
        elif (hit is not None and hit != CONFIRM_HIT and now - self.gaze_candidate_since > 0.7
              and hit != self.selected_index):
            self.select_option(hit, source="gaze")  # dwell = highlight/preview only

    def start_app(self):
        try:
            self.set_status("Loading face tracking model...")
            self.root.update_idletasks()
            if self.landmarker is None:
                self.initialize_landmarker()
            self.cap = self.open_camera()
            self.grabber = LatestFrameGrabber(self.cap)
            self.worker = DetectionWorker(self.grabber, self.landmarker)
            self.frame_seq = 0
            self.last_frame_time = time.perf_counter()
            self.running = True
            self.mode = "gaze"
            self.tracking_label.configure(text="Camera On  |  Gaze Mode")
            self.tracking_button.configure(text="Pause Tracking / Camera Off")
            self.calibrate_button.configure(state="normal")
            self.set_status("Camera ready. Select 'Calibrate gaze' to start eye tracking.")
            self.update_frame()
        except Exception as exc:
            self.enable_mouse_mode()
            self.set_status(f"Camera unavailable: {exc}. Mouse Mode still works.")
            messagebox.showwarning("Camera unavailable", f"{exc}\n\nYou can still use Mouse Mode.")

    def open_camera(self):
        """Open the webcam asking for MJPEG at 30 fps.

        Many webcams only deliver 30 fps at HD with MJPEG; their uncompressed default is often
        5-10 fps at that size, which shows up as a laggy marker. On Windows DirectShow is also
        faster to start and honours these settings more reliably than the default backend.
        """
        def attempt(backend):
            cap = cv2.VideoCapture(CAMERA_INDEX, backend) if backend is not None else cv2.VideoCapture(CAMERA_INDEX)
            if not cap.isOpened():
                cap.release()
                return None
            try:
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))  # set before the size
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
                cap.set(cv2.CAP_PROP_FPS, CAMERA_FPS)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # low latency (ignored by some backends)
            except Exception:
                pass
            ok, _ = cap.read()  # make sure frames really arrive with these settings
            if not ok:
                cap.release()
                return None
            return cap

        cap = attempt(cv2.CAP_DSHOW) if sys.platform.startswith("win") else None
        if cap is None:
            cap = attempt(None)
        if cap is None:
            raise RuntimeError("Could not open webcam. Check camera permissions and that no other app is using it.")
        print(f"[Camera] {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}, "
              f"driver reports {cap.get(cv2.CAP_PROP_FPS):.0f} fps. The measured rate shows in the top bar.", flush=True)
        return cap

    def initialize_landmarker(self):
        opts = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=ensure_model()),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_faces=1,
            output_face_blendshapes=True,
        )
        self.landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(opts)

    extract_features = staticmethod(extract_gaze_features)

    def start_calibration(self):
        if not self.running:
            return
        self.root.update_idletasks()
        self.app_x = self.root.winfo_rootx()
        self.app_y = self.root.winfo_rooty()
        self.app_w = max(400, self.root.winfo_width())
        self.app_h = max(300, self.root.winfo_height())
        self.calibrating = True
        self.calibration_index = 0
        self.calibration_phase_start = time.perf_counter()
        self.calibration_samples = []
        self.calibration_features = []
        self.calibration_targets = []
        self.gaze_model = None
        self.calibration_quality = ""
        self.reset_gaze_filters()
        self.hide_gaze_marker()

        # Display calibration targets across the application window.
        self.calibration_window = tk.Toplevel(self.root)
        self.calibration_window.configure(bg="#101010")
        self.calibration_window.overrideredirect(True)
        self.calibration_window.attributes("-topmost", True)
        self.calibration_window.geometry(
            f"{self.app_w}x{self.app_h}+{self.app_x}+{self.app_y}"
        )
        self.calibration_canvas = tk.Canvas(
            self.calibration_window, bg="#101010", highlightthickness=0, cursor="none"
        )
        self.calibration_canvas.pack(fill=tk.BOTH, expand=True)
        self.calibration_window.bind("<Escape>", self.cancel_calibration)
        self.draw_calibration_target()
        self.set_status("Application-window calibration started. Follow the targets inside this window. Press Esc to cancel.")

    def draw_calibration_target(self):
        if self.calibration_canvas is None:
            return
        canvas = self.calibration_canvas
        canvas.delete("all")
        nx, ny = TARGETS[self.calibration_index]
        x, y = int(nx * self.app_w), int(ny * self.app_h)
        self.cal_xy = (x, y)
        canvas.create_text(self.app_w // 2, 38,
            text=f"CALIBRATION - Point {self.calibration_index + 1}/{len(TARGETS)}",
            fill="white", font=("Arial", 18, "bold"))
        canvas.create_text(self.app_w // 2, 72,
            text="Keep your head still and relaxed - move only your eyes. Try not to blink.",
            fill="#cccccc", font=("Arial", 13))
        canvas.create_oval(x-22, y-22, x+22, y+22,
            fill="#ffff00", outline="white", width=3)
        canvas.create_oval(x-5, y-5, x+5, y+5, fill="#111111", outline="#111111")
        canvas.create_text(self.app_w // 2, self.app_h - 34,
            text="Follow the yellow target - the green ring fills while it is being measured - Esc cancels",
            fill="#aaaaaa", font=("Arial", 11))

    def update_calibration_progress(self, elapsed, count):
        c = self.calibration_canvas
        if c is None or self.cal_xy is None:
            return
        x, y = self.cal_xy
        c.delete("progress")
        if elapsed < SETTLE_SECONDS:  # grey ring: eyes are still travelling to the target
            c.create_oval(x-34, y-34, x+34, y+34, outline="#666666", width=3, tags="progress")
        else:                          # green ring fills with CLEAN frames collected
            frac = min(1.0, count / SAMPLE_TARGET_FRAMES)
            if frac > 0:
                c.create_arc(x-34, y-34, x+34, y+34, start=90, extent=-359.9 * frac,
                             style="arc", outline="#00ff88", width=5, tags="progress")
        note = self.frame_note
        text = f"Clean frames {count}/{SAMPLE_TARGET_FRAMES}" + (f"   -   {note}" if note else "")
        c.create_text(self.app_w // 2, self.app_h - 62, text=text,
                      fill="#ff9966" if note else "#88ddaa", font=("Arial", 12), tags="progress")

    def cancel_calibration(self, _event=None):
        self.calibrating = False
        if self.calibration_window is not None:
            self.calibration_window.destroy()
            self.calibration_window = None
            self.calibration_canvas = None
        self.set_status("Calibration cancelled.")

    def show_gaze_marker(self, x, y):
        # A separate topmost, click-through-looking ring in full-screen coordinates.
        # It is hollow (the centre is transparent) so you can still see what you look at.
        size = MARKER_SIZE
        if self.gaze_window is None:
            self.gaze_window = tk.Toplevel(self.root)
            self.gaze_window.overrideredirect(True)
            self.gaze_window.attributes("-topmost", True)
            transparent = "#ff00ff"
            try:
                if sys.platform == "darwin":
                    self.gaze_window.attributes("-transparent", True)
                    transparent = "systemTransparent"
                else:
                    self.gaze_window.attributes("-transparentcolor", "#ff00ff")
            except tk.TclError:
                pass
            self.gaze_window.configure(bg=transparent)
            self.gaze_canvas = tk.Canvas(self.gaze_window, width=size, height=size,
                                         bg=transparent, highlightthickness=0)
            self.gaze_canvas.pack()
            c, mid, r = self.gaze_canvas, size / 2, size / 2 - 11
            # dark halo + bright cyan ring + thin white inner edge: readable on any background
            c.create_oval(mid-r, mid-r, mid+r, mid+r, outline="#0b1f2a", width=10)
            c.create_oval(mid-r, mid-r, mid+r, mid+r, outline="#00e5ff", width=6)
            c.create_oval(mid-r+4, mid-r+4, mid+r-4, mid+r-4, outline="white", width=1)
            self.gaze_window.lift()

        gx, gy, gw, gh = self.layout()  # follows the app if it is moved or resized
        px = gx + max(0, min(gw - size, int(x * gw) - size // 2))
        py = gy + max(0, min(gh - size, int(y * gh) - size // 2))
        if (px, py) != self.marker_pos:  # skip redundant window moves
            self.gaze_window.geometry(f"{size}x{size}+{px}+{py}")
            self.marker_pos = (px, py)
        self.render_count += 1
        if self.render_count % 120 == 0:
            self.gaze_window.lift()

    def render_marker(self):
        """Redraw the ring ~60x/s, easing toward the newest estimate (the camera only gives ~30)."""
        try:
            now = time.perf_counter()
            target = self.marker_target
            if target is None or not self.running or self.calibrating:
                if self.marker_disp is not None:
                    self.marker_disp = None
                    self.hide_gaze_marker()
            else:
                if self.marker_disp is None:
                    self.marker_disp = [target[0], target[1]]
                else:
                    a = 1.0 - math.exp(-max(now - self.marker_time, 1e-3) / MARKER_SMOOTHING_SECONDS)
                    self.marker_disp[0] += (target[0] - self.marker_disp[0]) * a
                    self.marker_disp[1] += (target[1] - self.marker_disp[1]) * a
                self.show_gaze_marker(self.marker_disp[0], self.marker_disp[1])
            self.marker_time = now
        except Exception:
            import traceback
            traceback.print_exc()
        self.root.after(16, self.render_marker)

    def learn_from_click(self, event):
        """A mouse click is a free calibration sample: the user was (almost always) looking at it."""
        if (not IMPLICIT_CORRECTION or self.gaze_model is None or self.calibrating
                or self.mode != "gaze" or self.last_gaze is None or self.frozen_gaze is not None):
            return
        if time.perf_counter() - self.last_gaze_time > 0.5:  # the estimate must be fresh
            return
        gx, gy, gw, gh = self.layout()
        cx, cy = (event.x_root - gx) / gw, (event.y_root - gy) / gh
        if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0):
            return
        ex, ey = cx - self.last_gaze[0], cy - self.last_gaze[1]
        if math.hypot(ex, ey) > CORRECTION_GATE:  # looking elsewhere: don't learn from this click
            return
        self.gaze_offset[0] = max(-CORRECTION_MAX, min(CORRECTION_MAX, self.gaze_offset[0] + CORRECTION_RATE * ex))
        self.gaze_offset[1] = max(-CORRECTION_MAX, min(CORRECTION_MAX, self.gaze_offset[1] + CORRECTION_RATE * ey))
        self.correction_count += 1

    def hide_gaze_marker(self):
        if self.gaze_window is not None:
            self.gaze_window.destroy()
            self.gaze_window = None
            self.gaze_canvas = None
            self.marker_pos = None

    def advance_calibration(self, features, now):
        if not self.calibrating:
            return
        elapsed = now - self.calibration_phase_start
        # `features` is None on blink / half-closed / no-face frames, so those are never sampled.
        if elapsed >= SETTLE_SECONDS and features is not None:
            self.calibration_samples.append(features)
        count = len(self.calibration_samples)
        self.update_calibration_progress(elapsed, count)

        done = count >= SAMPLE_TARGET_FRAMES and elapsed >= SETTLE_SECONDS + SAMPLE_MIN_SECONDS
        timed_out = elapsed >= SETTLE_SECONDS + SAMPLE_TIMEOUT_SECONDS
        if not (done or timed_out):
            return

        if count < MIN_POINT_SAMPLES:
            self.calibration_samples = []
            self.calibration_phase_start = now
            reason = self.frame_note or "looking at the target with eyes open"
            self.set_status(f"Point not captured ({count} clean frames). Problem: {reason}. Trying again.")
            return

        samples = reject_outliers(np.stack(self.calibration_samples))
        self.calibration_features.append(samples)
        self.calibration_targets.append(np.array(TARGETS[self.calibration_index]))
        self.calibration_index += 1
        self.calibration_samples = []
        self.calibration_phase_start = now

        if self.calibration_index < len(TARGETS):
            self.draw_calibration_target()
            self.set_status(f"Calibration point {self.calibration_index + 1}/{len(TARGETS)}: look at the next target.")
            return

        model = GazeModel()
        model.fit(self.calibration_features, self.calibration_targets, self.app_w, self.app_h)
        self.gaze_model = model
        self.reset_gaze_filters()
        self.calibrating = False
        if self.calibration_window is not None:
            self.calibration_window.destroy()
            self.calibration_window = None
            self.calibration_canvas = None

        frac = model.loo_error_px / math.hypot(self.app_w, self.app_h)
        label = "good" if frac < 0.06 else "fair" if frac < 0.12 else "poor - press Calibrate gaze again"
        self.calibration_quality = f"estimated error ~{model.loo_error_px:.0f}px ({label})"
        print("Calibration per-point error (px):",
              [round(e) for e in model.point_errors], f"ridge alpha={model.alpha}")
        self.set_status(f"Calibration complete: {self.calibration_quality}.")

    def reset_gaze_filters(self):
        self.filter_x.reset()
        self.filter_y.reset()
        self.raw_buffer.clear()
        self.gaze_history.clear()
        self.blink_history.clear()
        self.frozen_gaze = None
        self.hold_until = 0.0
        self.last_gaze = None
        self.gaze_offset = [0.0, 0.0]
        self.correction_count = 0

    @staticmethod
    def blink_score(result):
        if not result.face_blendshapes:
            return 0.0
        sc = {c.category_name: c.score for c in result.face_blendshapes[0]}
        return (sc.get("eyeBlinkLeft", 0.0) + sc.get("eyeBlinkRight", 0.0)) / 2.0

    def eyes_open_state(self, blink):
        """False while the eyelids are closing, closed, or a blink is starting. `blink` is 0..1."""
        recent_min = min(self.blink_history) if self.blink_history else blink
        self.blink_history.append(blink)
        self.blink_baseline.append(blink)
        # Some people (glasses, narrow eyes, squinting at a bright screen) rest above the fixed
        # limit; follow their resting level so their eyes are never treated as permanently closed.
        baseline = float(np.percentile(self.blink_baseline, 20))
        limit = min(0.70, max(EYE_OPEN_MAX, baseline + 0.25))
        rising = blink - recent_min > BLINK_RISE
        if blink >= limit or rising:
            self.frame_note = f"eyes look closed/squinting (blink score {blink:.2f}) - open them wider"
            return False
        return True

    def gaze_before(self, t):
        older = [g for ts, g in self.gaze_history if ts <= t]
        if older:
            return older[-1]
        return self.gaze_history[0][1] if self.gaze_history else None

    def predict_gaze(self, features, eyes_open, now=None):
        if self.gaze_model is None:
            return None
        if now is None:
            now = time.perf_counter()

        # Blink: iris landmarks are unreliable while the eyelids move, so FREEZE the marker
        # at where it was just before the blink instead of letting it fly around.
        if not eyes_open:
            if self.frozen_gaze is None:
                self.frozen_gaze = self.gaze_before(now - FREEZE_LOOKBACK_SECONDS)
            self.hold_until = now + REOPEN_HOLD_SECONDS
            return self.frozen_gaze
        if self.frozen_gaze is not None:
            if now < self.hold_until:
                return self.frozen_gaze
            # Resume smoothly from the held position (no jump).
            self.raw_buffer.clear()
            self.filter_x.reset(self.frozen_gaze[0], now)
            self.filter_y.reset(self.frozen_gaze[1], now)
            self.frozen_gaze = None
        if features is None:
            return None

        x, y = self.gaze_model.predict_raw(features)
        x, y = x + self.gaze_offset[0], y + self.gaze_offset[1]  # learned from mouse clicks
        self.raw_buffer.append((x, y))
        mx, my = np.median(np.array(self.raw_buffer), axis=0)  # kills single-frame spikes
        x = float(np.clip(self.filter_x(float(mx), now), 0.01, 0.99))
        y = float(np.clip(self.filter_y(float(my), now), 0.01, 0.99))
        self.last_gaze = (x, y)
        self.last_gaze_time = now
        self.gaze_history.append((now, self.last_gaze))
        while self.gaze_history and now - self.gaze_history[0][0] > 1.0:
            self.gaze_history.popleft()
        return self.last_gaze

    def note_blink(self, text):
        """Say what happened to a blink (status bar + terminal) so a 'missed' blink is explained."""
        self.blink_note = text
        self.blink_note_until = time.perf_counter() + 4.0
        print(f"[Blink] {text}", flush=True)

    def process_blink(self, result):
        if not result.face_landmarks or not result.face_blendshapes:
            if self.closed_since is not None:
                self.note_blink("the face was lost while your eyes were closed, so the blink was not counted "
                                "(more light on your face usually helps)")
            self.closed_since = None
            return
        scores = {c.category_name: c.score for c in result.face_blendshapes[0]}
        both_closed = (scores.get("eyeBlinkLeft", 0.0) > BLINK_THRESHOLD and
                       scores.get("eyeBlinkRight", 0.0) > BLINK_THRESHOLD)
        now_ms = time.perf_counter() * 1000
        if both_closed:
            if self.closed_since is None:
                self.closed_since = now_ms
                # Remember what was being looked at BEFORE the eyes closed.
                self.blink_target = self.pick_blink_target(now_ms / 1000)
            return
        if self.closed_since is None:
            return

        duration = now_ms - self.closed_since
        self.closed_since = None
        target, self.blink_target = self.blink_target, None
        secs = duration / 1000.0
        if duration < MIN_BLINK_DURATION_MS:
            if duration >= 300:  # ordinary blinks are shorter than this; only explain near-misses
                self.note_blink(f"{secs:.2f} s is too short - hold the blink for {MIN_BLINK_DURATION_MS/1000:.1f}-{MAX_BLINK_DURATION_MS/1000:.1f} s")
            return
        if duration > MAX_BLINK_DURATION_MS:
            self.note_blink(f"{secs:.2f} s is too long - keep it under {MAX_BLINK_DURATION_MS/1000:.1f} s")
            return
        if now_ms - self.last_blink_time <= CLICK_COOLDOWN_MS:
            self.note_blink(f"{secs:.2f} s ignored: too soon after the previous click")
            return
        self.last_blink_time = now_ms
        if self.mode != "gaze" or self.door_dialog is not None:
            return

        # Blink acts on the button you were steadily looking at; if the gaze wasn't clearly on
        # any button, fall back to the device that is already highlighted.
        index = target if target is not None else self.selected_index
        if index == CONFIRM_HIT:
            self.note_blink(f"{secs:.2f} s -> pressed Confirm" if self.selected_index is not None
                            else f"{secs:.2f} s -> Confirm, but no device is highlighted")
            self.confirm_from_blink()
        elif index is not None:
            self.note_blink(f"{secs:.2f} s -> clicked {self.DEVICES[index][1]}")
            self.click_option(index, "blink")
        else:
            self.note_blink(f"{secs:.2f} s counted, but you were not looking at a button and no device is highlighted")

    def update_frame(self):
        # A single bad frame or exception must never stop the tracking loop (this used to
        # freeze calibration on the current dot).
        try:
            self.process_frame()
        except Exception as exc:
            import traceback
            traceback.print_exc()
            self.set_status(f"Tracking error: {exc} (details in the terminal)")
        if self.running and self.worker is not None:
            self.root.after(4, self.update_frame)  # newest-frame grabber paces the real rate

    def process_frame(self):
        """Collect the newest finished detection (inference runs on the DetectionWorker thread)."""
        if not self.running or self.worker is None:
            return
        item, self.frame_seq = self.worker.get(self.frame_seq)
        if item is None:  # nothing new yet
            if self.worker.error:
                self.set_status(f"Face tracking error: {self.worker.error}")
            elif time.perf_counter() - self.last_frame_time > 3.0:
                self.set_status("Unable to read from webcam")
            return
        raw_frame, result, now = item
        self.last_frame_time = time.perf_counter()

        # measured processing rate, shown in the top bar (a low number = slow camera or PC)
        self.fps_count += 1
        if self.last_frame_time - self.fps_time >= 1.0:
            fps = self.fps_count / (self.last_frame_time - self.fps_time)
            self.fps_count, self.fps_time = 0, self.last_frame_time
            self.tracking_label.configure(text=f"Camera On  |  Gaze Mode  |  {fps:.0f} fps")

        scores = ({c.category_name: c.score for c in result.face_blendshapes[0]}
                  if result.face_blendshapes else {})
        self.frame_note = ""
        eyes_open = self.eyes_open_state((scores.get("eyeBlinkLeft", 0.0) + scores.get("eyeBlinkRight", 0.0)) / 2.0)
        features = self.extract_features(result.face_landmarks[0], scores) if result.face_landmarks else None
        if not result.face_landmarks:
            self.frame_note = "no face detected - move into the camera view"
        elif features is None:
            self.frame_note = "eyes not clearly visible - face the camera"
        self.advance_calibration(features if eyes_open else None, now)
        gaze = self.predict_gaze(features, eyes_open, now) if not self.calibrating else None
        if self.mode == "gaze":
            self.update_gaze_selection(gaze)
            self.process_blink(result)

        self.frame_count += 1
        show_hint = False
        if self.calibrating:
            self.marker_target = None          # the render loop hides the ring
        elif gaze is not None:
            self.marker_target = gaze          # the render loop eases the ring toward it
        elif result.face_landmarks and self.gaze_model is None:
            show_hint = True

        if not result.face_landmarks:
            self.set_status("No face detected - move into the camera view.")
        elif self.calibrating:
            self.set_status(f"Application calibration point {self.calibration_index+1}/{len(TARGETS)}. Keep looking at the yellow target.")
        elif self.gaze_model is None:
            self.set_status("Face detected. Click 'Calibrate gaze' to calibrate across this application window.")
        elif gaze is not None:
            adjusted = f" (fine-tuned by {self.correction_count} clicks)" if self.correction_count else ""
            last = f"   Last blink: {self.blink_note}" if time.perf_counter() < self.blink_note_until else ""
            self.set_status("Gaze tracking active - " + self.calibration_quality + adjusted + ". Blink for 0.5-1s to click." + last)

        # Compact preview (not recorded). Refreshed every 3rd frame: converting and drawing an
        # image every frame costs time the gaze marker needs.
        if self.mode == "gaze" and self.frame_count % 3 == 0:
            small = cv2.resize(cv2.flip(raw_frame, 1), (260, 165), interpolation=cv2.INTER_AREA)
            if show_hint:
                cv2.putText(small, "Click Calibrate gaze", (8, 22), cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, (0, 255, 255), 1, cv2.LINE_AA)
            photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB)))
            self.video_label.configure(image=photo, text="")
            self.video_label.image = photo

    def stop_capture(self):
        # Order matters: the worker uses the grabber and the landmarker, the grabber uses the camera.
        if self.worker is not None:
            self.worker.stop()
            self.worker = None
        if self.grabber is not None:
            self.grabber.stop()
            self.grabber = None
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def close_resources(self):
        self.running = False
        if self.door_dialog is not None:
            self.close_door_dialog()
        if self.calibration_window is not None:
            self.calibration_window.destroy()
            self.calibration_window = None
            self.calibration_canvas = None
        self.marker_target = None
        self.hide_gaze_marker()
        self.stop_capture()
        if self.landmarker is not None:
            self.landmarker.close()
            self.landmarker = None

    def close(self):
        if self.unity_client is not None:
            self.unity_client.stop()
        self.voice.stop()
        self.close_resources()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = BlinkDetectionApp(root)
    root.mainloop()
