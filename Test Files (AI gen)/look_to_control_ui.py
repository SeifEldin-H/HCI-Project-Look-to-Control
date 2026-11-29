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
import json
import socket
from datetime import datetime, timezone
import time
import urllib.request
import tkinter as tk
from tkinter import messagebox

import cv2
import mediapipe as mp
import numpy as np
from PIL import Image, ImageTk

BLINK_THRESHOLD = 0.65
MIN_BLINK_DURATION_MS = 500
MAX_BLINK_DURATION_MS = 1200
CLICK_COOLDOWN_MS = 900
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "face_landmarker.task")
PREVIEW_W, PREVIEW_H = 640, 480
TARGETS = [(x, y) for y in (0.08, 0.50, 0.92) for x in (0.08, 0.50, 0.92)]
SETTLE_SECONDS = 1.0
SAMPLE_SECONDS = 1.8


def ensure_model():
    if not os.path.exists(MODEL_PATH):
        print("Downloading MediaPipe face model...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    return MODEL_PATH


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
        self.gaze_model_x = None
        self.gaze_model_y = None
        self.last_gaze = None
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
                                       font=("Arial", 12, "bold"), bg="#c7d9ee",
                                       command=lambda: self.confirm_selected("mouse"))
        self.confirm_button.pack(fill="x", padx=5, pady=(0, 8))

        tk.Label(right, text="Virtual living room — top-down view", bg=self.BG,
                 fg=self.NAVY, font=("Arial", 15, "bold")).pack(anchor="w", pady=(0, 8))
        self.room_canvas = tk.Canvas(right, width=445, height=332, bg="#fff4d9",
                                     highlightthickness=1, highlightbackground="#d8c8a9")
        self.room_canvas.pack(anchor="w", pady=(0, 8))
        tk.Label(right, text="Room layout: click a device to select it. This is a 2D reference for Unity.",
                 bg=self.BG, fg="#53677d", font=("Arial", 10), wraplength=440).pack(anchor="w")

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
        tk.Label(controls, text="Gaze selects · deliberate blink confirms · door requires extra click",
                 bg=self.BG, fg="#52657a", font=("Arial", 10)).pack(side="right")
        self.refresh_cards()

    def state_text(self, device_id):
        val = self.device_states[device_id]
        if device_id == "door_lock":
            return "Locked" if val else "Unlocked"
        if device_id == "thermostat":
            return f"{val}°C"
        return "On" if val else "Off"

    def set_status(self, msg):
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

    def toggle_tracking(self):
        if self.running:
            self.enable_mouse_mode()
        else:
            self.start_app()

    def enable_mouse_mode(self):
        self.running = False
        self.mode = "mouse"
        self.closed_since = None
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.hide_gaze_marker()
        if self.calibrating:
            self.cancel_calibration()
        self.tracking_label.configure(text="Camera Off  |  Mouse Mode")
        self.tracking_button.configure(text="Start Eye Tracking")
        self.calibrate_button.configure(state="disabled")
        self.video_label.configure(image="", text="Camera preview off")
        self.video_label.image = None
        self.set_status("Camera off. Use the mouse to select and confirm devices.")

    def update_gaze_selection(self, gaze):
        if gaze is None or self.mode != "gaze" or self.door_dialog is not None:
            self.gaze_candidate = None
            return
        self.root.update_idletasks()
        abs_x = self.root.winfo_rootx() + gaze[0] * self.root.winfo_width()
        abs_y = self.root.winfo_rooty() + gaze[1] * self.root.winfo_height()
        hit = None
        for i, b in enumerate(self.option_buttons):
            if (b.winfo_rootx() <= abs_x <= b.winfo_rootx() + b.winfo_width() and
                    b.winfo_rooty() <= abs_y <= b.winfo_rooty() + b.winfo_height()):
                hit = i
                break
        if hit is None:
            cx = abs_x - self.room_canvas.winfo_rootx()
            cy = abs_y - self.room_canvas.winfo_rooty()
            for i, (device_id, _) in enumerate(self.DEVICES):
                x1, y1, x2, y2 = self.room_hits[device_id]
                if x1 <= cx <= x2 and y1 <= cy <= y2:
                    hit = i
                    break
        now = time.perf_counter()
        if hit != self.gaze_candidate:
            self.gaze_candidate = hit
            self.gaze_candidate_since = now
        elif hit is not None and now - self.gaze_candidate_since > 0.7 and hit != self.selected_index:
            self.select_option(hit, source="gaze")

    def start_app(self):
        try:
            self.set_status("Loading face tracking model...")
            self.root.update_idletasks()
            if self.landmarker is None:
                self.initialize_landmarker()
            self.cap = cv2.VideoCapture(0)
            if not self.cap.isOpened():
                raise RuntimeError("Could not open webcam. Check camera permissions.")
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

    def initialize_landmarker(self):
        opts = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=ensure_model()),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_faces=1,
            output_face_blendshapes=True,
        )
        self.landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(opts)

    @staticmethod
    def extract_features(landmarks):
        """Four iris positions normalized to each eye's width and height."""
        if len(landmarks) < 478:
            return None
        li, ri = landmarks[468], landmarks[473]
        # Use min/max x corners so both eyes share the same image direction.
        l_outer, l_inner = landmarks[33], landmarks[133]
        r_inner, r_outer = landmarks[362], landmarks[263]
        l_top, l_bottom = landmarks[159], landmarks[145]
        r_top, r_bottom = landmarks[386], landmarks[374]
        lmin, lmax = min(l_outer.x, l_inner.x), max(l_outer.x, l_inner.x)
        rmin, rmax = min(r_outer.x, r_inner.x), max(r_outer.x, r_inner.x)
        lden, rden = l_bottom.y - l_top.y, r_bottom.y - r_top.y
        if min(lmax-lmin, rmax-rmin, abs(lden), abs(rden)) < 1e-4:
            return None
        return np.array([
            (li.x-lmin)/(lmax-lmin),
            (ri.x-rmin)/(rmax-rmin),
            (li.y-l_top.y)/lden,
            (ri.y-r_top.y)/rden,
        ], dtype=np.float64)

    @staticmethod
    def design_row(features):
        # Affine model: four eye features -> screen x/y.
        return np.array([1.0, *features], dtype=np.float64)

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
        self.gaze_model_x = None
        self.gaze_model_y = None
        self.last_gaze = None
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
        canvas.create_text(self.app_w // 2, 38,
            text=f"APPLICATION WINDOW CALIBRATION - Point {self.calibration_index + 1}/{len(TARGETS)}",
            fill="white", font=("Arial", 18, "bold"))
        canvas.create_text(self.app_w // 2, 72,
            text="Look at the yellow target inside this application window",
            fill="#cccccc", font=("Arial", 13))
        canvas.create_oval(x-22, y-22, x+22, y+22,
            fill="#ffff00", outline="white", width=3)
        canvas.create_oval(x-5, y-5, x+5, y+5, fill="#111111", outline="#111111")
        canvas.create_text(self.app_w // 2, self.app_h - 34,
            text="Targets cover this application window - press Esc to cancel",
            fill="#aaaaaa", font=("Arial", 11))

    def cancel_calibration(self, _event=None):
        self.calibrating = False
        if self.calibration_window is not None:
            self.calibration_window.destroy()
            self.calibration_window = None
            self.calibration_canvas = None
        self.set_status("Calibration cancelled.")

    def show_gaze_marker(self, x, y):
        # A separate topmost marker positioned in full-screen coordinates.
        if self.gaze_window is None:
            self.gaze_window = tk.Toplevel(self.root)
            self.gaze_window.overrideredirect(True)
            self.gaze_window.attributes("-topmost", True)
            self.gaze_window.attributes("-alpha", 0.88)
            self.gaze_window.configure(bg="#ff00ff")
            try:
                self.gaze_window.attributes("-transparentcolor", "#ff00ff")
            except tk.TclError:
                pass
            self.gaze_canvas = tk.Canvas(self.gaze_window, width=30, height=30,
                bg="#ff00ff", highlightthickness=0)
            self.gaze_canvas.pack()
            self.gaze_canvas.create_oval(4, 4, 26, 26,
                fill="#00ffff", outline="white", width=2)
        # Follow the app if the user moves or resizes its window.
        self.root.update_idletasks()
        app_x = self.root.winfo_rootx()
        app_y = self.root.winfo_rooty()
        app_w = max(1, self.root.winfo_width())
        app_h = max(1, self.root.winfo_height())
        px = app_x + max(0, min(app_w - 30, int(x * app_w) - 15))
        py = app_y + max(0, min(app_h - 30, int(y * app_h) - 15))
        self.gaze_window.geometry(f"30x30+{px}+{py}")
        self.gaze_window.lift()

    def hide_gaze_marker(self):
        if self.gaze_window is not None:
            self.gaze_window.destroy()
            self.gaze_window = None
            self.gaze_canvas = None

    def advance_calibration(self, features, now):
        if not self.calibrating:
            return
        elapsed = now - self.calibration_phase_start
        if elapsed >= SETTLE_SECONDS:
            if features is not None:
                self.calibration_samples.append(features)
        if elapsed >= SETTLE_SECONDS + SAMPLE_SECONDS:
            if len(self.calibration_samples) < 8:
                self.calibration_samples = []
                self.calibration_phase_start = now
                self.set_status("Couldn't see your irises clearly. Keep your face in view and look at the target.")
                return
            average = np.mean(np.stack(self.calibration_samples), axis=0)
            self.calibration_features.append(self.design_row(average))
            self.calibration_targets.append(np.array(TARGETS[self.calibration_index]))
            self.calibration_index += 1
            self.calibration_samples = []
            self.calibration_phase_start = now
            if self.calibration_index >= len(TARGETS):
                X = np.stack(self.calibration_features)
                Y = np.stack(self.calibration_targets)
                # Least-squares linear mapping, fitted separately for x and y.
                self.gaze_model_x = np.linalg.lstsq(X, Y[:, 0], rcond=None)[0]
                self.gaze_model_y = np.linalg.lstsq(X, Y[:, 1], rcond=None)[0]
                self.calibrating = False
                if self.calibration_window is not None:
                    self.calibration_window.destroy()
                    self.calibration_window = None
                    self.calibration_canvas = None
                self.set_status("Application-window calibration complete! The gaze marker is active inside this window.")
            else:
                self.draw_calibration_target()
                self.set_status(f"Screen calibration point {self.calibration_index + 1}/{len(TARGETS)}: look at the next target.")

    def predict_gaze(self, features):
        if features is None or self.gaze_model_x is None:
            return None
        row = self.design_row(features)
        x = float(row @ self.gaze_model_x)
        y = float(row @ self.gaze_model_y)
        # Keep the marker within the application and damp frame-to-frame jitter.
        x = float(np.clip(x, 0.01, 0.99))
        y = float(np.clip(y, 0.01, 0.99))
        if self.last_gaze is not None:
            alpha = 0.28
            x = alpha*x + (1-alpha)*self.last_gaze[0]
            y = alpha*y + (1-alpha)*self.last_gaze[1]
        self.last_gaze = (x, y)
        return self.last_gaze

    def process_blink(self, result):
        if not result.face_landmarks:
            self.closed_since = None
            return
        if not result.face_blendshapes:
            self.closed_since = None
            return
        scores = {c.category_name: c.score for c in result.face_blendshapes[0]}
        both_closed = (scores.get("eyeBlinkLeft", 0.0) > BLINK_THRESHOLD and
                       scores.get("eyeBlinkRight", 0.0) > BLINK_THRESHOLD)
        now_ms = time.perf_counter() * 1000
        if both_closed:
            if self.closed_since is None:
                self.closed_since = now_ms
            return
        if self.closed_since is not None:
            duration = now_ms - self.closed_since
            self.closed_since = None
            if MIN_BLINK_DURATION_MS <= duration <= MAX_BLINK_DURATION_MS and now_ms-self.last_blink_time > CLICK_COOLDOWN_MS:
                self.last_blink_time = now_ms
                if self.mode == "gaze" and self.selected_index is not None and self.door_dialog is None:
                    self.confirm_selected("blink")

    def update_frame(self):
        if not self.running or self.cap is None:
            return
        ok, raw_frame = self.cap.read()
        if not ok:
            self.set_status("Unable to read from webcam")
            self.root.after(30, self.update_frame)
            return

        # Detect on raw camera frame. The preview is mirrored only for display.
        rgb = cv2.cvtColor(raw_frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        timestamp_ms = int(time.perf_counter() * 1000)
        result = self.landmarker.detect_for_video(mp_image, timestamp_ms)

        features = self.extract_features(result.face_landmarks[0]) if result.face_landmarks else None
        now = time.perf_counter()
        self.advance_calibration(features, now)
        gaze = self.predict_gaze(features) if not self.calibrating else None
        if self.mode == "gaze":
            self.update_gaze_selection(gaze)
            self.process_blink(result)

        display = cv2.flip(raw_frame, 1)
        display = cv2.resize(display, (PREVIEW_W, PREVIEW_H))

        if gaze is not None and not self.calibrating:
            self.show_gaze_marker(*gaze)
        elif self.calibrating:
            self.hide_gaze_marker()
        elif result.face_landmarks and self.gaze_model_x is None:
            cv2.putText(display, "Click Calibrate gaze", (12, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0,255,255), 2, cv2.LINE_AA)

        if not result.face_landmarks:
            self.set_status("No face detected - move into the camera view.")
        elif self.calibrating:
            self.set_status(f"Application calibration point {self.calibration_index+1}/{len(TARGETS)}. Keep looking at the yellow target.")
        elif self.gaze_model_x is None:
            self.set_status("Face detected. Click 'Calibrate gaze' to calibrate across this application window.")
        elif gaze is not None:
            self.set_status("Calibrated gaze tracking active. The cyan marker follows your estimated gaze inside this application window.")

        # Show a compact preview without recording camera images.
        if self.mode == "gaze":
            small = cv2.resize(display, (260, 165))
            photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB)))
            self.video_label.configure(image=photo, text="")
            self.video_label.image = photo
        if self.running:
            self.root.after(35, self.update_frame)

    def close_resources(self):
        self.running = False
        if self.door_dialog is not None:
            self.close_door_dialog()
        if self.calibration_window is not None:
            self.calibration_window.destroy()
            self.calibration_window = None
            self.calibration_canvas = None
        self.hide_gaze_marker()
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        if self.landmarker is not None:
            self.landmarker.close()
            self.landmarker = None

    def close(self):
        self.close_resources()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = BlinkDetectionApp(root)
    root.mainloop()