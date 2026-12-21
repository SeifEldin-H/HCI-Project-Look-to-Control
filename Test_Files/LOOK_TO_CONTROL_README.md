# Look to Control — Python UI prototype

**Design:** Yuxing's FigJam interface and 2D living-room floor plan.  
**Starting code:** Seif's `Test Files (AI gen)/blink_detection.py`.

This is a **separate working-copy file**, `look_to_control_ui.py`. It does not replace the original `blink_detection.py`.

## What the UI includes

- Six devices in the same **2-column × 3-row** arrangement as the FigJam design: Lights, TV, Speaker, Thermostat, Fan, Door Lock.
- Status labels, **blue selection**, **green success feedback**, and a dedicated **door safety confirmation** popup with a cancel option.
- A **2D room layout** matching the FigJam top-down diagram: window and TV at top; speaker upper-left; lights near center; fan right; thermostat left wall; sofa lower center; entrance/door lock lower-right. The layout can also be clicked to select a device.
- Mouse alternative, camera on/off status, start/pause camera control, calibrated gaze-position marker and blink recognition from the existing Python code.
- A deliberately simple local **Unity event interface**. It is not yet a Unity connection.

## Running on macOS, Linux or an Ubuntu lab laptop

Place `look_to_control_ui.py` in the same folder as `face_landmarker.task` (optional: otherwise the model is downloaded on first camera start). In a terminal opened in that folder:

```bash
python3 -m venv test_venv
source test_venv/bin/activate
pip install opencv-python mediapipe pillow numpy vosk sounddevice
python3 look_to_control_ui.py
```

Windows uses `test_venv\Scripts\activate` instead of `source ...`.

**First test (no camera needed):** click **Lights**, then **Confirm selected action**. Lights should turn green briefly and the status should read `On`. Click **Door Lock**, then **Confirm selected action** to open the special safety prompt; click **Cancel** to verify the door remains locked.

**Eye tracking:** click **Start Eye Tracking**, allow camera access, then **Calibrate gaze**. Look at the **nine** points. A steady gaze inside a device card or its room-map rectangle for about **0.7 seconds** selects it. A deliberate blink (both eyes, roughly **500–1200 ms**) attempts to confirm it. Eye tracking remains experimental and its accuracy has *not* been validated. **Pause Tracking / Camera Off** releases the webcam and returns to Mouse Mode.

**Door safety:** gaze plus blink can only open the door confirmation window. Unlocking requires a **separate mouse click on `Confirm unlock`**. This is a conservative prototype safety rule and not an implemented voice confirmation. Seif and the team can decide the final safe hands-free confirmation method later.

**Thermostat:** currently a small simulated toggle between 20°C and 22°C, not a fully implemented temperature control.

## For Seif — Unity integration handoff

The Python app simulates device changes and writes only *action events* to `unity_events.jsonl` in its working directory. Video, face landmarks, and gaze coordinates are **not** saved in this log. Each successful action becomes one line of JSON, for example:

```json
{"event":"device_action","device_id":"lights","action":"turn_on","state":"On","source":"mouse","timestamp_utc":"2026-11-27T16:00:00+00:00"}
```

Stable `device_id` names to map to Unity GameObjects:

| Device | `device_id` | Possible `action` values |
|---|---|---|
| Lights | `lights` | `turn_on`, `turn_off` |
| TV | `tv` | `turn_on`, `turn_off` |
| Speaker | `speaker` | `turn_on`, `turn_off` |
| Thermostat | `thermostat` | `set_temperature` (`state`: `20°C` or `22°C`) |
| Fan | `fan` | `turn_on`, `turn_off` |
| Door Lock | `door_lock` | `unlock`, `lock` |

**Optional local UDP events:** set the `UNITY_UDP_PORT` environment variable when starting Python, e.g.:

```bash
UNITY_UDP_PORT=9000 python3 look_to_control_ui.py
```

With that setting, a successful action also transmits the same JSON as a UDP datagram to **127.0.0.1:5005**. Unity must have its **own listener** and map those events to room objects/animations; **no Unity receiver is included here**, and no end-to-end Unity integration is claimed. Without `UNITY_UDP_PORT`, the app does not open a Unity socket. The JSONL log is sufficient to inspect emitted messages even without Unity running. The UDP event format is a proposed interface, so coordinate port, field names, object IDs, and transport choice with Seif before integration.

## Known limitations and testing status

- Python syntax has been checked and the interface's **mouse flows**, cancellation safety, thermostat state changes, event log format, and UI gaze-hit geometry have been exercised in a headless graphical environment.
- **Real webcam, MediaPipe calibration, gaze accuracy, blink recognition, and Unity end-to-end behavior have not been tested** in this environment. Validate these on the actual lab/Mac hardware with Seif before merging.
- The 2D floor plan is **not a Unity scene or 3D model**, but a design/reference map for the Unity implementation.
- Python's Tkinter display can vary slightly across macOS/Linux; use the provided screenshot as a preview, not a claim of pixel-perfect rendering on every machine.
- Keep the original `blink_detection.py` unchanged until the updated file has been reviewed and tested. Use a separate branch or pull request for team review.
- Unity not integrated with app so must clone repository from https://github.com/SeifEldin-H/Look-To-Control and download Unity to run and see how testing activates the devices.
