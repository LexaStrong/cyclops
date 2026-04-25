# AntiGravity 🖐️

**Control your mouse entirely with hand gestures — no hardware required.**

AntiGravity uses your webcam and Google's MediaPipe Hands to track 21 hand landmarks in real time, translating specific hand shapes and movements into every standard mouse operation plus system-level gestures for desktop navigation.

> Built by **LexaStrong** · Python 3.9+ · Windows / macOS / Linux

---

## Table of Contents

- [Features](#features)
- [Requirements](#requirements)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Gesture Reference](#gesture-reference)
- [Architecture](#architecture)
- [Configuration](#configuration)
- [Platform Notes](#platform-notes)
- [Troubleshooting](#troubleshooting)
- [Extending AntiGravity](#extending-antigravity)
- [Project Structure](#project-structure)
- [Credits & Licence](#credits--licence)

---

## Features

- **Full mouse control** — move, click, double-click, right-click, drag, scroll
- **System gestures** — switch desktops, open Task View / Mission Control, maximise and minimise windows
- **Pause / resume toggle** with an open palm — no keyboard needed
- **Smart dead-zone + smoothing filter** — eliminates cursor jitter without adding noticeable lag
- **Gesture hold gate** — prevents accidental one-frame triggers
- **Cross-platform** — Windows, macOS, and Linux supported
- **Live HUD overlay** — shows active gesture name and real-time FPS

---

## Requirements

### Python

Python **3.9 or higher** is required. Python 3.10 or 3.11 is recommended.

### Dependencies

| Package | Version | Purpose |
|---|---|---|
| `opencv-python` | ≥ 4.8 | Camera capture and frame rendering |
| `mediapipe` | ≥ 0.10 | 21-point hand landmark detection |
| `pynput` | ≥ 1.7 | OS-level mouse and keyboard control |
| `numpy` | ≥ 1.24 | Coordinate maths and smoothing buffer |

### Hardware

- Any USB or built-in webcam
- **Resolution:** 640×480 (recommended) — higher resolution wastes CPU with no meaningful accuracy gain for hand tracking
- **Frame rate:** 30 FPS target — below ~20 FPS causes noticeable cursor lag
- **Lighting:** a well-lit room facing your hand makes the biggest difference; poor light causes MediaPipe jitter that no filter can fully correct

> **ASUS VivoBook X512D note:** your built-in webcam is detected as camera index `0`. The script sets 640×480 explicitly — no manual camera configuration needed.

---

## Installation

```bash
# 1. Clone the repository
git clone https://github.com/lexastrong/antigravity.git
cd antigravity

# 2. Install dependencies
pip install opencv-python mediapipe pynput numpy
```

---

## Quick Start

```bash
python gesture_mouse.py
```

A webcam window opens with a live HUD showing the detected gesture and FPS. Hold your hand in front of the camera to begin.

- **Open palm** → pause or resume the controller at any time
- **Press `Q`** or close the window to quit

---

## Gesture Reference

All gestures are detected using the geometry of 21 hand landmarks. A gesture must be held for at least **4 consecutive frames** before triggering, preventing accidental activation. System-level gestures require **10 frames** (~333 ms at 30 FPS).

### Mouse Control

| Gesture | Hand Trigger | Action |
|---|---|---|
| **Move** | Index finger up, others curled | Moves the cursor |
| **Left Click** | Index + thumb pinch | Single left click |
| **Double Click** | Quick index + thumb pinch × 2 | Double left click |
| **Right Click** | Middle finger + thumb pinch | Opens context menu |
| **Drag** | Closed fist + move hand | Holds left button and moves |
| **Scroll** | Index + middle up, move vertically | Scrolls page up or down |

### System Gestures

| Gesture | Hand Trigger | Action | Shortcut fired |
|---|---|---|---|
| **Switch Desktop** | Three fingers up, hand left or right of centre | Next / previous desktop | Win: `Ctrl+Win+Arrow` · Mac: `Ctrl+Arrow` · Linux: `Ctrl+Alt+Arrow` |
| **All Windows** | Four fingers spread (no thumb) | Task View / Mission Control | Win: `Win+Tab` · Mac: `Ctrl+Up` · Linux: `Super+Tab` |
| **Maximise** | Closed fist + thumb pointing up | Maximises focused window | Win: `Win+Up` · Mac: `Ctrl+Cmd+F` · Linux: `Super+Up` |
| **Minimise** | Closed fist + thumb pointing down | Minimises focused window | Win: `Win+Down` · Mac: `Cmd+M` · Linux: `Super+Down` |

### Controller

| Gesture | Hand Trigger | Action |
|---|---|---|
| **Pause / Resume** | Open palm (all 5 fingers extended) | Toggles controller on/off |

> **Switch Desktop direction:** finger pointing left of screen centre = switch right; pointing right = switch left. This feels natural — as if you are pushing the desktop sideways.

---

## Architecture

### Pipeline

Each video frame flows through five sequential stages:

```
Camera → MediaPipe → Smoothing → Gesture Classifier → Action Dispatcher
  640×480   21 landmarks   Moving avg     Rule-based         pynput
  30 FPS    normalised     (10 frames)    geometry           mouse/keyboard
```

### Smoothing Filter

Raw landmark coordinates jitter by 2–5 pixels per frame even with a stationary hand. AntiGravity maintains a `deque` of the last 10 x-positions and 10 y-positions and takes the mean before mapping to screen coordinates. This gives smooth cursor movement with only ~80 ms of latency at 30 FPS — imperceptible in normal use.

### Dead Zone

A **5-pixel dead zone** prevents micro-movements from causing constant cursor drift when your hand is stationary. The cursor only updates if the smoothed position differs from the current mouse position by more than 5 pixels on either axis.

### Gesture Hold Gate

One-shot gestures (click, right-click) must be seen for **4 consecutive frames** before firing. System-level gestures require **10 frames** to prevent accidental window management.

### Double-Click Detection

A double click fires when two pinch gestures occur within **350 ms** of each other, tracked via `last_click_time`.

### Coordinate Mapping

MediaPipe returns normalised `[0.0, 1.0]` coordinates. These are mapped to screen pixels with the x-axis mirrored so gesture direction matches cursor direction naturally:

```python
screen_x = (1.0 - landmark_x) * SCREEN_WIDTH
screen_y = landmark_y * SCREEN_HEIGHT
```

---

## Configuration

All tuneable parameters are declared as constants at the top of `gesture_mouse.py`:

```python
CAM_WIDTH          = 640     # Camera capture width
CAM_HEIGHT         = 480     # Camera capture height
CAM_FPS            = 30      # Target frame rate

SMOOTH_BUFFER      = 10      # Moving-average window (frames) — increase for smoother, decrease for snappier
DEAD_ZONE          = 5       # Min pixel delta before cursor moves
PINCH_THRESH       = 0.045   # Max normalised distance for pinch detection
DCLICK_INTERVAL    = 0.35    # Max seconds between clicks for double-click
GESTURE_HOLD_FRAMES= 4       # Frames a gesture must hold before triggering
```

**Tuning tips:**

- `SMOOTH_BUFFER 8–12` is the recommended range. Go higher if your cursor still feels jittery; go lower if it feels sluggish.
- `PINCH_THRESH` — increase if clicks are hard to trigger; decrease if they fire accidentally.
- `DCLICK_INTERVAL` — increase if your double-click isn't registering; decrease if single clicks accidentally double-click.

---

## Platform Notes

### Windows

- All gestures work out of the box — no additional permissions required
- If pynput raises an access error on first run, try running the terminal as Administrator once

### macOS

- **Accessibility permission required:** System Settings → Privacy & Security → Accessibility → add Terminal (or your Python environment)
- **Camera permission** will be requested on first run — click Allow
- Maximise uses `Ctrl+Cmd+F` (fullscreen toggle) — standard macOS behaviour

### Linux

- Supported desktop environments: GNOME, KDE, XFCE, and most others
- Desktop switch fires `Ctrl+Alt+Arrow` — remap in your DE settings if this conflicts with existing shortcuts
- May need additional packages: `pip install pynput python3-xlib`
- **Wayland:** pynput has limited support under Wayland — use an **X11 session** for full functionality

---

## Troubleshooting

### Camera not detected

```python
# Try index 1 or 2 if index 0 doesn't work
cap = cv2.VideoCapture(1)
```

Also check that no other application (Teams, Zoom, OBS) is currently using the webcam.

### Cursor jitter

- Increase `SMOOTH_BUFFER` to 14–16
- Improve lighting — point a lamp toward your hand
- Reduce background movement in the camera's field of view

### Gestures not recognised

- Keep your hand 30–60 cm from the camera
- Ensure the hand is fully visible and well-lit
- Reduce `min_detection_confidence` to `0.65` in the `Hands()` initialiser if detection is intermittent

### High CPU usage

```python
# In the Hands() initialiser, change:
model_complexity=0    # 0 = lite model, much faster, slightly less accurate
```

Or reduce camera resolution:

```python
CAM_WIDTH  = 320
CAM_HEIGHT = 240
CAM_FPS    = 20
```

### System gestures not working

- **Windows:** run the script from an elevated terminal
- **macOS:** confirm Accessibility permission is granted (see Platform Notes)
- **Linux Wayland:** switch to an X11 session

---

## Extending AntiGravity

### Adding a new gesture

All gesture logic lives in `classify_gesture()`. To add a new gesture:

1. Define the hand shape using `extended_fingers()` and `dist()` helpers
2. Return a unique string label, e.g. `"pinky_salute"`
3. Handle the label in `handle_gesture()` with your action code
4. Add a display label to `GESTURE_LABELS` for the HUD

Example — detecting a "rock on" (index + pinky up, middle + ring curled):

```python
def classify_gesture(landmarks):
    idx, mid, rng, pnk = extended_fingers(landmarks)
    ...
    if idx and not mid and not rng and pnk:
        return "rock_on"
    ...
```

```python
def handle_gesture(gesture, landmarks):
    ...
    elif gesture == "rock_on":
        if gesture_confirmed("rock_on"):
            if "rock_on" not in _oneshot_fired:
                # your action here
                _oneshot_fired.add("rock_on")
```

### Upgrading to ML classification

The current classifier is rule-based and works well for the built-in gesture set. For arbitrary custom gestures, replace `classify_gesture()` with an `sklearn` SVM or a tiny TensorFlow model trained on raw landmark coordinates. The 21 landmarks × 3 dimensions = **63 features per frame** make a compact, fast input for any classifier.

### Two-hand support

MediaPipe supports up to two hands simultaneously. Expand the loop over `results.multi_hand_landmarks` and assign different roles — for example, left hand for system gestures and right hand for cursor control.

---

## Project Structure

```
antigravity/
├── gesture_mouse.py    # Main entry point — run this
├── README.md           # This file
└── README.docx         # Formatted Word version
```

---

## Credits & Licence

Built by **LexaStrong** as an open-source personal project.

- [MediaPipe Hands](https://developers.google.com/mediapipe/solutions/vision/hand_landmarker) — Google LLC, Apache 2.0
- [OpenCV](https://opencv.org/) — OpenCV Foundation, Apache 2.0
- [pynput](https://github.com/moses-palmer/pynput) — Moses Palmér, LGPL-3.0

This project is released under the **MIT Licence** — free to use, modify, and distribute with attribution.
# cyclops
