"""
Cyclops — Gesture-Controlled Mouse
=======================================
Control your mouse entirely with hand gestures via webcam.
Author: LexaStrong
Stack: MediaPipe Hands + OpenCV + pynput

Gesture Map
-----------
Index finger up (others curled)    → Move cursor
Index + thumb pinch                → Left click
Middle + thumb pinch               → Right click
Quick double pinch (index+thumb)   → Double click
Closed fist + move                 → Drag
Two fingers up + vertical move     → Scroll
Three fingers up                   → Switch desktop (Win+Ctrl+Left/Right)
Four fingers spread (no thumb)     → Show all open windows (Task View / Mission Control)
Thumb up (fist + thumb extended)   → Maximise focused window
Thumb down (fist + thumb down)     → Minimise focused window
Open palm (all five fingers)       → PAUSE / RESUME controller
"""

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import time
import platform
from collections import deque
from pynput.mouse import Button, Controller as MouseController
from pynput.keyboard import Key, Controller as KeyboardController

# ──────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────

CAM_WIDTH   = 640
CAM_HEIGHT  = 480
CAM_FPS     = 30

# Smoothing: larger = smoother but laggier (8–15 recommended)
SMOOTH_BUFFER = 10

# Dead zone: cursor won't move unless delta > this (prevents micro-jitter)
DEAD_ZONE = 5

# Pinch distance threshold (as fraction of frame width)
PINCH_THRESH = 0.045

# Double-click max interval in seconds
DCLICK_INTERVAL = 0.35

# Gesture hold time before triggering (prevents accidental activation)
GESTURE_HOLD_FRAMES = 4

# ──────────────────────────────────────────────
# MediaPipe Tasks setup
# ──────────────────────────────────────────────

base_options = python.BaseOptions(model_asset_path='hand_landmarker.task')
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1,
    min_hand_detection_confidence=0.75,
    min_hand_presence_confidence=0.75,
    min_tracking_confidence=0.75
)
landmarker = vision.HandLandmarker.create_from_options(options)

# Legacy compatibility helper (HAND_CONNECTIONS)
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]

def draw_landmarks_manual(frame, landmarks):
    h, w = frame.shape[:2]
    # Draw connections
    for start_idx, end_idx in HAND_CONNECTIONS:
        if start_idx < len(landmarks) and end_idx < len(landmarks):
            pt1 = (int(landmarks[start_idx].x * w), int(landmarks[start_idx].y * h))
            pt2 = (int(landmarks[end_idx].x * w), int(landmarks[end_idx].y * h))
            cv2.line(frame, pt1, pt2, (200, 200, 200), 2)
    # Draw joints
    for lm in landmarks:
        cx, cy = int(lm.x * w), int(lm.y * h)
        cv2.circle(frame, (cx, cy), 5, (60, 120, 255), -1)


# ──────────────────────────────────────────────
# Controllers
# ──────────────────────────────────────────────

mouse    = MouseController()
keyboard = KeyboardController()

# ──────────────────────────────────────────────
# Screen dimensions
# ──────────────────────────────────────────────

import tkinter as tk
_root = tk.Tk()
SCREEN_W = _root.winfo_screenwidth()
SCREEN_H = _root.winfo_screenheight()
_root.destroy()

# ──────────────────────────────────────────────
# Landmark indices (MediaPipe Hands)
# ──────────────────────────────────────────────
# 0=Wrist  4=Thumb tip  8=Index tip  12=Middle tip  16=Ring tip  20=Pinky tip
# Each finger: MCP(base) PIP(mid) DIP(upper) TIP

WRIST      = 0
THUMB_TIP  = 4
THUMB_IP   = 3
INDEX_TIP  = 8
INDEX_PIP  = 6
MIDDLE_TIP = 12
MIDDLE_PIP = 10
RING_TIP   = 16
RING_PIP   = 14
PINKY_TIP  = 20
PINKY_PIP  = 18

# ──────────────────────────────────────────────
# State
# ──────────────────────────────────────────────

smooth_x = deque(maxlen=SMOOTH_BUFFER)
smooth_y = deque(maxlen=SMOOTH_BUFFER)

paused          = False
dragging        = False
last_click_time = 0.0
gesture_counts  = {}   # gesture_name -> consecutive frame count

prev_scroll_y   = None  # for scroll delta


# ──────────────────────────────────────────────
# Helper: landmark coordinates (normalised 0–1)
# ──────────────────────────────────────────────

def lm(landmarks, idx):
    """Return (x, y) normalised coords for landmark index."""
    p = landmarks[idx]
    return p.x, p.y


def dist(a, b):
    """Euclidean distance between two (x,y) points."""
    return np.sqrt((a[0]-b[0])**2 + (a[1]-b[1])**2)


# ──────────────────────────────────────────────
# Finger-state helpers
# ──────────────────────────────────────────────

def finger_up(landmarks, tip, pip):
    """True if finger is extended (tip above pip in image coords = lower y)."""
    return landmarks[tip].y < landmarks[pip].y


def thumb_up_check(landmarks):
    """True if thumb tip is clearly above thumb IP (extended upward)."""
    ty = landmarks[THUMB_TIP].y
    iy = landmarks[THUMB_IP].y
    wy = landmarks[WRIST].y
    # Thumb tip above IP joint AND wrist below both (hand not inverted)
    return ty < iy and wy > ty


def thumb_down_check(landmarks):
    """True if thumb tip is clearly below thumb IP."""
    ty = landmarks[THUMB_TIP].y
    iy = landmarks[THUMB_IP].y
    wy = landmarks[WRIST].y
    return ty > iy and wy < ty


def extended_fingers(landmarks):
    """Return list of which fingers are extended: [index, middle, ring, pinky]."""
    pairs = [
        (INDEX_TIP,  INDEX_PIP),
        (MIDDLE_TIP, MIDDLE_PIP),
        (RING_TIP,   RING_PIP),
        (PINKY_TIP,  PINKY_PIP),
    ]
    return [finger_up(landmarks, tip, pip) for tip, pip in pairs]


# ──────────────────────────────────────────────
# Gesture classifier
# ──────────────────────────────────────────────

def classify_gesture(landmarks):
    """
    Returns a string gesture label based on landmark geometry.
    Priority order matters — check most specific gestures first.
    """
    idx, mid, rng, pnk = extended_fingers(landmarks)

    index_tip_pos  = lm(landmarks, INDEX_TIP)
    thumb_tip_pos  = lm(landmarks, THUMB_TIP)
    middle_tip_pos = lm(landmarks, MIDDLE_TIP)

    pinch_index  = dist(index_tip_pos,  thumb_tip_pos)
    pinch_middle = dist(middle_tip_pos, thumb_tip_pos)

    # ── Open palm → pause/resume ──────────────────────
    if idx and mid and rng and pnk:
        return "pause_toggle"

    # ── Four fingers (no thumb spread) → Task View ───
    if idx and mid and rng and pnk:
        return "task_view"

    # ── Three fingers up → switch desktop ─────────────
    if idx and mid and rng and not pnk:
        return "switch_desktop"

    # ── Fist + thumb up → Maximise ────────────────────
    if not idx and not mid and not rng and not pnk and thumb_up_check(landmarks):
        return "maximise"

    # ── Fist + thumb down → Minimise ──────────────────
    if not idx and not mid and not rng and not pnk and thumb_down_check(landmarks):
        return "minimise"

    # ── Closed fist (no thumb) → Drag ─────────────────
    if not idx and not mid and not rng and not pnk:
        return "drag"

    # ── Two fingers up → Scroll ───────────────────────
    if idx and mid and not rng and not pnk:
        return "scroll"

    # ── Middle + thumb pinch → Right click ────────────
    if pinch_middle < PINCH_THRESH and not idx:
        return "right_click"

    # ── Index + thumb pinch → Click / Double click ────
    if pinch_index < PINCH_THRESH:
        return "click"

    # ── Index only → Move cursor ──────────────────────
    if idx and not mid and not rng and not pnk:
        return "move"

    return "none"


# ──────────────────────────────────────────────
# Gesture hold gate
# Prevents accidental one-frame triggers
# ──────────────────────────────────────────────

def gesture_confirmed(name, required=GESTURE_HOLD_FRAMES):
    """Returns True once a gesture has been seen for `required` consecutive frames."""
    gesture_counts[name] = gesture_counts.get(name, 0) + 1
    # Reset all other gestures
    for k in list(gesture_counts.keys()):
        if k != name:
            gesture_counts[k] = 0
    return gesture_counts[name] >= required


# ──────────────────────────────────────────────
# Coordinate mapping with smoothing
# ──────────────────────────────────────────────

def map_to_screen(nx, ny):
    """
    Map normalised [0,1] camera coords to screen pixels.
    Mirrors x-axis so gesture direction matches cursor direction.
    Applies moving-average smoothing.
    """
    # Mirror X (webcam image is naturally mirrored)
    mx = (1.0 - nx) * SCREEN_W
    my = ny * SCREEN_H

    smooth_x.append(mx)
    smooth_y.append(my)

    sx = int(np.mean(smooth_x))
    sy = int(np.mean(smooth_y))
    return sx, sy


def move_cursor(sx, sy):
    """Move mouse only if outside dead zone."""
    cx, cy = mouse.position
    dx = abs(sx - cx)
    dy = abs(sy - cy)
    if dx > DEAD_ZONE or dy > DEAD_ZONE:
        mouse.position = (sx, sy)


# ──────────────────────────────────────────────
# System-level gestures (keyboard shortcuts)
# ──────────────────────────────────────────────

OS = platform.system()  # "Windows", "Darwin", "Linux"


def switch_desktop(direction="right"):
    if OS == "Windows":
        with keyboard.pressed(Key.ctrl):
            with keyboard.pressed(Key.cmd):
                keyboard.press(Key.right if direction == "right" else Key.left)
                keyboard.release(Key.right if direction == "right" else Key.left)
    elif OS == "Darwin":
        with keyboard.pressed(Key.ctrl):
            keyboard.press(Key.right if direction == "right" else Key.left)
            keyboard.release(Key.right if direction == "right" else Key.left)
    else:  # Linux (most DEs)
        with keyboard.pressed(Key.ctrl):
            with keyboard.pressed(Key.alt):
                keyboard.press(Key.right if direction == "right" else Key.left)
                keyboard.release(Key.right if direction == "right" else Key.left)


def show_task_view():
    if OS == "Windows":
        with keyboard.pressed(Key.cmd):
            keyboard.press(Key.tab)
            keyboard.release(Key.tab)
    elif OS == "Darwin":
        with keyboard.pressed(Key.ctrl):
            keyboard.press(Key.up)
            keyboard.release(Key.up)
    else:
        with keyboard.pressed(Key.super):
            keyboard.press(Key.tab)
            keyboard.release(Key.tab)


def maximise_window():
    if OS == "Windows":
        with keyboard.pressed(Key.cmd):
            keyboard.press(Key.up)
            keyboard.release(Key.up)
    elif OS == "Darwin":
        # macOS: zoom via AppleScript; fallback to Ctrl+Cmd+F
        with keyboard.pressed(Key.ctrl):
            with keyboard.pressed(Key.cmd):
                keyboard.press("f")
                keyboard.release("f")
    else:
        with keyboard.pressed(Key.super):
            keyboard.press(Key.up)
            keyboard.release(Key.up)


def minimise_window():
    if OS == "Windows":
        with keyboard.pressed(Key.cmd):
            keyboard.press(Key.down)
            keyboard.release(Key.down)
    elif OS == "Darwin":
        with keyboard.pressed(Key.cmd):
            keyboard.press("m")
            keyboard.release("m")
    else:
        with keyboard.pressed(Key.super):
            keyboard.press(Key.down)
            keyboard.release(Key.down)


# ──────────────────────────────────────────────
# Gesture action dispatcher
# ──────────────────────────────────────────────

# Track which one-shot gestures have already fired this activation
_oneshot_fired = set()
_last_gesture  = None


def handle_gesture(gesture, landmarks):
    global paused, dragging, last_click_time, prev_scroll_y, _last_gesture

    index_tip = lm(landmarks, INDEX_TIP)
    sx, sy    = map_to_screen(index_tip[0], index_tip[1])

    # ── Pause/resume toggle ─────────────────────────────────
    if gesture == "pause_toggle":
        if gesture_confirmed("pause_toggle", required=8):
            if "pause_toggle" not in _oneshot_fired:
                paused = not paused
                _oneshot_fired.add("pause_toggle")
        return

    if paused:
        return

    # Reset oneshot set when gesture changes
    if gesture != _last_gesture:
        _oneshot_fired.clear()
    _last_gesture = gesture

    # ── Cursor movement ──────────────────────────────────────
    if gesture == "move":
        if dragging:
            mouse.release(Button.left)
            dragging = False
        move_cursor(sx, sy)

    # ── Left click / double click ────────────────────────────
    elif gesture == "click":
        move_cursor(sx, sy)
        if gesture_confirmed("click"):
            if "click" not in _oneshot_fired:
                now = time.time()
                if now - last_click_time < DCLICK_INTERVAL:
                    mouse.click(Button.left, 2)   # double click
                else:
                    mouse.click(Button.left, 1)
                last_click_time = now
                _oneshot_fired.add("click")

    # ── Right click ──────────────────────────────────────────
    elif gesture == "right_click":
        move_cursor(sx, sy)
        if gesture_confirmed("right_click"):
            if "right_click" not in _oneshot_fired:
                mouse.click(Button.right, 1)
                _oneshot_fired.add("right_click")

    # ── Drag ─────────────────────────────────────────────────
    elif gesture == "drag":
        if not dragging:
            mouse.press(Button.left)
            dragging = True
        move_cursor(sx, sy)

    # ── Scroll (two fingers, vertical movement) ───────────────
    elif gesture == "scroll":
        if dragging:
            mouse.release(Button.left)
            dragging = False
        curr_y = landmarks[INDEX_TIP].y
        if prev_scroll_y is not None:
            delta = prev_scroll_y - curr_y       # positive = scroll up
            scroll_amount = int(delta * 20)
            if abs(scroll_amount) > 0:
                mouse.scroll(0, scroll_amount)
        prev_scroll_y = curr_y

    # ── Desktop switching ────────────────────────────────────
    elif gesture == "switch_desktop":
        if gesture_confirmed("switch_desktop", required=10):
            if "switch_desktop" not in _oneshot_fired:
                # Use index finger x-position to determine direction
                direction = "right" if index_tip.x < 0.5 else "left"
                switch_desktop(direction)
                _oneshot_fired.add("switch_desktop")

    # ── Task view / show all windows ────────────────────────
    elif gesture == "task_view":
        if gesture_confirmed("task_view", required=10):
            if "task_view" not in _oneshot_fired:
                show_task_view()
                _oneshot_fired.add("task_view")

    # ── Maximise ─────────────────────────────────────────────
    elif gesture == "maximise":
        if gesture_confirmed("maximise", required=10):
            if "maximise" not in _oneshot_fired:
                maximise_window()
                _oneshot_fired.add("maximise")

    # ── Minimise ─────────────────────────────────────────────
    elif gesture == "minimise":
        if gesture_confirmed("minimise", required=10):
            if "minimise" not in _oneshot_fired:
                minimise_window()
                _oneshot_fired.add("minimise")

    # ── Reset scroll state if not scrolling ──────────────────
    if gesture != "scroll":
        prev_scroll_y = None

    # Release drag if fist is gone
    if gesture != "drag" and dragging:
        mouse.release(Button.left)
        dragging = False


# ──────────────────────────────────────────────
# HUD overlay
# ──────────────────────────────────────────────

GESTURE_LABELS = {
    "move":           "Move cursor",
    "click":          "Click",
    "right_click":    "Right click",
    "drag":           "Drag",
    "scroll":         "Scroll",
    "switch_desktop": "Switch desktop",
    "task_view":      "All windows",
    "maximise":       "Maximise",
    "minimise":       "Minimise",
    "pause_toggle":   "Pause / Resume",
    "none":           "—",
}

STATUS_COLOR = {
    True:  (60, 200, 90),    # paused  = green pill
    False: (60, 120, 255),   # active  = blue pill
}


def draw_hud(frame, gesture, fps):
    h, w = frame.shape[:2]
    label = GESTURE_LABELS.get(gesture, gesture)
    status = "PAUSED" if paused else "ACTIVE"
    color  = STATUS_COLOR[paused]

    # Semi-transparent top bar
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 42), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    cv2.putText(frame, f"Cyclops  |  {status}  |  Gesture: {label}  |  {fps:.0f} FPS",
                (12, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 1, cv2.LINE_AA)

    # Gesture hint at bottom
    cv2.putText(frame, "Open palm = Pause/Resume  |  Press Q to quit",
                (12, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 180, 180), 1, cv2.LINE_AA)


# ──────────────────────────────────────────────
# Main loop
# ──────────────────────────────────────────────

def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CAM_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS,          CAM_FPS)

    # Verify actual camera settings
    actual_w   = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    actual_h   = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    actual_fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"[Cyclops] Camera: {actual_w:.0f}x{actual_h:.0f} @ {actual_fps:.0f} FPS")
    print(f"[Cyclops] Screen: {SCREEN_W}x{SCREEN_H}")
    print(f"[Cyclops] OS: {OS}")
    print("[Cyclops] Ready. Show hand to begin. Open palm to pause/resume.")

    prev_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[Cyclops] Camera read failed — retrying...")
            continue

        # Flip horizontally so user sees mirror image (natural interaction)
        frame = cv2.flip(frame, 1)

        # Convert BGR → RGB for MediaPipe
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Prepare MediaPipe Image
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        
        # Detect landmarks
        timestamp_ms = int(time.time() * 1000)
        result = landmarker.detect_for_video(mp_image, timestamp_ms)

        gesture = "none"

        if result.hand_landmarks:
            hand_lm = result.hand_landmarks[0]

            # Draw skeleton manually
            draw_landmarks_manual(frame, hand_lm)

            gesture = classify_gesture(hand_lm)
            handle_gesture(gesture, hand_lm)

        # FPS counter
        now = time.time()
        fps = 1.0 / max(now - prev_time, 1e-6)
        prev_time = now

        draw_hud(frame, gesture, fps)
        cv2.imshow("Cyclops", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    # Cleanup
    if dragging:
        mouse.release(Button.left)
    cap.release()
    cv2.destroyAllWindows()
    landmarker.close()
    print("[Cyclops] Closed.")


if __name__ == "__main__":
    main()
