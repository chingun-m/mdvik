import ctypes
import os
import time

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from pynput.mouse import Button, Controller

# Fix Windows display scaling
try:
    ctypes.windll.shcore.SetProcessDpiAwareness(1)
except Exception:
    pass

mouse = Controller()
user32 = ctypes.windll.user32
SCREEN_W, SCREEN_H = user32.GetSystemMetrics(0), user32.GetSystemMetrics(1)

# Tuning parameters
SENSITIVITY = 2.2         # Higher = less hand movement needed (try 1.8 to 3.0)
SMOOTHING = 0.25          # Smooths out micro-jitter in your movement delta
DEADZONE = 0.002          # Ignores tiny hand tremors when holding still
PINCH_DOWN_THRESH = 0.045 # Distance to trigger left click
PINCH_UP_THRESH = 0.065   # Distance to reset click
SCROLL_SENSITIVITY = 25
SCROLL_DEADZONE = 0.008

is_pinching = False
prev_scroll_y = None
prev_finger_x, prev_finger_y = None, None
smooth_dx, smooth_dy = 0.0, 0.0

# MediaPipe HandLandmarker setup
model_path = os.path.join(os.path.dirname(__file__), "hand_landmarker.task")
base_options = python.BaseOptions(model_asset_path=model_path)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1,
    min_hand_detection_confidence=0.5,
    min_tracking_confidence=0.5,
)
detector = vision.HandLandmarker.create_from_options(options)

WINDOW_NAME = "yup"
cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_TOPMOST, 1)

cap = cv2.VideoCapture(0)
start_time = time.time()

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    timestamp_ms = int((time.time() - start_time) * 1000)

    result = detector.detect_for_video(mp_image, timestamp_ms)

    if result.hand_landmarks:
        hand = result.hand_landmarks[0]
        idx_tip = hand[8]
        mid_tip = hand[12]
        thumb_tip = hand[4]

        # Check extended fingers
        index_up = hand[8].y < hand[6].y
        middle_up = hand[12].y < hand[10].y
        ring_up = hand[16].y < hand[14].y
        pinky_up = hand[20].y < hand[18].y

        # Gestures
        is_scroll_mode = index_up and middle_up and not ring_up and not pinky_up
        # Replace the old is_paused line with this:
        # Only pauses when all 4 fingers are curled AND thumb is tucked across palm
        thumb_tucked = thumb_tip.x < hand[5].x if hand[5].x < hand[17].x else thumb_tip.x > hand[5].x
        is_paused = (not index_up and not middle_up and not ring_up and not pinky_up) and thumb_tucked

        if is_paused:
            # Reset anchors so you can comfortably reposition your hand in the air
            prev_finger_x, prev_finger_y = None, None
            prev_scroll_y = None
            smooth_dx, smooth_dy = 0.0, 0.0
            cv2.putText(frame, "CLUTCH (PAUSED)", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        elif is_scroll_mode:
            is_pinching = False
            prev_finger_x, prev_finger_y = None, None
            curr_scroll_y = (idx_tip.y + mid_tip.y) / 2

            if prev_scroll_y is not None:
                dy = prev_scroll_y - curr_scroll_y
                if abs(dy) > SCROLL_DEADZONE:
                    mouse.scroll(0, int(dy * SCROLL_SENSITIVITY))

            prev_scroll_y = curr_scroll_y
            cv2.putText(frame, "SCROLL MODE", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2)
            cv2.circle(frame, (int(idx_tip.x * w), int(idx_tip.y * h)), 8, (0, 165, 255), -1)
            cv2.circle(frame, (int(mid_tip.x * w), int(mid_tip.y * h)), 8, (0, 165, 255), -1)

        else:
            prev_scroll_y = None

            # Pinch-to-click check
            dist = ((idx_tip.x - thumb_tip.x) ** 2 + (idx_tip.y - thumb_tip.y) ** 2) ** 0.5
            if dist < PINCH_DOWN_THRESH and not is_pinching:
                is_pinching = True
                mouse.click(Button.left, 1)
            elif dist > PINCH_UP_THRESH and is_pinching:
                is_pinching = False

            # Trackpad-style relative movement
            if not is_pinching:
                if prev_finger_x is not None and prev_finger_y is not None:
                    raw_dx = idx_tip.x - prev_finger_x
                    raw_dy = idx_tip.y - prev_finger_y

                    # Apply deadzone to block micro-shakes
                    if abs(raw_dx) < DEADZONE:
                        raw_dx = 0.0
                    if abs(raw_dy) < DEADZONE:
                        raw_dy = 0.0

                    # Smooth the velocity delta and scale to screen pixels
                    smooth_dx = smooth_dx + (raw_dx - smooth_dx) * SMOOTHING
                    smooth_dy = smooth_dy + (raw_dy - smooth_dy) * SMOOTHING

                    move_x = smooth_dx * SCREEN_W * SENSITIVITY
                    move_y = smooth_dy * SCREEN_H * SENSITIVITY

                    if move_x != 0 or move_y != 0:
                        curr_x, curr_y = mouse.position
                        new_x = max(0, min(SCREEN_W - 1, curr_x + move_x))
                        new_y = max(0, min(SCREEN_H - 1, curr_y + move_y))
                        mouse.position = (int(new_x), int(new_y))

                prev_finger_x, prev_finger_y = idx_tip.x, idx_tip.y
            else:
                # Keep updating anchor while pinched so cursor doesn't jump on release
                prev_finger_x, prev_finger_y = idx_tip.x, idx_tip.y
                smooth_dx, smooth_dy = 0.0, 0.0

            # Visual feedback
            p_idx = (int(idx_tip.x * w), int(idx_tip.y * h))
            p_thumb = (int(thumb_tip.x * w), int(thumb_tip.y * h))
            color = (255, 255, 0) if is_pinching else (0, 255, 0)
            cv2.line(frame, p_idx, p_thumb, color, 2)
            cv2.circle(frame, p_idx, 8, color, -1)
            cv2.circle(frame, p_thumb, 8, color, -1)
    else:
        prev_finger_x, prev_finger_y = None, None
        prev_scroll_y = None
        smooth_dx, smooth_dy = 0.0, 0.0

    cv2.imshow(WINDOW_NAME, frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
