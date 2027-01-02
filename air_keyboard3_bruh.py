import os
import time
import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision
from pynput.keyboard import Controller, Key

# Initialize OS keyboard controller
keyboard = Controller()

# 1. Initialize HandLandmarker for 2 hands
model_path = os.path.join(os.path.dirname(__file__), "hand_landmarker.task")
options = vision.HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_tracking_confidence=0.5,
)
detector = vision.HandLandmarker.create_from_options(options)

ROWS = [
    ["Q", "W", "E", "R", "T", "Y", "U", "I", "O", "P"],
    ["A", "S", "D", "F", "G", "H", "J", "K", "L"],
    ["Z", "X", "C", "V", "B", "N", "M", "SPACE", "DEL", "ENTER"],
]

typed_text = ""
smooth_x, smooth_y = None, None
SMOOTHING = 0.65
trigger_active = False  # Debounce flag so one tap = one letter

# Set which hand aims ("Right" or "Left" as seen in mirrored view)
POINTER_HAND = "Right"

# Create window and keep it pinned on top of Instagram
WINDOW_NAME = "yea"
cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_TOPMOST, 1)

cap = cv2.VideoCapture(0)
start_time = time.time()

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Mirror frame so movements match your perspective
    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    # Downscale copy for faster 2-hand CPU inference
    small_rgb = cv2.cvtColor(cv2.resize(frame, (480, 360)), cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=small_rgb)
    timestamp_ms = int((time.time() - start_time) * 1000)
    result = detector.detect_for_video(mp_image, timestamp_ms)

    pointer_pos = None
    trigger_pressed = False
    trigger_pos = None

    # 2. Separate Pointer Hand vs. Trigger Hand
    if result.hand_landmarks and result.handedness:
        for hand_landmarks, handedness_list in zip(result.hand_landmarks, result.handedness):
            raw_label = handedness_list[0].category_name
            mirrored_label = "Right" if raw_label == "Left" else "Left"

            tip = hand_landmarks[8]   # Index fingertip
            pip = hand_landmarks[6]   # Index middle joint

            if mirrored_label == POINTER_HAND:
                raw_x, raw_y = tip.x * w, tip.y * h
                if smooth_x is None:
                    smooth_x, smooth_y = raw_x, raw_y
                else:
                    smooth_x = SMOOTHING * smooth_x + (1 - SMOOTHING) * raw_x
                    smooth_y = SMOOTHING * smooth_y + (1 - SMOOTHING) * raw_y
                pointer_pos = (int(smooth_x), int(smooth_y))
            else:
                trigger_pos = (int(tip.x * w), int(tip.y * h))
                trigger_pressed = tip.y < (pip.y - 0.04)

    if pointer_pos is None:
        smooth_x, smooth_y = None, None

    # 3. Draw semi-transparent keyboard
    overlay = frame.copy()
    hovered_key = None
    margin_x, gap = 16, 6
    max_units = 13  # Updated to fit SPACE, DEL, and ENTER cleanly
    key_w = int((w - (2 * margin_x) - (gap * (max_units - 1))) / max_units)
    key_h = int(key_w * 1.25)
    start_y = 20

    for row_idx, row in enumerate(ROWS):
        row_units = sum(2 if k in ("SPACE", "DEL", "ENTER") else 1 for k in row)
        row_pixel_w = row_units * key_w + (len(row) - 1) * gap
        cur_x = (w - row_pixel_w) // 2
        y1 = start_y + row_idx * (key_h + gap)
        y2 = y1 + key_h

        for key in row:
            cur_w = (key_w * 2 + gap) if key in ("SPACE", "DEL", "ENTER") else key_w
            x1, x2 = cur_x, cur_x + cur_w

            is_hover = pointer_pos and (x1 <= pointer_pos[0] <= x2 and y1 <= pointer_pos[1] <= y2)
            if is_hover:
                hovered_key = key

            bg_color = (0, 200, 0) if (is_hover and trigger_pressed) else ((255, 160, 0) if is_hover else (50, 50, 50))
            cv2.rectangle(overlay, (x1, y1), (x2, y2), bg_color, -1)
            cv2.rectangle(overlay, (x1, y1), (x2, y2), (255, 255, 255), 1)

            font_scale = 0.45 if len(key) > 1 else 0.75
            (tw, th), _ = cv2.getTextSize(key, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
            cv2.putText(
                overlay,
                key,
                (x1 + (cur_w - tw) // 2, y1 + (key_h + th) // 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (255, 255, 255),
                2,
            )
            cur_x += cur_w + gap

    cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)

    # 4. Register keypress on rising edge & send to active app (Instagram)
    if trigger_pressed and not trigger_active and hovered_key:
        trigger_active = True
        if hovered_key == "SPACE":
            typed_text += " "
            keyboard.tap(Key.space)
        elif hovered_key == "DEL":
            typed_text = typed_text[:-1]
            keyboard.tap(Key.backspace)
        elif hovered_key == "ENTER":
            typed_text = ""
            keyboard.tap(Key.enter)
        else:
            typed_text += hovered_key
            keyboard.tap(hovered_key.lower())
    elif not trigger_pressed:
        trigger_active = False

    # 5. Draw visual indicators for both hands
    if pointer_pos:
        cv2.circle(frame, pointer_pos, 9, (255, 127, 127), -1)
    if trigger_pos:
        t_color = (0, 128, 0) if trigger_pressed else (255, 127, 127)
        cv2.circle(frame, trigger_pos, 10, t_color, -1)
        cv2.putText(frame, "click" if trigger_pressed else "ready", (trigger_pos[0] + 12, trigger_pos[1]),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, t_color, 2)

    # 6. Output text bar
    cv2.rectangle(frame, (16, h - 85), (w - 16, h - 20), (250, 240, 230), -1)
    cv2.putText(frame, typed_text[-32:] + "|", (30, h - 42), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (80, 35, 15), 2)

    cv2.imshow(WINDOW_NAME, frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

detector.close()
cap.release()
cv2.destroyAllWindows()
