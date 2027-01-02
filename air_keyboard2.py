import os
import time
import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision

# 1. Initialize HandLandmarker
model_path = os.path.join(os.path.dirname(__file__), "hand_landmarker.task")
options = vision.HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1,
)
detector = vision.HandLandmarker.create_from_options(options)

ROWS = [
    ["Q", "W", "E", "R", "T", "Y", "U", "I", "O", "P"],
    ["A", "S", "D", "F", "G", "H", "J", "K", "L"],
    ["Z", "X", "C", "V", "B", "N", "M", "SPACE", "DEL"],
]

typed_text = ""
smooth_x, smooth_y = None, None
SMOOTHING = 0.7  # Higher = smoother cursor (0.0 to 0.9)

# Dwell-click state
DWELL_TIME = 0.65  # Seconds to hold over a key to press it
current_hover = None
hover_start_time = 0.0
key_locked = False  # Prevents repeating until you move off or wait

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

    # 2. Track & smooth index fingertip (Landmark 8)
    index_pos = None
    if result.hand_landmarks:
        hand = result.hand_landmarks[0]
        raw_x, raw_y = hand[8].x * w, hand[8].y * h
        if smooth_x is None:
            smooth_x, smooth_y = raw_x, raw_y
        else:
            smooth_x = SMOOTHING * smooth_x + (1 - SMOOTHING) * raw_x
            smooth_y = SMOOTHING * smooth_y + (1 - SMOOTHING) * raw_y
        index_pos = (int(smooth_x), int(smooth_y))
    else:
        smooth_x, smooth_y = None, None

    # 3. Draw semi-transparent keyboard on an overlay layer
    overlay = frame.copy()
    hovered_key = None
    margin_x, gap = 16, 6
    max_units = 11
    key_w = int((w - (2 * margin_x) - (gap * (max_units - 1))) / max_units)
    key_h = int(key_w * 1.15)  # Taller keys are easier to hit
    start_y = 20

    for row_idx, row in enumerate(ROWS):
        row_units = sum(2 if k in ("SPACE", "DEL") else 1 for k in row)
        row_pixel_w = row_units * key_w + (len(row) - 1) * gap
        cur_x = (w - row_pixel_w) // 2
        y1 = start_y + row_idx * (key_h + gap)
        y2 = y1 + key_h

        for key in row:
            cur_w = (key_w * 2 + gap) if key in ("SPACE", "DEL") else key_w
            x1, x2 = cur_x, cur_x + cur_w

            is_hover = index_pos and (x1 <= index_pos[0] <= x2 and y1 <= index_pos[1] <= y2)
            if is_hover:
                hovered_key = key

            bg_color = (255, 160, 0) if is_hover else (50, 50, 50)
            cv2.rectangle(overlay, (x1, y1), (x2, y2), bg_color, -1)
            cv2.rectangle(overlay, (x1, y1), (x2, y2), (255, 255, 255), 1)

            font_scale = 0.5 if len(key) > 1 else 0.75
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

    # Blend keyboard at 50% transparency so your hand remains visible
    cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)

    # 4. Dwell-to-click timer logic
    now = time.time()
    progress = 0.0

    if hovered_key is not None:
        if hovered_key != current_hover:
            current_hover = hovered_key
            hover_start_time = now
            key_locked = False
        elif not key_locked:
            elapsed = now - hover_start_time
            progress = min(elapsed / DWELL_TIME, 1.0)
            if progress >= 1.0:
                key_locked = True
                if hovered_key == "SPACE":
                    typed_text += " "
                elif hovered_key == "DEL":
                    typed_text = typed_text[:-1]
                else:
                    typed_text += hovered_key
    else:
        current_hover = None
        key_locked = False

    # 5. Draw smoothed cursor & circular dwell progress ring
    if index_pos:
        cv2.circle(frame, index_pos, 8, (0, 255, 255), -1)
        if progress > 0 and not key_locked:
            angle = int(360 * progress)
            cv2.ellipse(frame, index_pos, (18, 18), -90, 0, angle, (0, 255, 0), 3)

    # 6. Output text bar
    cv2.rectangle(frame, (16, h - 85), (w - 16, h - 20), (30, 30, 30), -1)
    cv2.putText(frame, typed_text[-32:] + "|", (30, h - 42), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

    cv2.imshow("Dwell Air Keyboard", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

detector.close()
cap.release()
cv2.destroyAllWindows()
