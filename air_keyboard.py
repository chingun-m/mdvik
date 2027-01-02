import math
import os
import time
import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision

# 1. Initialize HandLandmarker in fast VIDEO mode
model_path = os.path.join(os.path.dirname(__file__), "hand_landmarker.task")
options = vision.HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1,
)
detector = vision.HandLandmarker.create_from_options(options)

# 2. Define keyboard layout
ROWS = [
    ["Q", "W", "E", "R", "T", "Y", "U", "I", "O", "P"],
    ["A", "S", "D", "F", "G", "H", "J", "K", "L"],
    ["Z", "X", "C", "V", "B", "N", "M", "SPACE", "DEL"],
]

typed_text = ""
pinch_active = False  # Prevents repeating letters while holding a pinch

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)
start_time = time.time()

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Mirror the frame so movement feels natural
    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    timestamp_ms = int((time.time() - start_time) * 1000)
    result = detector.detect_for_video(mp_image, timestamp_ms)

    # Get index fingertip (8) and thumb tip (4) pixel coordinates
    index_pos = None
    is_pinching = False
    if result.hand_landmarks:
        hand = result.hand_landmarks[0]
        ix, iy = int(hand[8].x * w), int(hand[8].y * h)
        tx, ty = int(hand[4].x * w), int(hand[4].y * h)
        index_pos = (ix, iy)

        # Measure pixel distance between thumb tip and index tip
        dist = math.hypot(ix - tx, iy - ty)
        is_pinching = dist < 35

        # Draw cursor dot & pinch line
        cv2.circle(frame, (ix, iy), 10, (0, 255, 0) if is_pinching else (255, 0, 255), -1)
        cv2.line(frame, (ix, iy), (tx, ty), (0, 255, 255), 2)

        # 3. Draw keyboard keys (auto-scaled to fit any webcam width)
        hovered_key = None
        margin_x = 20
        gap = 6
        # Longest row has 10 keys (Q-P); bottom row has 7 regular keys + 2 double-width keys (11 units)
        max_units = 11
        key_w = int((w - (2 * margin_x) - (gap * (max_units - 1))) / max_units)
        key_h = key_w
        start_y = 20

        for row_idx, row in enumerate(ROWS):
            # Calculate total pixel width of this row so we can center it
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

                color = (0, 200, 0) if (is_hover and is_pinching) else ((255, 180, 0) if is_hover else (60, 60, 60))
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, -1)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 255), 1)

                # Center the label inside each key
                font_scale = 0.55 if len(key) > 1 else 0.75
                (tw, th), _ = cv2.getTextSize(key, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
                tx_pos = x1 + (cur_w - tw) // 2
                ty_pos = y1 + (key_h + th) // 2
                cv2.putText(frame, key, (tx_pos, ty_pos), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 2)

                cur_x += cur_w + gap

    # 4. Register keypress once per pinch
    if is_pinching and not pinch_active and hovered_key:
        pinch_active = True
        if hovered_key == "SPACE":
            typed_text += " "
        elif hovered_key == "DEL":
            typed_text = typed_text[:-1]
        else:
            typed_text += hovered_key
    elif not is_pinching:
        pinch_active = False

    # 5. Draw output text box at the bottom
    cv2.rectangle(frame, (40, h - 100), (w - 40, h - 30), (30, 30, 30), -1)
    cv2.putText(frame, typed_text + "|", (55, h - 55), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 2)

    cv2.imshow("Air Keyboard", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

detector.close()
cap.release()
cv2.destroyAllWindows()
