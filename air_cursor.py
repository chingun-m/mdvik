from dataclasses import dataclass
import ctypes
import os
import time

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from pynput.keyboard import Controller as KeyboardController, Key
from pynput.mouse import Button, Controller as MouseController




try:
    ctypes.windll.shcore.SetProcessDpiAwareness(1)
except Exception:
    pass

mouse = MouseController()
keyboard = KeyboardController()
user32 = ctypes.windll.user32
SCREEN_W, SCREEN_H = user32.GetSystemMetrics(0), user32.GetSystemMetrics(1)

# --- Action primitives (keep these, swap your gesture layer in) ---
def move_cursor_delta(dx: float, dy: float, sensitivity: float = 2.2) -> None:
    curr_x, curr_y = mouse.position
    nx = max(0, min(SCREEN_W - 1, int(curr_x + dx * SCREEN_W * sensitivity)))
    ny = max(0, min(SCREEN_H - 1, int(curr_y + dy * SCREEN_H * sensitivity)))
    mouse.position = (nx, ny)

def click_left() -> None:
    mouse.click(Button.left, 1)

def scroll_vertical(steps: int) -> None:
    if steps != 0:
        mouse.scroll(0, steps)

def zoom_chrome(direction: int) -> None:
    """direction: +1 for Ctrl+=, -1 for Ctrl+-"""
    key_char = "=" if direction > 0 else "-"
    keyboard.press(Key.ctrl)
    try:
        keyboard.press(key_char)
        keyboard.release(key_char)
    finally:
        keyboard.release(Key.ctrl)


@dataclass
class GestureOutput:
    mode: str = "IDLE"          # e.g. "IDLE", "CURSOR", "SCROLL", "ZOOM", "CLUTCH"
    cursor_delta: tuple[float, float] = (0.0, 0.0)
    click: bool = False
    scroll_steps: int = 0
    zoom_dir: int = 0           # -1, 0, +1


class MyGestureEngine:
    """Implement your own rules here."""
    def update(self, landmarks, now: float) -> GestureOutput:
        # TODO: compute finger states, debounce/hysteresis, and return GestureOutput
        return GestureOutput(mode="IDLE")


def main() -> None:
    model_path = os.path.join(os.path.dirname(__file__), "hand_landmarker.task")
    options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=model_path),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    detector = vision.HandLandmarker.create_from_options(options)
    engine = MyGestureEngine()

    cap = cv2.VideoCapture(0)
    start = time.time()
    last_ts = -1

    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        now = time.time()
        ts = max(last_ts + 1, int((now - start) * 1000))
        last_ts = ts

        result = detector.detect_for_video(mp_image, ts)
        if result.hand_landmarks:
            out = engine.update(result.hand_landmarks[0], now)
            dx, dy = out.cursor_delta
            if dx != 0.0 or dy != 0.0:
                move_cursor_delta(dx, dy)
            if out.click:
                click_left()
            if out.scroll_steps:
                scroll_vertical(out.scroll_steps)
            if out.zoom_dir:
                zoom_chrome(out.zoom_dir)
            cv2.putText(frame, out.mode, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        cv2.imshow("yup", frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
