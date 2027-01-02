from collections import deque
from dataclasses import dataclass
import ctypes
import math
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


# --- Action primitives ---
def move_cursor_delta(dx: float, dy: float, sensitivity: float = 2.2) -> None:
    curr_x, curr_y = mouse.position
    nx = max(0, min(SCREEN_W - 1, int(curr_x + dx * SCREEN_W * sensitivity)))
    ny = max(0, min(SCREEN_H - 1, int(curr_y + dy * SCREEN_H * sensitivity)))
    mouse.position = (nx, ny)


def click_left() -> None:
    mouse.click(Button.left, 1)


def click_right() -> None:
    mouse.click(Button.right, 1)


def set_left_button(down: bool) -> None:
    if down:
        mouse.press(Button.left)
    else:
        mouse.release(Button.left)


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
    mode: str = "IDLE"
    cursor_delta: tuple[float, float] = (0.0, 0.0)
    click: bool = False
    right_click: bool = False
    left_down: bool = False
    scroll_steps: int = 0
    zoom_dir: int = 0


def _dist2d(a, b) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)


def _hand_pointing_thumb_index(lm) -> bool:
    palm = max(_dist2d(lm[0], lm[9]), 1e-5)

    # Index extended, middle/ring/pinky curled
    index_up = lm[8].y < lm[6].y - 0.02
    middle_curled = lm[12].y > lm[10].y - 0.01
    ring_curled = lm[16].y > lm[14].y - 0.01
    pinky_curled = lm[20].y > lm[18].y - 0.01

    # Thumb extended away from palm/pinky base, but NOT pinched onto index
    thumb_out = _dist2d(lm[4], lm[17]) > _dist2d(lm[3], lm[17]) * 1.08
    not_pinched = (_dist2d(lm[4], lm[8]) / palm) > 0.36

    return (
        index_up
        and thumb_out
        and not_pinched
        and middle_curled
        and ring_curled
        and pinky_curled
    )


def _hand_anchor(lm) -> tuple[float, float]:
    return (0.5 * (lm[4].x + lm[8].x), 0.5 * (lm[4].y + lm[8].y))


class MyGestureEngine:
    def __init__(
        self,
        alpha: float = 0.35,
        deadzone: float = 0.003,
        pinch_down: float = 0.28,
        pinch_up: float = 0.36,
        drag_hold_s: float = 0.25,
        click_cooldown: float = 0.25,
        scroll_cooldown: float = 0.08,
        zoom_cooldown: float = 0.16,
        zoom_step_delta: float = 0.045,
    ) -> None:
        self.alpha = alpha
        self.deadzone = deadzone
        self.pinch_down = pinch_down
        self.pinch_up = pinch_up
        self.drag_hold_s = drag_hold_s
        self.click_cooldown = click_cooldown
        self.scroll_cooldown = scroll_cooldown
        self.zoom_cooldown = zoom_cooldown
        self.zoom_step_delta = zoom_step_delta

        self.prev_anchor: tuple[float, float] | None = None
        self.smooth_delta: tuple[float, float] = (0.0, 0.0)
        self.mode_history: deque[str] = deque(maxlen=5)
        self.active_mode = "CURSOR"

        self.left_pinched = False
        self.left_pinch_start = 0.0
        self.is_dragging = False
        self.last_click_t = 0.0

        self.right_pinched = False
        self.last_rclick_t = 0.0
        self.last_scroll_t = 0.0

        self.last_zoom_t = 0.0
        self.prev_hand_span: float | None = None
        self.zoom_accum = 0.0

    def reset_anchor(self) -> None:
        self.prev_anchor = None
        self.smooth_delta = (0.0, 0.0)

    def reset_zoom(self) -> None:
        self.prev_hand_span = None
        self.zoom_accum = 0.0

    def _finger_up(self, lm, tip: int, pip: int, margin: float = 0.02) -> bool:
        return lm[tip].y < lm[pip].y - margin

    def _smooth_move(self, x: float, y: float) -> tuple[float, float]:
        if self.prev_anchor is None:
            self.prev_anchor = (x, y)
            return (0.0, 0.0)

        raw_dx = x - self.prev_anchor[0]
        raw_dy = y - self.prev_anchor[1]
        self.prev_anchor = (x, y)

        if math.hypot(raw_dx, raw_dy) < self.deadzone:
            raw_dx, raw_dy = 0.0, 0.0

        sx = self.smooth_delta[0] + self.alpha * (raw_dx - self.smooth_delta[0])
        sy = self.smooth_delta[1] + self.alpha * (raw_dy - self.smooth_delta[1])
        self.smooth_delta = (sx, sy)
        return (sx, sy)

    def _stabilize_mode(self, raw_mode: str) -> str:
        self.mode_history.append(raw_mode)
        if self.mode_history.count(raw_mode) >= 3:
            self.active_mode = raw_mode
        return self.active_mode

    def update_hands(self, hands_landmarks, now: float) -> GestureOutput:
        if len(hands_landmarks) >= 2:
            h0, h1 = hands_landmarks[0], hands_landmarks[1]
            if _hand_pointing_thumb_index(h0) and _hand_pointing_thumb_index(h1):
                a0 = _hand_anchor(h0)
                a1 = _hand_anchor(h1)
                palm_avg = 0.5 * (
                    max(_dist2d(h0[0], h0[9]), 1e-5)
                    + max(_dist2d(h1[0], h1[9]), 1e-5)
                )
                span = math.hypot(a0[0] - a1[0], a0[1] - a1[1]) / palm_avg

                self.reset_anchor()
                self.left_pinched = False
                self.is_dragging = False

                out = GestureOutput(mode="ZOOM", left_down=False)
                if self.prev_hand_span is None:
                    self.prev_hand_span = span
                    self.zoom_accum = 0.0
                    return out

                delta = span - self.prev_hand_span
                self.prev_hand_span = span
                self.zoom_accum += delta

                if now - self.last_zoom_t >= self.zoom_cooldown:
                    if self.zoom_accum >= self.zoom_step_delta:
                        out.zoom_dir = 1
                        self.zoom_accum = 0.0
                        self.last_zoom_t = now
                    elif self.zoom_accum <= -self.zoom_step_delta:
                        out.zoom_dir = -1
                        self.zoom_accum = 0.0
                        self.last_zoom_t = now

                return out

        self.reset_zoom()
        return self.update(hands_landmarks[0], now)

    def update(self, landmarks, now: float) -> GestureOutput:
        palm = max(_dist2d(landmarks[0], landmarks[9]), 1e-5)

        index_up = self._finger_up(landmarks, 8, 6)
        middle_up = self._finger_up(landmarks, 12, 10)
        ring_up = self._finger_up(landmarks, 16, 14)
        pinky_up = self._finger_up(landmarks, 20, 18)

        left_pinch_ratio = _dist2d(landmarks[4], landmarks[8]) / palm
        right_pinch_ratio = _dist2d(landmarks[4], landmarks[12]) / palm

        if not index_up and not middle_up and not ring_up and not pinky_up:
            raw_mode = "CLUTCH"
        elif index_up and middle_up and not ring_up and not pinky_up:
            raw_mode = "SCROLL"
        else:
            raw_mode = "CURSOR"

        if self.left_pinched or self.is_dragging:
            raw_mode = "CURSOR"

        mode = self._stabilize_mode(raw_mode)
        out = GestureOutput(mode=mode)

        if mode == "CLUTCH":
            self.reset_anchor()
            self.is_dragging = False
            return out

        if mode == "SCROLL":
            mid_y = 0.5 * (landmarks[8].y + landmarks[12].y)
            _, dy = self._smooth_move(landmarks[8].x, mid_y)
            if abs(dy) > 0.01 and (now - self.last_scroll_t >= self.scroll_cooldown):
                mag = min(5, max(1, int(abs(dy) * 140)))
                out.scroll_steps = mag if dy < 0 else -mag
                self.last_scroll_t = now
            return out

        out.cursor_delta = self._smooth_move(landmarks[8].x, landmarks[8].y)

        if not self.left_pinched and left_pinch_ratio < self.pinch_down:
            self.left_pinched = True
            self.left_pinch_start = now
        elif self.left_pinched and not self.is_dragging:
            if (now - self.left_pinch_start) >= self.drag_hold_s:
                self.is_dragging = True
                out.mode = "DRAG"
            elif left_pinch_ratio > self.pinch_up:
                self.left_pinched = False
                if now - self.last_click_t >= self.click_cooldown:
                    out.click = True
                    self.last_click_t = now
                out.mode = "CLICK"
        elif self.is_dragging:
            out.mode = "DRAG"
            if left_pinch_ratio > self.pinch_up:
                self.left_pinched = False
                self.is_dragging = False

        out.left_down = self.is_dragging

        if not self.right_pinched and not self.left_pinched and right_pinch_ratio < self.pinch_down:
            self.right_pinched = True
            if now - self.last_rclick_t >= self.click_cooldown:
                out.right_click = True
                self.last_rclick_t = now
            out.mode = "RIGHT_CLICK"
        elif self.right_pinched and right_pinch_ratio > self.pinch_up:
            self.right_pinched = False

        return out


def main() -> None:
    model_path = os.path.join(os.path.dirname(__file__), "hand_landmarker.task")
    options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=model_path),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    detector = vision.HandLandmarker.create_from_options(options)
    engine = MyGestureEngine()

    cap = cv2.VideoCapture(0)
    start = time.time()
    last_ts = -1
    prev_left_down = False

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
            out = engine.update_hands(result.hand_landmarks, now)
            dx, dy = out.cursor_delta
            if dx != 0.0 or dy != 0.0:
                move_cursor_delta(dx, dy)
            if out.left_down != prev_left_down:
                set_left_button(out.left_down)
                prev_left_down = out.left_down
            if out.click:
                click_left()
            if out.right_click:
                click_right()
            if out.scroll_steps:
                scroll_vertical(out.scroll_steps)
            if out.zoom_dir:
                zoom_chrome(out.zoom_dir)
            cv2.putText(frame, out.mode, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        else:
            engine.reset_anchor()
            engine.reset_zoom()
            if prev_left_down:
                set_left_button(False)
                prev_left_down = False

        cv2.imshow("yup", frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break

    if prev_left_down:
        set_left_button(False)
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
