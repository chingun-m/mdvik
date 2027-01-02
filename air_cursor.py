from collections import deque
from dataclasses import dataclass
import ctypes
import math
import os
import platform
import shutil
import subprocess
import time
import tkinter as tk

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from pynput.keyboard import Controller as KeyboardController, Key
from pynput.mouse import Button, Controller as MouseController


OS_NAME = platform.system()
IS_WINDOWS = OS_NAME == "Windows"
IS_LINUX = OS_NAME == "Linux"
HAS_YDOTOOL = IS_LINUX and (shutil.which("ydotool") is not None)

YDOTOOL_ENV = {
    **os.environ,
    "YDOTOOL_SOCKET": os.environ.get(
        "YDOTOOL_SOCKET",
        f"/run/user/{os.geteuid()}/.ydotool_socket" if IS_LINUX else "",
    ),
}

if IS_WINDOWS:
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass
    user32 = ctypes.windll.user32
    SCREEN_W, SCREEN_H = user32.GetSystemMetrics(0), user32.GetSystemMetrics(1)
else:
    root = tk.Tk()
    SCREEN_W = root.winfo_screenwidth()
    SCREEN_H = root.winfo_screenheight()
    root.destroy()

mouse = MouseController()
keyboard = KeyboardController()


class OneEuroFilter:
    """Smooths heavily when slow (less jitter), lightly when fast (less lag)."""

    def __init__(self, min_cutoff: float = 1.2, beta: float = 8.0) -> None:
        self.min_cutoff = min_cutoff  # lower = steadier when still
        self.beta = beta  # higher = less lag when moving fast
        self.reset()

    def reset(self) -> None:
        self.x = None
        self.dx = 0.0
        self.t = 0.0

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        return 1.0 / (1.0 + 1.0 / (2.0 * math.pi * cutoff * dt))

    def __call__(self, x: float, t: float) -> float:
        if self.x is None:
            self.x, self.t = x, t
            return x
        dt = max(t - self.t, 1e-3)
        self.t = t
        a_d = self._alpha(1.0, dt)
        self.dx += a_d * ((x - self.x) / dt - self.dx)
        a = self._alpha(self.min_cutoff + self.beta * abs(self.dx), dt)
        self.x += a * (x - self.x)
        return self.x


class InputBackend:


    def __init__(
        self,
        sensitivity: float = 1.0,
        max_step: int = 80,
        min_move_interval_s: float = 0.016,
    ) -> None:
        self.sensitivity = sensitivity
        self.max_step = max_step
        self.min_move_interval_s = min_move_interval_s
        self.rem_x = 0.0
        self.rem_y = 0.0
        self.last_move_t = 0.0
        self.left_down = False

    def reset_motion(self) -> None:
        self.rem_x = 0.0
        self.rem_y = 0.0

    def move_delta(self, dx: float, dy: float) -> None:
        self.rem_x += dx * SCREEN_W * self.sensitivity
        self.rem_y += dy * SCREEN_H * self.sensitivity

        if HAS_YDOTOOL:
            now = time.monotonic()
            if now - self.last_move_t < self.min_move_interval_s:
                return

            step_x = int(self.rem_x)
            step_y = int(self.rem_y)
            if step_x == 0 and step_y == 0:
                return

            step_x = max(-self.max_step, min(self.max_step, step_x))
            step_y = max(-self.max_step, min(self.max_step, step_y))
            # Keep only the sub-pixel part. Saving up clipped movement would
            # make the cursor keep moving after the hand stops.
            self.rem_x = math.modf(self.rem_x)[0]
            self.rem_y = math.modf(self.rem_y)[0]
            self.last_move_t = now

            subprocess.run(
                ["ydotool", "mousemove", "-x", str(step_x), "-y", str(step_y)],
                env=YDOTOOL_ENV,
                check=False,
            )
        else:
            step_x = int(self.rem_x)
            step_y = int(self.rem_y)
            if step_x == 0 and step_y == 0:
                return
            self.rem_x -= step_x
            self.rem_y -= step_y
            curr_x, curr_y = mouse.position
            nx = max(0, min(SCREEN_W - 1, curr_x + step_x))
            ny = max(0, min(SCREEN_H - 1, curr_y + step_y))
            mouse.position = (nx, ny)

    def set_left_button(self, down: bool) -> None:
        if down == self.left_down:
            return
        self.left_down = down
        if HAS_YDOTOOL:
            code = "0x40" if down else "0x80"
            subprocess.run(["ydotool", "click", code], env=YDOTOOL_ENV, check=False)
        elif down:
            mouse.press(Button.left)
        else:
            mouse.release(Button.left)

    def click_left(self) -> None:
        self.set_left_button(False)
        if HAS_YDOTOOL:
            subprocess.run(["ydotool", "click", "0xC0"], env=YDOTOOL_ENV, check=False)
        else:
            mouse.click(Button.left, 1)

    def click_right(self) -> None:
        if HAS_YDOTOOL:
            subprocess.run(["ydotool", "click", "0xC1"], env=YDOTOOL_ENV, check=False)
        else:
            mouse.click(Button.right, 1)

    def scroll_vertical(self, steps: int) -> None:
        if steps == 0:
            return
        if HAS_YDOTOOL:
            subprocess.run(
                ["ydotool", "mousemove", "-w", "-x", "0", "-y", str(steps)],
                env=YDOTOOL_ENV,
                check=False,
            )
        else:
            mouse.scroll(0, steps)

    def zoom_chrome(self, direction: int) -> None:
        """direction: +1 for Ctrl+=, -1 for Ctrl+-"""
        if HAS_YDOTOOL:
            # 29 = LeftCtrl, 13 = Equal (=), 12 = Minus (-)
            key_code = "13" if direction > 0 else "12"
            subprocess.run(
                ["ydotool", "key", "29:1", f"{key_code}:1", f"{key_code}:0", "29:0"],
                env=YDOTOOL_ENV,
                check=False,
            )
        else:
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

    index_up = lm[8].y < lm[6].y - 0.02
    middle_curled = lm[12].y > lm[10].y - 0.01
    ring_curled = lm[16].y > lm[14].y - 0.01
    pinky_curled = lm[20].y > lm[18].y - 0.01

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
        deadzone: float = 0.0025,
        max_jump: float = 0.12,
        pinch_down: float = 0.28,
        pinch_up: float = 0.36,
        drag_hold_s: float = 0.25,
        click_cooldown: float = 0.25,
        scroll_cooldown: float = 0.08,
        zoom_cooldown: float = 0.16,
        zoom_step_delta: float = 0.045,
    ) -> None:
        self.deadzone = deadzone
        self.max_jump = max_jump
        self.filter_x = OneEuroFilter()
        self.filter_y = OneEuroFilter()
        self.prev_raw: tuple[float, float] | None = None
        self.pinch_down = pinch_down
        self.pinch_up = pinch_up
        self.drag_hold_s = drag_hold_s
        self.click_cooldown = click_cooldown
        self.scroll_cooldown = scroll_cooldown
        self.zoom_cooldown = zoom_cooldown
        self.zoom_step_delta = zoom_step_delta

        self.prev_anchor: tuple[float, float] | None = None
        self.prev_scroll_y: float | None = None
        self.mode_history: deque[str] = deque(maxlen=5)
        self.active_mode = "CURSOR"
        self.prev_mode = "CURSOR"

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
        self.prev_scroll_y = None
        self.prev_raw = None
        self.filter_x.reset()
        self.filter_y.reset()

    def reset_zoom(self) -> None:
        self.prev_hand_span = None
        self.zoom_accum = 0.0

    def _release_left_gesture(self) -> None:
        self.left_pinched = False
        self.is_dragging = False
        self.left_pinch_start = 0.0

    def _finger_up(self, lm, tip: int, pip: int, margin: float = 0.02) -> bool:
        return lm[tip].y < lm[pip].y - margin

    def _smooth_move(self, x: float, y: float, now: float) -> tuple[float, float]:
        # A sudden teleport means tracking glitched or switched hands.
        if self.prev_raw is not None:
            if math.hypot(x - self.prev_raw[0], y - self.prev_raw[1]) > self.max_jump:
                self.reset_anchor()
        self.prev_raw = (x, y)

        fx, fy = self.filter_x(x, now), self.filter_y(y, now)
        if self.prev_anchor is None:
            self.prev_anchor = (fx, fy)
            return (0.0, 0.0)

        # Leash deadzone: the anchor only follows once the hand pulls past it,
        # so tremor is ignored but slow, steady movement still registers.
        ax, ay = self.prev_anchor
        dist = math.hypot(fx - ax, fy - ay)
        if dist <= self.deadzone:
            return (0.0, 0.0)
        k = (dist - self.deadzone) / dist
        dx, dy = (fx - ax) * k, (fy - ay) * k
        self.prev_anchor = (ax + dx, ay + dy)
        return (dx, dy)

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
                self._release_left_gesture()
                self.prev_mode = "ZOOM"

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
        if mode != self.prev_mode:
            self.reset_anchor()
            self.prev_mode = mode

        out = GestureOutput(mode=mode)

        if mode == "CLUTCH":
            self._release_left_gesture()
            out.left_down = False
            return out

        if mode == "SCROLL":
            mid_y = 0.5 * (landmarks[8].y + landmarks[12].y)
            if self.prev_scroll_y is None:
                self.prev_scroll_y = mid_y
                return out
            dy = mid_y - self.prev_scroll_y
            self.prev_scroll_y = mid_y
            if abs(dy) > 0.01 and (now - self.last_scroll_t >= self.scroll_cooldown):
                mag = min(5, max(1, int(abs(dy) * 140)))
                out.scroll_steps = mag if dy < 0 else -mag
                self.last_scroll_t = now
            return out

        # Track the index knuckle: unlike the fingertip, it barely moves
        # when you pinch.
        delta = self._smooth_move(landmarks[5].x, landmarks[5].y, now)
        pinching = min(left_pinch_ratio, right_pinch_ratio) < self.pinch_up
        if self.is_dragging or not pinching:
            out.cursor_delta = delta

        # Left pinch -> short tap click or hold-to-drag
        if not self.left_pinched and left_pinch_ratio < self.pinch_down:
            self.left_pinched = True
            self.left_pinch_start = now
        elif self.left_pinched:
            if left_pinch_ratio > self.pinch_up:
                held_s = now - self.left_pinch_start
                if not self.is_dragging and held_s < self.drag_hold_s:
                    if now - self.last_click_t >= self.click_cooldown:
                        out.click = True
                        self.last_click_t = now
                        out.mode = "CLICK"
                self._release_left_gesture()
            elif (now - self.left_pinch_start) >= self.drag_hold_s:
                self.is_dragging = True
                out.mode = "DRAG"

        out.left_down = self.is_dragging

        # Right pinch (thumb + middle)
        if (
            not self.right_pinched
            and not self.left_pinched
            and not self.is_dragging
            and right_pinch_ratio < self.pinch_down
        ):
            self.right_pinched = True
            if now - self.last_rclick_t >= self.click_cooldown:
                out.right_click = True
                self.last_rclick_t = now
                out.mode = "RIGHT_CLICK"
        elif self.right_pinched and right_pinch_ratio > self.pinch_up:
            self.right_pinched = False

        return out


def draw_hand(frame, lm) -> None:
    h, w = frame.shape[:2]
    pts = [(int(p.x * w), int(p.y * h)) for p in lm]
    for c in vision.HandLandmarksConnections.HAND_CONNECTIONS:
        cv2.line(frame, pts[c.start], pts[c.end], (255, 255, 255), 1)
    for i, pt in enumerate(pts):
        # Red = the knuckle that moves the cursor, green = everything else
        color = (235, 206, 135) if i == 5 else (128, 0, 0
        )
        cv2.circle(frame, pt, 7 if i == 5 else 4, color, -1)


def main() -> None:
    model_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "hand_landmarker.task",
    )
    options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=model_path),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.7,
        min_hand_presence_confidence=0.7,
        min_tracking_confidence=0.7,
    )
    detector = vision.HandLandmarker.create_from_options(options)
    engine = MyGestureEngine()
    backend = InputBackend()

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    start = time.time()
    last_ts = -1

    try:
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
                    backend.move_delta(dx, dy)
                backend.set_left_button(out.left_down)
                if out.click:
                    backend.click_left()
                if out.right_click:
                    backend.click_right()
                if out.scroll_steps:
                    backend.scroll_vertical(out.scroll_steps)
                if out.zoom_dir:
                    backend.zoom_chrome(out.zoom_dir)

                for hand in result.hand_landmarks:
                    draw_hand(frame, hand)

                cv2.putText(
                    frame,
                    out.mode,
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2,
                )
            else:
                engine.reset_anchor()
                engine.reset_zoom()
                backend.reset_motion()
                backend.set_left_button(False)

            cv2.imshow("yup", frame)
            if cv2.waitKey(1) & 0xFF == 27:
                break
    finally:
        backend.set_left_button(False)
        cap.release()
        cv2.destroyAllWindows()
        close_fn = getattr(detector, "close", None)
        if callable(close_fn):
            close_fn()


if __name__ == "__main__":
    main()
