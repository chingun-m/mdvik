import ctypes
import math
import os
import threading
import time

import cv2
import mediapipe as mp
import numpy as np
import pygame
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

FINGER_TIPS = {"index": 8, "middle": 12, "ring": 16, "pinky": 20}
FINGER_MCPS = {"index": 5, "middle": 9, "ring": 13, "pinky": 17}

NOTE_MAP = {
    ("Left", "pinky"): ("C4", 261.63),
    ("Left", "ring"): ("D4", 293.66),
    ("Left", "middle"): ("E4", 329.63),
    ("Left", "index"): ("F4", 349.23),
    ("Right", "index"): ("G4", 392.00),
    ("Right", "middle"): ("A4", 440.00),
    ("Right", "ring"): ("B4", 493.88),
    ("Right", "pinky"): ("C5", 523.25),
}

# Tune these to your hands (2.5D palm-normalized ratios)
PINCH_ON = 0.34
PINCH_OFF = 0.46
SWITCH_MARGIN = 0.09
CONFIRM_FRAMES = 2
RETRIGGER_COOLDOWN = 0.14  # seconds before the same finger can re-fire after release
LOST_FRAMES = 4            # tolerate brief tracking dropouts

SAMPLE_RATE = 44100


def create_note_sound(freq, duration=0.5):
    t = np.arange(int(SAMPLE_RATE * duration)) / SAMPLE_RATE
    wave = (
        0.70 * np.sin(2 * np.pi * freq * t)
        + 0.22 * np.sin(4 * np.pi * freq * t)
        + 0.08 * np.sin(6 * np.pi * freq * t)
    )
    attack = np.minimum(1.0, t / 0.005)
    release = np.minimum(1.0, (duration - t) / 0.03)  # avoids a click at the end
    audio = (wave * attack * release * np.exp(-4.2 * t) * 32767 * 0.4).astype(np.int16)
    return pygame.sndarray.make_sound(np.column_stack((audio, audio)))


class Camera:
    """Reads in the background so we always process the newest frame."""

    def __init__(self):
        self.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 480)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 360)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.frame = None
        self.running = self.cap.isOpened()
        self.new_frame = threading.Condition()
        self.thread = threading.Thread(target=self._reader, daemon=True)
        self.thread.start()

    def _reader(self):
        while self.running:
            ok, frame = self.cap.read()
            with self.new_frame:
                if ok:
                    self.frame = frame
                else:
                    self.running = False
                self.new_frame.notify()

    def read(self):
        with self.new_frame:
            self.new_frame.wait_for(lambda: self.frame is not None or not self.running, timeout=2)
            frame, self.frame = self.frame, None
            return frame

    def close(self):
        self.running = False
        self.thread.join(timeout=2)
        self.cap.release()


def distance(a, b, z_weight=0.35):
    dx = a.x - b.x
    dy = a.y - b.y
    dz = (a.z - b.z) * z_weight
    return math.sqrt(dx * dx + dy * dy + dz * dz)


def palm_scale(points):
    wrist_to_mid = distance(points[0], points[9], z_weight=0.5)
    index_to_pinky = distance(points[5], points[17], z_weight=0.5)
    return max(wrist_to_mid, index_to_pinky * 1.15, 1e-4)


class Hand:
    def __init__(self, side):
        self.side = side
        self.active = None
        self.pinched = {f: False for f in FINGER_TIPS}
        self.missing = 0
        self.smoothed = {}
        self.ratios = {}
        self.candidate = None
        self.candidate_frames = 0
        self.last_release_time = {f: 0.0 for f in FINGER_TIPS}

    def lost(self):
        self.missing += 1
        if self.missing >= LOST_FRAMES:
            self.active = None
            self.pinched = {f: False for f in FINGER_TIPS}
            self.candidate = None
            self.candidate_frames = 0
            self.smoothed.clear()
            self.ratios.clear()

    def update(self, points, now=None):
        if now is None:
            now = time.monotonic()
        self.missing = 0

        scale = palm_scale(points)
        thumb = points[4]

        raw = {}
        for finger, tip_idx in FINGER_TIPS.items():
            mcp_idx = FINGER_MCPS[finger]
            tip_to_thumb = distance(points[tip_idx], thumb) / scale
            tip_to_mcp = distance(points[tip_idx], points[mcp_idx]) / scale
            fist_penalty = max(0.0, 0.42 - tip_to_mcp) * 0.45
            raw[finger] = tip_to_thumb + fist_penalty

        alpha = 0.55
        for finger, value in raw.items():
            prev = self.smoothed.get(finger, value)
            self.smoothed[finger] = alpha * value + (1.0 - alpha) * prev

        self.ratios = self.smoothed

        # Reject whole-hand fist: if 3+ fingers are simultaneously below PINCH_OFF, mute triggers
        collapsed_count = sum(1 for v in self.ratios.values() if v < PINCH_OFF)
        if collapsed_count >= 3:
            for f in self.pinched:
                if self.pinched[f]:
                    self.last_release_time[f] = now
                self.pinched[f] = False
            self.active = None
            self.candidate = None
            self.candidate_frames = 0
            return None

        # Update per-finger hysteresis states
        for finger, ratio in self.ratios.items():
            if self.pinched[finger]:
                if ratio > PINCH_OFF:
                    self.pinched[finger] = False
                    self.last_release_time[finger] = now
            else:
                if ratio < PINCH_ON:
                    self.pinched[finger] = True

        # Release active note if it unpinched
        if self.active is not None and not self.pinched[self.active]:
            self.active = None

        closest = min(self.ratios, key=self.ratios.get)
        closest_ratio = self.ratios[closest]

        # Allow switching to a clearly closer pinched finger
        if self.active is not None and closest != self.active:
            if (
                self.pinched[closest]
                and closest_ratio + SWITCH_MARGIN < self.ratios[self.active]
                and (now - self.last_release_time[closest]) >= RETRIGGER_COOLDOWN
            ):
                self.active = closest
                self.candidate = None
                self.candidate_frames = 0
                return closest
            return None

        # Trigger a new note if confirmed across consecutive frames
        if self.active is None and self.pinched[closest]:
            if (now - self.last_release_time[closest]) < RETRIGGER_COOLDOWN:
                return None

            if self.candidate == closest:
                self.candidate_frames += 1
            else:
                self.candidate = closest
                self.candidate_frames = 1

            if self.candidate_frames >= CONFIRM_FRAMES:
                self.active = closest
                self.candidate = None
                self.candidate_frames = 0
                return closest
        else:
            self.candidate = None
            self.candidate_frames = 0

        return None


def draw_hand_overlay(frame, img_landmarks, hand):
    h, w = frame.shape[:2]
    to_px = lambda lm: (int(lm.x * w), int(lm.y * h))

    thumb_px = to_px(img_landmarks[4])
    cv2.circle(frame, thumb_px, 8, (0, 220, 255), -1)
    cv2.circle(frame, thumb_px, 11, (255, 255, 255), 1)

    for finger, tip_idx in FINGER_TIPS.items():
        tip_px = to_px(img_landmarks[tip_idx])
        is_active = hand.active == finger
        is_pinched = hand.pinched.get(finger, False)
        ratio = hand.ratios.get(finger)

        line_color = (0, 255, 140) if is_pinched else (180, 180, 180)
        cv2.line(frame, thumb_px, tip_px, line_color, 2 if is_active else 1)

        if is_active:
            fill = (255, 0, 220)
        elif is_pinched:
            fill = (0, 255, 120)
        else:
            fill = (40, 40, 40)

        cv2.circle(frame, tip_px, 7, fill, -1)
        cv2.circle(frame, tip_px, 10 if is_active else 7, (255, 255, 255), 1)

        if ratio is not None:
            cv2.putText(
                frame,
                f"{finger[0].upper()}:{ratio:.2f}",
                (tip_px[0] + 8, tip_px[1] - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (255, 255, 255),
                1,
            )


def main():
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass

    pygame.mixer.pre_init(frequency=SAMPLE_RATE, size=-16, channels=2, buffer=256)
    pygame.mixer.init()
    pygame.mixer.set_num_channels(16)
    sounds = {key: create_note_sound(freq) for key, (_, freq) in NOTE_MAP.items()}

    model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task")
    options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=model_path),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    hands = {side: Hand(side) for side in ("Left", "Right")}
    label = ""
    last_ts = -1
    cv2.namedWindow("yup", cv2.WINDOW_NORMAL)
    cv2.setWindowProperty("yup", cv2.WND_PROP_TOPMOST, 1)
    camera = Camera()

    try:
        with vision.HandLandmarker.create_from_options(options) as detector:
            while True:
                frame = camera.read()
                if frame is None:
                    break
                frame = cv2.flip(frame, 1)

                image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                )
                started = time.perf_counter()
                last_ts = max(last_ts + 1, int(time.monotonic() * 1000))
                result = detector.detect_for_video(image, last_ts)
                detect_ms = (time.perf_counter() - started) * 1000
                now = time.monotonic()

                seen_world = {}
                seen_img = {}
                for world_pts, img_pts, handedness in zip(
                    result.hand_world_landmarks,
                    result.hand_landmarks,
                    result.handedness,
                ):
                    side, score = handedness[0].category_name, handedness[0].score
                    if score >= 0.6 and score > seen_world.get(side, (0, None))[0]:
                        seen_world[side] = (score, world_pts)
                        seen_img[side] = img_pts

                for side, hand in hands.items():
                    if side not in seen_world:
                        hand.lost()
                        continue
                    finger = hand.update(seen_world[side][1], now=now)
                    if finger:
                        sounds[(side, finger)].play()
                        label = f"{side} {finger}: {NOTE_MAP[(side, finger)][0]}"
                    draw_hand_overlay(frame, seen_img[side], hand)

                h, _ = frame.shape[:2]
                cv2.putText(frame, label, (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 180), 2)
                cv2.putText(
                    frame,
                    f"detect {detect_ms:.0f} ms",
                    (20, h - 14),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    1,
                )
                cv2.imshow("yup", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        camera.close()
        cv2.destroyAllWindows()
        pygame.mixer.quit()


if __name__ == "__main__":
    cv2.setNumThreads(2)
    main()
