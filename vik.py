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

# Tune these to your hands
PINCH_ON = 0.42        # below this, a note triggers
PINCH_OFF = 0.55       # above this, the pinch releases
SWITCH_MARGIN = 0.08   # how much closer another finger must be to take over
LOST_FRAMES = 4        # tolerate brief tracking dropouts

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
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_FPS, 60)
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


def distance(a, b):
    return math.dist((a.x, a.y, a.z), (b.x, b.y, b.z))


class Hand:
    def __init__(self, side):
        self.side = side
        self.active = None
        self.missing = 0

    def lost(self):
        self.missing += 1
        if self.missing >= LOST_FRAMES:
            self.active = None

    def update(self, points):
        """Returns the finger that was just pinched, or None."""
        self.missing = 0
        size = distance(points[0], points[9])
        if size == 0:
            return None

        ratios = {f: distance(points[4], points[i]) / size for f, i in FINGER_TIPS.items()}
        closest = min(ratios, key=ratios.get)

        if self.active:
            if ratios[self.active] > PINCH_OFF:
                self.active = None
            elif ratios[self.active] - ratios[closest] < SWITCH_MARGIN:
                return None  # still holding the same finger

        if ratios[closest] < PINCH_ON and closest != self.active:
            self.active = closest
            return closest
        return None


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

                # World landmarks are real 3D distances, unaffected by frame shape
                seen = {}
                for points, handedness in zip(result.hand_world_landmarks, result.handedness):
                    side, score = handedness[0].category_name, handedness[0].score
                    if score >= 0.6 and score > seen.get(side, (0, None))[0]:
                        seen[side] = (score, points)

                for side, hand in hands.items():
                    if side not in seen:
                        hand.lost()
                        continue
                    finger = hand.update(seen[side][1])
                    if finger:
                        sounds[(side, finger)].play()
                        label = f"{side} {finger}: {NOTE_MAP[(side, finger)][0]}"

                cv2.putText(frame, label, (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 180), 2)
                cv2.putText(frame, f"detect {detect_ms:.0f} ms", (20, 460),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
                cv2.imshow("yup", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        camera.close()
        cv2.destroyAllWindows()
        pygame.mixer.quit()


if __name__ == "__main__":
    main()
