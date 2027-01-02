import cv2 as cv
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision




options = vision.HandLandmarkerOptions(
    base_options = BaseOptions(model_asset_path = "hand_landmarker.task"),
    running_mode = vision.RunningMode.IMAGE,
    num_hands = 1,
    min_hand_detection_confidence = 0.5,
    min_tracking_confidence = 0.5,
)

detector = vision.HandLandmarker.create_from_options(options)

cap = cv.VideoCapture(0)

while cap.isOpened():
    success, frame = cap.read()
    frame = cv.flip(frame, 1)

    if not success:
        break

    rgb_frame = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format = mp.ImageFormat.SRGB, data = rgb_frame)

    result = detector.detect(mp_image)

    if result.hand_landmarks:
        for hand_landmarks in result.hand_landmarks:
            vision.drawing_utils.draw_landmarks(
                image = frame,
                landmark_list = hand_landmarks,
                connections = vision.HandLandmarksConnections.HAND_CONNECTIONS,
                landmark_drawing_spec = vision.drawing_styles.get_default_hand_landmarks_style(),
                connection_drawing_spec = vision.drawing_styles.get_default_hand_connections_style(),
            )

    cv.imshow("lol", frame)
    key = cv.waitKey(1) & 0xFF
    if key == ord('q'):
        break

detector.close()
cap.release()
cv.destroyAllWindows()
