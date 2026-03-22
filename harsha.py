import cv2
import numpy as np
from pathlib import Path
import mediapipe as mp
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core.base_options import BaseOptions

# Get the absolute path to the model
model_path = Path(__file__).parent / "hand_landmarker.task"

if not model_path.exists():
    raise FileNotFoundError(f"Model not found: {model_path}")

# HandLandmarker options
options = vision.HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=str(model_path.resolve())),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2  # Changed to detect both hands
)

# Create the HandLandmarker
landmarker = vision.HandLandmarker.create_from_options(options)

# Open webcam
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Cannot open camera")
    exit()

canvas = None
# Store previous fingertip positions for both hands
prev_x = [None, None]
prev_y = [None, None]
timestamp = 0

while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)  # Mirror
    if canvas is None:
        canvas = np.zeros_like(frame)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Create MediaPipe Input
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    # Detect hands
    result = landmarker.detect_for_video(mp_image, timestamp)
    timestamp += 1  # Increment timestamp for video mode

    if result.hand_landmarks:
        for i, hand in enumerate(result.hand_landmarks):
            x = int(hand[8].x * frame.shape[1])  # Index fingertip
            y = int(hand[8].y * frame.shape[0])

            cv2.circle(frame, (x, y), 8, (0, 0, 255), -1)

            # Draw line if previous point exists
            if prev_x[i] is not None and prev_y[i] is not None:
                cv2.line(canvas, (prev_x[i], prev_y[i]), (x, y), (255, 255, 255), 4)

            prev_x[i], prev_y[i] = x, y
    else:
        # No hands detected, reset previous points
        prev_x = [None, None]
        prev_y = [None, None]

    # Combine webcam feed with drawing
    combined = cv2.addWeighted(frame, 0.5, canvas, 0.5, 0)
    cv2.imshow("Air Writing", combined)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('c'):
        canvas = np.zeros_like(frame)

cap.release()
cv2.destroyAllWindows()
