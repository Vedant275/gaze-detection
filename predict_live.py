import cv2
import joblib
import numpy as np
import os
import sys

# Add parent directory to path to import from backend
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from backend.app import _make_X, classify_zone, GazeSmoother

from utils.landmarks import FaceTracker
from utils.headpose import HeadPoseEstimator
from utils.smoothing import GazeSmoother

model_path = "gaze_model.pkl"
if not os.path.exists(model_path):
    print(f"Error: Model file '{model_path}' not found. Please run train_model.py first.")
    exit(1)

model = joblib.load(model_path)

tracker = FaceTracker()
headpose = HeadPoseEstimator()
smoother = GazeSmoother(alpha=0.35)


def open_camera(indices=(0, 1, 2, 3)):
    for idx in indices:
        cap = cv2.VideoCapture(idx)
        if cap.isOpened():
            ret, _ = cap.read()
            if ret:
                print(f"Using camera index {idx}")
                return cap
            cap.release()
    return None

cap = open_camera()

if cap is None:
    print("Error: no working camera found. Check camera permissions or try a different device index.")
    exit(1)

while True:

    ret, frame = cap.read()

    if not ret:
        break

    features = tracker.get_features(frame)

    if features:

        pose = headpose.estimate(
            features["landmarks"],
            frame.shape
        )

        if pose:
            X = _make_X(features, pose)

            pred = model.predict(X)[0]
            gx, gy = smoother.smooth(pred[0], pred[1])
            screen_x, screen_y = int(gx), int(gy)

            # Classify zone (assume standard 1920x1080 screen for live debug)
            sw, sh = 1920, 1080
            zone = classify_zone(gx, gy, pose["yaw"], pose["pitch"], sw, sh)

            color = (0, 255, 0) if zone == "safe" else (0, 165, 255) if zone == "medium" else (0, 0, 255)

            cv2.putText(
                frame,
                f"({screen_x}, {screen_y}) [{zone.upper()}]",
                (20,40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                color,
                2
            )

    cv2.imshow("Prediction", frame)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()