import cv2
import joblib
import numpy as np
import os
import pandas as pd
import warnings

warnings.filterwarnings("ignore", category=UserWarning, module="google.protobuf")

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
smoother = GazeSmoother(alpha=0.2)

# Define the screen boundaries based on your calibration resolution
SCREEN_W = 1920
SCREEN_H = 1080

# Replace with the path to your recorded video
video_path = "data/recorded_session.mp4" 
if not os.path.exists(video_path):
    print(f"Error: Video file '{video_path}' not found. Please provide a valid video file.")
    exit(1)

cap = cv2.VideoCapture(video_path)

# Get video FPS for realistic playback speed
fps = int(cap.get(cv2.CAP_PROP_FPS))
if fps == 0:
    fps = 30 # Fallback FPS
delay_ms = int(1000 / fps)

# Setup VideoWriter to save the output
frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
output_path = "data/output_session.mp4"
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))
print(f"Saving output video to: {output_path}")

print("Processing video... Press ESC to stop.")

while True:
    ret, frame = cap.read()

    if not ret:
        print("End of video reached.")
        break

    features = tracker.get_features(frame)

    if features:
        pose = headpose.estimate(
            features["landmarks"],
            frame.shape
        )

        if pose:
            X = pd.DataFrame([[
                features["left_iris_x_norm"],
                features["left_iris_y_norm"],
                features["right_iris_x_norm"],
                features["right_iris_y_norm"],
                pose["yaw"],
                pose["pitch"],
                pose["roll"]
            ]], columns=[
                "left_iris_x_norm", "left_iris_y_norm", "right_iris_x_norm", "right_iris_y_norm",
                "yaw", "pitch", "roll"
            ])

            raw_pred = model.predict(X)[0]
            smooth_pred = smoother.smooth(raw_pred[0], raw_pred[1])

            screen_x = int(smooth_pred[0])
            screen_y = int(smooth_pred[1])

            MARGIN = 200
            if 0 <= screen_x <= SCREEN_W and 0 <= screen_y <= SCREEN_H:
                zone = "safe"
                color = (0, 255, 0) # Green
                text = "SAFE"
            elif -MARGIN <= screen_x <= SCREEN_W + MARGIN and -MARGIN <= screen_y <= SCREEN_H + MARGIN:
                zone = "maybe"
                color = (0, 255, 255) # Yellow
                text = "WARNING: LOOKING NEAR EDGE"
            else:
                zone = "outside"
                color = (0, 0, 255) # Red
                text = "ALERT: LOOKING AWAY"

            if zone != "safe":
                cv2.rectangle(frame, (0, 0), (frame_width, frame_height), color, 20)
                cv2.putText(frame, text, (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 2, color, 5)

            # Keep gaze coordinates visible at the bottom for debugging
            cv2.putText(frame, f"Estimated Gaze: ({screen_x}, {screen_y}) | Zone: {text}", (20, frame_height - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    cv2.imshow("Video Detection", frame)

    # Save the frame with annotations to the new video file
    out.write(frame)

    # Wait to match video framerate, or exit if ESC is pressed
    if cv2.waitKey(delay_ms) == 27:
        break

cap.release()
out.release()
cv2.destroyAllWindows()