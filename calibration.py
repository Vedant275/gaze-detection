import cv2
import csv
import os
import time
import numpy as np
import threading
import sys
import select
import tkinter as tk

# For non-blocking terminal input on Windows
if sys.platform == 'win32':
    import msvcrt

from utils.landmarks import FaceTracker
from utils.headpose import HeadPoseEstimator

tracker = FaceTracker()
headpose = HeadPoseEstimator()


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

root = tk.Tk()
screen_w = root.winfo_screenwidth()
screen_h = root.winfo_screenheight()
root.destroy()

print(f"Detected screen resolution: {screen_w}x{screen_h}")

points = [
    (0, 0),
    (screen_w//2, 0),
    (screen_w, 0),

    (0, screen_h//2),
    (screen_w//2, screen_h//2),
    (screen_w, screen_h//2),

    (0, screen_h),
    (screen_w//2, screen_h),
    (screen_w, screen_h)
]

csv_path = "data/calibration.csv"

os.makedirs("data", exist_ok=True)

with open(csv_path, "w", newline="") as f:

    writer = csv.writer(f)

    writer.writerow([
        "left_iris_x_norm",
        "left_iris_y_norm",
        "right_iris_x_norm",
        "right_iris_y_norm",
        "yaw",
        "pitch",
        "roll",
        "screen_x",
        "screen_y"
    ])

    for idx, (screen_x, screen_y) in enumerate(points):

        print(f"\nPoint {idx+1}/9")
        print("Look at the target and press SPACE in the Target window to capture")

        # create fullscreen target window showing the calibration point
        target_img = np.zeros((screen_h, screen_w, 3), dtype=np.uint8)
        cv2.namedWindow("Target", cv2.WINDOW_NORMAL)
        try:
            cv2.setWindowProperty("Target", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        except Exception:
            pass

        # Add a clickable button and allow ENTER in terminal as alternative triggers
        button_w, button_h = 200, 80
        button_x = screen_w - button_w - 50
        button_y = screen_h - button_h - 50

        capture_event = threading.Event()
        mouse_clicked = {"val": False}

        def mouse_callback(event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN:
                if button_x <= x <= button_x + button_w and button_y <= y <= button_y + button_h:
                    mouse_clicked["val"] = True
                    capture_event.set()

        cv2.setMouseCallback("Target", mouse_callback)

        print("(You can press ENTER in the terminal, click the on-screen button, or press SPACE)")

        waiting = True
        while waiting:
            # non-blocking check for ENTER in terminal
            try:
                if sys.platform == 'win32':
                    if msvcrt.kbhit():
                        key = msvcrt.getch()
                        if key in (b'\r', b'\n'):
                            capture_event.set()
                else:
                    if sys.stdin in select.select([sys.stdin], [], [], 0)[0]:
                        _ = sys.stdin.readline()
                        capture_event.set()
            except Exception:
                pass
            target_img[:] = 0
            cv2.circle(target_img, (screen_x, screen_y), 20, (0, 255, 0), -1)
            # draw button
            cv2.rectangle(target_img, (button_x, button_y), (button_x + button_w, button_y + button_h), (50, 50, 50), -1)
            cv2.putText(target_img, "Capture", (button_x + 30, button_y + 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)
            cv2.imshow("Target", target_img)
            k = cv2.waitKey(50) & 0xFF
            # SPACE (32) or ENTER key (13) to start capture, ESC (27) to abort
            if k == 32 or k == 13 or capture_event.is_set() or mouse_clicked["val"]:
                waiting = False
            elif k == 27:
                print("Calibration aborted")
                cap.release()
                cv2.destroyAllWindows()
                exit(1)

        start = time.time()
        frame_count = 0
        success_count = 0

        while time.time() - start < 2:

            ret, frame = cap.read()

            if not ret:
                continue

            frame_count += 1

            features = tracker.get_features(frame)

            if not features:
                # Diagnostic: log occasional failure to detect face/iris
                if frame_count % 10 == 0:
                    print(f"[calibration] frame {frame_count}: no face/iris detected")
                continue

            pose = headpose.estimate(
                features["landmarks"],
                frame.shape
            )

            if not pose:
                if frame_count % 10 == 0:
                    print(f"[calibration] frame {frame_count}: headpose estimation failed")
                continue

            writer.writerow([
                features["left_iris_x_norm"],
                features["left_iris_y_norm"],
                features["right_iris_x_norm"],
                features["right_iris_y_norm"],
                pose["yaw"],
                pose["pitch"],
                pose["roll"],
                screen_x,
                screen_y
            ])

            success_count += 1

            # Draw feedback on frame
            display_frame = frame.copy()
            
            # Draw iris positions
            cv2.circle(display_frame, 
                      (int(features["left_iris_x"]), int(features["left_iris_y"])), 
                      5, (0, 255, 0), -1)
            cv2.circle(display_frame, 
                      (int(features["right_iris_x"]), int(features["right_iris_y"])), 
                      5, (0, 255, 0), -1)
            
            # Draw head pose angles
            cv2.putText(display_frame, 
                       f"Yaw: {pose['yaw']:.1f}° Pitch: {pose['pitch']:.1f}° Roll: {pose['roll']:.1f}°",
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # Draw success indicator
            cv2.putText(display_frame, 
                       f"Frames: {success_count}/{frame_count}",
                       (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            cv2.imshow("Calibration", display_frame)

            cv2.waitKey(1)

        print(f"  ✓ Captured {success_count}/{frame_count} frames")

cap.release()
cv2.destroyAllWindows()

print("\n" + "="*60)
print("✓ CALIBRATION COMPLETE")
print("="*60)
print(f"\nCalibration data saved to: {csv_path}")
print("\nNext steps:")
print("1. Run: python train_model.py")
print("   This will train your personalized gaze model")
print("\n2. Start the backend:")
print("   cd backend && python app.py")
print("\n3. Start the frontend:")
print("   cd frontend && npm start")
print("\nThen open http://localhost:3000 and try Live Prediction!")
print("="*60)