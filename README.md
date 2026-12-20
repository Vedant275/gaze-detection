# 🎯 AI Eye Gaze Tracking & Calibration System

A modern, full-stack application for real-time web-based eye gaze detection, personalized calibration, proctoring analysis, and video processing.

---

## 🏛 Project Architecture

This application consists of a **React Frontend** that interfaces with a **Flask Backend** executing computer vision algorithms and a machine learning model to estimate screen-space coordinates.

```mermaid
graph TD
    User([User's Face]) -->|Webcam Stream| WebApp[React Web App]
    WebApp -->|HTTP POST Frame Blobs| Backend[Flask API Server]
    Backend -->|1. Detect Face ROI| HaarCascade[OpenCV Haar Cascade]
    Backend -->|2. Locate Eyes & Iris Centers| DarkPixelScan[Row-Mean Dark Pixel Scan]
    Backend -->|3. Pitch, Yaw, Roll| HeadPose[EMA-Smoothed Head Pose]
    HaarCascade --> ML[RandomForestRegressor]
    DarkPixelScan --> ML
    HeadPose --> ML
    ML -->|4. Return screen coordinates X, Y| WebApp
    WebApp -->|5. Render Glow Gaze Dot| UI[Interactive Screen UI]
```

---

## 🚀 Key Features

*   **🐍 Continuous Path (Snake/Trail) Calibration**: A high-performance calibration system. A target dot moves smoothly along the screen borders (interpolated at 60fps via `requestAnimationFrame`) leaving a fading visual trail. Webcam frames are captured continuously every 150ms and sent to the backend to train a personalized Random Forest model in real time.
*   **🔵 Real-Time Gaze Tracking**: Predicts and overlays a glowing blue dot on your screen exactly where your eyes are looking. Uses **Exponential Moving Average (EMA)** smoothing (`α = 0.3`) on the frontend to deliver a steady, jitter-free cursor.
*   **⚖️ Dual-Model Support**: Instantly detects and displays whether the application is using the baseline **Pre-trained Model** or a personalized **Calibrated Model** tailored specifically to the user's camera angle and seating position.
*   **🛡 Exam Proctoring Demo**: Tracks gaze focus in a simulated examination context. Triggers a fullscreen red border warning and a `"LOOKING AWAY"` alert if the estimated gaze falls off-screen for an extended period.
*   **📼 Video Upload Processing**: Allows users to upload pre-recorded mp4 files. The backend runs frame-by-frame gaze tracking, highlights look-away moments, burns gaze annotations into the frame, and returns the compiled video as a base64 download stream.

---

## 🛠 Tech Stack

*   **Frontend**: React, Axios, Vanilla CSS
*   **Backend**: Flask, Python 3.9+
*   **Computer Vision / ML Pipeline**:
    *   **OpenCV**: Frontal face cascade classifier (`haarcascade_frontalface_default.xml`) to identify the facial bounding box.
    *   **Custom Image Analytics**: A precise, lightweight row-mean darkest pixel scan to find pupil/iris centers inside the eye regions (avoiding bulky libraries like MediaPipe).
    *   **EMA Head Pose Estimator**: Measures Pitch, Yaw, and Roll based on facial feature positions with exponential moving average smoothing.
    *   **scikit-learn**: Random Forest Regressor (`RandomForestRegressor`) mapping eye-gaze and headpose dimensions to screen coordinates.

---

## 📂 Repository Structure

```
gaze-detection/
├── backend/
│   ├── app.py                     # Flask API endpoints & ML training pipeline
│   └── requirements.txt           # Python backend dependencies
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   │   ├── Calibration.js     # Trace-path calibration logic & trail effect
│   │   │   ├── Calibration.css    # Fullscreen overlay & animation styles
│   │   │   ├── LivePrediction.js  # Glowing tracking dot overlay & EMA filtering
│   │   │   ├── Proctoring.js      # Proctoring exam simulation page
│   │   │   └── VideoUpload.js     # Video upload & conversion UI
│   │   └── App.js                 # App layout and tab routing
│   └── package.json               # Node.js frontend dependencies
├── utils/
│   ├── landmarks.py               # Face and eye tracking calculations
│   └── headpose.py                # Head orientation & smoothing calculations
├── data/
│   ├── calibration.csv            # Static calibration dataset (CLI use only)
│   └── output_session.mp4         # Output from predict_video.py
├── gaze_model.pkl                 # Active gaze detection model (overwritten by Web App Calibration)
├── gaze_model_pretrained.pkl      # Backup of the default baseline model
└── README.md                      # Project documentation
```

---

## ⚙️ Installation & Setup

Both servers are pre-configured to run locally. Ensure you have python 3.9+ and Node.js installed.

### 1. Backend Server Setup
From the project root:
```bash
# Activate virtual environment
source .venv/bin/activate

# Start the Flask API server
python backend/app.py
```
The backend server runs on **`http://localhost:5001`**.

### 2. Frontend React Setup
Open a new terminal window, navigate to the `frontend` subdirectory:
```bash
cd frontend

# Install Node modules (if not already done)
npm install

# Start the React development server
npm start
```
The web app will automatically open at **`http://localhost:3000`**.

---

## 📈 ML Calibration Files

*   **Active Model**: **[gaze_model.pkl](file:///Users/vedant/gaze-detection/gaze_model.pkl)** — Stored at the root, updated immediately after the web calibration completes.
*   **Pre-trained Backup**: **[gaze_model_pretrained.pkl](file:///Users/vedant/gaze-detection/gaze_model_pretrained.pkl)** — Automatically saved as a fallback the first time you perform a calibration.

---

## 🔍 Troubleshooting

*   **"No Face Detected" Errors**: Make sure your face is centered in the camera and well-lit. The calibration system requires a valid face landmark reading to record coordinates.
*   **Jittery Tracking**: Perform calibration in the **Calibration** tab. A personalized model takes your exact screen dimensions, seating height, and camera offset into account, which heavily reduces tracking noise.
*   **Camera Permission Refused**: Ensure that no other background process is holding your webcam stream captive and click the browser URL bar padlock to verify permissions.