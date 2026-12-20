import os
import sys
import cv2
import joblib
import numpy as np
import json
import threading
import base64
import shutil
from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
from io import BytesIO
import warnings
try:
    from sklearn.exceptions import InconsistentVersionWarning
    warnings.filterwarnings("ignore", category=InconsistentVersionWarning)
except ImportError:
    pass
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
try:
    from ultralytics import YOLO
    _YOLO_AVAILABLE = True
except ImportError:
    YOLO = None
    _YOLO_AVAILABLE = False
    print("[WARNING] ultralytics not installed — /proctor-frame device detection will be disabled.")
from sklearn.svm import SVR
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# Add parent directory to path for utils
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.landmarks import FaceTracker
from utils.headpose import HeadPoseEstimator
from utils.smoothing import GazeSmoother

app = Flask(__name__)
CORS(app)


class GazeSmoother:
    """Exponential moving average smoother for gaze coordinates."""
    def __init__(self, alpha=0.2):
        self.alpha = alpha
        self._x = None
        self._y = None

    def smooth(self, x, y):
        if self._x is None:
            self._x, self._y = x, y
        else:
            self._x = self.alpha * x + (1 - self.alpha) * self._x
            self._y = self.alpha * y + (1 - self.alpha) * self._y
        return self._x, self._y

# ── Model paths ───────────────────────────────────────────────────────────────
ROOT_DIR               = os.path.dirname(os.path.dirname(__file__))
model_path             = os.path.join(ROOT_DIR, "gaze_model.pkl")
pretrained_backup_path = os.path.join(ROOT_DIR, "gaze_model_pretrained.pkl")
classifier_path        = os.path.join(ROOT_DIR, "gaze_classifier.pkl")

# Feature columns for the SVR regressor — kept as module-level constant so
# training and prediction always use the exact same set.
FEATURE_COLS = [
    # ── Face-bbox normalised (original) ──
    "left_iris_x_norm",
    "left_iris_y_norm",
    "right_iris_x_norm",
    "right_iris_y_norm",
    "inter_iris_ratio",
    # ── Eye-socket normalised (actual gaze direction) ──
    "left_eye_x_ratio",
    "left_eye_y_ratio",
    "right_eye_x_ratio",
    "right_eye_y_ratio",
    # ── Frame-normalised (direct screen-position proxy) ──
    "left_iris_x_screen",
    "left_iris_y_screen",
    "right_iris_x_screen",
    "right_iris_y_screen",
    # ── Head pose ──
    "yaw",
    "pitch",
    "roll",
]

# Classifier uses ONLY the pure eye-socket ratios — independent of head rotation.
# These 5 features capture exactly how far the iris has moved inside the eye socket.
EYE_FEATURE_COLS = [
    "left_eye_x_ratio",   # 0 = iris at left edge, 1 = iris at right edge of socket
    "left_eye_y_ratio",   # 0 = iris at top lid,   1 = iris at bottom lid
    "right_eye_x_ratio",
    "right_eye_y_ratio",
    "inter_iris_ratio",   # convergence proxy (useful for depth/distance)
]

# ── Load model ────────────────────────────────────────────────────────────────
def _load_model(path):
    if not os.path.exists(path):
        return None, False
    try:
        m = joblib.load(path)
        # Quick validation: try to get feature_names_in_ from the scaler step.
        fn = None
        try:
            fn = m.named_steps['scaler'].feature_names_in_
        except Exception:
            fn = getattr(m, 'feature_names_in_', None)

        if fn is not None and list(fn) != FEATURE_COLS:
            print(f"[Model] WARNING: model at '{path}' has different features — will still load but accuracy may be reduced. Calibrate to fix.")
            # Don't delete — just load anyway so the app can still run
        return m, True
    except Exception as e:
        print(f"[Model] Error loading '{path}': {e}")
        return None, False


model, _ = _load_model(model_path)
is_user_trained = model is not None and os.path.exists(pretrained_backup_path)
if model is None:
    print("No compatible model found. Please calibrate first.")


def _load_classifier(path):
    """Load the gaze direction classifier from disk."""
    if not os.path.exists(path):
        return None
    try:
        clf = joblib.load(path)
        print(f"[Classifier] Loaded from '{path}'.")
        return clf
    except Exception as e:
        print(f"[Classifier] Error loading '{path}': {e}")
        return None


def _build_classifier():
    """Build the Random Forest Classifier pipeline for gaze direction."""
    return Pipeline([
        ('scaler', StandardScaler()),
        ('classifier', RandomForestClassifier(
            n_estimators=200,
            max_depth=8,
            min_samples_leaf=2,
            class_weight='balanced',
            random_state=42,
            n_jobs=-1,
        ))
    ])


# Gaze labels — on_screen means inside the calibrated screen boundary
GAZE_LABELS = ['on_screen', 'left', 'right', 'up', 'down']

gaze_classifier = _load_classifier(classifier_path)
if gaze_classifier is None:
    print("[Classifier] No classifier found — train by completing calibration.")

classifier_lock = threading.Lock()

# How many consecutive off-screen classifications before flagging a violation
OFF_SCREEN_FRAMES_THRESHOLD = 2
# Per-session counter tracked in memory (reset on /reset-tracker)
_off_screen_streak = 0

model_lock    = threading.Lock()
tracker       = FaceTracker()
headpose      = HeadPoseEstimator()
live_smoother = GazeSmoother(alpha=0.35)

# ── YOLO device detector (lazy-loaded on first /proctor-frame call) ───────────
_yolo_model  = None
_yolo_lock   = threading.Lock()

# COCO classes that indicate a cheating risk
CHEATING_CLASSES = {
    "cell phone", "laptop", "tablet", "book",
    "remote", "keyboard",
}

def _get_yolo():
    global _yolo_model
    if not _YOLO_AVAILABLE:
        return None
    if _yolo_model is None:
        with _yolo_lock:
            if _yolo_model is None:          # double-checked locking
                print("[YOLO] Loading YOLOv8-nano model…")
                _yolo_model = YOLO("yolov8n.pt")  # auto-downloads ~6 MB
                print("[YOLO] Model ready.")
    return _yolo_model


# ── Helper: extract normalised features from a frame ─────────────────────────
def _extract(frame):
    """
    Returns (feature_dict, pose_dict) or (None, None) if no face.
    feature_dict contains all FEATURE_COLS values plus raw iris coords.
    """
    features = tracker.get_features(frame)
    if not features:
        return None, None
    pose = headpose.estimate(features["landmarks"], frame.shape)
    return features, pose


def _make_X(features, pose):
    """Build a 1-row DataFrame matching FEATURE_COLS (for SVR regressor)."""
    return pd.DataFrame([[
        features["left_iris_x_norm"],
        features["left_iris_y_norm"],
        features["right_iris_x_norm"],
        features["right_iris_y_norm"],
        features["inter_iris_ratio"],
        features.get("left_eye_x_ratio",    0.5),
        features.get("left_eye_y_ratio",    0.5),
        features.get("right_eye_x_ratio",   0.5),
        features.get("right_eye_y_ratio",   0.5),
        features.get("left_iris_x_screen",  features["left_iris_x_norm"]),
        features.get("left_iris_y_screen",  features["left_iris_y_norm"]),
        features.get("right_iris_x_screen", features["right_iris_x_norm"]),
        features.get("right_iris_y_screen", features["right_iris_y_norm"]),
        pose["yaw"],
        pose["pitch"],
        pose["roll"],
    ]], columns=FEATURE_COLS)


def _make_eye_X(features):
    """Build a 1-row DataFrame matching EYE_FEATURE_COLS (for gaze classifier).
    Uses ONLY the iris-in-socket ratios — no head pose, no absolute pixel coords.
    This makes the classifier independent of head rotation and camera position.
    """
    return pd.DataFrame([[
        features.get("left_eye_x_ratio",  0.5),
        features.get("left_eye_y_ratio",  0.5),
        features.get("right_eye_x_ratio", 0.5),
        features.get("right_eye_y_ratio", 0.5),
        features.get("inter_iris_ratio",  0.45),
    ]], columns=EYE_FEATURE_COLS)

def _build_model():
    """Build the SVR model pipeline used for gaze prediction."""
    return Pipeline([
        ('scaler', StandardScaler()),
        ('regressor', MultiOutputRegressor(
            SVR(kernel='rbf', C=100.0, gamma=0.1, epsilon=0.1)
        ))
    ])


def _generate_synthetic_offscreen(X_on, margin_yaw=18.0, margin_pitch=14.0, n_per_class=40):
    """
    Synthesise off-screen samples by extrapolating head yaw/pitch beyond the
    range observed in the calibration data.  Returns (X_synth, y_synth).

    Strategy:
      - right  : yaw pushed above max_yaw + margin
      - left   : yaw pushed below min_yaw - margin
      - down   : pitch pushed above max_pitch + margin
      - up     : pitch pushed below min_pitch - margin
    Eye-socket ratios are also shifted toward extreme values to mimic the
    iris movement that accompanies each gaze direction.
    """
    yaw_col   = FEATURE_COLS.index('yaw')
    pitch_col = FEATURE_COLS.index('pitch')
    le_x_col  = FEATURE_COLS.index('left_eye_x_ratio')
    re_x_col  = FEATURE_COLS.index('right_eye_x_ratio')
    le_y_col  = FEATURE_COLS.index('left_eye_y_ratio')
    re_y_col  = FEATURE_COLS.index('right_eye_y_ratio')

    min_yaw, max_yaw     = X_on[:, yaw_col].min(),   X_on[:, yaw_col].max()
    min_pitch, max_pitch = X_on[:, pitch_col].min(), X_on[:, pitch_col].max()

    rng = np.random.default_rng(seed=42)

    def _jitter(base_rows, col, target_val, spread=5.0):
        """Copy base rows, set col to target_val + small noise."""
        rows = base_rows.copy()
        rows[:, col] = target_val + rng.normal(0, spread, size=len(rows))
        return rows

    X_parts, y_parts = [], []
    n = min(n_per_class, len(X_on))
    base = X_on[rng.choice(len(X_on), n, replace=(n > len(X_on)))]

    # right — high positive yaw, iris shifted toward right edge of socket
    rows = _jitter(base, yaw_col, max_yaw + margin_yaw)
    rows[:, le_x_col] = np.clip(rows[:, le_x_col] + 0.35, 0.5, 1.2)
    rows[:, re_x_col] = np.clip(rows[:, re_x_col] + 0.35, 0.5, 1.2)
    X_parts.append(rows); y_parts.extend(['right'] * n)

    # left — high negative yaw, iris shifted toward left edge of socket
    rows = _jitter(base, yaw_col, min_yaw - margin_yaw)
    rows[:, le_x_col] = np.clip(rows[:, le_x_col] - 0.35, -0.2, 0.5)
    rows[:, re_x_col] = np.clip(rows[:, re_x_col] - 0.35, -0.2, 0.5)
    X_parts.append(rows); y_parts.extend(['left'] * n)

    # down — high positive pitch, iris shifted toward bottom of socket
    rows = _jitter(base, pitch_col, max_pitch + margin_pitch)
    rows[:, le_y_col] = np.clip(rows[:, le_y_col] + 0.35, 0.5, 1.2)
    rows[:, re_y_col] = np.clip(rows[:, re_y_col] + 0.35, 0.5, 1.2)
    X_parts.append(rows); y_parts.extend(['down'] * n)

    # up — high negative pitch, iris shifted toward top of socket
    rows = _jitter(base, pitch_col, min_pitch - margin_pitch)
    rows[:, le_y_col] = np.clip(rows[:, le_y_col] - 0.35, -0.2, 0.5)
    rows[:, re_y_col] = np.clip(rows[:, re_y_col] - 0.35, -0.2, 0.5)
    X_parts.append(rows); y_parts.extend(['up'] * n)

    return np.vstack(X_parts), np.array(y_parts)

def classify_zone(gx, gy, yaw, pitch, screen_w, screen_h):
    """Classify the gaze point into safe, medium, or danger zones."""
    safe_x_min = screen_w * 0.2
    safe_x_max = screen_w * 0.8
    safe_y_min = screen_h * 0.2
    safe_y_max = screen_h * 0.8
    
    if safe_x_min <= gx <= safe_x_max and safe_y_min <= gy <= safe_y_max:
        return "safe"
    elif 0 <= gx <= screen_w and 0 <= gy <= screen_h:
        return "medium"
    else:
        return "danger"

# =============================================================================
# Routes
# =============================================================================

@app.route('/health', methods=['GET'])
def health():
    return jsonify({"status": "ok", "model_loaded": model is not None,
                    "user_trained": is_user_trained})


@app.route('/model-status', methods=['GET'])
def model_status():
    return jsonify({
        "model_loaded":  model is not None,
        "user_trained":  is_user_trained,
        "message": (
            "Personal model ready" if is_user_trained
            else "No calibration done — please calibrate first" if model is None
            else "Using pre-trained model — calibrate for best accuracy"
        )
    })


@app.route('/reset-model', methods=['POST'])
def reset_model():
    """
    Delete the user-trained model and restore the pretrained baseline.
    Useful for re-calibrating from scratch.
    """
    global model, is_user_trained
    try:
        if os.path.exists(pretrained_backup_path):
            shutil.copy2(pretrained_backup_path, model_path)
            m, _ = _load_model(model_path)
            with model_lock:
                model = m
                is_user_trained = False
            return jsonify({"success": True, "message": "Restored pretrained model."}), 200
        elif os.path.exists(model_path):
            os.remove(model_path)
            with model_lock:
                model = None
                is_user_trained = False
            return jsonify({"success": True, "message": "User model deleted. No pretrained backup available."}), 200
        else:
            return jsonify({"success": True, "message": "No model to reset."}), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/reset-tracker', methods=['POST'])
def reset_tracker():
    """Reset the temporal smoothing state of the face and headpose trackers."""
    global _off_screen_streak
    try:
        if hasattr(tracker, 'reset_smoothing'):
            tracker.reset_smoothing()
        if hasattr(headpose, 'reset_smoothing'):
            headpose.reset_smoothing()
        _off_screen_streak = 0
        return jsonify({"success": True}), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/extract-features', methods=['POST'])
def extract_features():
    """
    Extract gaze features from a webcam frame (used during calibration).
    Returns normalised iris coords + head pose + inter_iris_ratio.
    """
    try:
        if 'image' not in request.files:
            return jsonify({"error": "No image provided"}), 400

        nparr = np.frombuffer(request.files['image'].read(), np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if frame is None:
            return jsonify({"error": "Could not decode image"}), 400

        features, pose = _extract(frame)
        if features is None:
            return jsonify({"face_detected": False}), 200

        return jsonify({
            "face_detected":         True,
            # Raw pixel coords (kept for backwards compat / debug)
            "left_iris_x":           float(features["left_iris_x"]),
            "left_iris_y":           float(features["left_iris_y"]),
            "right_iris_x":          float(features["right_iris_x"]),
            "right_iris_y":          float(features["right_iris_y"]),
            # Face-bbox normalised
            "left_iris_x_norm":      float(features["left_iris_x_norm"]),
            "left_iris_y_norm":      float(features["left_iris_y_norm"]),
            "right_iris_x_norm":     float(features["right_iris_x_norm"]),
            "right_iris_y_norm":     float(features["right_iris_y_norm"]),
            "inter_iris_ratio":      float(features["inter_iris_ratio"]),
            # Eye-socket normalised (actual gaze direction)
            "left_eye_x_ratio":      float(features.get("left_eye_x_ratio",  0.5)),
            "left_eye_y_ratio":      float(features.get("left_eye_y_ratio",  0.5)),
            "right_eye_x_ratio":     float(features.get("right_eye_x_ratio", 0.5)),
            "right_eye_y_ratio":     float(features.get("right_eye_y_ratio", 0.5)),
            # Frame-normalised (screen-position proxy)
            "left_iris_x_screen":    float(features.get("left_iris_x_screen",  features["left_iris_x_norm"])),
            "left_iris_y_screen":    float(features.get("left_iris_y_screen",  features["left_iris_y_norm"])),
            "right_iris_x_screen":   float(features.get("right_iris_x_screen", features["right_iris_x_norm"])),
            "right_iris_y_screen":   float(features.get("right_iris_y_screen", features["right_iris_y_norm"])),
            # Head pose
            "yaw":                   float(pose["yaw"]),
            "pitch":                 float(pose["pitch"]),
            "roll":                  float(pose["roll"]),
        }), 200

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/predict-frame', methods=['POST'])
def predict_frame():
    """Predict gaze on a single image frame."""
    try:
        if 'image' not in request.files:
            return jsonify({"error": "No image provided"}), 400

        nparr = np.frombuffer(request.files['image'].read(), np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if frame is None:
            return jsonify({"error": "Could not decode image"}), 400

        features, pose = _extract(frame)

        if features is None:
            return jsonify({
                "success":      False,
                "face_detected": False,
                "message":      "No face detected in frame",
                "gaze_point":   None,
            }), 200

        X = _make_X(features, pose)

        if model is not None:
            raw_point  = model.predict(X)[0]
            gaze_point = live_smoother.smooth(raw_point[0], raw_point[1])
            gaze_point = [gaze_point[0], gaze_point[1]]
        else:
            gaze_point = None

        return jsonify({
            "success":       True,
            "face_detected": True,
            "gaze_point":    gaze_point,
            "head_pose": {
                "pitch": float(pose["pitch"]),
                "yaw":   float(pose["yaw"]),
                "roll":  float(pose["roll"]),
            },
        }), 200

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/calibration-points', methods=['GET'])
def get_calibration_points():
    """
    Return a 16-point 4×4 grid that spans the FULL screen.
    Minimal 8-px padding just enough to avoid CSS overflow.
    """
    try:
        sw = request.args.get('width',  1920, type=int)
        sh = request.args.get('height', 1080, type=int)

        # PAD must be at least half the dot diameter (10 px) plus a safety margin
        # so the dot circle is never clipped by the viewport edge.
        # 40 px gives a comfortable visible margin on all sides.
        PAD = 40

        # Five evenly-spaced columns and rows spanning the full screen (5×5 = 25 pts)
        xs = [PAD,
              PAD + (sw - 2 * PAD) // 4,
              PAD + 2 * (sw - 2 * PAD) // 4,
              PAD + 3 * (sw - 2 * PAD) // 4,
              sw - PAD]
        ys = [PAD,
              PAD + (sh - 2 * PAD) // 4,
              PAD + 2 * (sh - 2 * PAD) // 4,
              PAD + 3 * (sh - 2 * PAD) // 4,
              sh - PAD]

        points = [[x, y] for y in ys for x in xs]  # 25 points, row-major

        return jsonify({
            "points":        points,
            "screen_width":  sw,
            "screen_height": sh,
        }), 200

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/calibration-data', methods=['POST'])
def calibration_data():
    """
    Train a personal gaze model from calibration samples.

    Expects JSON:
    {
      "screen_width":  int,
      "screen_height": int,
      "samples": [
        {
          "screen_x": float, "screen_y": float,
          "features": {
            "left_iris_x_norm": float, "left_iris_y_norm": float,
            "right_iris_x_norm": float, "right_iris_y_norm": float,
            "inter_iris_ratio": float,
            "yaw": float, "pitch": float, "roll": float
          }
        }, ...
      ]
    }
    """
    global model, is_user_trained

    try:
        data    = request.json
        samples = data.get('samples', [])
        MIN_SAMPLES = 16  # at least 1 per calibration point

        if len(samples) < MIN_SAMPLES:
            return jsonify({
                "success": False,
                "message": f"Not enough samples ({len(samples)}). Need at least {MIN_SAMPLES}."
            }), 400

        X_rows, y_rows = [], []
        for s in samples:
            f = s.get('features', {})
            if not f:
                continue
            # Accept both old (raw) and new (normalised) feature sets
            l_x  = f.get('left_iris_x_norm',    f.get('left_iris_x'))
            l_y  = f.get('left_iris_y_norm',    f.get('left_iris_y'))
            r_x  = f.get('right_iris_x_norm',   f.get('right_iris_x'))
            r_y  = f.get('right_iris_y_norm',   f.get('right_iris_y'))
            iir  = f.get('inter_iris_ratio',    0.45)
            if any(v is None for v in [l_x, l_y, r_x, r_y]):
                continue
            # Eye-socket ratios (NEW — fallback neutral 0.5 for old clients)
            le_x = f.get('left_eye_x_ratio',    0.5)
            le_y = f.get('left_eye_y_ratio',    0.5)
            re_x = f.get('right_eye_x_ratio',   0.5)
            re_y = f.get('right_eye_y_ratio',   0.5)
            # Frame-normalised iris (NEW — fallback to face-bbox norm)
            lsx  = f.get('left_iris_x_screen',  l_x)
            lsy  = f.get('left_iris_y_screen',  l_y)
            rsx  = f.get('right_iris_x_screen', r_x)
            rsy  = f.get('right_iris_y_screen', r_y)
            X_rows.append([
                l_x, l_y, r_x, r_y, iir,
                le_x, le_y, re_x, re_y,
                lsx, lsy, rsx, rsy,
                f['yaw'], f['pitch'], f['roll'],
            ])
            y_rows.append([s['screen_x'], s['screen_y']])

        if len(X_rows) < MIN_SAMPLES:
            return jsonify({
                "success": False,
                "message": f"Only {len(X_rows)} valid samples after filtering. Need ≥{MIN_SAMPLES}."
            }), 400

        X = np.array(X_rows, dtype=np.float64)
        y = np.array(y_rows, dtype=np.float64)

        print(f"[Calibration] Training on {len(X_rows)} samples with features: {FEATURE_COLS}")

        new_model = _build_model()
        # Fit with a DataFrame so sklearn records feature names automatically
        import pandas as pd_train
        X_df = pd_train.DataFrame(X, columns=FEATURE_COLS)
        new_model.fit(X_df, y)

        # Backup original model once
        if not os.path.exists(pretrained_backup_path) and os.path.exists(model_path):
            shutil.copy2(model_path, pretrained_backup_path)
            print(f"[Calibration] Pretrained backup saved to {pretrained_backup_path}")

        joblib.dump(new_model, model_path)
        with model_lock:
            model = new_model
            is_user_trained = True

        print(f"[Calibration] Done. Model ready.")
        return jsonify({
            "success":      True,
            "samples_used": len(X_rows),
            "message":      f"Model trained on {len(X_rows)} samples!"
        }), 200

    except Exception as e:
        print(f"[Calibration] Error: {e}")
        return jsonify({"error": str(e)}), 500


@app.route('/calibration-data-classifier', methods=['POST'])
def calibration_data_classifier():
    """
    Train the gaze direction classifier from the same calibration samples.

    Expects the same JSON body as /calibration-data.
    Automatically synthesises off-screen samples so no extra calibration
    step is needed from the user.
    """
    global gaze_classifier

    try:
        data    = request.json
        samples = data.get('samples', [])
        MIN_SAMPLES = 16

        if len(samples) < MIN_SAMPLES:
            return jsonify({
                "success": False,
                "message": f"Not enough samples ({len(samples)}). Need at least {MIN_SAMPLES}."
            }), 400

        X_rows = []
        for s in samples:
            f = s.get('features', {})
            if not f:
                continue
            l_x  = f.get('left_iris_x_norm',    f.get('left_iris_x'))
            l_y  = f.get('left_iris_y_norm',    f.get('left_iris_y'))
            r_x  = f.get('right_iris_x_norm',   f.get('right_iris_x'))
            r_y  = f.get('right_iris_y_norm',   f.get('right_iris_y'))
            if any(v is None for v in [l_x, l_y, r_x, r_y]):
                continue
            iir  = f.get('inter_iris_ratio',    0.45)
            le_x = f.get('left_eye_x_ratio',    0.5)
            le_y = f.get('left_eye_y_ratio',    0.5)
            re_x = f.get('right_eye_x_ratio',   0.5)
            re_y = f.get('right_eye_y_ratio',   0.5)
            lsx  = f.get('left_iris_x_screen',  l_x)
            lsy  = f.get('left_iris_y_screen',  l_y)
            rsx  = f.get('right_iris_x_screen', r_x)
            rsy  = f.get('right_iris_y_screen', r_y)
            X_rows.append([
                l_x, l_y, r_x, r_y, iir,
                le_x, le_y, re_x, re_y,
                lsx, lsy, rsx, rsy,
                f['yaw'], f['pitch'], f['roll'],
            ])

        if len(X_rows) < MIN_SAMPLES:
            return jsonify({
                "success": False,
                "message": f"Only {len(X_rows)} valid samples after filtering."
            }), 400

        X_on = np.array(X_rows, dtype=np.float64)
        y_on = np.array(['on_screen'] * len(X_on))

        # Synthesise off-screen samples from boundary extrapolation
        X_off, y_off = _generate_synthetic_offscreen(X_on)

        X_all = np.vstack([X_on, X_off])
        y_all = np.concatenate([y_on, y_off])

        print(f"[Classifier] Training on {len(X_on)} on-screen + {len(X_off)} synthetic off-screen samples.")

        clf = _build_classifier()
        X_df = pd.DataFrame(X_all, columns=FEATURE_COLS)
        clf.fit(X_df, y_all)

        joblib.dump(clf, classifier_path)
        with classifier_lock:
            gaze_classifier = clf

        classes = list(clf.named_steps['classifier'].classes_)
        print(f"[Classifier] Done. Classes: {classes}")
        return jsonify({
            "success":           True,
            "on_screen_samples": len(X_on),
            "synthetic_samples": len(X_off),
            "classes":           classes,
            "message":           f"Gaze classifier trained on {len(X_all)} total samples!"
        }), 200

    except Exception as e:
        print(f"[Classifier] Error: {e}")
        return jsonify({"error": str(e)}), 500


@app.route('/calibration-offscreen', methods=['POST'])
def calibration_offscreen():
    """
    Train the eye-gaze classifier from REAL captured off-screen samples.

    Expects JSON:
    {
      "on_screen_features": [ feature_dict, ... ],   # from Phase 1 calibration
      "offscreen": {
        "left":  [ feature_dict, ... ],
        "right": [ feature_dict, ... ],
        "up":    [ feature_dict, ... ],
        "down":  [ feature_dict, ... ]
      }
    }
    Each feature_dict must contain at minimum the EYE_FEATURE_COLS keys.
    """
    global gaze_classifier
    try:
        data          = request.json
        on_screen_raw = data.get('on_screen_features', [])
        offscreen_raw = data.get('offscreen', {})

        def eye_row(f):
            """Extract the 5 eye-socket features from a feature dict."""
            return [
                float(f.get('left_eye_x_ratio',  0.5)),
                float(f.get('left_eye_y_ratio',  0.5)),
                float(f.get('right_eye_x_ratio', 0.5)),
                float(f.get('right_eye_y_ratio', 0.5)),
                float(f.get('inter_iris_ratio',  0.45)),
            ]

        X_rows, y_rows = [], []

        # ── On-screen samples from Phase 1 ──────────────────────────────────────
        for f in on_screen_raw:
            # Phase 1 samples carry features nested under 'features' key
            feat = f.get('features', f)
            X_rows.append(eye_row(feat))
            y_rows.append('on_screen')

        # ── Real off-screen samples from Phase 2 ──────────────────────────────
        for direction in ['left', 'right', 'up', 'down']:
            dir_samples = offscreen_raw.get(direction, [])
            for f in dir_samples:
                X_rows.append(eye_row(f))
                y_rows.append(direction)

        MIN_SAMPLES = 20
        if len(X_rows) < MIN_SAMPLES:
            return jsonify({
                'success': False,
                'message': f'Only {len(X_rows)} valid samples. Need at least {MIN_SAMPLES}.'
            }), 400

        from collections import Counter
        class_counts = dict(Counter(y_rows))
        print(f"[Offscreen Classifier] Training on: {class_counts}")

        X_df = pd.DataFrame(X_rows, columns=EYE_FEATURE_COLS)
        y    = np.array(y_rows)

        clf = _build_classifier()
        clf.fit(X_df, y)

        joblib.dump(clf, classifier_path)
        with classifier_lock:
            gaze_classifier = clf

        classes = list(clf.named_steps['classifier'].classes_)
        print(f"[Offscreen Classifier] Done. Classes trained: {classes}")

        return jsonify({
            'success':      True,
            'class_counts': class_counts,
            'classes':      classes,
            'message':      f'Eye-gaze classifier trained with real data! ({len(X_rows)} total samples)',
        }), 200

    except Exception as e:
        print(f"[Offscreen Classifier] Error: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/gaze-classify', methods=['POST'])
def gaze_classify():
    """
    Classify the gaze direction from a single webcam frame.
    Returns:
      {
        "face_detected": bool,
        "label": "on_screen" | "left" | "right" | "up" | "down" | null,
        "confidence": float | null,
        "classifier_ready": bool
      }
    """
    try:
        if 'image' not in request.files:
            return jsonify({"error": "No image provided"}), 400

        nparr = np.frombuffer(request.files['image'].read(), np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if frame is None:
            return jsonify({"error": "Could not decode image"}), 400

        features, pose = _extract(frame)
        if features is None:
            return jsonify({
                "face_detected":    False,
                "label":            None,
                "confidence":       None,
                "classifier_ready": gaze_classifier is not None,
            }), 200

        if gaze_classifier is None:
            return jsonify({
                "face_detected":    True,
                "label":            None,
                "confidence":       None,
                "classifier_ready": False,
            }), 200

        X = _make_eye_X(features)
        with classifier_lock:
            proba  = gaze_classifier.predict_proba(X)[0]
            label  = gaze_classifier.predict(X)[0]
            conf   = float(np.max(proba))

        return jsonify({
            "face_detected":    True,
            "label":            label,
            "confidence":       round(conf, 3),
            "classifier_ready": True,
        }), 200

    except Exception as e:
        print(f"[gaze-classify] Error: {e}")
        return jsonify({"error": str(e)}), 500


@app.route('/proctor-frame', methods=['POST'])
def proctor_frame():
    """
    Analyse a single webcam frame for proctoring violations.
    Returns:
      {
        "face_count": int,
        "multiple_faces": bool,
        "devices_detected": [str, ...],
        "any_device": bool,
        "gaze_label": str | null,
        "gaze_confidence": float | null,
        "looking_away": bool,
        "violations": [str, ...]
      }
    """
    global _off_screen_streak
    try:
        if 'image' not in request.files:
            return jsonify({"error": "No image provided"}), 400

        nparr  = np.frombuffer(request.files['image'].read(), np.uint8)
        frame  = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if frame is None:
            return jsonify({"error": "Could not decode image"}), 400

        violations       = []
        devices_detected = []

        # ── 1. Multi-face detection (Haar cascade, already available) ─────────
        gray  = cv2.equalizeHist(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        faces = tracker.face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=4, minSize=(60, 60)
        )
        face_count     = len(faces)
        multiple_faces = face_count > 1
        if multiple_faces:
            violations.append(f"Multiple faces detected ({face_count})")
        elif face_count == 0:
            violations.append("No face detected")

        # ── 2. Device detection (YOLOv8-nano) ────────────────────────────────
        yolo = _get_yolo()
        if yolo is not None:
            results = yolo(frame, verbose=False, conf=0.40)[0]
            for box in results.boxes:
                cls_id   = int(box.cls[0])
                cls_name = results.names[cls_id].lower()
                if cls_name in CHEATING_CLASSES:
                    devices_detected.append(cls_name)

        devices_detected = list(dict.fromkeys(devices_detected))
        any_device       = len(devices_detected) > 0
        if any_device:
            violations.append(f"Device detected: {', '.join(devices_detected)}")

        # ── 3. Gaze direction classification ─────────────────────────────────
        gaze_label      = None
        gaze_confidence = None
        looking_away    = False

        if gaze_classifier is not None and face_count == 1:
            try:
                features, _ = _extract(frame)
                if features is not None:
                    X_clf = _make_eye_X(features)
                    with classifier_lock:
                        proba       = gaze_classifier.predict_proba(X_clf)[0]
                        gaze_label  = gaze_classifier.predict(X_clf)[0]
                        gaze_confidence = round(float(np.max(proba)), 3)

                    if gaze_label != 'on_screen':
                        _off_screen_streak += 1
                    else:
                        _off_screen_streak = 0

                    if _off_screen_streak >= OFF_SCREEN_FRAMES_THRESHOLD:
                        looking_away = True
                        direction    = gaze_label.replace('_', ' ').title()
                        violations.append(f"Looking Away ({direction}) — {int(gaze_confidence * 100)}% confidence")
            except Exception as clf_err:
                print(f"[Proctor/gaze] Classification error: {clf_err}")

        return jsonify({
            "face_count":       face_count,
            "multiple_faces":   multiple_faces,
            "devices_detected": devices_detected,
            "any_device":       any_device,
            "gaze_label":       gaze_label,
            "gaze_confidence":  gaze_confidence,
            "looking_away":     looking_away,
            "violations":       violations,
        }), 200

    except Exception as e:
        print(f"[Proctor] Error: {e}")
        return jsonify({"error": str(e)}), 500


@app.route('/process-video', methods=['POST'])
def process_video():
    """
    Process an uploaded video file frame by frame using the calibrated gaze model.

    Form data:
      - video        : video file (multipart)
      - screen_width : int (default 1920)
      - screen_height: int (default 1080)
      - frame_skip   : int (default 2 — analyse every Nth frame for speed)
      - gaze_conf_threshold: float (default 0.80 — only log gaze >= this confidence)

    Returns JSON with:
      - gaze_records    : list of high-confidence gaze events (>= threshold)
      - object_events   : list of ALL YOLO object detections (no confidence filter)
      - video_base64    : base64-encoded annotated MP4
      - summary         : aggregated statistics
    """
    import tempfile

    try:
        if 'video' not in request.files:
            return jsonify({"error": "No video file provided"}), 400

        video_file   = request.files['video']
        screen_w     = int(request.form.get('screen_width',  1920))
        screen_h     = int(request.form.get('screen_height', 1080))
        frame_skip   = max(1, int(request.form.get('frame_skip', 2)))
        conf_thresh  = float(request.form.get('gaze_conf_threshold', 0.80))

        # ── Save upload to a temp file ─────────────────────────────────────────
        suffix = os.path.splitext(video_file.filename or 'video.mp4')[1] or '.mp4'
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_in:
            video_file.save(tmp_in.name)
            input_path = tmp_in.name

        with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as tmp_out:
            output_path = tmp_out.name

        try:
            cap = cv2.VideoCapture(input_path)
            if not cap.isOpened():
                return jsonify({"error": "Could not open video file"}), 400

            fps          = cap.get(cv2.CAP_PROP_FPS) or 30.0
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            frame_w      = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            frame_h      = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            duration_sec = total_frames / fps if fps > 0 else 0

            # 'avc1' is H.264, which is required for HTML5 <video> support in browsers
            fourcc = cv2.VideoWriter_fourcc(*'avc1')
            writer = cv2.VideoWriter(output_path, fourcc, fps, (frame_w, frame_h))

            # Results accumulators
            gaze_records   = []   # only >= conf_thresh
            object_events  = []   # ALL YOLO detections

            # Stats
            frames_with_face     = 0
            frames_processed     = 0
            direction_counts     = {}
            on_screen_count      = 0

            # Throttling
            last_gaze_log_time   = {}      # { direction: timestamp_sec }
            last_object_log_time = -10.0

            # Annotation colours
            ZONE_COLOURS = {
                "safe":    (0,   220,  80),   # green
                "medium":  (0,   200, 255),   # yellow
                "danger":  (0,    40, 255),   # red
            }
            DIR_LABELS = {
                "on_screen": "ON SCREEN",
                "left":      "LOOKING LEFT",
                "right":     "LOOKING RIGHT",
                "up":        "LOOKING UP",
                "down":      "LOOKING DOWN",
            }

            frame_idx = 0
            video_smoother = GazeSmoother(alpha=0.35)

            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                annotated = frame.copy()

                # ── Timestamp overlay (always) ─────────────────────────────────
                ts_sec  = frame_idx / fps
                minutes = int(ts_sec // 60)
                seconds = ts_sec % 60
                ts_str  = f"{minutes:02d}:{seconds:05.2f}"
                cv2.putText(annotated, ts_str,
                            (12, frame_h - 18),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)

                # ── YOLO object detection (every frame) ────────────────────────
                # Only log/draw objects that are suspicious in an exam context.
                # Everything else (person, furniture, household items) is skipped.
                SKIP_CLASSES = {
                    # People (always present, not suspicious)
                    "person",
                    # Furniture & fixtures
                    "chair", "couch", "sofa", "bench", "bed",
                    "dining table", "table", "desk",
                    "potted plant", "plant",
                    "door", "window", "wall", "floor", "curtain", "carpet",
                    # Household appliances
                    "refrigerator", "microwave", "oven", "sink", "toaster",
                    "toilet", "hair drier", "toothbrush",
                    # Decor / miscellaneous
                    "vase", "clock", "teddy bear", "scissors",
                    # Large screens (not portable — less suspicious)
                    "tv",
                }
                yolo = _get_yolo()
                frame_objects = []
                if yolo is not None:
                    try:
                        yolo_results = yolo(frame, verbose=False, conf=0.30)[0]
                        for box in yolo_results.boxes:
                            cls_id   = int(box.cls[0])
                            cls_name = yolo_results.names[cls_id].lower()
                            obj_conf = float(box.conf[0])

                            # Skip irrelevant classes
                            if cls_name in SKIP_CLASSES:
                                continue

                            frame_objects.append({
                                "object":     cls_name,
                                "confidence": round(obj_conf, 3),
                            })
                            # Draw detection box on annotated frame
                            x1, y1, x2, y2 = map(int, box.xyxy[0])
                            cv2.rectangle(annotated, (x1, y1), (x2, y2), (255, 160, 0), 2)
                            cv2.putText(annotated,
                                        f"{cls_name} {obj_conf:.0%}",
                                        (x1, max(y1 - 8, 16)),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 160, 0), 2, cv2.LINE_AA)

                        if frame_objects and (ts_sec - last_object_log_time >= 10.0):
                            last_object_log_time = ts_sec
                            object_events.append({
                                "frame":         frame_idx,
                                "timestamp_sec": round(ts_sec, 3),
                                "timestamp_str": ts_str,
                                "objects":       frame_objects,
                            })
                    except Exception as yolo_err:
                        print(f"[process-video/yolo] frame {frame_idx}: {yolo_err}")

                # ── Gaze analysis (every Nth frame) ────────────────────────────
                if frame_idx % frame_skip == 0:
                    frames_processed += 1
                    features, pose = _extract(frame)

                    if features is not None:
                        frames_with_face += 1

                        # Regressor → gaze coordinates
                        gaze_x, gaze_y = None, None
                        if model is not None:
                            try:
                                X      = _make_X(features, pose)
                                raw    = model.predict(X)[0]
                                smooth = video_smoother.smooth(raw[0], raw[1])
                                gaze_x = round(float(smooth[0]), 1)
                                gaze_y = round(float(smooth[1]), 1)
                            except Exception:
                                pass

                        # Classifier → direction + confidence
                        direction     = None
                        dir_conf      = None
                        zone          = None

                        if gaze_classifier is not None:
                            try:
                                X_eye  = _make_eye_X(features)
                                with classifier_lock:
                                    proba     = gaze_classifier.predict_proba(X_eye)[0]
                                    direction = gaze_classifier.predict(X_eye)[0]
                                    dir_conf  = round(float(np.max(proba)), 3)
                            except Exception:
                                pass

                        if gaze_x is not None and gaze_y is not None:
                            zone = classify_zone(gaze_x, gaze_y, pose["yaw"], pose["pitch"], screen_w, screen_h)

                        # ── Draw gaze annotation on frame ──────────────────────
                        col = ZONE_COLOURS.get(zone, (200, 200, 200)) if zone else (200, 200, 200)

                        # Coloured border based on zone
                        if zone and zone != "safe":
                            border = 12 if zone == "medium" else 20
                            cv2.rectangle(annotated, (0, 0), (frame_w, frame_h), col, border)

                        # Gaze label top-left
                        dir_text = DIR_LABELS.get(direction, direction or "NO FACE") if direction else "NO FACE"
                        conf_text = f"  {dir_conf:.0%}" if dir_conf is not None else ""
                        cv2.putText(annotated,
                                    dir_text + conf_text,
                                    (12, 40),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, col, 2, cv2.LINE_AA)

                        # Gaze point indicator (minimap in top-right corner)
                        if gaze_x is not None:
                            MAP_W, MAP_H = 120, 68
                            MAP_X = frame_w - MAP_W - 10
                            MAP_Y = 10
                            cv2.rectangle(annotated, (MAP_X, MAP_Y), (MAP_X + MAP_W, MAP_Y + MAP_H), (60, 60, 60), -1)
                            cv2.rectangle(annotated, (MAP_X, MAP_Y), (MAP_X + MAP_W, MAP_Y + MAP_H), (160, 160, 160), 1)
                            dot_x = MAP_X + int(np.clip(gaze_x / screen_w, 0, 1) * MAP_W)
                            dot_y = MAP_Y + int(np.clip(gaze_y / screen_h, 0, 1) * MAP_H)
                            cv2.circle(annotated, (dot_x, dot_y), 6, col, -1)

                        # ── Only log gaze if: direction is off-screen (not on_screen)
                        #    AND confidence >= threshold (default 0.80)
                        OFF_SCREEN_DIRS = {"left", "right", "up", "down"}
                        if (direction is not None
                                and dir_conf is not None
                                and direction in OFF_SCREEN_DIRS
                                and dir_conf >= conf_thresh):
                            direction_counts[direction] = direction_counts.get(direction, 0) + 1

                            # Throttle: Only log the SAME direction once every 10 seconds
                            if ts_sec - last_gaze_log_time.get(direction, -10.0) >= 10.0:
                                last_gaze_log_time[direction] = ts_sec
                                gaze_records.append({
                                    "frame":         frame_idx,
                                    "timestamp_sec": round(ts_sec, 3),
                                    "timestamp_str": ts_str,
                                    "face_detected": True,
                                    "gaze_x":        gaze_x,
                                    "gaze_y":        gaze_y,
                                    "direction":     direction,
                                    "direction_confidence": dir_conf,
                                    "zone":          zone,
                                    "head_pose": {
                                        "pitch": round(float(pose["pitch"]), 2),
                                        "yaw":   round(float(pose["yaw"]),   2),
                                        "roll":  round(float(pose["roll"]),  2),
                                    },
                                })

                writer.write(annotated)
                frame_idx += 1

            cap.release()
            writer.release()

            # ── Get output filename ───────────────────────────────────────────
            video_filename = os.path.basename(output_path)

            # ── Summary stats ──────────────────────────────────────────────────
            total_logged   = len(gaze_records)
            on_screen_pct  = round((on_screen_count / total_logged * 100), 1) if total_logged else 0
            off_screen_pct = round(100 - on_screen_pct, 1) if total_logged else 0
            face_det_pct   = round((frames_with_face / frames_processed * 100), 1) if frames_processed else 0

            summary = {
                "total_frames":      total_frames,
                "frames_processed":  frames_processed,
                "fps":               round(fps, 2),
                "duration_seconds":  round(duration_sec, 2),
                "gaze_conf_threshold_used": conf_thresh,
                "on_screen_pct":     on_screen_pct,
                "off_screen_pct":    off_screen_pct,
                "face_detected_pct": face_det_pct,
                "direction_counts":  direction_counts,
                "total_object_events": len(object_events),
            }

            return jsonify({
                "success":        True,
                "video_url":      f"/download-video/{video_filename}",
                "gaze_records":   gaze_records,
                "object_events":  object_events,
                "summary":        summary,
            }), 200


        finally:
            # Clean up input temp file only (keep output so frontend can download)
            try:
                os.unlink(input_path)
            except Exception:
                pass

    except Exception as e:
        import traceback
        print(f"[process-video] Error: {e}\n{traceback.format_exc()}")
        return jsonify({"error": str(e), "traceback": traceback.format_exc()}), 500

@app.route('/download-video/<filename>', methods=['GET'])
def serve_video(filename):
    import tempfile
    from flask import send_from_directory
    directory = tempfile.gettempdir()
    return send_from_directory(directory, filename)

if __name__ == '__main__':
    app.run(debug=False, host='0.0.0.0', port=5001, use_reloader=False)
