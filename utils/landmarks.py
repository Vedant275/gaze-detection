import cv2
import numpy as np
import os

LEFT_IRIS  = [474, 475, 476, 477]
RIGHT_IRIS = [469, 470, 471, 472]


class FaceTracker:
    def __init__(self):
        self.use_mediapipe = False
        self.prev_iris_coords = None
        self.max_iris_delta = 50  # Max pixel movement per frame

        try:
            import mediapipe as mp
            from mediapipe.tasks import python
            from mediapipe.tasks.python import vision
            
            task_path = os.path.join(os.path.dirname(__file__), '..', 'face_landmarker.task')
            base_options = python.BaseOptions(model_asset_path=task_path)
            options = vision.FaceLandmarkerOptions(
                base_options=base_options,
                output_face_blendshapes=False,
                output_facial_transformation_matrixes=False,
                num_faces=1)
            
            self.mp_face_mesh = vision.FaceLandmarker.create_from_options(options)
            self.use_mediapipe = True
            print("MediaPipe FaceLandmarker initialised as primary tracker.")
        except Exception as e:
            print(f"MediaPipe unavailable: {e}. Falling back to Haar Cascades.")

        cascade_path = cv2.data.haarcascades
        self.face_cascade = cv2.CascadeClassifier(
            os.path.join(cascade_path, 'haarcascade_frontalface_default.xml')
        )

    def reset_smoothing(self):
        """
        Reset temporal smoothing state.

        CALL THIS between each calibration point so that the smoother doesn't
        carry over iris positions from the previous target.  Without resetting,
        the first ~8 frames at each new dot are a weighted blend of the old and
        new gaze positions, which poisons the training labels and is the single
        biggest accuracy killer in the calibration pipeline.
        """
        self.prev_iris_coords = None

    # ------------------------------------------------------------------
    # Haar-cascade fallback: locate eye-centre by darkest row/column scan
    # ------------------------------------------------------------------
    def _find_eye_center(self, face_gray, col_start, col_end, row_start, row_end):
        roi = face_gray[row_start:row_end, col_start:col_end]
        rh, rw = roi.shape[:2]
        if rh < 2 or rw < 2:
            return (col_start + col_end) // 2, (row_start + row_end) // 2

        blurred = cv2.GaussianBlur(roi, (7, 7), 1.5)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        morph = cv2.morphologyEx(blurred, cv2.MORPH_CLOSE, kernel)

        row_means = morph.mean(axis=1)
        darkest_row = int(np.argmin(row_means))
        r_lo = max(0, darkest_row - 5)
        r_hi = min(rh, darkest_row + 6)

        col_means = morph[r_lo:r_hi, :].mean(axis=0)
        darkest_col = int(np.argmin(col_means))

        return col_start + darkest_col, row_start + darkest_row

    def _validate_iris_coords(self, left_x, left_y, right_x, right_y, face_w):
        inter_iris = abs(right_x - left_x)
        if inter_iris < face_w * 0.25 or inter_iris > face_w * 0.55:
            return False
        if abs(left_y - right_y) > face_w * 0.15:
            return False
        return True

    def _smooth_iris_coords(self, left_x, left_y, right_x, right_y):
        """
        Apply temporal smoothing to iris coordinates.

        NOTE: This smoothing is appropriate for live prediction but should be
        DISABLED for calibration frames by calling reset_smoothing() at the
        start of each calibration point.  See reset_smoothing() docstring.
        """
        if self.prev_iris_coords is None:
            self.prev_iris_coords = (left_x, left_y, right_x, right_y)
            return left_x, left_y, right_x, right_y

        prev_lx, prev_ly, prev_rx, prev_ry = self.prev_iris_coords

        # Revert to previous if jump is unrealistically large (blink / occlusion)
        if (abs(left_x  - prev_lx) > self.max_iris_delta or
            abs(left_y  - prev_ly) > self.max_iris_delta or
            abs(right_x - prev_rx) > self.max_iris_delta or
            abs(right_y - prev_ry) > self.max_iris_delta):
            left_x, left_y, right_x, right_y = self.prev_iris_coords
        else:
            alpha = 0.25
            left_x  = prev_lx * (1 - alpha) + left_x  * alpha
            left_y  = prev_ly * (1 - alpha) + left_y  * alpha
            right_x = prev_rx * (1 - alpha) + right_x * alpha
            right_y = prev_ry * (1 - alpha) + right_y * alpha

        self.prev_iris_coords = (left_x, left_y, right_x, right_y)
        return left_x, left_y, right_x, right_y

    def _calculate_ear(self, landmarks):
        """
        Calculate Eye Aspect Ratio (EAR) to detect blinks.
        Returns the average EAR of both eyes.
        """
        # Left eye vertical (386, 374) and horizontal (362, 263)
        left_v = np.linalg.norm(landmarks[386] - landmarks[374])
        left_h = np.linalg.norm(landmarks[362] - landmarks[263]) + 1e-6
        left_ear = left_v / left_h

        # Right eye vertical (159, 145) and horizontal (33, 133)
        right_v = np.linalg.norm(landmarks[159] - landmarks[145])
        right_h = np.linalg.norm(landmarks[33] - landmarks[133]) + 1e-6
        right_ear = right_v / right_h

        return (left_ear + right_ear) / 2.0

    # ------------------------------------------------------------------
    # Build the standard feature dict from raw coordinates + face box
    # ------------------------------------------------------------------
    @staticmethod
    def _build_features(left_iris_x, left_iris_y,
                        right_iris_x, right_iris_y,
                        face_x, face_y, face_w, face_h,
                        landmarks, frame_w=None, frame_h=None):
        if face_w <= 0 or face_h <= 0:
            return None

        # ── 1. Face-bbox normalised ────────────────────────────────────
        left_iris_x_norm  = (left_iris_x  - face_x) / face_w
        left_iris_y_norm  = (left_iris_y  - face_y) / face_h
        right_iris_x_norm = (right_iris_x - face_x) / face_w
        right_iris_y_norm = (right_iris_y - face_y) / face_h
        inter_iris_ratio  = abs(right_iris_x - left_iris_x) / face_w

        # ── 2. Frame-normalised (direct screen-position proxy) ─────────
        if frame_w and frame_h and frame_w > 0 and frame_h > 0:
            left_iris_x_screen  = left_iris_x  / frame_w
            left_iris_y_screen  = left_iris_y  / frame_h
            right_iris_x_screen = right_iris_x / frame_w
            right_iris_y_screen = right_iris_y / frame_h
        else:
            left_iris_x_screen  = left_iris_x_norm
            left_iris_y_screen  = left_iris_y_norm
            right_iris_x_screen = right_iris_x_norm
            right_iris_y_screen = right_iris_y_norm

        # ── 3. Eye-socket normalised (actual gaze direction) ──────────
        # This is the most informative feature — it captures how far the
        # iris has moved within the eye socket, independent of head distance.
        left_eye_x_ratio  = 0.5
        left_eye_y_ratio  = 0.5
        right_eye_x_ratio = 0.5
        right_eye_y_ratio = 0.5

        if landmarks is not None and len(landmarks) >= 478:
            try:
                re_xs = sorted([landmarks[33][0], landmarks[133][0]])
                re_w  = re_xs[1] - re_xs[0] + 1e-6
                re_yt = min(landmarks[159][1], landmarks[145][1])
                re_h  = abs(landmarks[159][1] - landmarks[145][1]) + 1e-6
                right_eye_x_ratio = float(np.clip((right_iris_x - re_xs[0]) / re_w, -0.2, 1.2))
                right_eye_y_ratio = float(np.clip((right_iris_y - re_yt) / re_h,    -0.2, 1.2))

                le_xs = sorted([landmarks[362][0], landmarks[263][0]])
                le_w  = le_xs[1] - le_xs[0] + 1e-6
                le_yt = min(landmarks[386][1], landmarks[374][1])
                le_h  = abs(landmarks[386][1] - landmarks[374][1]) + 1e-6
                left_eye_x_ratio = float(np.clip((left_iris_x - le_xs[0]) / le_w, -0.2, 1.2))
                left_eye_y_ratio = float(np.clip((left_iris_y - le_yt) / le_h,    -0.2, 1.2))
            except Exception:
                pass

        iris_size = int(face_w * 0.20)

        return {
            "left_iris_x":          float(left_iris_x),
            "left_iris_y":          float(left_iris_y),
            "right_iris_x":         float(right_iris_x),
            "right_iris_y":         float(right_iris_y),
            "left_iris_x_norm":     float(left_iris_x_norm),
            "left_iris_y_norm":     float(left_iris_y_norm),
            "right_iris_x_norm":    float(right_iris_x_norm),
            "right_iris_y_norm":    float(right_iris_y_norm),
            "inter_iris_ratio":     float(inter_iris_ratio),
            "left_eye_x_ratio":     float(left_eye_x_ratio),
            "left_eye_y_ratio":     float(left_eye_y_ratio),
            "right_eye_x_ratio":    float(right_eye_x_ratio),
            "right_eye_y_ratio":    float(right_eye_y_ratio),
            "left_iris_x_screen":   float(left_iris_x_screen),
            "left_iris_y_screen":   float(left_iris_y_screen),
            "right_iris_x_screen":  float(right_iris_x_screen),
            "right_iris_y_screen":  float(right_iris_y_screen),
            "face_x":               float(face_x),
            "face_y":               float(face_y),
            "face_w":               float(face_w),
            "face_h":               float(face_h),
            "iris_center":          np.array([left_iris_x, left_iris_y,
                                             right_iris_x, right_iris_y]),
            "iris_size":            np.array([iris_size, iris_size]),
            "landmarks":            landmarks,
        }

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def get_features(self, frame):
        h, w = frame.shape[:2]

        # ── MediaPipe path ────────────────────────────────────────────
        if self.use_mediapipe:
            try:
                import mediapipe as mp
                rgb     = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                results = self.mp_face_mesh.detect(mp_image)

                if results.face_landmarks:
                    lms = results.face_landmarks[0]

                    pts = np.zeros((478, 2), dtype=np.float32)
                    for idx, lm in enumerate(lms):
                        pts[idx] = [lm.x * w, lm.y * h]

                    face_pts = pts[:468]
                    x_min = max(0,   int(np.min(face_pts[:, 0])))
                    y_min = max(0,   int(np.min(face_pts[:, 1])))
                    x_max = min(w,   int(np.max(face_pts[:, 0])))
                    y_max = min(h,   int(np.max(face_pts[:, 1])))
                    fw, fh = x_max - x_min, y_max - y_min

                    if fw > 0 and fh > 0:
                        left_ix,  left_iy  = pts[473]
                        right_ix, right_iy = pts[468]

                        # Filter out blinks using EAR
                        ear = self._calculate_ear(pts)
                        if ear < 0.10:  # Very conservative threshold for blinks
                            return None

                        if not self._validate_iris_coords(left_ix, left_iy, right_ix, right_iy, fw):
                            return None

                        return self._build_features(
                            left_ix, left_iy, right_ix, right_iy,
                            x_min, y_min, fw, fh, pts,
                            frame_w=w, frame_h=h,
                        )
            except Exception as e:
                print(f"MediaPipe processing error: {e}. Falling back to Haar.")

        # ── Haar-cascade fallback ─────────────────────────────────────
        gray  = cv2.equalizeHist(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        faces = self.face_cascade.detectMultiScale(gray, 1.1, 4, minSize=(60, 60))
        if len(faces) == 0:
            faces = self.face_cascade.detectMultiScale(gray, 1.05, 3, minSize=(40, 40))
        if len(faces) == 0:
            return None

        faces = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)
        x, y, fw, fh = faces[0]

        eye_row_start = int(fh * 0.20)
        eye_row_end   = int(fh * 0.55)
        mid_col       = fw // 2
        face_gray     = gray[y:y + fh, x:x + fw]

        l_xr, l_yr = self._find_eye_center(face_gray, 0,       mid_col, eye_row_start, eye_row_end)
        r_xr, r_yr = self._find_eye_center(face_gray, mid_col, fw,      eye_row_start, eye_row_end)

        left_ix,  left_iy  = x + l_xr, y + l_yr
        right_ix, right_iy = x + r_xr, y + r_yr

        if not self._validate_iris_coords(left_ix, left_iy, right_ix, right_iy, fw):
            return None

        left_ix, left_iy, right_ix, right_iy = self._smooth_iris_coords(
            left_ix, left_iy, right_ix, right_iy
        )

        pts = np.zeros((478, 2), dtype=np.float32)
        for idx in LEFT_IRIS:
            pts[idx] = [left_ix, left_iy]
        for idx in RIGHT_IRIS:
            pts[idx] = [right_ix, right_iy]

        return self._build_features(
            left_ix, left_iy, right_ix, right_iy,
            x, y, fw, fh, pts
        )