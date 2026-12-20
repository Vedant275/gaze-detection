import cv2
import numpy as np

NOSE_TIP        = 1
CHIN            = 152
LEFT_EYE_CORNER = 33
RIGHT_EYE_CORNER= 263
LEFT_MOUTH      = 61
RIGHT_MOUTH     = 291


class HeadPoseEstimator:

    def __init__(self):
        self.prev_yaw   = None
        self.prev_pitch = None
        self.prev_roll  = None
        self.max_angle_delta  = 15   # Max degrees per frame
        self.smoothing_factor = 0.3  # Exponential smoothing

    def reset_smoothing(self):
        """
        Reset temporal smoothing state.

        CALL THIS between each calibration point alongside FaceTracker.reset_smoothing().
        The head-pose smoother carries the same contamination problem: when the user
        moves their gaze to a new calibration dot, early angle readings are still a
        blend of the old and new head orientation.
        """
        self.prev_yaw   = None
        self.prev_pitch = None
        self.prev_roll  = None

    def estimate(self, landmarks, frame_shape):
        h, w = frame_shape[:2]

        required_indices = [NOSE_TIP, CHIN, LEFT_EYE_CORNER, RIGHT_EYE_CORNER, LEFT_MOUTH, RIGHT_MOUTH]
        if np.all(landmarks[required_indices] == 0):
            return self._estimate_approximate(landmarks, h, w)

        image_points = np.array([
            landmarks[NOSE_TIP],
            landmarks[CHIN],
            landmarks[LEFT_EYE_CORNER],
            landmarks[RIGHT_EYE_CORNER],
            landmarks[LEFT_MOUTH],
            landmarks[RIGHT_MOUTH]
        ], dtype=np.float64)

        model_points = np.array([
            (0.0,   0.0,   0.0),
            (0.0,  -63.6, -12.5),
            (-43.3, 32.7, -26.0),
            (43.3,  32.7, -26.0),
            (-28.9,-28.9, -24.1),
            (28.9, -28.9, -24.1)
        ])

        focal_length  = w
        camera_matrix = np.array([
            [focal_length, 0,            w / 2],
            [0,            focal_length, h / 2],
            [0,            0,            1    ]
        ], dtype=np.float64)

        dist_coeffs = np.zeros((4, 1))

        success, rotation_vector, _ = cv2.solvePnP(
            model_points, image_points, camera_matrix, dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE
        )

        if not success:
            return self._estimate_approximate(landmarks, h, w)

        rotation_matrix, _ = cv2.Rodrigues(rotation_vector)

        sy       = np.sqrt(rotation_matrix[0, 0] ** 2 + rotation_matrix[1, 0] ** 2)
        singular = sy < 1e-6

        if not singular:
            pitch = np.arctan2(rotation_matrix[2, 1], rotation_matrix[2, 2])
            yaw   = np.arctan2(-rotation_matrix[2, 0], sy)
            roll  = np.arctan2(rotation_matrix[1, 0], rotation_matrix[0, 0])
        else:
            pitch = np.arctan2(-rotation_matrix[1, 2], rotation_matrix[1, 1])
            yaw   = np.arctan2(-rotation_matrix[2, 0], sy)
            roll  = 0

        pitch = np.degrees(pitch)
        yaw   = np.degrees(yaw)
        roll  = np.degrees(roll)

        pitch, yaw, roll = self._smooth_angles(pitch, yaw, roll)

        return {"pitch": float(pitch), "yaw": float(yaw), "roll": float(roll)}

    def _smooth_angles(self, pitch, yaw, roll):
        if self.prev_pitch is None:
            self.prev_pitch, self.prev_yaw, self.prev_roll = pitch, yaw, roll
            return pitch, yaw, roll

        # Clamp unrealistic jumps
        for attr, val, prev in [('pitch', pitch, self.prev_pitch),
                                 ('yaw',   yaw,   self.prev_yaw),
                                 ('roll',  roll,  self.prev_roll)]:
            pass  # handled below

        if abs(pitch - self.prev_pitch) > self.max_angle_delta:
            pitch = self.prev_pitch + np.sign(pitch - self.prev_pitch) * self.max_angle_delta
        if abs(yaw - self.prev_yaw) > self.max_angle_delta:
            yaw = self.prev_yaw + np.sign(yaw - self.prev_yaw) * self.max_angle_delta
        if abs(roll - self.prev_roll) > self.max_angle_delta:
            roll = self.prev_roll + np.sign(roll - self.prev_roll) * self.max_angle_delta

        alpha  = self.smoothing_factor
        pitch  = alpha * pitch + (1 - alpha) * self.prev_pitch
        yaw    = alpha * yaw   + (1 - alpha) * self.prev_yaw
        roll   = alpha * roll  + (1 - alpha) * self.prev_roll

        self.prev_pitch, self.prev_yaw, self.prev_roll = pitch, yaw, roll
        return pitch, yaw, roll

    def _estimate_approximate(self, landmarks, h, w):
        LEFT_IRIS_INDICES  = [474, 475, 476, 477]
        RIGHT_IRIS_INDICES = [469, 470, 471, 472]

        left_pts  = landmarks[LEFT_IRIS_INDICES]
        right_pts = landmarks[RIGHT_IRIS_INDICES]

        left_ix,  left_iy  = np.mean(left_pts[:, 0]),  np.mean(left_pts[:, 1])
        right_ix, right_iy = np.mean(right_pts[:, 0]), np.mean(right_pts[:, 1])

        eye_distance = right_ix - left_ix
        eye_mid_y    = (left_iy + right_iy) / 2

        pitch = (eye_mid_y - h / 2) / (h / 2) * 30
        yaw   = ((left_ix + right_ix) / 2 - w / 2) / (w / 2) * 30
        roll  = ((left_iy - right_iy) / eye_distance * 20) if eye_distance > 0 else 0

        pitch, yaw, roll = self._smooth_angles(pitch, yaw, roll)
        return {"pitch": float(pitch), "yaw": float(yaw), "roll": float(roll)}