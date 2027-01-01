from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np


class HandTracker:
    """MediaPipe video-mode hand landmark detector and visualizer."""

    HAND_CONNECTIONS = [
        (0, 1), (1, 2), (2, 3), (3, 4),
        (0, 5), (5, 6), (6, 7), (7, 8),
        (5, 9), (9, 10), (10, 11), (11, 12),
        (9, 13), (13, 14), (14, 15), (15, 16),
        (13, 17), (17, 18), (18, 19), (19, 20),
        (0, 17),
    ]

    def __init__(self, max_hands=1):
        if max_hands < 1:
            raise ValueError("max_hands doit être supérieur ou égal à 1.")

        root = Path(__file__).resolve().parents[2]
        self.model_path = root / "models" / "hand_landmarker.task"
        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"Modèle MediaPipe introuvable : {self.model_path}. "
                "Télécharge hand_landmarker.task et place-le dans models/."
            )

        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(
                model_asset_path=str(self.model_path)
            ),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=max_hands,
            min_hand_detection_confidence=0.6,
            min_hand_presence_confidence=0.6,
            min_tracking_confidence=0.6,
        )
        self.detector = mp.tasks.vision.HandLandmarker.create_from_options(options)
        self.last_timestamp_ms = -1

    def process(self, frame, timestamp_ms):
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            raise ValueError("Frame vidéo vide ou invalide.")
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("La frame doit être une image BGR à trois canaux.")

        timestamp_ms = int(timestamp_ms)
        if timestamp_ms <= self.last_timestamp_ms:
            timestamp_ms = self.last_timestamp_ms + 1
        self.last_timestamp_ms = timestamp_ms

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=np.ascontiguousarray(rgb),
        )
        result = self.detector.detect_for_video(mp_image, timestamp_ms)

        all_landmarks = []
        height, width = frame.shape[:2]

        if result.hand_landmarks:
            for hand in result.hand_landmarks:
                if len(hand) != 21:
                    continue

                hand_data = []
                points = []
                for landmark in hand:
                    x, y, z = float(landmark.x), float(landmark.y), float(landmark.z)
                    hand_data.extend((x, y, z))
                    px = int(np.clip(round(x * width), 0, width - 1))
                    py = int(np.clip(round(y * height), 0, height - 1))
                    points.append((px, py))

                for start, end in self.HAND_CONNECTIONS:
                    cv2.line(
                        frame, points[start], points[end], (0, 255, 0), 2
                    )
                for point in points:
                    cv2.circle(frame, point, 4, (0, 0, 255), -1)

                all_landmarks.append(hand_data)

        return frame, all_landmarks

    def close(self):
        if getattr(self, "detector", None) is not None:
            self.detector.close()
            self.detector = None
