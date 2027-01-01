
import cv2
import mediapipe as mp
import numpy as np
from pathlib import Path


class HandTracker:

    HAND_CONNECTIONS = [
        (0, 1), (1, 2), (2, 3), (3, 4),
        (0, 5), (5, 6), (6, 7), (7, 8),
        (5, 9), (9, 10), (10, 11), (11, 12),
        (9, 13), (13, 14), (14, 15), (15, 16),
        (13, 17), (17, 18), (18, 19), (19, 20),
        (0, 17)
    ]

    def __init__(self, max_hands=2):

        root = Path(__file__).resolve().parents[2]
        self.model_path = root / "models" / "hand_landmarker.task"

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Modèle introuvable : {self.model_path}"
            )

        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(
                model_asset_path=str(self.model_path)
            ),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=max_hands,
            min_hand_detection_confidence=0.6,
            min_hand_presence_confidence=0.6,
            min_tracking_confidence=0.6
        )

        self.detector = (
            mp.tasks.vision.HandLandmarker.create_from_options(options)
        )

    def process(self, frame, timestamp_ms):

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=np.ascontiguousarray(rgb)
        )

        result = self.detector.detect_for_video(
            mp_image,
            timestamp_ms
        )

        all_landmarks = []

        height, width, _ = frame.shape

        if result.hand_landmarks:

            for hand in result.hand_landmarks:

                hand_data = []

                points = []

                for landmark in hand:

                    x = landmark.x
                    y = landmark.y
                    z = landmark.z

                    hand_data.extend([x, y, z])

                    px = int(x * width)
                    py = int(y * height)

                    points.append((px, py))

                # Dessiner les connexions
                for start, end in self.HAND_CONNECTIONS:
                    cv2.line(
                        frame,
                        points[start],
                        points[end],
                        (0, 255, 0),
                        2
                    )

                # Dessiner les 21 points
                for point in points:
                    cv2.circle(
                        frame,
                        point,
                        5,
                        (0, 0, 255),
                        -1
                    )

                all_landmarks.append(hand_data)

        return frame, all_landmarks

    def close(self):
        self.detector.close()
