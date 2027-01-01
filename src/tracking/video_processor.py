
import sys
import json
from pathlib import Path
from collections import deque, Counter

import cv2
import torch
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR))

from src.models.lstm_model import LSTMModel
from src.tracking.hand_tracker import HandTracker


MODEL_PATH = ROOT_DIR / "models" / "lstm_landmarks.pth"
CLASSES_PATH = ROOT_DIR / "models" / "lstm_classes.json"

SEQUENCE_LENGTH = 30
CONFIDENCE_THRESHOLD = 0.60


class VideoProcessor:

    def __init__(self):

        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"Modèle introuvable : {MODEL_PATH}")

        if not CLASSES_PATH.exists():
            raise FileNotFoundError(f"Classes introuvables : {CLASSES_PATH}")

        with open(CLASSES_PATH, "r", encoding="utf-8") as file:
            classes_data = json.load(file)

        if isinstance(classes_data, dict):
            if all(isinstance(v, int) for v in classes_data.values()):
                self.classes = [
                    name for name, index in
                    sorted(classes_data.items(), key=lambda item: item[1])
                ]
            else:
                self.classes = list(classes_data.values())
        else:
            self.classes = classes_data

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.model = LSTMModel(
            input_size=63,
            hidden_size=128,
            num_layers=2,
            num_classes=len(self.classes)
        )

        checkpoint = torch.load(
            MODEL_PATH,
            map_location=self.device,
            weights_only=True
        )

        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            checkpoint = checkpoint["model_state_dict"]

        self.model.load_state_dict(checkpoint)
        self.model.to(self.device)
        self.model.eval()

        self.tracker = HandTracker(max_hands=1)

    def normalize_sequence(self, sequence):

        sequence = np.asarray(sequence, dtype=np.float32)
        sequence = sequence.reshape(SEQUENCE_LENGTH, 21, 3).copy()

        sequence = sequence - sequence[:, 0:1, :]

        scale = np.linalg.norm(sequence[:, 9, :2], axis=1)
        scale = np.maximum(scale, 1e-6)

        sequence = sequence / scale[:, None, None]

        return sequence.reshape(SEQUENCE_LENGTH, 63)

    def predict(self, sequence):

        normalized = self.normalize_sequence(sequence)

        tensor = torch.tensor(
            normalized,
            dtype=torch.float32
        ).unsqueeze(0).to(self.device)

        with torch.no_grad():
            outputs = self.model(tensor)
            probabilities = torch.softmax(outputs, dim=1)

            confidence, predicted = torch.max(probabilities, dim=1)

        confidence = confidence.item()
        predicted_index = predicted.item()

        if confidence < CONFIDENCE_THRESHOLD:
            return "Inconnu", confidence

        return self.classes[predicted_index], confidence

    def process_video(self, video_path, output_path, progress_callback=None):

        cap = cv2.VideoCapture(str(video_path))

        if not cap.isOpened():
            raise RuntimeError("Impossible d'ouvrir la vidéo.")

        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps or fps <= 0:
            fps = 25.0

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")

        writer = cv2.VideoWriter(
            str(output_path),
            fourcc,
            fps,
            (width, height)
        )

        if not writer.isOpened():
            cap.release()
            raise RuntimeError("Impossible de créer la vidéo annotée.")

        sequence_buffer = deque(maxlen=SEQUENCE_LENGTH)

        prediction = "En attente..."
        confidence = 0.0

        predictions_history = []
        confidence_history = []

        frame_index = 0

        try:

            while True:

                ret, frame = cap.read()

                if not ret:
                    break

                # Même orientation que pendant la collecte du dataset
                frame = cv2.flip(frame, 1)

                timestamp_ms = int(frame_index * 1000 / fps)

                annotated_frame, landmarks = self.tracker.process(
                    frame,
                    timestamp_ms
                )

                if landmarks:

                    sequence_buffer.append(landmarks[0])

                    if len(sequence_buffer) == SEQUENCE_LENGTH:

                        prediction, confidence = self.predict(
                            list(sequence_buffer)
                        )

                        if prediction != "Inconnu":
                            predictions_history.append(prediction)
                            confidence_history.append(confidence)

                else:

                    sequence_buffer.clear()
                    prediction = "Aucune main detectee"
                    confidence = 0.0

                cv2.putText(
                    annotated_frame,
                    f"Prediction: {prediction}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    annotated_frame,
                    f"Confiance: {confidence * 100:.1f}%",
                    (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 0),
                    2
                )

                cv2.putText(
                    annotated_frame,
                    f"Frames: {len(sequence_buffer)}/{SEQUENCE_LENGTH}",
                    (20, 120),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2
                )

                writer.write(annotated_frame)

                frame_index += 1

                if progress_callback and total_frames > 0:
                    progress_callback(
                        min(frame_index / total_frames, 1.0)
                    )

        finally:

            cap.release()
            writer.release()
            self.tracker.close()

        # Statistiques des prédictions
        summary = Counter(predictions_history)

        # Une seule prédiction finale : la classe majoritaire
        if predictions_history:
            final_prediction, final_count = summary.most_common(1)[0]

            total_predictions = len(predictions_history)

            final_confidence = (
                sum(
                    conf for pred, conf
                    in zip(predictions_history, confidence_history)
                    if pred == final_prediction
                ) / final_count
            )

        else:
            final_prediction = "Inconnu"
            final_count = 0
            total_predictions = 0
            final_confidence = 0.0

        return {
            "output_path": str(output_path),
            "total_frames": frame_index,
            "predictions": dict(summary),
            "recognized_signs": [final_prediction] if final_prediction != "Inconnu" else [],
            "final_prediction": final_prediction,
            "final_confidence": final_confidence,
            "total_predictions": total_predictions,
            "final_count": final_count
        }
