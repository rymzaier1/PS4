import json
from collections import Counter, deque
from pathlib import Path

import cv2
import numpy as np
import torch

from src.models.lstm_model import LSTMModel
from src.tracking.hand_tracker import HandTracker


ROOT_DIR = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT_DIR / "models" / "lstm_landmarks.pth"
CLASSES_PATH = ROOT_DIR / "models" / "lstm_classes.json"

SEQUENCE_LENGTH = 30
FEATURES_PER_FRAME = 63
CONFIDENCE_THRESHOLD = 0.60


class VideoProcessor:
    """Process an uploaded video and classify sliding windows of hand landmarks."""

    def __init__(self):
        if not MODEL_PATH.is_file():
            raise FileNotFoundError(f"Modèle LSTM introuvable : {MODEL_PATH}")
        if not CLASSES_PATH.is_file():
            raise FileNotFoundError(f"Fichier des classes introuvable : {CLASSES_PATH}")

        with CLASSES_PATH.open("r", encoding="utf-8") as file:
            classes_data = json.load(file)

        if isinstance(classes_data, dict):
            if all(isinstance(value, int) for value in classes_data.values()):
                self.classes = [
                    name for name, _ in sorted(
                        classes_data.items(), key=lambda item: item[1]
                    )
                ]
            else:
                self.classes = list(classes_data.values())
        elif isinstance(classes_data, list):
            self.classes = classes_data
        else:
            raise ValueError("Format invalide dans lstm_classes.json.")

        if not self.classes or not all(isinstance(name, str) for name in self.classes):
            raise ValueError("La liste des classes LSTM est vide ou invalide.")

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = LSTMModel(
            input_size=FEATURES_PER_FRAME,
            hidden_size=128,
            num_layers=2,
            num_classes=len(self.classes),
        ).to(self.device)

        checkpoint = torch.load(
            MODEL_PATH, map_location=self.device, weights_only=True
        )
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            checkpoint = checkpoint["model_state_dict"]

        self.model.load_state_dict(checkpoint)
        self.model.eval()
        self.tracker = None

    @staticmethod
    def normalize_sequence(sequence):
        sequence = np.asarray(sequence, dtype=np.float32)
        expected_shape = (SEQUENCE_LENGTH, FEATURES_PER_FRAME)
        if sequence.shape != expected_shape:
            raise ValueError(
                f"Séquence invalide : forme attendue {expected_shape}, "
                f"reçue {sequence.shape}."
            )
        if not np.isfinite(sequence).all():
            raise ValueError("La séquence contient des valeurs NaN ou infinies.")

        sequence = sequence.reshape(SEQUENCE_LENGTH, 21, 3).copy()
        sequence -= sequence[:, 0:1, :]
        scale = np.linalg.norm(sequence[:, 9, :2], axis=1)
        scale = np.maximum(scale, 1e-6)
        sequence /= scale[:, None, None]
        return sequence.reshape(SEQUENCE_LENGTH, FEATURES_PER_FRAME)

    def predict(self, sequence):
        normalized = self.normalize_sequence(sequence)
        tensor = torch.from_numpy(normalized).unsqueeze(0).to(self.device)

        with torch.inference_mode():
            probabilities = torch.softmax(self.model(tensor), dim=1)
            confidence, predicted = probabilities.max(dim=1)

        score = float(confidence.item())
        index = int(predicted.item())
        if score < CONFIDENCE_THRESHOLD:
            return "Inconnu", score
        return self.classes[index], score

    def process_video(self, video_path, output_path, progress_callback=None):
        video_path = Path(video_path)
        output_path = Path(output_path)
        if not video_path.is_file():
            raise FileNotFoundError(f"Vidéo introuvable : {video_path}")
        output_path.parent.mkdir(parents=True, exist_ok=True)

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            cap.release()
            raise RuntimeError("Impossible d'ouvrir la vidéo. Vérifie son format.")

        writer = None
        tracker = None
        frame_index = 0
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 0:
            fps = 25.0

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if width <= 0 or height <= 0:
            cap.release()
            raise RuntimeError("Dimensions de vidéo invalides.")

        sequence_buffer = deque(maxlen=SEQUENCE_LENGTH)
        prediction = "En attente..."
        confidence = 0.0
        predictions_history = []
        confidence_history = []

        try:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(
                str(output_path), fourcc, fps, (width, height)
            )
            if not writer.isOpened():
                raise RuntimeError(
                    "Impossible de créer la vidéo annotée. "
                    "Vérifie le codec MP4 et les permissions du dossier."
                )

            tracker = HandTracker(max_hands=1)

            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                if frame.shape[1] != width or frame.shape[0] != height:
                    frame = cv2.resize(frame, (width, height))

                # Keep the same horizontal orientation as the collection pipeline.
                frame = cv2.flip(frame, 1)
                timestamp_ms = int(round(frame_index * 1000.0 / fps))

                annotated_frame, landmarks = tracker.process(frame, timestamp_ms)

                if landmarks:
                    sequence_buffer.append(landmarks[0])
                    if len(sequence_buffer) == SEQUENCE_LENGTH:
                        prediction, confidence = self.predict(list(sequence_buffer))
                        if prediction != "Inconnu":
                            predictions_history.append(prediction)
                            confidence_history.append(confidence)
                else:
                    sequence_buffer.clear()
                    prediction = "Aucune main détectée"
                    confidence = 0.0

                cv2.putText(
                    annotated_frame,
                    f"Prediction: {prediction}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2,
                )
                cv2.putText(
                    annotated_frame,
                    f"Confiance: {confidence * 100:.1f}%",
                    (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 0),
                    2,
                )
                cv2.putText(
                    annotated_frame,
                    f"Frames: {len(sequence_buffer)}/{SEQUENCE_LENGTH}",
                    (20, 120),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2,
                )

                writer.write(annotated_frame)
                frame_index += 1

                if progress_callback and total_frames > 0:
                    progress_callback(min(frame_index / total_frames, 1.0))

        finally:
            cap.release()
            if writer is not None:
                writer.release()
            if tracker is not None:
                tracker.close()

        if frame_index == 0:
            raise RuntimeError("La vidéo ne contient aucune frame lisible.")
        if not output_path.is_file() or output_path.stat().st_size == 0:
            raise RuntimeError("Le fichier vidéo annoté n'a pas été généré.")

        summary = Counter(predictions_history)
        if predictions_history:
            final_prediction, final_count = summary.most_common(1)[0]
            total_predictions = len(predictions_history)
            final_confidence = float(
                sum(
                    score
                    for label, score in zip(
                        predictions_history, confidence_history
                    )
                    if label == final_prediction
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
            "recognized_signs": list(summary.keys()),
            "final_prediction": final_prediction,
            "final_confidence": final_confidence,
            "total_predictions": total_predictions,
            "final_count": final_count,
        }
