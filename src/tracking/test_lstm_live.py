
import sys
import json
import time
from pathlib import Path
from collections import deque

import cv2
import torch
import numpy as np

# =====================================================
# 1. CONFIGURATION DES CHEMINS
# =====================================================

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR))

from src.models.lstm_model import LSTMModel
from src.tracking.hand_tracker import HandTracker

MODEL_PATH = ROOT_DIR / "models" / "lstm_landmarks.pth"
CLASSES_PATH = ROOT_DIR / "models" / "lstm_classes.json"

SEQUENCE_LENGTH = 30
CONFIDENCE_THRESHOLD = 0.60

# =====================================================
# 2. NORMALISATION DES LANDMARKS
# =====================================================

def normalize_sequence(sequence):
    """
    Normalise une séquence de 30 frames.
    Chaque frame contient 21 landmarks (x, y, z).
    """

    sequence = sequence.reshape(
        SEQUENCE_LENGTH, 21, 3
    ).copy()

    # Position du poignet comme origine
    sequence = sequence - sequence[:, 0:1, :]

    # Normalisation selon la distance poignet - landmark 9
    scale = np.linalg.norm(
        sequence[:, 9, :2],
        axis=1
    )

    scale = np.maximum(scale, 1e-6)

    sequence = sequence / scale[:, None, None]

    return sequence.reshape(SEQUENCE_LENGTH, 63)


# =====================================================
# 3. CHARGEMENT DU MODELE
# =====================================================

def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Modèle introuvable : {MODEL_PATH}"
        )

    if not CLASSES_PATH.exists():
        raise FileNotFoundError(
            f"Fichier des classes introuvable : {CLASSES_PATH}"
        )

    with open(CLASSES_PATH, "r", encoding="utf-8") as file:
        classes = json.load(file)

    if isinstance(classes, dict):
        classes = list(classes.values())

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = LSTMModel(
        input_size=63,
        hidden_size=128,
        num_layers=2,
        num_classes=len(classes)
    )

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=True
    )

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        checkpoint = checkpoint["model_state_dict"]

    model.load_state_dict(checkpoint)
    model.to(device)
    model.eval()

    print("Modèle chargé avec succès.")
    print("Classes :", classes)
    print("Device :", device)

    return model, classes, device


# =====================================================
# 4. PREDICTION
# =====================================================

def predict(model, sequence, classes, device):

    normalized = normalize_sequence(
        np.array(sequence, dtype=np.float32)
    )

    tensor = torch.tensor(
        normalized,
        dtype=torch.float32
    ).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(tensor)
        probabilities = torch.softmax(outputs, dim=1)

        confidence, predicted = torch.max(
            probabilities, dim=1
        )

    confidence = confidence.item()
    predicted_index = predicted.item()

    if confidence >= CONFIDENCE_THRESHOLD:
        label = classes[predicted_index]
    else:
        label = "Inconnu"

    return label, confidence


# =====================================================
# 5. APPLICATION WEBCAM
# =====================================================

def main():

    model, classes, device = load_model()

    tracker = HandTracker(max_hands=1)

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        tracker.close()
        raise RuntimeError(
            "Impossible d'ouvrir la webcam."
        )

    sequence_buffer = deque(maxlen=SEQUENCE_LENGTH)

    prediction = "En attente..."
    confidence = 0.0

    start_time = time.monotonic()
    last_prediction_time = 0

    print("\nWebcam active.")
    print("Montre un signe A, B, C, D ou E.")
    print("Appuie sur Q pour quitter.\n")

    try:

        while True:

            ret, frame = cap.read()

            if not ret:
                print("Erreur de lecture webcam.")
                break

            frame = cv2.flip(frame, 1)

            timestamp_ms = int(
                (time.monotonic() - start_time) * 1000
            )

            # Détection et tracking des mains
            annotated_frame, landmarks = tracker.process(
                frame,
                timestamp_ms
            )

            if landmarks:

                # Utiliser la première main détectée
                hand_landmarks = landmarks[0]

                sequence_buffer.append(hand_landmarks)

                if len(sequence_buffer) == SEQUENCE_LENGTH:

                    current_time = time.monotonic()

                    if current_time - last_prediction_time >= 0.2:

                        prediction, confidence = predict(
                            model,
                            list(sequence_buffer),
                            classes,
                            device
                        )

                        last_prediction_time = current_time

            else:

                sequence_buffer.clear()
                prediction = "Aucune main detectee"
                confidence = 0.0

            # Affichage de la prédiction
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

            cv2.imshow(
                "Sign Language Recognition - LSTM",
                annotated_frame
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:

        cap.release()
        cv2.destroyAllWindows()
        tracker.close()

        print("\nApplication fermee.")


# =====================================================
# 6. POINT D'ENTREE
# =====================================================

if __name__ == "__main__":
    main()
