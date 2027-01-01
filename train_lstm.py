
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from src.models.lstm_model import LSTMModel


# Reproductibilité
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "landmarks"
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)

CLASSES = ["A", "B", "C", "D", "E"]

EPOCHS = 50
BATCH_SIZE = 8
LEARNING_RATE = 0.001


def normalize_sequence(sequence):
    """
    Centre les landmarks sur le poignet
    et normalise leur échelle.
    Input: (30, 63)
    Output: (30, 63)
    """

    sequence = sequence.reshape(30, 21, 3).copy()

    # Le landmark 0 correspond au poignet
    sequence = sequence - sequence[:, 0:1, :]

    # Échelle basée sur la distance poignet-base index
    scale = np.linalg.norm(
        sequence[:, 9, :2],
        axis=1
    )

    scale = np.maximum(scale, 1e-6)

    sequence = sequence / scale[:, None, None]

    return sequence.reshape(30, 63)


def load_dataset():

    X = []
    y = []

    for label_index, label in enumerate(CLASSES):

        class_dir = DATA_DIR / label

        files = sorted(class_dir.glob("*.npy"))

        print(f"{label}: {len(files)} séquences")

        for file in files:

            sequence = np.load(file).astype(np.float32)

            if sequence.shape != (30, 63):
                print(f"Fichier ignoré : {file}")
                continue

            sequence = normalize_sequence(sequence)

            X.append(sequence)
            y.append(label_index)

    if not X:
        raise RuntimeError("Aucune séquence trouvée.")

    return np.array(X, dtype=np.float32), np.array(y)


def main():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    X, y = load_dataset()

    print("Dataset:", X.shape)
    print("Labels:", y.shape)

    # 70% entraînement, 15% validation, 15% test
    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=SEED,
        stratify=y
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        random_state=SEED,
        stratify=y_temp
    )

    print("Train:", len(X_train))
    print("Validation:", len(X_val))
    print("Test:", len(X_test))

    def make_loader(features, labels, shuffle=False):

        dataset = TensorDataset(
            torch.tensor(features, dtype=torch.float32),
            torch.tensor(labels, dtype=torch.long)
        )

        return DataLoader(
            dataset,
            batch_size=BATCH_SIZE,
            shuffle=shuffle
        )

    train_loader = make_loader(X_train, y_train, True)
    val_loader = make_loader(X_val, y_val)
    test_loader = make_loader(X_test, y_test)

    model = LSTMModel(num_classes=len(CLASSES)).to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_val_loss = float("inf")
    best_path = MODEL_DIR / "lstm_landmarks.pth"

    for epoch in range(EPOCHS):

        model.train()
        train_loss = 0

        for inputs, labels in train_loader:

            inputs = inputs.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(inputs)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        model.eval()
        val_loss = 0
        val_predictions = []
        val_targets = []

        with torch.no_grad():

            for inputs, labels in val_loader:

                inputs = inputs.to(device)
                labels = labels.to(device)

                outputs = model(inputs)
                loss = criterion(outputs, labels)

                val_loss += loss.item()

                predictions = outputs.argmax(dim=1)

                val_predictions.extend(predictions.cpu().tolist())
                val_targets.extend(labels.cpu().tolist())

        train_loss /= len(train_loader)
        val_loss /= len(val_loader)

        val_accuracy = accuracy_score(
            val_targets,
            val_predictions
        )

        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] "
            f"Train Loss: {train_loss:.4f} "
            f"Val Loss: {val_loss:.4f} "
            f"Val Accuracy: {val_accuracy:.4f}"
        )

        if val_loss < best_val_loss:

            best_val_loss = val_loss

            torch.save(model.state_dict(), best_path)

    # Évaluation finale sur le jeu de test
    model.load_state_dict(
        torch.load(best_path, map_location=device)
    )

    model.eval()

    test_predictions = []
    test_targets = []

    with torch.no_grad():

        for inputs, labels in test_loader:

            inputs = inputs.to(device)

            outputs = model(inputs)

            predictions = outputs.argmax(dim=1)

            test_predictions.extend(predictions.cpu().tolist())
            test_targets.extend(labels.tolist())

    test_accuracy = accuracy_score(
        test_targets,
        test_predictions
    )

    print("\n===== TEST RESULTS =====")
    print("Test Accuracy:", round(test_accuracy, 4))

    print(
        classification_report(
            test_targets,
            test_predictions,
            labels=list(range(len(CLASSES))),
            target_names=CLASSES,
            zero_division=0
        )
    )

    print("Confusion Matrix:")
    print(confusion_matrix(
        test_targets,
        test_predictions,
        labels=list(range(len(CLASSES)))
    ))

    with open(MODEL_DIR / "lstm_classes.json", "w") as f:
        json.dump(CLASSES, f)

    print("\nModèle sauvegardé :", best_path)


if __name__ == "__main__":
    main()
