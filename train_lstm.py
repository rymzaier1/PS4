import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

from src.models.lstm_model import LSTMModel


SEED = 42
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "landmarks"
MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "experiments" / "results"

CLASSES = ["A", "B", "C", "D", "E"]
SEQUENCE_LENGTH = 30
FEATURES_PER_FRAME = 63
EPOCHS = 50
BATCH_SIZE = 8
LEARNING_RATE = 0.001
PATIENCE = 10


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def normalize_sequence(sequence):
    """Center each frame on wrist landmark 0 and scale by landmark 9."""
    sequence = np.asarray(sequence, dtype=np.float32)
    if sequence.shape != (SEQUENCE_LENGTH, FEATURES_PER_FRAME):
        raise ValueError(
            f"Expected ({SEQUENCE_LENGTH}, {FEATURES_PER_FRAME}), "
            f"received {sequence.shape}"
        )

    sequence = sequence.reshape(SEQUENCE_LENGTH, 21, 3).copy()
    sequence -= sequence[:, 0:1, :]
    scale = np.linalg.norm(sequence[:, 9, :2], axis=1)
    scale = np.maximum(scale, 1e-6)
    sequence /= scale[:, None, None]
    return sequence.reshape(SEQUENCE_LENGTH, FEATURES_PER_FRAME)


def load_dataset():
    features, labels = [], []
    missing_classes = []

    for label_index, label in enumerate(CLASSES):
        class_dir = DATA_DIR / label
        files = sorted(class_dir.glob("*.npy")) if class_dir.is_dir() else []
        print(f"{label}: {len(files)} séquences")

        if not files:
            missing_classes.append(label)

        for file_path in files:
            try:
                sequence = np.load(file_path, allow_pickle=False).astype(np.float32)
                features.append(normalize_sequence(sequence))
                labels.append(label_index)
            except (ValueError, OSError) as error:
                print(f"Séquence ignorée ({file_path}): {error}")

    if missing_classes:
        raise RuntimeError(
            "Classes sans séquence: " + ", ".join(missing_classes)
            + ". Ajoute des fichiers .npy dans data/landmarks/<classe>/."
        )

    X = np.asarray(features, dtype=np.float32)
    y = np.asarray(labels, dtype=np.int64)

    counts = np.bincount(y, minlength=len(CLASSES))
    if np.any(counts < 3):
        details = {CLASSES[i]: int(counts[i]) for i in range(len(CLASSES))}
        raise RuntimeError(
            "Il faut au moins 3 séquences par classe pour le découpage "
            f"stratifié train/validation/test. Comptages: {details}"
        )

    return X, y


def make_loader(features, labels, shuffle=False):
    dataset = TensorDataset(
        torch.as_tensor(features, dtype=torch.float32),
        torch.as_tensor(labels, dtype=torch.long),
    )
    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        num_workers=0,
    )


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    predictions, targets = [], []

    with torch.no_grad():
        for inputs, labels in loader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            outputs = model(inputs)
            total_loss += criterion(outputs, labels).item()
            predictions.extend(outputs.argmax(dim=1).cpu().tolist())
            targets.extend(labels.cpu().tolist())

    return (
        total_loss / max(len(loader), 1),
        np.asarray(targets, dtype=np.int64),
        np.asarray(predictions, dtype=np.int64),
    )


def main():
    set_seed()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    X, y = load_dataset()
    print("Dataset:", X.shape, "| Labels:", y.shape)

    # Stratified 70/15/15 split. The test set is kept untouched until final evaluation.
    indices = np.arange(len(y))
    train_idx, temp_idx = train_test_split(
        indices,
        test_size=0.30,
        random_state=SEED,
        stratify=y,
    )
    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=0.50,
        random_state=SEED,
        stratify=y[temp_idx],
    )

    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]
    X_test, y_test = X[test_idx], y[test_idx]

    print(
        f"Train: {len(train_idx)} ({len(train_idx) / len(y):.1%}) | "
        f"Validation: {len(val_idx)} ({len(val_idx) / len(y):.1%}) | "
        f"Test: {len(test_idx)} ({len(test_idx) / len(y):.1%})"
    )

    train_loader = make_loader(X_train, y_train, shuffle=True)
    val_loader = make_loader(X_val, y_val)
    test_loader = make_loader(X_test, y_test)

    model = LSTMModel(
        input_size=FEATURES_PER_FRAME,
        hidden_size=128,
        num_layers=2,
        num_classes=len(CLASSES),
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=1e-4,
    )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    best_path = MODEL_DIR / "lstm_landmarks.pth"
    history_path = RESULTS_DIR / "lstm_training_history.json"
    best_val_loss = float("inf")
    epochs_without_improvement = 0
    history = []

    print("\n===== TRAINING =====")
    for epoch in range(EPOCHS):
        start = time.time()
        model.train()
        running_loss = 0.0

        for inputs, labels in train_loader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        train_loss = running_loss / max(len(train_loader), 1)
        val_loss, val_targets, val_predictions = evaluate(
            model, val_loader, criterion, device
        )
        val_accuracy = accuracy_score(val_targets, val_predictions)
        val_macro_f1 = f1_score(
            val_targets, val_predictions, average="macro", zero_division=0
        )

        row = {
            "epoch": epoch + 1,
            "train_loss": float(train_loss),
            "val_loss": float(val_loss),
            "val_accuracy": float(val_accuracy),
            "val_macro_f1": float(val_macro_f1),
        }
        history.append(row)
        history_path.write_text(
            json.dumps(history, indent=2),
            encoding="utf-8",
        )

        print(
            f"Epoch {epoch + 1:02d}/{EPOCHS} | "
            f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
            f"val_acc={val_accuracy:.4f} | val_macro_f1={val_macro_f1:.4f} | "
            f"{time.time() - start:.1f}s",
            flush=True,
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_without_improvement = 0
            # Save a plain state_dict for compatibility with VideoProcessor.
            torch.save(model.state_dict(), best_path)
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= PATIENCE:
            print(f"Early stopping after {epoch + 1} epochs.")
            break

    # Final held-out test evaluation uses only the checkpoint selected on validation.
    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    test_loss, test_targets, test_predictions = evaluate(
        model, test_loader, criterion, device
    )

    test_accuracy = accuracy_score(test_targets, test_predictions)
    test_macro_f1 = f1_score(
        test_targets, test_predictions, average="macro", zero_division=0
    )
    test_balanced_accuracy = balanced_accuracy_score(
        test_targets, test_predictions
    )
    report = classification_report(
        test_targets,
        test_predictions,
        labels=list(range(len(CLASSES))),
        target_names=CLASSES,
        zero_division=0,
    )
    matrix = confusion_matrix(
        test_targets,
        test_predictions,
        labels=list(range(len(CLASSES))),
    )

    metrics = {
        "model": "LSTM",
        "seed": SEED,
        "split": {"train": 0.70, "validation": 0.15, "test": 0.15},
        "total_sequences": int(len(y)),
        "train_sequences": int(len(train_idx)),
        "validation_sequences": int(len(val_idx)),
        "test_sequences": int(len(test_idx)),
        "test_loss": float(test_loss),
        "test_accuracy": float(test_accuracy),
        "test_macro_f1": float(test_macro_f1),
        "test_balanced_accuracy": float(test_balanced_accuracy),
        "classes": CLASSES,
        "note": (
            "Random stratified sequence split. If multiple sequences come "
            "from the same recording session or participant, use a grouped "
            "participant/session split for a stronger generalization estimate."
        ),
    }

    (RESULTS_DIR / "lstm_test_metrics.json").write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )
    (RESULTS_DIR / "lstm_classification_report.txt").write_text(
        report,
        encoding="utf-8",
    )
    np.savetxt(
        RESULTS_DIR / "lstm_confusion_matrix.csv",
        matrix,
        delimiter=",",
        fmt="%d",
        header="rows=true_labels, columns=predicted_labels",
        comments="",
    )
    (MODEL_DIR / "lstm_classes.json").write_text(
        json.dumps(CLASSES, indent=2),
        encoding="utf-8",
    )

    print("\n===== HELD-OUT TEST RESULTS =====")
    print(json.dumps(metrics, indent=2))
    print("\nClassification report:\n", report)
    print("Confusion matrix:\n", matrix)
    print("Checkpoint:", best_path)
    print("Results:", RESULTS_DIR)


if __name__ == "__main__":
    main()
