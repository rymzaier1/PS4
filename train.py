import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

from src.models.cnn_model import CNNModel
from src.models.transfer_model import create_resnet18


SEED = 42
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "raw" / "asl_alphabet_train" / "asl_alphabet_train"
MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "experiments" / "results"


class TransformDataset(Dataset):
    """Apply a split-specific transform to selected ImageFolder samples."""

    def __init__(self, base_dataset, indices, transform):
        self.base_dataset = base_dataset
        self.indices = np.asarray(indices)
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        image, label = self.base_dataset[int(self.indices[index])]
        if self.transform:
            image = self.transform(image)
        return image, label


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    predictions, targets = [], []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            total_loss += criterion(outputs, labels).item()
            predictions.extend(outputs.argmax(dim=1).cpu().tolist())
            targets.extend(labels.cpu().tolist())

    return (
        total_loss / max(len(loader), 1),
        np.asarray(targets),
        np.asarray(predictions),
    )


def main():
    parser = argparse.ArgumentParser(
        description="Train and evaluate a CNN/ResNet model on the ASL Alphabet dataset."
    )
    parser.add_argument(
        "--model",
        choices=["cnn", "resnet18", "finetune"],
        default="cnn",
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.001)
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1 or args.lr <= 0:
        parser.error("epochs, batch_size and lr must be positive.")

    set_seed()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", flush=True)

    if not DATA_DIR.is_dir():
        raise FileNotFoundError(
            f"Dataset directory not found: {DATA_DIR}. "
            "Place the ASL Alphabet class folders at this location."
        )

    train_transform = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.15, contrast=0.15),
        transforms.ToTensor(),
        transforms.Normalize([0.5] * 3, [0.5] * 3),
    ])
    eval_transform = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
        transforms.Normalize([0.5] * 3, [0.5] * 3),
    ])

    print("\n[1/6] Loading dataset...", flush=True)
    base_dataset = datasets.ImageFolder(str(DATA_DIR))
    if len(base_dataset) == 0:
        raise RuntimeError(f"No images found in {DATA_DIR}")

    labels = np.asarray([label for _, label in base_dataset.samples])
    indices = np.arange(len(labels))
    print(f"Images: {len(base_dataset)} | Classes: {len(base_dataset.classes)}")
    print(f"Class names: {base_dataset.classes}")

    print("\n[2/6] Creating stratified 70/15/15 splits...", flush=True)
    train_idx, temp_idx = train_test_split(
        indices,
        test_size=0.30,
        random_state=SEED,
        stratify=labels,
    )
    temp_labels = labels[temp_idx]
    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=0.50,
        random_state=SEED,
        stratify=temp_labels,
    )

    train_dataset = TransformDataset(base_dataset, train_idx, train_transform)
    val_dataset = TransformDataset(base_dataset, val_idx, eval_transform)
    test_dataset = TransformDataset(base_dataset, test_idx, eval_transform)

    print(
        f"Train: {len(train_dataset)} ({len(train_dataset) / len(base_dataset):.1%})"
    )
    print(
        f"Validation: {len(val_dataset)} ({len(val_dataset) / len(base_dataset):.1%})"
    )
    print(
        f"Test: {len(test_dataset)} ({len(test_dataset) / len(base_dataset):.1%})"
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )

    print("\n[3/6] Creating model...", flush=True)
    num_classes = len(base_dataset.classes)
    if args.model == "cnn":
        model = CNNModel(num_classes)
    else:
        model = create_resnet18(
            num_classes,
            freeze=(args.model == "resnet18"),
        )
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        filter(lambda parameter: parameter.requires_grad, model.parameters()),
        lr=args.lr,
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        patience=2,
        factor=0.5,
    )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODEL_DIR / f"best_{args.model}.pth"
    history_path = RESULTS_DIR / f"history_{args.model}.json"
    best_f1 = -1.0
    history = []

    print("\n[4/6] Training...", flush=True)
    for epoch in range(args.epochs):
        epoch_start = time.time()
        model.train()
        running_loss = 0.0

        for batch_index, (images, batch_labels) in enumerate(train_loader, start=1):
            images = images.to(device)
            batch_labels = batch_labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            outputs = model(images)
            loss = criterion(outputs, batch_labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

            if batch_index % 50 == 0 or batch_index == len(train_loader):
                print(
                    f"Epoch {epoch + 1}/{args.epochs}: "
                    f"batch {batch_index}/{len(train_loader)}",
                    flush=True,
                )

        train_loss = running_loss / max(len(train_loader), 1)
        val_loss, val_targets, val_predictions = evaluate(
            model, val_loader, criterion, device
        )
        val_accuracy = accuracy_score(val_targets, val_predictions)
        val_macro_f1 = f1_score(
            val_targets,
            val_predictions,
            average="macro",
            zero_division=0,
        )
        scheduler.step(val_macro_f1)

        row = {
            "epoch": epoch + 1,
            "train_loss": float(train_loss),
            "val_loss": float(val_loss),
            "val_accuracy": float(val_accuracy),
            "val_macro_f1": float(val_macro_f1),
        }
        history.append(row)
        with history_path.open("w", encoding="utf-8") as file:
            json.dump(history, file, indent=2)

        print(
            f"Epoch {epoch + 1}/{args.epochs} | "
            f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
            f"val_accuracy={val_accuracy:.4f} | val_macro_f1={val_macro_f1:.4f} | "
            f"time={(time.time() - epoch_start) / 60:.2f} min",
            flush=True,
        )

        if val_macro_f1 > best_f1:
            best_f1 = val_macro_f1
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_name": args.model,
                    "classes": base_dataset.classes,
                    "class_to_idx": base_dataset.class_to_idx,
                    "num_classes": num_classes,
                    "seed": SEED,
                    "split": {"train": 0.70, "validation": 0.15, "test": 0.15},
                },
                model_path,
            )
            print(f"Best validation model saved: {model_path}", flush=True)

    print("\n[5/6] Loading best checkpoint and evaluating held-out test set...", flush=True)
    checkpoint = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_loss, test_targets, test_predictions = evaluate(
        model, test_loader, criterion, device
    )

    test_accuracy = accuracy_score(test_targets, test_predictions)
    test_macro_f1 = f1_score(
        test_targets,
        test_predictions,
        average="macro",
        zero_division=0,
    )
    report = classification_report(
        test_targets,
        test_predictions,
        labels=list(range(num_classes)),
        target_names=base_dataset.classes,
        zero_division=0,
    )
    matrix = confusion_matrix(
        test_targets,
        test_predictions,
        labels=list(range(num_classes)),
    )

    report_path = RESULTS_DIR / f"classification_report_{args.model}.txt"
    matrix_path = RESULTS_DIR / f"confusion_matrix_{args.model}.csv"
    metrics_path = RESULTS_DIR / f"test_metrics_{args.model}.json"

    report_path.write_text(report, encoding="utf-8")
    np.savetxt(
        matrix_path,
        matrix,
        delimiter=",",
        fmt="%d",
        header="rows=true_labels, columns=predicted_labels",
        comments="",
    )
    metrics = {
        "model": args.model,
        "seed": SEED,
        "split": {"train": 0.70, "validation": 0.15, "test": 0.15},
        "test_samples": int(len(test_targets)),
        "test_loss": float(test_loss),
        "test_accuracy": float(test_accuracy),
        "test_macro_f1": float(test_macro_f1),
        "classes": base_dataset.classes,
    }
    with metrics_path.open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)

    print("\n[6/6] Final test results")
    print(json.dumps(metrics, indent=2))
    print("\nClassification report:")
    print(report)
    print(f"Confusion matrix: {matrix_path}")
    print(f"Metrics: {metrics_path}")
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
