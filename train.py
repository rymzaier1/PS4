
import os
import json
import time
import argparse
import torch
import torch.nn as nn
import numpy as np

from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

from src.models.cnn_model import CNNModel
from src.models.transfer_model import create_resnet18


class TransformDataset(Dataset):
    def __init__(self, base_dataset, indices, transform):
        self.base_dataset = base_dataset
        self.indices = indices
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        image, label = self.base_dataset[self.indices[index]]

        if self.transform:
            image = self.transform(image)

        return image, label


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--model", choices=["cnn", "resnet18", "finetune"],
                        default="cnn")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.001)

    args = parser.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"\nDevice: {device}", flush=True)

    DATA_DIR = r"data/raw/asl_alphabet_train/asl_alphabet_train"

    train_transform = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.15, contrast=0.15),
        transforms.ToTensor(),
        transforms.Normalize([0.5] * 3, [0.5] * 3)
    ])

    val_transform = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
        transforms.Normalize([0.5] * 3, [0.5] * 3)
    ])

    print("\n[1/5] Loading dataset...", flush=True)

    start = time.time()

    base_dataset = datasets.ImageFolder(DATA_DIR)

    print(f"Dataset loaded: {len(base_dataset)} images", flush=True)
    print(f"Number of classes: {len(base_dataset.classes)}", flush=True)
    print(f"Classes: {base_dataset.classes}", flush=True)
    print(f"Loading time: {time.time() - start:.2f}s", flush=True)

    print("\n[2/5] Splitting dataset...", flush=True)

    labels = [label for _, label in base_dataset.samples]
    indices = np.arange(len(labels))

    train_idx, val_idx = train_test_split(
        indices,
        test_size=0.15,
        random_state=42,
        stratify=labels
    )

    train_dataset = TransformDataset(
        base_dataset, train_idx, train_transform
    )

    val_dataset = TransformDataset(
        base_dataset, val_idx, val_transform
    )

    print(f"Training images: {len(train_dataset)}", flush=True)
    print(f"Validation images: {len(val_dataset)}", flush=True)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=(device.type == "cuda")
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda")
    )

    print("\n[3/5] Creating model...", flush=True)

    num_classes = len(base_dataset.classes)

    if args.model == "cnn":
        model = CNNModel(num_classes)

    elif args.model == "resnet18":
        model = create_resnet18(num_classes, freeze=True)

    else:
        model = create_resnet18(num_classes, freeze=False)

    model = model.to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr,
        weight_decay=0.0001
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        patience=2,
        factor=0.5
    )

    best_f1 = 0
    history = []

    os.makedirs("models", exist_ok=True)
    os.makedirs("experiments/results", exist_ok=True)

    print("\n[4/5] Starting training...", flush=True)

    for epoch in range(args.epochs):

        epoch_start = time.time()

        model.train()
        running_loss = 0.0

        print(
            f"\n========== EPOCH {epoch + 1}/{args.epochs} ==========",
            flush=True
        )

        for batch_idx, (images, labels) in enumerate(train_loader):

            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            running_loss += loss.item()

            if (batch_idx + 1) % 50 == 0 or (batch_idx + 1) == len(train_loader):
                print(
                    f"Training: {batch_idx + 1}/{len(train_loader)} batches "
                    f"| Loss: {loss.item():.4f}",
                    flush=True
                )

        train_loss = running_loss / len(train_loader)

        print("\nValidation...", flush=True)

        model.eval()

        predictions = []
        actuals = []
        val_loss = 0.0

        with torch.no_grad():

            for batch_idx, (images, labels) in enumerate(val_loader):

                images = images.to(device)
                labels = labels.to(device)

                outputs = model(images)

                loss = criterion(outputs, labels)
                val_loss += loss.item()

                preds = torch.argmax(outputs, dim=1)

                predictions.extend(preds.cpu().numpy())
                actuals.extend(labels.cpu().numpy())

                if (batch_idx + 1) % 50 == 0 or (batch_idx + 1) == len(val_loader):
                    print(
                        f"Validation: {batch_idx + 1}/{len(val_loader)} batches",
                        flush=True
                    )

        accuracy = accuracy_score(actuals, predictions)

        macro_f1 = f1_score(
            actuals,
            predictions,
            average="macro"
        )

        val_loss = val_loss / len(val_loader)

        scheduler.step(macro_f1)

        results = {
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_accuracy": accuracy,
            "val_macro_f1": macro_f1
        }

        history.append(results)

        elapsed = time.time() - epoch_start

        print("\nEpoch results:", flush=True)
        print(f"Train Loss: {train_loss:.4f}", flush=True)
        print(f"Validation Loss: {val_loss:.4f}", flush=True)
        print(f"Accuracy: {accuracy:.4f}", flush=True)
        print(f"Macro-F1: {macro_f1:.4f}", flush=True)
        print(f"Epoch time: {elapsed / 60:.2f} minutes", flush=True)

        if macro_f1 > best_f1:

            best_f1 = macro_f1

            torch.save({
                "model_state_dict": model.state_dict(),
                "model_name": args.model,
                "classes": base_dataset.classes,
                "class_to_idx": base_dataset.class_to_idx,
                "num_classes": num_classes
            }, f"models/best_{args.model}.pth")

            print("Best model saved!", flush=True)

        with open(
            f"experiments/results/history_{args.model}.json",
            "w"
        ) as file:
            json.dump(history, file, indent=4)

    print("\n[5/5] Training completed!", flush=True)
    print(f"Best validation Macro-F1: {best_f1:.4f}", flush=True)


if __name__ == "__main__":
    main()
