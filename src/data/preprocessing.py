
import os
import pandas as pd
from sklearn.model_selection import train_test_split
from torchvision.datasets import ImageFolder
from torchvision import transforms
from torch.utils.data import DataLoader, Subset

DATA_DIR = "data/asl_alphabet_train"
BATCH_SIZE = 32
SEED = 42

dataset = ImageFolder(DATA_DIR)

indices = list(range(len(dataset)))
labels = [dataset.samples[i][1] for i in indices]

train_idx, temp_idx = train_test_split(
    indices,
    test_size=0.30,
    stratify=labels,
    random_state=SEED
)

temp_labels = [labels[i] for i in temp_idx]

val_idx, test_idx = train_test_split(
    temp_idx,
    test_size=0.50,
    stratify=temp_labels,
    random_state=SEED
)

train_transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.15, contrast=0.15),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3)
])

test_transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3)
])

class ASLDataset(ImageFolder):
    pass

train_dataset = ASLDataset(DATA_DIR, transform=train_transform)
val_dataset = ASLDataset(DATA_DIR, transform=test_transform)
test_dataset = ASLDataset(DATA_DIR, transform=test_transform)

train_loader = DataLoader(
    Subset(train_dataset, train_idx),
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    Subset(val_dataset, val_idx),
    batch_size=BATCH_SIZE,
    shuffle=False
)

test_loader = DataLoader(
    Subset(test_dataset, test_idx),
    batch_size=BATCH_SIZE,
    shuffle=False
)

print("Training:", len(train_idx))
print("Validation:", len(val_idx))
print("Testing:", len(test_idx))

os.makedirs("experiments/results", exist_ok=True)

pd.DataFrame({
    "set": ["train", "validation", "test"],
    "images": [len(train_idx), len(val_idx), len(test_idx)]
}).to_csv("experiments/results/data_split.csv", index=False)
