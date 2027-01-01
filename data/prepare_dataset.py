
from pathlib import Path
from collections import Counter
import random

import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image, UnidentifiedImageError
from sklearn.model_selection import train_test_split

# Configuration
PROJECT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = (
    PROJECT_DIR / "data" / "raw" /
    "asl_alphabet_train" / "asl_alphabet_train"
)
OUTPUT_DIR = PROJECT_DIR / "data" / "splits"
RESULTS_DIR = PROJECT_DIR / "experiments" / "results"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
random.seed(SEED)

# 1. Vérifier le dataset
if not DATA_DIR.exists():
    raise FileNotFoundError(f"Dossier introuvable : {DATA_DIR}")

class_dirs = sorted([p for p in DATA_DIR.iterdir() if p.is_dir()])

print(f"Nombre de classes détectées : {len(class_dirs)}")
print("Classes :", [p.name for p in class_dirs])

if len(class_dirs) != 29:
    raise ValueError("Le dataset doit contenir 29 dossiers de classes.")

# 2. Construire les métadonnées
records = []
corrupted = []

for class_dir in class_dirs:
    for image_path in class_dir.iterdir():
        if not image_path.is_file():
            continue

        try:
            with Image.open(image_path) as img:
                img.verify()

            with Image.open(image_path) as img:
                width, height = img.size
                records.append({
                    "filepath": str(image_path.resolve()),
                    "label": class_dir.name,
                    "width": width,
                    "height": height
                })

        except (UnidentifiedImageError, OSError, ValueError):
            corrupted.append(str(image_path))

df = pd.DataFrame(records)

print("\nNombre total d'images valides :", len(df))
print("Nombre d'images corrompues :", len(corrupted))

if df.empty:
    raise ValueError("Aucune image valide détectée.")

# 3. Distribution des classes
counts = df["label"].value_counts().sort_index()

print("\nNombre d'images par classe :")
print(counts)

plt.figure(figsize=(14, 5))
counts.plot(kind="bar")
plt.title("Distribution des images par classe - ASL Alphabet")
plt.xlabel("Classe")
plt.ylabel("Nombre d'images")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(RESULTS_DIR / "class_distribution.png", dpi=300)
plt.show()

# 4. Exemples d'images
labels = sorted(df["label"].unique())
fig, axes = plt.subplots(5, 6, figsize=(14, 11))
axes = axes.flatten()

for i, label in enumerate(labels):
    sample = df[df["label"] == label].sample(1, random_state=SEED)
    image_path = sample.iloc[0]["filepath"]

    with Image.open(image_path) as img:
        axes[i].imshow(img.convert("RGB"))

    axes[i].set_title(label)
    axes[i].axis("off")

for i in range(len(labels), len(axes)):
    axes[i].axis("off")

plt.suptitle("Exemples des 29 classes ASL Alphabet")
plt.tight_layout()
plt.savefig(RESULTS_DIR / "sample_images.png", dpi=300)
plt.show()

# 5. Partition stratifiée : 70 % / 15 % / 15 %
train_df, temp_df = train_test_split(
    df,
    test_size=0.30,
    random_state=SEED,
    stratify=df["label"]
)

val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    random_state=SEED,
    stratify=temp_df["label"]
)

train_df.to_csv(OUTPUT_DIR / "train.csv", index=False)
val_df.to_csv(OUTPUT_DIR / "validation.csv", index=False)
test_df.to_csv(OUTPUT_DIR / "test.csv", index=False)

# 6. Sauvegarder les métadonnées
df.to_csv(OUTPUT_DIR / "all_images.csv", index=False)

print("\n===== RÉSULTAT DES PARTITIONS =====")
print(f"Train      : {len(train_df)} images")
print(f"Validation : {len(val_df)} images")
print(f"Test       : {len(test_df)} images")
print("\nExploration terminée avec succès !")
print(f"Résultats enregistrés dans : {RESULTS_DIR}")

