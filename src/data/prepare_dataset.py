
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.model_selection import train_test_split

# 1. Configuration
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
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

# 2. Vérification des classes
class_dirs = sorted(
    p for p in DATA_DIR.iterdir() if p.is_dir()
)

print("Nombre de classes :", len(class_dirs))
print("Classes :", [p.name for p in class_dirs])

if len(class_dirs) != 29:
    raise ValueError("29 classes sont attendues.")

# 3. Collecte rapide des chemins
records = []

for class_dir in class_dirs:
    images = [
        p for p in class_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ]

    for image_path in images:
        records.append({
"filepath": image_path.relative_to(PROJECT_DIR).as_posix(),
            "label": class_dir.name
        })

df = pd.DataFrame(records)

print("\nNombre total de fichiers :", len(df))

if df.empty:
    raise ValueError("Aucune image trouvée.")

# 4. Vérification rapide d'un échantillon
corrupted = []

for label in sorted(df["label"].unique()):
    samples = df[df["label"] == label].sample(
        min(5, len(df[df["label"] == label])),
        random_state=SEED
    )

    for path in samples["filepath"]:
        try:
            with Image.open(path) as img:
                img.verify()
        except Exception:
            corrupted.append(path)

print("Images illisibles dans l'échantillon :", len(corrupted))

# 5. Distribution des classes
counts = df["label"].value_counts().sort_index()

print("\nDistribution des classes :")
print(counts)

plt.figure(figsize=(14, 5))
counts.plot(kind="bar")
plt.title("Distribution des classes - ASL Alphabet")
plt.xlabel("Classe")
plt.ylabel("Nombre d'images")
plt.tight_layout()
plt.savefig(RESULTS_DIR / "class_distribution.png", dpi=300)
plt.close()

# 6. Visualisation des exemples
labels = sorted(df["label"].unique())

fig, axes = plt.subplots(5, 6, figsize=(14, 11))
axes = axes.flatten()

for i, label in enumerate(labels):
    sample = df[df["label"] == label].sample(
        1, random_state=SEED
    )

    with Image.open(sample.iloc[0]["filepath"]) as img:
        axes[i].imshow(img.convert("RGB"))

    axes[i].set_title(label)
    axes[i].axis("off")

for i in range(len(labels), len(axes)):
    axes[i].axis("off")

plt.tight_layout()
plt.savefig(RESULTS_DIR / "sample_images.png", dpi=300)
plt.close()

# 7. Partition stratifiée 70/15/15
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

# 8. Sauvegarde
train_df.to_csv(OUTPUT_DIR / "train.csv", index=False)
val_df.to_csv(OUTPUT_DIR / "validation.csv", index=False)
test_df.to_csv(OUTPUT_DIR / "test.csv", index=False)
df.to_csv(OUTPUT_DIR / "all_images.csv", index=False)

print("\n===== PARTITIONS CRÉÉES =====")
print("Train :", len(train_df))
print("Validation :", len(val_df))
print("Test :", len(test_df))

print("\nFichiers sauvegardés dans :", OUTPUT_DIR)
print("Exploration terminée avec succès !")
