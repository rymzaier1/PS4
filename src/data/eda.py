
import os
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from torchvision.datasets import ImageFolder
from collections import Counter

DATA_DIR = "data/asl_alphabet_train"

dataset = ImageFolder(DATA_DIR)

classes = dataset.classes
labels = [label for _, label in dataset.samples]
counts = Counter(labels)

print("Nombre total d'images :", len(dataset))
print("Nombre de classes :", len(classes))
print("\nDistribution des classes :")

for i, name in enumerate(classes):
    print(f"{name}: {counts[i]} images")

# Distribution des classes
plt.figure(figsize=(14, 6))
plt.bar(classes, [counts[i] for i in range(len(classes))])
plt.title("Distribution des classes ASL")
plt.xlabel("Classes")
plt.ylabel("Nombre d'images")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("experiments/results/class_distribution.png")
plt.show()

# Exemples d'images
fig, axes = plt.subplots(5, 6, figsize=(14, 12))

for i, ax in enumerate(axes.flat):
    if i < len(dataset):
        image, label = dataset[i * 3000]
        ax.imshow(image)
        ax.set_title(classes[label])
    ax.axis("off")

plt.tight_layout()
plt.savefig("experiments/results/sample_images.png")
plt.show()

# Dimensions des images
dimensions = []

for path, label in dataset.samples:
    with Image.open(path) as img:
        dimensions.append(img.size)

print("\nDimensions les plus fréquentes :")
print(Counter(dimensions).most_common(10))
