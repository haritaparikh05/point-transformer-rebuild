import os
import torch
import numpy as np
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt

from dataset import ModelNet10Dataset
from model import PointTransformerClassifier
from modelnet_utils import CLASSES

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

if os.path.isdir("/content/drive/MyDrive"):
    CHECKPOINT_DIR = "/content/drive/MyDrive/point_transformer_checkpoints"
else:
    CHECKPOINT_DIR = "checkpoints"
BEST_MODEL_PATH = os.path.join(CHECKPOINT_DIR, "best_model.pth")

test_set = ModelNet10Dataset(split="test")
test_loader = DataLoader(test_set, batch_size=16, shuffle=False)

model = PointTransformerClassifier(num_classes=10).to(device)
model.load_state_dict(torch.load(BEST_MODEL_PATH, map_location=device))
model.eval()

print("Model loaded from:", BEST_MODEL_PATH)

all_preds = []
all_labels = []

with torch.no_grad():
    for points, labels in test_loader:
        points, labels = points.to(device), labels.to(device)
        logits = model(points)
        preds = logits.argmax(dim=1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

all_preds = np.array(all_preds)
all_labels = np.array(all_labels)

accuracy = (all_preds == all_labels).mean()
print(f"Test accuracy: {accuracy:.4f}")
print(f"Total test samples: {len(all_labels)}")

cm = confusion_matrix(all_labels, all_preds)

fig, ax = plt.subplots(figsize=(8, 7))
im = ax.imshow(cm, cmap="Blues")

ax.set_xticks(range(len(CLASSES)))
ax.set_yticks(range(len(CLASSES)))
ax.set_xticklabels(CLASSES, rotation=45, ha="right")
ax.set_yticklabels(CLASSES)
ax.set_xlabel("Predicted label")
ax.set_ylabel("True label")
ax.set_title(f"Confusion Matrix (Test Accuracy: {accuracy:.4f})")

for i in range(len(CLASSES)):
    for j in range(len(CLASSES)):
        ax.text(j, i, cm[i, j], ha="center", va="center",
                color="white" if cm[i, j] > cm.max() / 2 else "black")

fig.colorbar(im, ax=ax)
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)
print("Saved confusion_matrix.png")