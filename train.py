import os
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from dataset import ModelNet10Dataset
from model import PointTransformerClassifier

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

NUM_EPOCHS = 100
BATCH_SIZE = 16
LEARNING_RATE = 1e-3

# Use Google Drive for checkpoints when running in Colab with Drive mounted,
# otherwise fall back to a local folder (e.g. when running on your Mac).
if os.path.isdir("/content/drive/MyDrive"):
    CHECKPOINT_DIR = "/content/drive/MyDrive/point_transformer_checkpoints"
else:
    CHECKPOINT_DIR = "checkpoints"
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

LATEST_CHECKPOINT_PATH = os.path.join(CHECKPOINT_DIR, "latest_checkpoint.pth")
BEST_MODEL_PATH = os.path.join(CHECKPOINT_DIR, "best_model.pth")
LOG_PATH = os.path.join(CHECKPOINT_DIR, "training_log.csv")

train_set = ModelNet10Dataset(split="train")
test_set = ModelNet10Dataset(split="test")

train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_set, batch_size=BATCH_SIZE, shuffle=False)

model = PointTransformerClassifier(num_classes=10).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS)
criterion = torch.nn.CrossEntropyLoss(label_smoothing=0.2)


def train_one_epoch():
    model.train()
    total_loss = 0.0
    for points, labels in tqdm(train_loader, desc="Training"):
        points, labels = points.to(device), labels.to(device)

        optimizer.zero_grad()
        logits = model(points)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * points.size(0)

    return total_loss / len(train_set)


def evaluate():
    model.eval()
    correct = 0
    total_loss = 0.0
    with torch.no_grad():
        for points, labels in test_loader:
            points, labels = points.to(device), labels.to(device)
            logits = model(points)
            loss = criterion(logits, labels)

            total_loss += loss.item() * points.size(0)
            predictions = logits.argmax(dim=1)
            correct += (predictions == labels).sum().item()

    accuracy = correct / len(test_set)
    avg_loss = total_loss / len(test_set)
    return avg_loss, accuracy


if __name__ == "__main__":
    start_epoch = 1
    best_accuracy = 0.0

    # Resume from a previous run if a checkpoint exists (e.g. after a Colab disconnect).
    if os.path.exists(LATEST_CHECKPOINT_PATH):
        checkpoint = torch.load(LATEST_CHECKPOINT_PATH, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        start_epoch = checkpoint["epoch"] + 1
        best_accuracy = checkpoint["best_accuracy"]
        print(f"Resuming from epoch {start_epoch} (best accuracy so far: {best_accuracy:.4f})")

    if not os.path.exists(LOG_PATH):
        with open(LOG_PATH, "w") as f:
            f.write("epoch,train_loss,test_loss,test_acc\n")

    for epoch in range(start_epoch, NUM_EPOCHS + 1):
        train_loss = train_one_epoch()
        test_loss, test_accuracy = evaluate()
        scheduler.step()

        print(f"Epoch {epoch}/{NUM_EPOCHS} | train_loss={train_loss:.4f} | "
              f"test_loss={test_loss:.4f} | test_acc={test_accuracy:.4f}")

        with open(LOG_PATH, "a") as f:
            f.write(f"{epoch},{train_loss:.4f},{test_loss:.4f},{test_accuracy:.4f}\n")

        if test_accuracy > best_accuracy:
            best_accuracy = test_accuracy
            torch.save(model.state_dict(), BEST_MODEL_PATH)

        # Save full training state every epoch so we can resume after a disconnect.
        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_accuracy": best_accuracy,
        }, LATEST_CHECKPOINT_PATH)

    print(f"Best test accuracy: {best_accuracy:.4f}")