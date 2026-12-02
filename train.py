import torch
from torch.utils.data import DataLoader
from dataset import ModelNet10Dataset
from model import PointTransformerClassifier
from tqdm import tqdm

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

NUM_EPOCHS = 100
BATCH_SIZE = 16
LEARNING_RATE = 1e-3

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
    best_accuracy = 0.0

    for epoch in range(1, NUM_EPOCHS + 1):
        train_loss = train_one_epoch()
        test_loss, test_accuracy = evaluate()
        scheduler.step()

        print(f"Epoch {epoch}/{NUM_EPOCHS} | train_loss={train_loss:.4f} | "
              f"test_loss={test_loss:.4f} | test_acc={test_accuracy:.4f}")

        if test_accuracy > best_accuracy:
            best_accuracy = test_accuracy
            torch.save(model.state_dict(), "checkpoints/best_model.pth")

    print(f"Best test accuracy: {best_accuracy:.4f}")