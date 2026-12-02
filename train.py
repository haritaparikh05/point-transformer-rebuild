import torch
from torch.utils.data import DataLoader
from dataset import ModelNet10Dataset
from model import PointTransformerClassifier

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

train_set = ModelNet10Dataset(split="train")
train_loader = DataLoader(train_set, batch_size=16, shuffle=True)

model = PointTransformerClassifier(num_classes=10).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
criterion = torch.nn.CrossEntropyLoss()

model.train()
for i, (points, labels) in enumerate(train_loader):
    points, labels = points.to(device), labels.to(device)

    optimizer.zero_grad()
    logits = model(points)
    loss = criterion(logits, labels)
    loss.backward()
    optimizer.step()

    print(f"Batch {i + 1}: loss = {loss.item():.4f}")

    if i == 4:  # just 5 batches, this is a smoke test, not real training
        break

print("Smoke test complete.")