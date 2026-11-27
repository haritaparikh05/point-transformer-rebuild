import torch
from model import InputEmbedding
from model import OffsetAttention
from model import PointTransformerBackbone
from model import ClassificationHead
import torch
import torch.nn as nn
from model import PointTransformerClassifier


embed = InputEmbedding()
dummy = torch.randn(8, 1024, 3)  # batch of 8, 1024 points, xyz
out = embed(dummy)
print("Input embedding output shape:", out.shape)

sa = OffsetAttention(channels=64)
sa_out = sa(out)
print("Offset-attention output shape:", sa_out.shape)

backbone = PointTransformerBackbone()
dummy = torch.randn(8, 1024, 3)
global_feat = backbone(dummy)
print("Global feature shape:", global_feat.shape)

head = ClassificationHead(num_classes=10)
logits = head(global_feat)
print("Logits shape:", logits.shape)

model = PointTransformerClassifier(num_classes=10)

dummy_points = torch.randn(8, 1024, 3)
dummy_labels = torch.randint(0, 10, (8,))

logits = model(dummy_points)
print("Logits shape:", logits.shape)

criterion = nn.CrossEntropyLoss()
loss = criterion(logits, dummy_labels)
print("Loss:", loss.item())

loss.backward()
print("Backward pass succeeded (gradients computed).")

total_params = sum(p.numel() for p in model.parameters())
print("Total parameters:", total_params)