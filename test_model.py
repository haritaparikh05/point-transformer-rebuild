import torch
from model import InputEmbedding

embed = InputEmbedding()
dummy = torch.randn(8, 1024, 3)  # batch of 8, 1024 points, xyz
out = embed(dummy)
print("Input embedding output shape:", out.shape)