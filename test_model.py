import torch
from model import InputEmbedding
from model import OffsetAttention

embed = InputEmbedding()
dummy = torch.randn(8, 1024, 3)  # batch of 8, 1024 points, xyz
out = embed(dummy)
print("Input embedding output shape:", out.shape)

sa = OffsetAttention(channels=64)
sa_out = sa(out)
print("Offset-attention output shape:", sa_out.shape)