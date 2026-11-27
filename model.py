import torch
import torch.nn as nn


class InputEmbedding(nn.Module):
    """Shared MLP applied per-point: maps raw (x, y, z) to a 64-dim feature."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv1d(3, 64, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm1d(64)
        self.conv2 = nn.Conv1d(64, 64, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm1d(64)
        self.relu = nn.ReLU()

    def forward(self, x):
        # x: (batch, num_points, 3) -> Conv1d expects (batch, channels, num_points)
        x = x.transpose(1, 2)
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        return x  # (batch, 64, num_points)