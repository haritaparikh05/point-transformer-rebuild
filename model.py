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

class OffsetAttention(nn.Module):
    """Self-attention with an 'offset' residual, as used in Point Cloud Transformer."""

    def __init__(self, channels=64):
        super().__init__()
        self.q_conv = nn.Conv1d(channels, channels // 4, kernel_size=1, bias=False)
        self.k_conv = nn.Conv1d(channels, channels // 4, kernel_size=1, bias=False)
        self.v_conv = nn.Conv1d(channels, channels, kernel_size=1, bias=False)

        self.trans_conv = nn.Conv1d(channels, channels, kernel_size=1)
        self.after_norm = nn.BatchNorm1d(channels)
        self.act = nn.ReLU()
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        # x: (batch, channels, num_points)
        q = self.q_conv(x).permute(0, 2, 1)   # (batch, num_points, channels//4)
        k = self.k_conv(x)                     # (batch, channels//4, num_points)
        v = self.v_conv(x)                      # (batch, channels, num_points)

        energy = torch.bmm(q, k)                # (batch, num_points, num_points)
        attention = self.softmax(energy)
        attention = attention / (1e-9 + attention.sum(dim=1, keepdim=True))

        out = torch.bmm(v, attention.permute(0, 2, 1))  # (batch, channels, num_points)

        offset = x - out
        offset = self.act(self.after_norm(self.trans_conv(offset)))
        return x + offset