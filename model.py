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

class PointTransformerBackbone(nn.Module):
    """Input embedding -> 4 stacked offset-attention layers -> concat -> shared MLP -> global feature."""

    def __init__(self):
        super().__init__()
        self.input_embedding = InputEmbedding()

        self.sa1 = OffsetAttention(channels=64)
        self.sa2 = OffsetAttention(channels=64)
        self.sa3 = OffsetAttention(channels=64)
        self.sa4 = OffsetAttention(channels=64)

        self.conv_fuse = nn.Conv1d(64 * 4, 1024, kernel_size=1, bias=False)
        self.bn_fuse = nn.BatchNorm1d(1024)
        self.relu = nn.ReLU()

    def forward(self, x):
        # x: (batch, num_points, 3)
        x = self.input_embedding(x)  # (batch, 64, num_points)

        x1 = self.sa1(x)
        x2 = self.sa2(x1)
        x3 = self.sa3(x2)
        x4 = self.sa4(x3)

        x_concat = torch.cat([x1, x2, x3, x4], dim=1)  # (batch, 256, num_points)
        x_fused = self.relu(self.bn_fuse(self.conv_fuse(x_concat)))  # (batch, 1024, num_points)

        global_feature = torch.max(x_fused, dim=2)[0]  # (batch, 1024)
        return global_feature

class ClassificationHead(nn.Module):
    """MLP decoder: global feature (1024) -> 512 -> 256 -> num_classes."""

    def __init__(self, num_classes=10, dropout=0.5):
        super().__init__()
        self.fc1 = nn.Linear(1024, 512)
        self.bn1 = nn.BatchNorm1d(512)
        self.fc2 = nn.Linear(512, 256)
        self.bn2 = nn.BatchNorm1d(256)
        self.fc3 = nn.Linear(256, num_classes)

        self.leaky_relu = nn.LeakyReLU(negative_slope=0.2)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.dropout(self.leaky_relu(self.bn1(self.fc1(x))))
        x = self.dropout(self.leaky_relu(self.bn2(self.fc2(x))))
        x = self.fc3(x)
        return x

class PointTransformerClassifier(nn.Module):
    """Full model: input embedding -> attention backbone -> classification head."""

    def __init__(self, num_classes=10, dropout=0.5):
        super().__init__()
        self.backbone = PointTransformerBackbone()
        self.head = ClassificationHead(num_classes=num_classes, dropout=dropout)

    def forward(self, x):
        global_feature = self.backbone(x)
        logits = self.head(global_feature)
        return logits