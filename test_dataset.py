from torch.utils.data import DataLoader
from dataset import ModelNet10Dataset
import numpy as np

train_set = ModelNet10Dataset(split="train")
print("Dataset size:", len(train_set))

points, label = train_set[0]
print("Single sample points shape:", points.shape, "label:", label)

loader = DataLoader(train_set, batch_size=8, shuffle=True)
batch_points, batch_labels = next(iter(loader))
print("Batch points shape:", batch_points.shape)
print("Batch labels shape:", batch_labels.shape)

# Same file, loaded twice — should differ now because of random augmentation
sample_a, _ = train_set[0]
sample_b, _ = train_set[0]
print("Are two loads of the same sample identical?", np.allclose(sample_a.numpy(), sample_b.numpy()))

test_set = ModelNet10Dataset(split="test")
test_a, _ = test_set[0]
test_b, _ = test_set[0]
print("Are two loads of the same TEST sample identical?", np.allclose(test_a.numpy(), test_b.numpy()))