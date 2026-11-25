from torch.utils.data import DataLoader
from dataset import ModelNet10Dataset

train_set = ModelNet10Dataset(split="train")
print("Dataset size:", len(train_set))

points, label = train_set[0]
print("Single sample points shape:", points.shape, "label:", label)

loader = DataLoader(train_set, batch_size=8, shuffle=True)
batch_points, batch_labels = next(iter(loader))
print("Batch points shape:", batch_points.shape)
print("Batch labels shape:", batch_labels.shape)