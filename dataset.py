import torch
from torch.utils.data import Dataset

from modelnet_utils import list_samples, load_off_as_pointcloud, normalize_pointcloud
from modelnet_utils import (
    list_samples,
    load_off_as_pointcloud,
    normalize_pointcloud,
    random_rotate_z,
    jitter_points,
)

class ModelNet10Dataset(Dataset):
    def __init__(self, root="data/ModelNet10", split="train", num_points=1024):
        self.samples = list_samples(root, split)
        self.num_points = num_points
        self.split = split

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        seed = idx if self.split == "test" else None
        points = load_off_as_pointcloud(path, self.num_points, seed=seed)
        points = normalize_pointcloud(points)

        if self.split == "train":
            points = random_rotate_z(points)
            points = jitter_points(points)

        points = torch.from_numpy(points)
        return points, label