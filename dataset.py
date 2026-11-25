import torch
from torch.utils.data import Dataset

from modelnet_utils import list_samples, load_off_as_pointcloud, normalize_pointcloud


class ModelNet10Dataset(Dataset):
    def __init__(self, root="data/ModelNet10", split="train", num_points=1024):
        self.samples = list_samples(root, split)
        self.num_points = num_points

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        points = load_off_as_pointcloud(path, self.num_points)
        points = normalize_pointcloud(points)
        points = torch.from_numpy(points)
        return points, label