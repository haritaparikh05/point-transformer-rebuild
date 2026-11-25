from modelnet_utils import load_off_as_pointcloud, normalize_pointcloud
from modelnet_utils import list_samples

path = "data/ModelNet10/chair/train/chair_0001.off"

points = load_off_as_pointcloud(path, num_points=1024)
print("Raw sampled shape:", points.shape)
print("Raw min/max:", points.min(), points.max())

points = normalize_pointcloud(points)
print("Normalized shape:", points.shape)
print("Normalized min/max:", points.min(), points.max())


train_samples = list_samples("data/ModelNet10", "train")
test_samples = list_samples("data/ModelNet10", "test")
print("Train samples:", len(train_samples))
print("Test samples:", len(test_samples))