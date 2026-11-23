from modelnet_utils import load_off_as_pointcloud, normalize_pointcloud

path = "data/ModelNet10/chair/train/chair_0001.off"

points = load_off_as_pointcloud(path, num_points=1024)
print("Raw sampled shape:", points.shape)
print("Raw min/max:", points.min(), points.max())

points = normalize_pointcloud(points)
print("Normalized shape:", points.shape)
print("Normalized min/max:", points.min(), points.max())