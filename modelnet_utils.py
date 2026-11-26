import trimesh
import numpy as np
import os

def load_off_as_pointcloud(path, num_points=1024, seed=None):
    """Load a .off mesh file and sample a fixed-size point cloud from its surface.
    If seed is given, sampling is deterministic (same points every call)."""
    mesh = trimesh.load(path, file_type="off", process=False)
    points, _ = trimesh.sample.sample_surface(mesh, num_points, seed=seed)
    return np.array(points, dtype=np.float32)

def normalize_pointcloud(points):
    """Center at origin and scale to fit inside a unit sphere."""
    centroid = points.mean(axis=0)
    points = points - centroid
    furthest_distance = np.max(np.linalg.norm(points, axis=1))
    points = points / furthest_distance
    return points

CLASSES = [
    "bathtub", "bed", "chair", "desk", "dresser",
    "monitor", "night_stand", "sofa", "table", "toilet",
]


def list_samples(root, split):
    """List (filepath, label_index) pairs for a given split ('train' or 'test')."""
    samples = []
    for label_idx, class_name in enumerate(CLASSES):
        class_dir = os.path.join(root, class_name, split)
        for fname in sorted(os.listdir(class_dir)):
            if fname.endswith(".off"):
                samples.append((os.path.join(class_dir, fname), label_idx))
    return samples

def random_rotate_z(points):
    """Randomly rotate the point cloud around the vertical (z) axis."""
    theta = np.random.uniform(0, 2 * np.pi)
    cos, sin = np.cos(theta), np.sin(theta)
    rotation_matrix = np.array([
        [cos, -sin, 0],
        [sin, cos, 0],
        [0, 0, 1],
    ], dtype=np.float32)
    return points @ rotation_matrix.T


def jitter_points(points, sigma=0.01, clip=0.02):
    """Add small random noise to each point's position."""
    noise = np.clip(sigma * np.random.randn(*points.shape), -clip, clip)
    return points + noise.astype(np.float32)