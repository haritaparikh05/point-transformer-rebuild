import trimesh
import numpy as np


def load_off_as_pointcloud(path, num_points=1024):
    """Load a .off mesh file and sample a fixed-size point cloud from its surface."""
    mesh = trimesh.load(path, file_type="off", process=False)
    points, _ = trimesh.sample.sample_surface(mesh, num_points)
    return np.array(points, dtype=np.float32)


def normalize_pointcloud(points):
    """Center at origin and scale to fit inside a unit sphere."""
    centroid = points.mean(axis=0)
    points = points - centroid
    furthest_distance = np.max(np.linalg.norm(points, axis=1))
    points = points / furthest_distance
    return points