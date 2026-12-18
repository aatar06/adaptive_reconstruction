"""Decisions about global memory. CUT3R pose memory is always updated."""
import numpy as np


def pose_distance(poses, pose, depth):
    # trace(R_i^T R) is the Frobenius inner product. Angles here are radians.
    trace = np.einsum("nij,ij->n", poses[:, :3, :3], pose[:3, :3])
    rotation = np.arccos(np.clip((trace - 1) / 2, -1., 1.))
    translation = np.linalg.norm(poses[:, :3, 3] - pose[:3, 3], axis=1)
    return rotation + translation / depth


class SceneBound:
    """Write the global state only when the pose is far from every prior write."""

    def __init__(self, radius):
        if not np.isfinite(radius) or radius <= 0:
            raise ValueError("Expected a positive SceneBound radius")
        self.radius = radius
        self.keys = []

    def accept(self, pose, first_depth=None):
        if not np.isfinite(pose).all():
            raise ValueError("Invalid predicted pose")
        if not self.keys:
            if first_depth is None or not np.isfinite(first_depth) or first_depth <= 0:
                raise ValueError("Missing initial median depth")
            self.depth = first_depth
        elif pose_distance(np.asarray(self.keys), pose, self.depth).min() < self.radius:
            return False
        self.keys.append(pose.copy())
        return True
