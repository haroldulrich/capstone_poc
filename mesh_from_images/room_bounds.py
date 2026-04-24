"""Compute room bounding volume from detected planes and Manhattan frame."""

import numpy as np
from typing import List, Tuple


def compute_room_bounds(
    planes: List[dict],
    R_manhattan: np.ndarray,
    margin: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute axis-aligned room bounds in Manhattan frame.

    Groups planes by manhattan_axis. For each axis, finds min/max offset
    to determine room extent, then adds margin.

    Args:
        planes: List of plane dicts with 'normal', 'offset', 'manhattan_axis'.
        R_manhattan: (3, 3) rotation matrix (columns = Manhattan axes in world).
        margin: Extra slack in world units beyond outermost planes.

    Returns:
        bounds_min: (3,) lower bounds in Manhattan frame.
        bounds_max: (3,) upper bounds in Manhattan frame.
    """
    # For each Manhattan axis, collect plane offsets
    axis_offsets = {0: [], 1: [], 2: []}
    for pl in planes:
        axis = pl["manhattan_axis"]
        axis_offsets[axis].append(pl["offset"])

    bounds_min = np.full(3, -np.inf)
    bounds_max = np.full(3, np.inf)

    for axis in range(3):
        if axis_offsets[axis]:
            offsets = np.array(axis_offsets[axis])
            bounds_min[axis] = offsets.min() - margin
            bounds_max[axis] = offsets.max() + margin

    # If any axis had no planes, use a generous default
    for axis in range(3):
        if np.isinf(bounds_min[axis]):
            bounds_min[axis] = -10.0
            bounds_max[axis] = 10.0

    return bounds_min, bounds_max


def is_inside_room(
    xyz: np.ndarray,
    R_manhattan: np.ndarray,
    bounds_min: np.ndarray,
    bounds_max: np.ndarray,
) -> np.ndarray:
    """Test which points lie inside the room bounding volume.

    Transforms points to Manhattan frame and checks axis-aligned bounds.

    Args:
        xyz: (N, 3) points in world frame.
        R_manhattan: (3, 3) rotation -- columns are Manhattan axes in world frame.
        bounds_min: (3,) lower bounds in Manhattan frame.
        bounds_max: (3,) upper bounds in Manhattan frame.

    Returns:
        (N,) bool mask -- True if inside room bounds.
    """
    # Transform to Manhattan frame: xyz_m = R_manhattan^T @ xyz^T
    # R_manhattan columns are the Manhattan axes, so R^T rotates world -> Manhattan
    xyz_m = (R_manhattan.T @ xyz.astype(np.float64).T).T  # (N, 3)

    inside = np.ones(len(xyz), dtype=bool)
    for axis in range(3):
        inside &= (xyz_m[:, axis] >= bounds_min[axis])
        inside &= (xyz_m[:, axis] <= bounds_max[axis])

    return inside
