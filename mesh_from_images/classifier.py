"""Classify Gaussians as structural (wall/floor/ceiling) or object (furniture)."""

import numpy as np
from typing import List, Tuple, TYPE_CHECKING

if TYPE_CHECKING:
    from room_volume import RoomVolume


def classify_gaussians(
    xyz: np.ndarray,
    planes: List[dict],
    distance_threshold: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Classify each Gaussian as structural or object based on plane proximity.

    For each Gaussian center, compute distance to every plane.
    Gaussians within distance_threshold of any plane are structural.

    Args:
        xyz: (N, 3) Gaussian centers in world frame.
        planes: List of plane dicts with 'normal' and 'offset' keys.
        distance_threshold: Max distance to be considered structural.

    Returns:
        is_structural: (N,) bool -- True if structural.
        nearest_plane_idx: (N,) int -- index of closest plane.
        min_distance: (N,) float -- distance to closest plane.
    """
    n = len(xyz)
    p = len(planes)

    # Build (P, 3) normals and (P,) offsets
    normals = np.array([pl["normal"] for pl in planes], dtype=np.float64)  # (P, 3)
    offsets = np.array([pl["offset"] for pl in planes], dtype=np.float64)  # (P,)

    # Compute signed distance of each point to each plane: (N, P)
    # dist = |xyz @ normal - offset|
    signed = xyz.astype(np.float64) @ normals.T - offsets[None, :]  # (N, P)
    distances = np.abs(signed)  # (N, P)

    # Find nearest plane for each Gaussian
    nearest_plane_idx = np.argmin(distances, axis=1)  # (N,)
    min_distance = distances[np.arange(n), nearest_plane_idx]  # (N,)

    # Structural if within threshold of any plane
    is_structural = min_distance < distance_threshold

    return is_structural, nearest_plane_idx, min_distance


def classify_gaussians_mesh(
    xyz: np.ndarray,
    room_volume: "RoomVolume",
    distance_threshold: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Classify Gaussians using a RoomVolume's surface distance.

    Works with any RoomVolume (RoomCube or RoomMesh). Uses the volume's
    distance_to_surface method instead of explicit plane equations.

    Args:
        xyz: (N, 3) Gaussian centers in world frame.
        room_volume: RoomVolume implementing distance_to_surface().
        distance_threshold: Max distance to be considered structural.

    Returns:
        is_structural: (N,) bool -- True if structural.
        nearest_face_idx: (N,) int -- index of closest surface element.
        min_distance: (N,) float -- distance to closest surface.
    """
    distances, face_indices = room_volume.distance_to_surface(xyz)
    is_structural = distances < distance_threshold
    return is_structural, face_indices, distances
