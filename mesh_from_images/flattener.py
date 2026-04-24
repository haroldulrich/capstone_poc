"""Project structural Gaussians onto their nearest detected plane or mesh surface."""

import numpy as np
from typing import Dict, List, TYPE_CHECKING

if TYPE_CHECKING:
    from room_volume import RoomVolume


def flatten_structural(
    splat: Dict[str, np.ndarray],
    is_structural: np.ndarray,
    nearest_plane_idx: np.ndarray,
    planes: List[dict],
    scale_dampen: float = 0.5,
) -> Dict[str, np.ndarray]:
    """Project structural Gaussian centers onto their nearest plane.

    For each structural Gaussian assigned to plane p:
      d = xyz @ normal_p - offset_p   (signed distance to plane)
      xyz_flat = xyz - d * normal_p   (project onto plane surface)

    Color (sh_dc, sh_rest), opacity are preserved (keeps wall texture).
    Log-scale values are reduced by log(scale_dampen) to flatten ellipsoids.

    Args:
        splat: Gaussian splat dict (xyz, scale, rotation, sh_dc, sh_rest, opacity).
        is_structural: (N,) bool mask of structural Gaussians.
        nearest_plane_idx: (N,) int -- which plane each Gaussian is nearest to.
        planes: List of plane dicts with 'normal' and 'offset'.
        scale_dampen: Factor to shrink structural Gaussian scales (0-1).

    Returns:
        New splat dict with structural positions projected onto planes.
    """
    result = {key: val.copy() for key, val in splat.items()}

    if not is_structural.any():
        return result

    normals = np.array([pl["normal"] for pl in planes], dtype=np.float64)
    offsets = np.array([pl["offset"] for pl in planes], dtype=np.float64)

    struct_mask = is_structural
    struct_xyz = result["xyz"][struct_mask].astype(np.float64)
    struct_plane_idx = nearest_plane_idx[struct_mask]

    # Per-Gaussian normal and offset from its assigned plane
    n_vec = normals[struct_plane_idx]  # (M, 3)
    o_vec = offsets[struct_plane_idx]  # (M,)

    # Signed distance to plane
    signed_dist = np.sum(struct_xyz * n_vec, axis=1) - o_vec  # (M,)

    # Project onto plane
    struct_xyz_flat = struct_xyz - signed_dist[:, None] * n_vec
    result["xyz"][struct_mask] = struct_xyz_flat.astype(np.float32)

    # Dampen scale of structural Gaussians (they're in log-space)
    if scale_dampen > 0 and scale_dampen < 1.0:
        result["scale"][struct_mask] += np.log(scale_dampen).astype(np.float32)

    return result


def flatten_structural_mesh(
    splat: Dict[str, np.ndarray],
    is_structural: np.ndarray,
    nearest_face_idx: np.ndarray,
    room_volume: "RoomVolume",
    scale_dampen: float = 0.5,
) -> Dict[str, np.ndarray]:
    """Project structural Gaussians onto the nearest mesh surface.

    Uses room_volume.project_onto_surface() instead of explicit plane projection.

    Args:
        splat: Gaussian splat dict.
        is_structural: (N,) bool mask.
        nearest_face_idx: (N,) int -- which surface element each is nearest to.
        room_volume: RoomVolume implementing project_onto_surface().
        scale_dampen: Factor to shrink structural Gaussian scales (0-1).

    Returns:
        New splat dict with structural positions projected onto surface.
    """
    result = {key: val.copy() for key, val in splat.items()}

    if not is_structural.any():
        return result

    struct_mask = is_structural
    struct_xyz = result["xyz"][struct_mask].astype(np.float64)
    struct_face = nearest_face_idx[struct_mask]

    projected, normals = room_volume.project_onto_surface(struct_xyz, struct_face)
    result["xyz"][struct_mask] = projected

    if scale_dampen > 0 and scale_dampen < 1.0:
        result["scale"][struct_mask] += np.log(scale_dampen).astype(np.float32)

    return result
