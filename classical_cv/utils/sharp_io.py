"""SHARP Gaussian Splat PLY I/O and transform utilities.

Reads/writes the non-standard PLY format produced by Apple's SHARP
(~1.2M Gaussians per image with position, scale, rotation quaternion,
spherical harmonic color coefficients, and opacity).
"""

import numpy as np
from pathlib import Path
from typing import Dict, Optional


# Fields in a SHARP Gaussian splat PLY (order matters for write-back)
SPLAT_POSITION_FIELDS = ["x", "y", "z"]
SPLAT_SCALE_FIELDS = ["scale_0", "scale_1", "scale_2"]
SPLAT_ROTATION_FIELDS = ["rot_0", "rot_1", "rot_2", "rot_3"]
SPLAT_DC_FIELDS = ["f_dc_0", "f_dc_1", "f_dc_2"]
SPLAT_REST_FIELDS = [f"f_rest_{i}" for i in range(45)]
SPLAT_OPACITY_FIELD = "opacity"

ALL_SPLAT_FIELDS = (
    SPLAT_POSITION_FIELDS
    + SPLAT_SCALE_FIELDS
    + SPLAT_ROTATION_FIELDS
    + SPLAT_DC_FIELDS
    + SPLAT_REST_FIELDS
    + [SPLAT_OPACITY_FIELD]
)


def load_sharp_ply(path: str) -> Dict[str, np.ndarray]:
    """Load a SHARP Gaussian splat PLY file.

    Returns a dict with keys:
        xyz:      (N, 3) float32 -- Gaussian centers
        scale:    (N, 3) float32 -- log-scale of ellipsoid axes
        rotation: (N, 4) float32 -- quaternion (w, x, y, z)
        sh_dc:    (N, 3) float32 -- base RGB (SH DC term)
        sh_rest:  (N, 45) float32 -- higher-order SH coefficients
        opacity:  (N,) float32 -- raw opacity (pre-sigmoid)
    """
    from plyfile import PlyData

    ply = PlyData.read(str(path))
    v = ply["vertex"]
    n = len(v)

    # Detect which SH rest fields are present (SHARP outputs may have none)
    available_fields = set(v.data.dtype.names)
    sh_rest_fields = [f"f_rest_{i}" for i in range(45) if f"f_rest_{i}" in available_fields]

    result = {
        "xyz": np.column_stack([v["x"], v["y"], v["z"]]).astype(np.float32),
        "scale": np.column_stack(
            [v["scale_0"], v["scale_1"], v["scale_2"]]
        ).astype(np.float32),
        "rotation": np.column_stack(
            [v["rot_0"], v["rot_1"], v["rot_2"], v["rot_3"]]
        ).astype(np.float32),
        "sh_dc": np.column_stack(
            [v["f_dc_0"], v["f_dc_1"], v["f_dc_2"]]
        ).astype(np.float32),
        "sh_rest": np.column_stack(
            [v[f] for f in sh_rest_fields]
        ).astype(np.float32) if sh_rest_fields else np.zeros((n, 0), dtype=np.float32),
        "opacity": np.array(v["opacity"], dtype=np.float32),
    }

    print(f"Loaded SHARP splat: {n:,} Gaussians from {path}")
    bbox_min = result["xyz"].min(axis=0)
    bbox_max = result["xyz"].max(axis=0)
    extent = bbox_max - bbox_min
    print(f"  Bounding box: [{bbox_min[0]:.3f}, {bbox_min[1]:.3f}, {bbox_min[2]:.3f}]"
          f" -> [{bbox_max[0]:.3f}, {bbox_max[1]:.3f}, {bbox_max[2]:.3f}]")
    print(f"  Extent: {extent[0]:.3f} x {extent[1]:.3f} x {extent[2]:.3f}")

    return result


def save_sharp_ply(splat: Dict[str, np.ndarray], path: str) -> str:
    """Write a Gaussian splat dict back to PLY format.

    Args:
        splat: Dict with same keys as load_sharp_ply output.
        path: Output .ply path.

    Returns:
        Absolute path to saved file.
    """
    from plyfile import PlyData, PlyElement

    n = len(splat["xyz"])
    n_sh_rest = splat["sh_rest"].shape[1] if splat["sh_rest"].ndim == 2 else 0
    sh_rest_fields = [f"f_rest_{i}" for i in range(n_sh_rest)]

    fields = (
        SPLAT_POSITION_FIELDS
        + SPLAT_SCALE_FIELDS
        + SPLAT_ROTATION_FIELDS
        + SPLAT_DC_FIELDS
        + sh_rest_fields
        + [SPLAT_OPACITY_FIELD]
    )
    dtype = [(f, "f4") for f in fields]
    arr = np.empty(n, dtype=dtype)

    # Position
    for i, f in enumerate(SPLAT_POSITION_FIELDS):
        arr[f] = splat["xyz"][:, i]
    # Scale
    for i, f in enumerate(SPLAT_SCALE_FIELDS):
        arr[f] = splat["scale"][:, i]
    # Rotation
    for i, f in enumerate(SPLAT_ROTATION_FIELDS):
        arr[f] = splat["rotation"][:, i]
    # SH DC
    for i, f in enumerate(SPLAT_DC_FIELDS):
        arr[f] = splat["sh_dc"][:, i]
    # SH rest (may be empty)
    for i, f in enumerate(sh_rest_fields):
        arr[f] = splat["sh_rest"][:, i]
    # Opacity
    arr[SPLAT_OPACITY_FIELD] = splat["opacity"]

    el = PlyElement.describe(arr, "vertex")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    PlyData([el]).write(str(path))
    print(f"Saved splat ({n:,} Gaussians) -> {path}")
    return str(Path(path).resolve())


def splat_bounding_box(splat: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Return bounding box info for a splat."""
    xyz = splat["xyz"]
    return {
        "min": xyz.min(axis=0),
        "max": xyz.max(axis=0),
        "center": xyz.mean(axis=0),
        "extent": xyz.max(axis=0) - xyz.min(axis=0),
    }


def splat_to_point_cloud(splat: Dict[str, np.ndarray]) -> np.ndarray:
    """Extract Gaussian centers as an (N, 3) point cloud."""
    return splat["xyz"].copy()


def quaternion_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Multiply quaternions. Each is (N, 4) with [w, x, y, z] convention.

    If one is (4,) and the other is (N, 4), broadcasts correctly.
    """
    w1, x1, y1, z1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    w2, x2, y2, z2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    return np.stack([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
    ], axis=-1).astype(np.float32)


def rotation_matrix_to_quaternion(R: np.ndarray) -> np.ndarray:
    """Convert a 3x3 rotation matrix to [w, x, y, z] quaternion."""
    # Shepperd's method
    trace = np.trace(R)
    if trace > 0:
        s = 0.5 / np.sqrt(trace + 1.0)
        w = 0.25 / s
        x = (R[2, 1] - R[1, 2]) * s
        y = (R[0, 2] - R[2, 0]) * s
        z = (R[1, 0] - R[0, 1]) * s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float32)
    return q / np.linalg.norm(q)


def transform_splat(
    splat: Dict[str, np.ndarray],
    R: np.ndarray,
    t: np.ndarray,
    scale: float = 1.0,
) -> Dict[str, np.ndarray]:
    """Transform a Gaussian splat from camera frame to world frame.

    Applies: world_xyz = R @ (scale * camera_xyz) + t

    Also rotates Gaussian orientations and scales ellipsoid sizes.

    Args:
        splat: Dict from load_sharp_ply.
        R: 3x3 rotation matrix (camera-to-world).
        t: 3x1 or (3,) translation vector.
        scale: Uniform scale factor.

    Returns:
        New splat dict (deep copy, original unchanged).
    """
    t = np.asarray(t, dtype=np.float64).ravel()

    # Transform positions
    xyz_scaled = splat["xyz"].astype(np.float64) * scale
    xyz_world = (R @ xyz_scaled.T).T + t[None, :]

    # Rotate Gaussian orientations (quaternion multiplication)
    R_quat = rotation_matrix_to_quaternion(R)
    rot_world = quaternion_multiply(
        R_quat[None, :],  # broadcast (1, 4) x (N, 4)
        splat["rotation"],
    )

    # Scale ellipsoid sizes (they're in log-space)
    scale_world = splat["scale"] + np.log(scale).astype(np.float32)

    return {
        "xyz": xyz_world.astype(np.float32),
        "scale": scale_world,
        "rotation": rot_world,
        "sh_dc": splat["sh_dc"].copy(),
        "sh_rest": splat["sh_rest"].copy(),
        "opacity": splat["opacity"].copy(),
    }


def concatenate_splats(splats: list) -> Dict[str, np.ndarray]:
    """Concatenate multiple splat dicts into one."""
    return {
        key: np.concatenate([s[key] for s in splats], axis=0)
        for key in splats[0].keys()
    }


def voxel_deduplicate(
    splat: Dict[str, np.ndarray],
    voxel_size: float = 0.01,
) -> Dict[str, np.ndarray]:
    """Deduplicate overlapping Gaussians via voxel grid.

    For each voxel cell, keeps the Gaussian with highest opacity.
    """
    xyz = splat["xyz"]
    opacity = splat["opacity"]

    # Quantize positions to voxel grid
    voxel_indices = np.floor(xyz / voxel_size).astype(np.int64)

    # Hash voxel indices to unique keys
    # Shift to non-negative
    voxel_indices -= voxel_indices.min(axis=0)
    dims = voxel_indices.max(axis=0) + 1

    keys = (
        voxel_indices[:, 0] * dims[1] * dims[2]
        + voxel_indices[:, 1] * dims[2]
        + voxel_indices[:, 2]
    )

    # For each unique voxel, keep the highest-opacity Gaussian
    unique_keys, inverse = np.unique(keys, return_inverse=True)
    n_unique = len(unique_keys)
    best_indices = np.full(n_unique, -1, dtype=np.int64)
    best_opacity = np.full(n_unique, -np.inf, dtype=np.float32)

    for i in range(len(opacity)):
        vk = inverse[i]
        if opacity[i] > best_opacity[vk]:
            best_opacity[vk] = opacity[i]
            best_indices[vk] = i

    keep = best_indices[best_indices >= 0]
    keep.sort()

    result = {key: val[keep] for key, val in splat.items()}
    removed = len(xyz) - len(keep)
    print(f"Dedup: {len(xyz):,} -> {len(keep):,} Gaussians "
          f"(removed {removed:,}, voxel_size={voxel_size})")
    return result


def _quaternion_to_matrix_batch(q: np.ndarray) -> np.ndarray:
    """Convert (N, 4) quaternions (w, x, y, z) to (N, 3, 3) rotation matrices."""
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    n = np.sqrt(w*w + x*x + y*y + z*z)
    w, x, y, z = w/n, x/n, y/n, z/n

    R = np.zeros((len(q), 3, 3), dtype=np.float64)
    R[:, 0, 0] = 1 - 2*(y*y + z*z)
    R[:, 0, 1] = 2*(x*y - z*w)
    R[:, 0, 2] = 2*(x*z + y*w)
    R[:, 1, 0] = 2*(x*y + z*w)
    R[:, 1, 1] = 1 - 2*(x*x + z*z)
    R[:, 1, 2] = 2*(y*z - x*w)
    R[:, 2, 0] = 2*(x*z - y*w)
    R[:, 2, 1] = 2*(y*z + x*w)
    R[:, 2, 2] = 1 - 2*(x*x + y*y)
    return R


def extract_normals(splat: Dict[str, np.ndarray]) -> np.ndarray:
    """Extract surface normals from Gaussian covariance.

    Each Gaussian is an ellipsoid defined by scale (3 axis lengths in log-space)
    and rotation (quaternion). The shortest axis of the ellipsoid approximates
    the surface normal -- flat Gaussians (walls, floors) have one very short axis
    perpendicular to the surface.

    Args:
        splat: Gaussian splat dict with 'scale' (N, 3) and 'rotation' (N, 4).

    Returns:
        (N, 3) unit normal vectors.
    """
    # Scale is in log-space: actual axis lengths = exp(scale)
    scale = np.exp(splat["scale"].astype(np.float64))  # (N, 3)
    rotation = splat["rotation"].astype(np.float64)     # (N, 4) -- w, x, y, z

    # Find which axis is shortest for each Gaussian
    shortest_axis = np.argmin(scale, axis=1)  # (N,) -- 0, 1, or 2

    # Build rotation matrices
    R = _quaternion_to_matrix_batch(rotation)  # (N, 3, 3)

    # The normal is the column of R corresponding to the shortest axis
    normals = np.zeros((len(scale), 3), dtype=np.float64)
    for i in range(len(scale)):
        normals[i] = R[i, :, shortest_axis[i]]

    # Normalize (should already be unit, but ensure)
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-10)
    return (normals / norms).astype(np.float32)


def consensus_fuse(
    splat: Dict[str, np.ndarray],
    voxel_size: float = 0.01,
    normal_threshold: float = 0.5,
) -> Dict[str, np.ndarray]:
    """Fuse overlapping Gaussians via opacity-weighted averaging with normal compatibility.

    When multiple Gaussians land in the same voxel:
    1. Compute surface normals from each Gaussian's covariance
    2. Group by normal compatibility (dot product > threshold)
    3. Within each compatible group: average position, color, scale weighted by opacity
    4. Set fused opacity to max (seen by multiple frames = confident)

    This replaces voxel_deduplicate with a method that preserves information
    from multiple observations instead of discarding all but one.

    Args:
        splat: Concatenated Gaussian splat dict.
        voxel_size: Spatial resolution for grouping.
        normal_threshold: Minimum dot product between normals to be considered
            compatible (0 = any angle, 1 = exactly parallel). 0.5 ~= 60 deg.

    Returns:
        Fused splat dict with fewer, higher-quality Gaussians.
    """
    xyz = splat["xyz"].astype(np.float64)
    opacity = splat["opacity"].astype(np.float64)
    n_input = len(xyz)

    # Sigmoid of pre-sigmoid opacity for weighting
    weights = 1.0 / (1.0 + np.exp(-opacity))  # (N,) in [0, 1]

    # Extract normals from Gaussian covariance
    normals = extract_normals(splat)  # (N, 3)

    # Quantize to voxels
    voxel_indices = np.floor(xyz / voxel_size).astype(np.int64)
    voxel_indices -= voxel_indices.min(axis=0)
    dims = voxel_indices.max(axis=0) + 1

    keys = (
        voxel_indices[:, 0] * dims[1] * dims[2]
        + voxel_indices[:, 1] * dims[2]
        + voxel_indices[:, 2]
    )

    unique_keys, inverse = np.unique(keys, return_inverse=True)
    n_voxels = len(unique_keys)

    # Build per-voxel lists of Gaussian indices
    voxel_members = [[] for _ in range(n_voxels)]
    for i in range(n_input):
        voxel_members[inverse[i]].append(i)

    # Identify which splat fields to fuse
    # Position and color are averaged; opacity takes max; scale averaged in log-space
    avg_fields = {"xyz", "sh_dc", "sh_rest", "scale"}
    max_fields = {"opacity"}
    # Rotation: take from the highest-opacity member (averaging quaternions is tricky)
    take_best_fields = {"rotation"}

    # Pre-allocate output
    fused_indices = []  # Will collect one output index per fused group

    # For each voxel, check normal compatibility and merge compatible groups
    fused_data = {key: [] for key in splat.keys()}

    for vk in range(n_voxels):
        members = voxel_members[vk]
        if not members:
            continue

        if len(members) == 1:
            # Single Gaussian -- keep as-is
            idx = members[0]
            for key in splat.keys():
                fused_data[key].append(splat[key][idx])
            continue

        # Multiple Gaussians in this voxel -- group by normal compatibility
        member_arr = np.array(members)
        member_normals = normals[member_arr]  # (M, 3)
        member_weights = weights[member_arr]  # (M,)

        # Simple greedy grouping: seed with highest-opacity, absorb compatible
        used = np.zeros(len(members), dtype=bool)
        order = np.argsort(-member_weights)  # highest opacity first

        for seed_pos in range(len(order)):
            if used[order[seed_pos]]:
                continue

            seed = order[seed_pos]
            group = [seed]
            used[seed] = True
            seed_normal = member_normals[seed]

            for other_pos in range(seed_pos + 1, len(order)):
                other = order[other_pos]
                if used[other]:
                    continue
                # Check normal compatibility
                dot = abs(np.dot(seed_normal, member_normals[other]))
                if dot >= normal_threshold:
                    group.append(other)
                    used[other] = True

            # Fuse the group
            group_indices = member_arr[group]
            group_weights = weights[group_indices]
            w_sum = group_weights.sum()

            if w_sum < 1e-10:
                # Degenerate -- keep the first
                idx = group_indices[0]
                for key in splat.keys():
                    fused_data[key].append(splat[key][idx])
                continue

            w_norm = group_weights / w_sum  # (G,) normalized weights

            for key in splat.keys():
                vals = splat[key][group_indices]  # (G, ...)
                if key in avg_fields:
                    # Weighted average
                    if vals.ndim == 1:
                        fused_val = np.sum(vals * w_norm)
                    else:
                        fused_val = np.sum(vals * w_norm[:, None], axis=0)
                    fused_data[key].append(fused_val.astype(vals.dtype))
                elif key in max_fields:
                    fused_data[key].append(vals.max(axis=0))
                elif key in take_best_fields:
                    # Take from highest-opacity member
                    fused_data[key].append(vals[0])  # already sorted by weight
                else:
                    # Unknown field -- take from best
                    fused_data[key].append(vals[0])

    # Stack into arrays
    result = {}
    for key in splat.keys():
        if fused_data[key]:
            result[key] = np.stack(fused_data[key], axis=0)
        else:
            result[key] = splat[key][:0]  # empty with correct dtype

    n_output = len(result["xyz"])
    print(f"Consensus fuse: {n_input:,} -> {n_output:,} Gaussians "
          f"(voxel={voxel_size}, normal_thresh={normal_threshold})")
    return result
