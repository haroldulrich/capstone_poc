"""Auto-generate a Starting Mesh from SHARP probe frames.

Instead of relying on Manhattan plane detection (which produces a rigid
axis-aligned box), this module derives the room volume directly from
SHARP's own depth predictions. A few well-spaced frames are enough to
approximate the scene extent.

Algorithm:
    1. Select N probe frames (well-spaced by SfM pose or user-specified)
    2. Load each frame's SHARP splat
    3. Filter to high-confidence Gaussians (high opacity, reasonable depth)
    4. Transform to world frame using SfM camera poses
    5. Compute the convex hull of the combined point cloud
    6. Optionally shrink the hull inward to tighten the volume
    7. Return as a RoomMesh for use with the pipeline

The resulting mesh is data-driven: an L-shaped room produces an L-shaped
volume, a room with a bay window extends to include it, etc.
"""

import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from room_volume import RoomMesh


def select_probe_frames(
    poses: Dict[int, object],
    n_probes: int = 5,
) -> List[int]:
    """Select well-spaced probe frames by maximizing angular diversity.

    Greedily picks frames whose viewing directions are most different
    from already-selected frames.

    Args:
        poses: {frame_idx: CameraPose} with R (world-to-camera rotation).
        n_probes: Number of probe frames to select.

    Returns:
        List of frame indices.
    """
    indices = sorted(poses.keys())
    if len(indices) <= n_probes:
        return indices

    # Camera forward direction in world frame
    forwards = {}
    for idx in indices:
        R = poses[idx].R
        forwards[idx] = R.T[:, 2]  # camera Z in world frame

    # Greedy selection: start with first frame, add most-different each step
    selected = [indices[0]]

    for _ in range(n_probes - 1):
        best_idx = None
        best_min_dist = -1

        for idx in indices:
            if idx in selected:
                continue
            # Min angular distance to any already-selected frame
            min_cos = max(np.dot(forwards[idx], forwards[s]) for s in selected)
            # We want to maximize the minimum angular distance (most different)
            angular_dist = 1.0 - min_cos  # 0 = same direction, 2 = opposite
            if angular_dist > best_min_dist:
                best_min_dist = angular_dist
                best_idx = idx

        if best_idx is not None:
            selected.append(best_idx)

    return sorted(selected)


def _filter_splat(
    splat: Dict[str, np.ndarray],
    min_opacity: float = 0.0,
    depth_percentile: float = 90.0,
    n_max: int = 10000,
) -> np.ndarray:
    """Filter a SHARP splat to high-confidence, foreground Gaussians.

    Returns (M, 3) xyz positions in camera frame.
    """
    xyz = splat["xyz"]
    opacity = splat["opacity"]

    # Sigmoid of pre-sigmoid opacity
    sigmoid_op = 1.0 / (1.0 + np.exp(-opacity.astype(np.float64)))

    # Opacity filter
    mask = sigmoid_op > min_opacity

    # Depth filter: keep only foreground (clip at percentile)
    z = xyz[:, 2]
    z_valid = z[mask & (z > 0.1)]
    if len(z_valid) > 0:
        z_cutoff = np.percentile(z_valid, depth_percentile)
        mask &= (z > 0.1) & (z < z_cutoff)

    xyz_filtered = xyz[mask]

    # Subsample if too many
    if len(xyz_filtered) > n_max:
        idx = np.random.choice(len(xyz_filtered), n_max, replace=False)
        xyz_filtered = xyz_filtered[idx]

    return xyz_filtered.astype(np.float64)


def _transform_to_world(
    xyz_cam: np.ndarray,
    pose,
    scale: float = 1.0,
) -> np.ndarray:
    """Transform camera-frame points to world frame.

    Args:
        xyz_cam: (N, 3) points in camera frame.
        pose: CameraPose (world-to-camera: X_cam = R @ X_world + t).
        scale: Uniform scale factor.

    Returns:
        (N, 3) points in world frame.
    """
    R_cam2world = pose.R.T
    t_cam2world = -pose.R.T @ pose.t.reshape(3, 1)
    xyz_scaled = xyz_cam * scale
    xyz_world = (R_cam2world @ xyz_scaled.T).T + t_cam2world.ravel()
    return xyz_world


def generate_starting_mesh(
    splats: Dict[int, Dict[str, np.ndarray]],
    poses: Dict[int, object],
    scales: Dict[int, float],
    n_probes: int = 5,
    min_opacity: float = 0.5,
    depth_percentile: float = 85.0,
    shrink_factor: float = 0.0,
    probe_indices: Optional[List[int]] = None,
) -> RoomMesh:
    """Generate a Starting Mesh from SHARP probe frames.

    Args:
        splats: {frame_idx: sharp_splat_dict} in camera frame.
        poses: {frame_idx: CameraPose} (world-to-camera).
        scales: {frame_idx: scale_factor} from scale estimation.
        n_probes: Number of probe frames to use (if probe_indices not specified).
        min_opacity: Minimum sigmoid opacity to include a Gaussian.
        depth_percentile: Clip depth at this percentile to exclude background.
        shrink_factor: Shrink the convex hull inward by this fraction (0 = no shrink,
            0.1 = shrink 10% toward centroid). Helps exclude distant outliers.
        probe_indices: Explicit frame indices to use as probes.

    Returns:
        RoomMesh -- convex hull of the filtered, world-frame probe points.
    """
    import trimesh

    # Select probe frames
    available = sorted(set(splats.keys()) & set(poses.keys()))
    if probe_indices:
        probes = [i for i in probe_indices if i in available]
    else:
        probes = select_probe_frames(
            {idx: poses[idx] for idx in available},
            n_probes=n_probes,
        )

    print(f"  Probe frames: {probes}")

    # Collect filtered, world-frame points from each probe
    all_points = []
    for idx in probes:
        xyz_cam = _filter_splat(
            splats[idx],
            min_opacity=min_opacity,
            depth_percentile=depth_percentile,
        )
        if len(xyz_cam) == 0:
            continue

        scale = scales.get(idx, 1.0)
        xyz_world = _transform_to_world(xyz_cam, poses[idx], scale)
        all_points.append(xyz_world)
        print(f"    Frame {idx}: {len(xyz_cam):,} points -> world frame (scale={scale:.4f})")

    if not all_points:
        raise ValueError("No probe points survived filtering. Check opacity/depth thresholds.")

    combined = np.concatenate(all_points, axis=0)
    print(f"  Combined: {len(combined):,} points")

    # Remove spatial outliers (>3 MADs from median)
    center = np.median(combined, axis=0)
    dists = np.linalg.norm(combined - center, axis=1)
    dist_med = np.median(dists)
    dist_mad = np.median(np.abs(dists - dist_med))
    if dist_mad > 1e-6:
        keep = dists < dist_med + 3.0 * dist_mad
        n_removed = (~keep).sum()
        if n_removed > 0:
            combined = combined[keep]
            print(f"  Outlier removal: {n_removed:,} points removed")

    # Compute convex hull
    cloud = trimesh.PointCloud(combined)
    hull = cloud.convex_hull

    if not hull.is_watertight:
        print("  Warning: convex hull is not watertight")

    # Optional: shrink hull toward centroid
    if shrink_factor > 0:
        centroid = hull.centroid
        hull.vertices = centroid + (1.0 - shrink_factor) * (hull.vertices - centroid)

    mesh = RoomMesh(
        vertices=np.array(hull.vertices, dtype=np.float64),
        faces=np.array(hull.faces, dtype=np.int64),
    )

    extent = combined.max(axis=0) - combined.min(axis=0)
    print(f"  Starting Mesh: {len(mesh.vertices)} vertices, {len(mesh.faces)} faces")
    print(f"  Scene extent: [{extent[0]:.2f} x {extent[1]:.2f} x {extent[2]:.2f}]")

    return mesh


def save_starting_mesh(mesh: RoomMesh, output_path: str) -> str:
    """Save a Starting Mesh to PLY file.

    Args:
        mesh: RoomMesh to save.
        output_path: Path to write the PLY file.

    Returns:
        Absolute path to saved file.
    """
    import trimesh

    tm = trimesh.Trimesh(vertices=mesh.vertices, faces=mesh.faces)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    tm.export(output_path)
    print(f"  Saved Starting Mesh -> {output_path}")
    return str(Path(output_path).resolve())
