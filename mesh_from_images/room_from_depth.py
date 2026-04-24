"""Build room shell mesh from SHARP depth analysis.

Replaces the SfM -> plane recon -> Starting Cube path with a direct
SHARP depth -> room shell path. Works for any capture type (stationary
or walking) because it reads room structure from SHARP's own depth
predictions rather than from SfM sparse points.

The room shell is derived by:
1. Analyzing depth profiles of each SHARP frame (depth_analysis.py)
2. Finding common wall depths across frames
3. Building a convex hull or bounding volume from the high-confidence
   Gaussians that represent structural surfaces (walls, floor, ceiling)
4. Outputting a RoomMesh that the pipeline uses for containment + classification
"""

import json
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from room_volume import RoomMesh


def build_room_from_sharp(
    splats: Dict[int, Dict[str, np.ndarray]],
    poses: Optional[Dict[int, object]] = None,
    scales: Optional[Dict[int, float]] = None,
    opacity_threshold: float = 0.5,
    depth_percentile: float = 90.0,
    shrink_factor: float = 0.05,
    vertical_axis: int = 1,
) -> Tuple[RoomMesh, dict]:
    """Build a room shell mesh directly from SHARP splats.

    For each frame, filters to high-opacity foreground Gaussians,
    transforms to world frame (if poses available) or keeps in a
    shared camera frame, then computes a bounding volume.

    This replaces the plane recon -> Starting Cube path and works
    even when SfM fails (stationary captures, poor feature matching).

    Args:
        splats: {frame_idx: splat_dict} in camera frame.
        poses: {frame_idx: CameraPose} -- optional. If None, uses splats
            in camera frame directly (single-viewpoint mode).
        scales: {frame_idx: scale} -- optional. Defaults to 1.0.
        opacity_threshold: Minimum sigmoid opacity to include.
        depth_percentile: Clip depth at this percentile.
        shrink_factor: Shrink hull inward (0-1).
        vertical_axis: Which world axis is up.

    Returns:
        (room_mesh, info_dict) -- the room shell mesh and metadata.
    """
    import trimesh

    print("  Building room shell from SHARP depth...")

    all_points = []
    frame_stats = []

    for idx in sorted(splats.keys()):
        splat = splats[idx]
        xyz = splat["xyz"].astype(np.float64)
        opacity = splat["opacity"].astype(np.float64)

        # Filter to high-opacity
        sigmoid_op = 1.0 / (1.0 + np.exp(-opacity))
        z = xyz[:, 2]
        mask = (sigmoid_op > opacity_threshold) & (z > 0.1)

        if mask.sum() < 50:
            continue

        xyz_filtered = xyz[mask]

        # Depth clip
        z_cutoff = np.percentile(xyz_filtered[:, 2], depth_percentile)
        depth_mask = xyz_filtered[:, 2] < z_cutoff
        xyz_fg = xyz_filtered[depth_mask]

        if len(xyz_fg) < 50:
            continue

        # Transform to world frame if poses available
        if poses and idx in poses:
            scale = (scales or {}).get(idx, 1.0)
            R_cam2world = poses[idx].R.T
            t_cam2world = (-poses[idx].R.T @ poses[idx].t.reshape(3, 1)).ravel()
            xyz_world = (R_cam2world @ (xyz_fg * scale).T).T + t_cam2world
        else:
            xyz_world = xyz_fg

        # Subsample for hull computation
        if len(xyz_world) > 5000:
            idx_sub = np.random.choice(len(xyz_world), 5000, replace=False)
            xyz_world = xyz_world[idx_sub]

        all_points.append(xyz_world)
        frame_stats.append({
            "frame_idx": idx,
            "n_points": len(xyz_world),
            "depth_median": float(np.median(xyz_fg[:, 2])),
        })

    if not all_points:
        raise ValueError("No SHARP frames had sufficient high-opacity Gaussians")

    combined = np.concatenate(all_points, axis=0)
    print(f"  Combined: {len(combined):,} high-confidence points from {len(frame_stats)} frames")

    # Remove spatial outliers
    center = np.median(combined, axis=0)
    dists = np.linalg.norm(combined - center, axis=1)
    dist_med = np.median(dists)
    dist_mad = np.median(np.abs(dists - dist_med))
    if dist_mad > 1e-6:
        keep = dists < dist_med + 3.0 * dist_mad
        n_removed = (~keep).sum()
        if n_removed > 0:
            combined = combined[keep]
            print(f"  Outlier removal: {n_removed:,} points")

    # Compute convex hull
    cloud = trimesh.PointCloud(combined)
    hull = cloud.convex_hull

    # Shrink toward centroid
    if shrink_factor > 0:
        centroid = hull.centroid
        hull.vertices = centroid + (1.0 - shrink_factor) * (hull.vertices - centroid)

    mesh = RoomMesh(
        vertices=np.array(hull.vertices, dtype=np.float64),
        faces=np.array(hull.faces, dtype=np.int64),
    )

    extent = combined.max(axis=0) - combined.min(axis=0)
    info = {
        "n_frames_used": len(frame_stats),
        "n_points_combined": len(combined),
        "n_vertices": len(mesh.vertices),
        "n_faces": len(mesh.faces),
        "extent": extent.tolist(),
        "frame_stats": frame_stats,
    }

    print(f"  Room shell: {len(mesh.vertices)} vertices, {len(mesh.faces)} faces")
    print(f"  Extent: [{extent[0]:.2f} x {extent[1]:.2f} x {extent[2]:.2f}]")

    return mesh, info


def build_and_save_room(
    splats: Dict[int, Dict[str, np.ndarray]],
    output_dir: str,
    poses: Optional[Dict[int, object]] = None,
    scales: Optional[Dict[int, float]] = None,
    **kwargs,
) -> Tuple[str, str, RoomMesh]:
    """Build room shell and save to PLY + JSON.

    Args:
        splats: {frame_idx: splat_dict}.
        output_dir: Where to save outputs.
        poses: Optional camera poses.
        scales: Optional scale factors.

    Returns:
        (mesh_ply_path, info_json_path, room_mesh)
    """
    import trimesh

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    mesh, info = build_room_from_sharp(splats, poses, scales, **kwargs)

    # Save mesh
    mesh_path = str(output_path / "room_shell_from_depth.ply")
    tm = trimesh.Trimesh(vertices=mesh.vertices, faces=mesh.faces)
    tm.export(mesh_path)
    print(f"  Saved room shell -> {mesh_path}")

    # Save info
    info_path = str(output_path / "room_from_depth_info.json")
    with open(info_path, "w") as f:
        json.dump(info, f, indent=2)

    mesh.mesh_path = mesh_path
    return mesh_path, info_path, mesh
