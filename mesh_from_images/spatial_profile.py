"""Spatial profiling for SHARP splat inputs.

Computes per-frame spatial characteristics before 3D assembly:
- Camera position and viewing direction (from SfM pose)
- Depth statistics (min, median, p85, max)
- Bird's eye 2D footprint (convex hull of XZ-projected Gaussians)
- Opacity/weight distribution ("boldness" -- how confident the frame is)
- Angular spread and FoV coverage
- Surface normal distribution (structural vs object character)

These profiles enable 2D pre-assembly analysis: overlap detection,
coverage mapping, and informed frame ordering.
"""

import json
import numpy as np
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple


@dataclass
class SpatialProfile:
    """Spatial characteristics of a single SHARP splat observation."""

    frame_idx: int
    frame_name: str

    # Camera pose in world frame
    camera_position: List[float]       # [x, y, z] world
    camera_forward: List[float]        # unit viewing direction
    camera_up: List[float]             # unit up direction

    # Depth statistics (camera frame, before scale)
    depth_min: float
    depth_median: float
    depth_p85: float
    depth_max: float
    depth_iqr: float                   # interquartile range

    # Depth after scale
    world_depth_median: float
    world_depth_p85: float

    # Bird's eye footprint (2D projection onto ground plane)
    footprint_vertices: List[List[float]]   # convex hull [(x, z), ...]
    footprint_area: float                    # world units^2
    footprint_centroid: List[float]          # [x, z]

    # Boldness / weight metrics
    n_total: int                        # total Gaussians in splat
    n_high_opacity: int                 # sigmoid(opacity) > 0.5
    n_foreground: int                   # depth < p85 AND high opacity
    high_opacity_fraction: float        # n_high_opacity / n_total
    foreground_fraction: float          # n_foreground / n_total
    mean_opacity: float                 # mean sigmoid opacity
    opacity_p75: float                  # 75th percentile sigmoid opacity
    total_weight: float                 # sum of sigmoid opacities (overall "boldness")

    # Angular spread
    fov_horizontal_deg: float
    fov_vertical_deg: float

    # Normal distribution (from Gaussian covariance)
    fraction_flat: float                # Gaussians where shortest axis < 0.2 * longest
    dominant_normal: List[float]        # most common normal direction (from flat Gaussians)

    # Scale
    scale: float                        # SfM-estimated scale factor

    def to_dict(self) -> dict:
        return asdict(self)


def _convex_hull_2d(points: np.ndarray) -> np.ndarray:
    """Compute 2D convex hull using Graham scan. No scipy needed.

    Args:
        points: (N, 2) 2D points.

    Returns:
        (K, 2) hull vertices in counter-clockwise order.
    """
    if len(points) < 3:
        return points.copy()

    # Find lowest point (min y, then min x)
    idx = np.lexsort((points[:, 0], points[:, 1]))[0]
    pivot = points[idx]

    # Sort by polar angle from pivot
    diff = points - pivot
    angles = np.arctan2(diff[:, 1], diff[:, 0])
    order = np.argsort(angles)
    sorted_pts = points[order]

    # Graham scan
    hull = []
    for pt in sorted_pts:
        while len(hull) >= 2:
            # Cross product to check turn direction
            o, a, b = hull[-2], hull[-1], pt
            cross = (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
            if cross <= 0:
                hull.pop()
            else:
                break
        hull.append(pt)

    return np.array(hull)


def _polygon_area(vertices: np.ndarray) -> float:
    """Compute area of a 2D polygon using the shoelace formula."""
    if len(vertices) < 3:
        return 0.0
    n = len(vertices)
    x = vertices[:, 0]
    y = vertices[:, 1]
    return 0.5 * abs(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def compute_spatial_profile(
    splat: Dict[str, np.ndarray],
    pose,
    scale: float,
    frame_idx: int,
    frame_name: str = "",
    vertical_axis: int = 1,
    opacity_threshold: float = 0.5,
    depth_percentile: float = 85.0,
) -> SpatialProfile:
    """Compute the spatial profile of a SHARP splat.

    Args:
        splat: Raw SHARP splat dict (camera frame).
        pose: CameraPose (world-to-camera).
        scale: Estimated scale factor.
        frame_idx: Frame index.
        frame_name: Frame filename stem.
        vertical_axis: Which world axis is up (0=X, 1=Y, 2=Z).
        opacity_threshold: Sigmoid opacity threshold for "high opacity".
        depth_percentile: Foreground depth cutoff percentile.

    Returns:
        SpatialProfile with all spatial characteristics.
    """
    xyz = splat["xyz"].astype(np.float64)
    opacity_raw = splat["opacity"].astype(np.float64)
    n_total = len(xyz)

    # Sigmoid opacity
    sigmoid_op = 1.0 / (1.0 + np.exp(-opacity_raw))

    # Camera info from pose
    R = pose.R
    t = pose.t.reshape(3, 1)
    cam_pos = (-R.T @ t).ravel()
    cam_forward = R.T[:, 2]  # Z axis in world
    cam_up = -R.T[:, 1]      # -Y axis in world (camera Y points down)

    # Depth statistics (camera frame z-coordinate)
    z = xyz[:, 2]
    z_valid = z[z > 0.1]
    if len(z_valid) > 0:
        depth_min = float(np.min(z_valid))
        depth_median = float(np.median(z_valid))
        depth_p85 = float(np.percentile(z_valid, depth_percentile))
        depth_max = float(np.max(z_valid))
        depth_iqr = float(np.percentile(z_valid, 75) - np.percentile(z_valid, 25))
    else:
        depth_min = depth_median = depth_p85 = depth_max = depth_iqr = 0.0

    # Opacity / boldness metrics
    high_op_mask = sigmoid_op > opacity_threshold
    n_high_opacity = int(high_op_mask.sum())
    foreground_mask = high_op_mask & (z > 0.1) & (z < depth_p85) if depth_p85 > 0 else high_op_mask
    n_foreground = int(foreground_mask.sum())

    mean_opacity = float(np.mean(sigmoid_op))
    opacity_p75 = float(np.percentile(sigmoid_op, 75))
    total_weight = float(np.sum(sigmoid_op[high_op_mask]))

    # Transform foreground points to world frame for footprint
    fg_xyz_cam = xyz[foreground_mask]
    if len(fg_xyz_cam) > 0:
        R_cam2world = R.T
        t_cam2world = cam_pos
        fg_xyz_world = (R_cam2world @ (fg_xyz_cam * scale).T).T + t_cam2world

        # Bird's eye projection -- drop the vertical axis
        horiz_axes = [i for i in range(3) if i != vertical_axis]
        fg_2d = fg_xyz_world[:, horiz_axes]  # (N, 2)

        # Subsample for hull computation
        if len(fg_2d) > 5000:
            idx = np.random.choice(len(fg_2d), 5000, replace=False)
            fg_2d_sample = fg_2d[idx]
        else:
            fg_2d_sample = fg_2d

        hull = _convex_hull_2d(fg_2d_sample)
        footprint_area = _polygon_area(hull)
        footprint_centroid = hull.mean(axis=0).tolist()
        footprint_vertices = hull.tolist()
    else:
        footprint_vertices = []
        footprint_area = 0.0
        footprint_centroid = [0.0, 0.0]

    # Angular spread (FoV from Gaussian pixel extents)
    if len(fg_xyz_cam) > 100:
        # Project to normalized image coords
        fx_approx = 935.0  # reasonable default if no intrinsics
        x_angles = np.arctan2(fg_xyz_cam[:, 0], fg_xyz_cam[:, 2])
        y_angles = np.arctan2(fg_xyz_cam[:, 1], fg_xyz_cam[:, 2])
        fov_h = float(np.degrees(np.percentile(x_angles, 95) - np.percentile(x_angles, 5)))
        fov_v = float(np.degrees(np.percentile(y_angles, 95) - np.percentile(y_angles, 5)))
    else:
        fov_h = fov_v = 0.0

    # Normal distribution (from Gaussian covariance)
    scale_vals = np.exp(splat["scale"][foreground_mask].astype(np.float64)) if foreground_mask.any() else np.ones((1, 3))
    if len(scale_vals) > 0:
        axis_ratios = scale_vals.min(axis=1) / (scale_vals.max(axis=1) + 1e-10)
        fraction_flat = float(np.mean(axis_ratios < 0.2))  # shortest < 20% of longest

        # Dominant normal from flat Gaussians
        flat_mask_local = axis_ratios < 0.2
        if flat_mask_local.sum() > 10:
            from classical_cv.utils.sharp_io import extract_normals
            flat_splat = {k: v[foreground_mask][flat_mask_local] for k, v in splat.items()}
            normals = extract_normals(flat_splat)
            # Take median direction (robust to sign ambiguity)
            abs_normals = np.abs(normals)
            dominant_axis = np.argmax(abs_normals.mean(axis=0))
            dominant_normal = [0.0, 0.0, 0.0]
            dominant_normal[dominant_axis] = 1.0
        else:
            dominant_normal = [0.0, 0.0, 0.0]
            fraction_flat = 0.0
    else:
        fraction_flat = 0.0
        dominant_normal = [0.0, 0.0, 0.0]

    return SpatialProfile(
        frame_idx=frame_idx,
        frame_name=frame_name,
        camera_position=cam_pos.tolist(),
        camera_forward=cam_forward.tolist(),
        camera_up=cam_up.tolist(),
        depth_min=depth_min,
        depth_median=depth_median,
        depth_p85=depth_p85,
        depth_max=depth_max,
        depth_iqr=depth_iqr,
        world_depth_median=depth_median * scale,
        world_depth_p85=depth_p85 * scale,
        footprint_vertices=footprint_vertices,
        footprint_area=footprint_area,
        footprint_centroid=footprint_centroid,
        n_total=n_total,
        n_high_opacity=n_high_opacity,
        n_foreground=n_foreground,
        high_opacity_fraction=n_high_opacity / max(n_total, 1),
        foreground_fraction=n_foreground / max(n_total, 1),
        mean_opacity=mean_opacity,
        opacity_p75=opacity_p75,
        total_weight=total_weight,
        fov_horizontal_deg=fov_h,
        fov_vertical_deg=fov_v,
        fraction_flat=fraction_flat,
        dominant_normal=dominant_normal,
        scale=scale,
    )


def compute_all_profiles(
    splats: Dict[int, Dict[str, np.ndarray]],
    poses: Dict[int, object],
    scales: Dict[int, float],
    frame_names: Optional[Dict[int, str]] = None,
) -> Dict[int, SpatialProfile]:
    """Compute spatial profiles for all frames.

    Args:
        splats: {frame_idx: splat_dict} in camera frame.
        poses: {frame_idx: CameraPose}.
        scales: {frame_idx: scale}.
        frame_names: {frame_idx: filename stem}.

    Returns:
        {frame_idx: SpatialProfile}
    """
    profiles = {}
    for idx in sorted(set(splats.keys()) & set(poses.keys())):
        name = (frame_names or {}).get(idx, f"frame_{idx:04d}")
        profiles[idx] = compute_spatial_profile(
            splats[idx], poses[idx], scales.get(idx, 1.0),
            frame_idx=idx, frame_name=name,
        )
    return profiles


def save_profiles(profiles: Dict[int, SpatialProfile], output_path: str):
    """Save all spatial profiles to JSON.

    Args:
        profiles: {frame_idx: SpatialProfile}.
        output_path: Path to write JSON file.
    """
    data = {
        "n_frames": len(profiles),
        "profiles": {str(idx): p.to_dict() for idx, p in sorted(profiles.items())},
        "summary": _compute_summary(profiles),
    }
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"  Saved {len(profiles)} spatial profiles -> {output_path}")


def _compute_summary(profiles: Dict[int, SpatialProfile]) -> dict:
    """Compute aggregate statistics across all profiles."""
    if not profiles:
        return {}

    ps = list(profiles.values())
    return {
        "n_frames": len(ps),
        "total_footprint_area": sum(p.footprint_area for p in ps),
        "mean_footprint_area": float(np.mean([p.footprint_area for p in ps])),
        "mean_foreground_fraction": float(np.mean([p.foreground_fraction for p in ps])),
        "mean_high_opacity_fraction": float(np.mean([p.high_opacity_fraction for p in ps])),
        "mean_boldness": float(np.mean([p.total_weight for p in ps])),
        "total_boldness": sum(p.total_weight for p in ps),
        "mean_depth_median": float(np.mean([p.depth_median for p in ps])),
        "mean_world_depth_median": float(np.mean([p.world_depth_median for p in ps])),
        "mean_fov_horizontal": float(np.mean([p.fov_horizontal_deg for p in ps])),
        "mean_fraction_flat": float(np.mean([p.fraction_flat for p in ps])),
        "depth_range": [
            float(min(p.depth_min for p in ps)),
            float(max(p.depth_max for p in ps)),
        ],
    }
