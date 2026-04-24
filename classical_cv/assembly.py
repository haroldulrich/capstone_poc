"""Assembly pipeline: align SHARP Gaussian splats using SfM camera poses.

Uses classical CV SfM to recover camera poses and consistent scale,
then transforms each per-image SHARP output into a shared world frame.
"""

import json
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .utils.camera import CameraIntrinsics, CameraPose
from .utils.sharp_io import (
    load_sharp_ply,
    save_sharp_ply,
    splat_bounding_box,
    splat_to_point_cloud,
    transform_splat,
    concatenate_splats,
    voxel_deduplicate,
)


def load_sfm_cameras(json_path: str) -> Tuple[CameraIntrinsics, Dict[int, CameraPose]]:
    """Load SfM camera data from the JSON written by sfm.py.

    Returns:
        (intrinsics, {image_index: CameraPose})
    """
    with open(json_path) as f:
        data = json.load(f)
    intrinsics = CameraIntrinsics.from_dict(data["intrinsics"])
    poses = {
        int(k): CameraPose.from_dict(v)
        for k, v in data["poses"].items()
    }
    print(f"Loaded SfM cameras: {len(poses)} poses from {json_path}")
    return intrinsics, poses


def estimate_scale_for_image(
    sfm_points: np.ndarray,
    sfm_pose: CameraPose,
    intrinsics: CameraIntrinsics,
    sharp_splat: Dict[str, np.ndarray],
    n_samples: int = 500,
) -> float:
    """Estimate the scale factor mapping SHARP depth to SfM depth.

    Strategy:
    1. Project SfM sparse points into this camera's image plane
    2. For each projected point, find the nearest SHARP Gaussian center
       projected to the same approximate pixel
    3. Compare their depths (z in camera frame)
    4. Return median ratio as the robust scale estimate

    Args:
        sfm_points: (M, 3) SfM sparse point cloud in world frame.
        sfm_pose: Camera pose for this image (world-to-camera).
        intrinsics: Camera intrinsics.
        sharp_splat: SHARP splat dict for this image.
        n_samples: Max SfM points to use for estimation.

    Returns:
        Scale factor s such that: SHARP_xyz * s ~= camera-frame positions.
    """
    K = intrinsics.K
    R, t = sfm_pose.R, sfm_pose.t.reshape(3, 1)

    # Transform SfM points to camera frame
    sfm_cam = (R @ sfm_points.T + t).T  # (M, 3)
    # Keep only points in front of camera
    in_front = sfm_cam[:, 2] > 0
    sfm_cam = sfm_cam[in_front]
    if len(sfm_cam) < 5:
        print("  Warning: <5 SfM points visible in this camera, using default scale 1.0")
        return 1.0, 0

    # Project to image
    sfm_px = (K @ sfm_cam.T).T
    sfm_px = sfm_px[:, :2] / sfm_px[:, 2:3]
    sfm_depths = sfm_cam[:, 2]

    # Subsample if too many
    if len(sfm_cam) > n_samples:
        idx = np.random.choice(len(sfm_cam), n_samples, replace=False)
        sfm_px = sfm_px[idx]
        sfm_depths = sfm_depths[idx]

    # SHARP splat is in its own camera-centric frame
    # Get SHARP depths (z-coordinate of Gaussian centers)
    sharp_xyz = sharp_splat["xyz"]
    sharp_depths = sharp_xyz[:, 2]

    # Project SHARP centers to pixel coords (they're already in camera frame)
    sharp_px = (K[:2, :2] @ sharp_xyz[:, :2].T).T + K[:2, 2]
    # More correctly: project through full K
    sharp_z = sharp_xyz[:, 2]
    valid_sharp = sharp_z > 0
    sharp_xyz_valid = sharp_xyz[valid_sharp]
    sharp_px_h = (K @ sharp_xyz_valid.T).T
    sharp_px = sharp_px_h[:, :2] / sharp_px_h[:, 2:3]
    sharp_z_valid = sharp_xyz_valid[:, 2]

    # For each SfM projected point, find nearest SHARP Gaussian in pixel space
    # and compare depths
    ratios = []
    for i in range(len(sfm_px)):
        px = sfm_px[i]
        # Distance in pixel space to all SHARP projections
        dists = np.linalg.norm(sharp_px - px[None, :], axis=1)
        # Take the closest SHARP Gaussian within 20 pixels
        close = dists < 20.0
        if not close.any():
            continue
        nearest = np.argmin(dists)
        z_sharp = sharp_z_valid[nearest]
        z_sfm = sfm_depths[i]
        if z_sharp > 1e-6:
            ratios.append(z_sfm / z_sharp)

    if len(ratios) < 3:
        print(f"  Warning: only {len(ratios)} depth correspondences, using default scale 1.0")
        return 1.0, len(ratios)

    ratios = np.array(ratios)
    # Robust median
    scale = float(np.median(ratios))
    iqr = np.percentile(ratios, 75) - np.percentile(ratios, 25)
    print(f"  Scale estimate: {scale:.4f} (from {len(ratios)} correspondences, IQR={iqr:.4f})")
    return scale, len(ratios)


def assemble(
    sfm_cameras_json: str,
    sfm_points_ply: str,
    sharp_dir: str,
    image_dir: str,
    output_dir: str = "_assembly_outputs",
    dedup_voxel_size: float = 0.01,
    skip_dedup: bool = False,
    min_correspondences: int = 20,
    max_gaussians_per_frame: int = 0,
) -> str:
    """Run the full assembly pipeline.

    Args:
        sfm_cameras_json: Path to sfm_cameras.json from SfM run.
        sfm_points_ply: Path to sfm_points.ply from SfM run.
        sharp_dir: Directory containing SHARP outputs (subdirs per image).
        image_dir: Directory with input images (to map indices to filenames).
        output_dir: Where to write assembled output.
        dedup_voxel_size: Voxel size for deduplication.
        skip_dedup: Skip deduplication step.
        min_correspondences: Skip frames with fewer scale correspondences
            (likely bad poses from essential matrix fallback).
        max_gaussians_per_frame: Cap Gaussians per frame to equalize
            contribution (0 = auto: total / num_frames).

    Returns:
        Path to the final assembled .ply file.
    """
    import trimesh

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # 1. Load SfM data
    intrinsics, poses = load_sfm_cameras(sfm_cameras_json)

    # Load SfM sparse point cloud
    sfm_cloud = trimesh.load(sfm_points_ply)
    sfm_points = np.array(sfm_cloud.vertices, dtype=np.float64)
    print(f"SfM sparse cloud: {len(sfm_points)} points")

    # 2. Map image indices to filenames
    img_path = Path(image_dir)
    img_files = sorted(
        list(img_path.glob("*.png"))
        + list(img_path.glob("*.jpg"))
        + list(img_path.glob("*.jpeg"))
        + list(img_path.glob("*.heic"))
    )
    print(f"Found {len(img_files)} input images")

    # 3. First pass: estimate scale for each image
    sharp_path = Path(sharp_dir)
    per_image_data = []  # list of (img_idx, stem, splat, pose, scale, n_corr)

    for img_idx, pose in sorted(poses.items()):
        if img_idx >= len(img_files):
            print(f"  Skipping pose {img_idx}: no corresponding image file")
            continue

        stem = img_files[img_idx].stem
        splat_dir = sharp_path / stem
        ply_files = list(splat_dir.glob("*.ply")) if splat_dir.exists() else []

        if not ply_files:
            print(f"  Skipping image {img_idx} ({stem}): no SHARP output found")
            continue

        ply_path = ply_files[0]
        print(f"\nProcessing image {img_idx}: {stem}")

        splat = load_sharp_ply(str(ply_path))
        scale, n_corr = estimate_scale_for_image(
            sfm_points, pose, intrinsics, splat
        )
        per_image_data.append((img_idx, stem, splat, pose, scale, n_corr))

    if not per_image_data:
        print("\nNo splats were loaded. Check SfM poses and SHARP outputs.")
        return ""

    # 3b. Filter frames with unreliable poses (too few scale correspondences)
    before_filter = len(per_image_data)
    per_image_data = [
        d for d in per_image_data if d[5] >= min_correspondences
    ]
    n_dropped = before_filter - len(per_image_data)
    if n_dropped > 0:
        print(f"\nDropped {n_dropped} frames with <{min_correspondences} "
              f"scale correspondences (unreliable poses)")

    if not per_image_data:
        print("\nNo frames survived pose quality filter.")
        return ""

    # 4. Filter scale outliers using median absolute deviation
    raw_scales = np.array([d[4] for d in per_image_data])
    median_scale = float(np.median(raw_scales))
    mad = float(np.median(np.abs(raw_scales - median_scale)))
    mad_threshold = 3.0  # reject scales more than 3 MADs from median

    print(f"\nScale statistics:")
    print(f"  Median: {median_scale:.4f}")
    print(f"  MAD:    {mad:.4f}")

    filtered_data = []
    for img_idx, stem, splat, pose, scale, n_corr in per_image_data:
        if mad > 1e-8 and abs(scale - median_scale) > mad_threshold * mad:
            print(f"  Image {img_idx} ({stem}): scale {scale:.4f} is outlier "
                  f"({abs(scale - median_scale) / mad:.1f} MADs from median), "
                  f"replacing with median {median_scale:.4f}")
            scale = median_scale
        filtered_data.append((img_idx, stem, splat, pose, scale))

    # 4b. Pre-filter each splat: remove low-opacity and depth-outlier Gaussians
    #     SHARP produces stray splats at frame edges and depth discontinuities
    #     that create noise trails when placed in world frame.
    print(f"\nPre-filtering per-frame splats...")
    for i, (img_idx, stem, splat, pose, scale) in enumerate(filtered_data):
        n_before = len(splat["xyz"])

        # 1. Remove very low opacity Gaussians (pre-sigmoid < -2 ~= sigmoid < 0.12)
        opacity_mask = splat["opacity"] > -2.0

        # 2. Remove depth outliers in camera frame (too close or too far)
        z = splat["xyz"][:, 2]
        z_valid = z[z > 0]
        if len(z_valid) > 100:
            z_med = np.median(z_valid)
            z_mad = np.median(np.abs(z_valid - z_med))
            if z_mad > 1e-6:
                depth_mask = (z > 0) & (np.abs(z - z_med) < 5.0 * z_mad)
            else:
                depth_mask = z > 0
        else:
            depth_mask = z > 0

        keep = opacity_mask & depth_mask
        if keep.sum() < n_before:
            splat = {key: val[keep] for key, val in splat.items()}
            filtered_data[i] = (img_idx, stem, splat, pose, scale)

        n_after = len(splat["xyz"])
        if n_before - n_after > 1000:
            print(f"  Image {img_idx}: {n_before:,} -> {n_after:,} "
                  f"(removed {n_before - n_after:,} noisy Gaussians)")

    # 5. Transform each splat to world frame
    transformed_splats = []
    for img_idx, stem, splat, pose, scale in filtered_data:
        R_cam2world = pose.R.T
        t_cam2world = -pose.R.T @ pose.t.reshape(3, 1)

        transformed = transform_splat(
            splat,
            R=R_cam2world,
            t=t_cam2world.ravel(),
            scale=scale,
        )
        transformed_splats.append(transformed)

        individual_path = output_path / f"aligned_{stem}.ply"
        save_sharp_ply(transformed, str(individual_path))

    # 5b. Equalize per-frame contribution by subsampling Gaussians
    #     Each frame contributes at most max_gaussians_per_frame Gaussians,
    #     keeping the highest-opacity ones. This prevents close-up frames
    #     from dominating the merge.
    n_frames = len(transformed_splats)
    if max_gaussians_per_frame <= 0:
        # Auto: target ~1.5M total Gaussians, divided equally among frames
        target_total = 1_500_000
        max_gaussians_per_frame = max(target_total // n_frames, 10_000)

    print(f"\nBalancing: {max_gaussians_per_frame:,} Gaussians per frame "
          f"({n_frames} frames)")
    for i in range(len(transformed_splats)):
        splat = transformed_splats[i]
        n = len(splat["xyz"])
        if n > max_gaussians_per_frame:
            # Keep highest-opacity Gaussians
            opacity = splat["opacity"]
            top_k = np.argpartition(opacity, -max_gaussians_per_frame)[
                -max_gaussians_per_frame:
            ]
            top_k.sort()
            transformed_splats[i] = {
                key: val[top_k] for key, val in splat.items()
            }

    # 6. Concatenate
    print(f"\nConcatenating {len(transformed_splats)} balanced splats...")
    merged = concatenate_splats(transformed_splats)
    total = len(merged["xyz"])
    print(f"Total Gaussians: {total:,}")

    # 6b. Remove spatial outliers from merged cloud
    #     Gaussians far from the scene center are noise trails.
    xyz = merged["xyz"]
    center = np.median(xyz, axis=0)
    dists = np.linalg.norm(xyz - center, axis=1)
    dist_med = np.median(dists)
    dist_mad = np.median(np.abs(dists - dist_med))
    if dist_mad > 1e-6:
        spatial_keep = dists < dist_med + 5.0 * dist_mad
        n_spatial_removed = (~spatial_keep).sum()
        if n_spatial_removed > 0:
            merged = {key: val[spatial_keep] for key, val in merged.items()}
            print(f"Spatial outlier removal: removed {n_spatial_removed:,} "
                  f"distant Gaussians (>{dist_med + 5*dist_mad:.2f} from center)")

    # Save raw merge
    raw_path = str(output_path / "merged_raw.ply")
    save_sharp_ply(merged, raw_path)

    # 7. Deduplicate with adaptive voxel size
    if not skip_dedup:
        # Adapt voxel size to scene scale if using the default
        if dedup_voxel_size <= 0:
            # Auto: use 0.1% of the median bounding box dimension.
            # This targets ~80-85% dedup (removing overlap while keeping detail).
            # For a 1-unit scene: voxel=0.001. For a 10-unit scene: voxel=0.01.
            bbox_extent = merged["xyz"].max(axis=0) - merged["xyz"].min(axis=0)
            median_extent = float(np.median(bbox_extent))
            dedup_voxel_size = max(median_extent * 0.001, 1e-5)
            print(f"\nAuto dedup voxel size: {dedup_voxel_size:.5f} "
                  f"(0.1% of median extent {median_extent:.3f})")
        print(f"\nDeduplicating (voxel_size={dedup_voxel_size})...")
        merged = voxel_deduplicate(merged, voxel_size=dedup_voxel_size)

    # Save final
    final_path = str(output_path / "assembled.ply")
    save_sharp_ply(merged, final_path)

    # 6. Also export a plain point cloud (for viewing in simpler tools)
    from .utils.mesh_export import save_point_cloud
    centers = splat_to_point_cloud(merged)
    # Use SH DC as approximate colors (map from SH to RGB)
    colors_float = merged["sh_dc"] * 0.2824 + 0.5  # SH DC to [0,1] approx
    colors = np.clip(colors_float * 255, 0, 255).astype(np.uint8)
    pc_path = str(output_path / "assembled_centers.ply")
    save_point_cloud(centers, pc_path, colors=colors)

    print(f"\nAssembly complete:")
    print(f"  Raw merge:      {raw_path}")
    print(f"  Final (deduped): {final_path}")
    print(f"  Point cloud:    {pc_path}")
    print(f"\nView the splat at: https://antimatter15.com/splat/")

    return final_path


def plot_assembly(
    sfm_points: np.ndarray,
    poses: Dict[int, CameraPose],
    splat_centers: Optional[np.ndarray] = None,
    save_path: Optional[str] = None,
):
    """Visualize SfM scaffold + assembled splat centers.

    Plots SfM sparse points (gray), camera poses (arrows),
    and optionally subsampled splat centers (colored).
    """
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection="3d")

    # SfM sparse points
    if sfm_points is not None and len(sfm_points) > 0:
        pts = sfm_points
        if len(pts) > 10000:
            idx = np.random.choice(len(pts), 10000, replace=False)
            pts = pts[idx]
        ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2],
                   c="gray", s=0.5, alpha=0.3, label="SfM sparse")

    # Camera poses
    cam_centers = []
    for idx in sorted(poses.keys()):
        pose = poses[idx]
        center = pose.camera_center.ravel()
        cam_centers.append(center)
        # Camera forward direction
        forward = pose.R[2, :]  # third row of R = camera Z in world
        ax.quiver(center[0], center[1], center[2],
                  forward[0], forward[1], forward[2],
                  length=0.2, color="red", arrow_length_ratio=0.3)
    cam_centers = np.array(cam_centers)
    if len(cam_centers) > 0:
        ax.scatter(cam_centers[:, 0], cam_centers[:, 1], cam_centers[:, 2],
                   c="blue", s=30, marker="^", label="Cameras")

    # Splat centers
    if splat_centers is not None and len(splat_centers) > 0:
        pts = splat_centers
        if len(pts) > 20000:
            idx = np.random.choice(len(pts), 20000, replace=False)
            pts = pts[idx]
        ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2],
                   c="green", s=0.2, alpha=0.1, label="Splat centers")

    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.legend()
    ax.set_title("Assembly: SfM scaffold + SHARP splats")

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved assembly plot -> {save_path}")
        plt.close(fig)
    else:
        plt.show()
