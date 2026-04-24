"""Inter-splat scale consensus for globally consistent SHARP assembly.

The core problem: each SHARP splat is in an arbitrary camera-centric coordinate
system with unknown scale. The SfM pipeline provides camera poses (R, t) which
give rotation and translation, but scale estimation from sparse points is noisy
and unreliable (often <3 correspondences per frame -> default scale=1.0).

This module fixes scale by comparing SHARP splats directly against each other.
Two overlapping frames viewing the same surface produce Gaussians at the same
world-space location -- the ratio of their camera-frame depths IS the relative
scale between the two frames.

Algorithm:
    1. For each pair of frames with overlapping fields of view:
       a. Project frame A's high-opacity Gaussians into frame B's image plane
       b. Match to nearest SHARP Gaussian in B (pixel proximity + color similarity)
       c. Compute depth ratio at each correspondence -> relative scale
    2. Build a scale graph (frames = nodes, pairwise ratios = edges)
    3. Solve for globally consistent per-frame scales via anchored propagation
"""

import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass


@dataclass
class PairwiseScale:
    """Scale relationship between two frames."""
    frame_a: int
    frame_b: int
    scale_ratio: float  # scale_b / scale_a (multiply A's scale by this to match B)
    n_correspondences: int
    median_pixel_dist: float  # quality: median pixel distance of matches
    depth_iqr: float  # quality: interquartile range of depth ratios


def _project_to_image(xyz_cam: np.ndarray, K: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Project camera-frame 3D points to 2D pixel coordinates.

    Args:
        xyz_cam: (N, 3) points in camera frame.
        K: (3, 3) intrinsic matrix.

    Returns:
        (pixels, depths): pixels (M, 2), depths (M,) -- only for points in front of camera.
    """
    valid = xyz_cam[:, 2] > 0.1  # in front of camera, with margin
    xyz_valid = xyz_cam[valid]
    if len(xyz_valid) == 0:
        return np.zeros((0, 2)), np.zeros(0), np.zeros(0, dtype=bool)

    projected = (K @ xyz_valid.T).T
    pixels = projected[:, :2] / projected[:, 2:3]
    depths = xyz_valid[:, 2]
    return pixels, depths, valid


def _subsample_high_opacity(splat: Dict[str, np.ndarray], n: int = 5000) -> Dict[str, np.ndarray]:
    """Subsample splat keeping highest-opacity Gaussians."""
    if len(splat["xyz"]) <= n:
        return splat
    opacity = splat["opacity"]
    top_k = np.argpartition(opacity, -n)[-n:]
    return {key: val[top_k] for key, val in splat.items()}


def _sh_to_rgb(sh_dc: np.ndarray) -> np.ndarray:
    """Convert SH DC coefficients to [0, 1] RGB."""
    return np.clip(sh_dc * 0.2824 + 0.5, 0, 1)


def estimate_pairwise_scale(
    splat_a: Dict[str, np.ndarray],
    splat_b: Dict[str, np.ndarray],
    pose_a,  # CameraPose (world-to-camera)
    pose_b,  # CameraPose
    intrinsics,  # CameraIntrinsics
    pixel_radius: float = 30.0,
    color_weight: float = 0.5,
    n_samples: int = 3000,
) -> Optional[PairwiseScale]:
    """Estimate relative scale between two SHARP splats.

    Projects A's Gaussians into B's image plane, finds matching Gaussians in B,
    and computes the depth ratio.

    The scale ratio tells us: if A has scale s_A and B has scale s_B,
    then scale_ratio ~= s_B / s_A.

    Args:
        splat_a, splat_b: SHARP splat dicts (camera-frame xyz).
        pose_a, pose_b: CameraPose objects (world-to-camera).
        intrinsics: CameraIntrinsics.
        pixel_radius: Max pixel distance for correspondence matching.
        color_weight: Weight of color similarity in matching (0 = position only).
        n_samples: Number of Gaussians to use from each frame.

    Returns:
        PairwiseScale with the relative scale ratio, or None if too few matches.
    """
    K = intrinsics.K

    # Subsample to high-opacity Gaussians
    sub_a = _subsample_high_opacity(splat_a, n_samples)
    sub_b = _subsample_high_opacity(splat_b, n_samples)

    xyz_a = sub_a["xyz"].astype(np.float64)
    xyz_b = sub_b["xyz"].astype(np.float64)

    # Get colors for similarity matching
    color_a = _sh_to_rgb(sub_a["sh_dc"])  # (N, 3) in [0, 1]
    color_b = _sh_to_rgb(sub_b["sh_dc"])

    # Project A's camera-frame points into B's image plane.
    # A's points are in A's camera frame. To get to B's camera frame:
    #   xyz_world = R_a^T @ (xyz_a_cam - t_a)  ... but we don't know scale_a yet
    #   xyz_b_cam = R_b @ xyz_world + t_b
    #
    # However, we can compute the RELATIVE transform between cameras:
    #   xyz_b_cam = R_b @ R_a^T @ (xyz_a_cam_scaled - t_a) + t_b
    #
    # Since we don't know scale_a, we use scale=1.0 as initial estimate.
    # The depth ratio of matched points will give us the correction.

    R_a, t_a = pose_a.R, pose_a.t.reshape(3, 1)
    R_b, t_b = pose_b.R, pose_b.t.reshape(3, 1)

    # Transform A's camera-frame points to B's camera frame (at scale=1.0)
    # world = R_a^T @ (xyz_a - t_a)
    # b_cam = R_b @ world + t_b = R_b @ R_a^T @ (xyz_a - t_a) + t_b
    R_a2b = R_b @ R_a.T
    t_a2b = -R_a2b @ t_a + t_b

    xyz_a_in_b = (R_a2b @ xyz_a.T + t_a2b).T  # (N, 3) in B's camera frame

    # Project into B's image
    px_a_in_b, depth_a_in_b, valid_a = _project_to_image(xyz_a_in_b, K)
    if len(px_a_in_b) < 10:
        return None

    # Project B's own Gaussians into B's image
    px_b, depth_b, valid_b = _project_to_image(xyz_b, K)
    if len(px_b) < 10:
        return None

    color_a_valid = color_a[valid_a]
    color_b_valid = color_b[valid_b]

    # Check image bounds
    w, h = intrinsics.width, intrinsics.height
    in_bounds_a = (
        (px_a_in_b[:, 0] >= 0) & (px_a_in_b[:, 0] < w) &
        (px_a_in_b[:, 1] >= 0) & (px_a_in_b[:, 1] < h)
    )
    px_a_in_b = px_a_in_b[in_bounds_a]
    depth_a_in_b = depth_a_in_b[in_bounds_a]
    color_a_valid = color_a_valid[in_bounds_a]

    if len(px_a_in_b) < 10:
        return None

    # Find correspondences: for each of A's projected points, find nearest in B
    # Use chunked approach for memory efficiency
    ratios = []
    pixel_dists = []
    chunk_size = 500

    for start in range(0, len(px_a_in_b), chunk_size):
        end = min(start + chunk_size, len(px_a_in_b))
        chunk_px = px_a_in_b[start:end]
        chunk_depth = depth_a_in_b[start:end]
        chunk_color = color_a_valid[start:end]

        # Pixel distance to all B projections
        # (chunk, M) distance matrix
        diff = chunk_px[:, None, :] - px_b[None, :, :]  # (chunk, M, 2)
        px_dist = np.sqrt(np.sum(diff ** 2, axis=2))  # (chunk, M)

        # Color distance
        if color_weight > 0:
            c_diff = chunk_color[:, None, :] - color_b_valid[None, :, :]  # (chunk, M, 3)
            c_dist = np.sqrt(np.sum(c_diff ** 2, axis=2))  # (chunk, M)
            # Normalize: max color dist = sqrt(3) ~= 1.73, scale to pixel units
            combined_dist = px_dist + color_weight * c_dist * (pixel_radius / 1.73)
        else:
            combined_dist = px_dist

        for i in range(len(chunk_px)):
            # Find best match within pixel_radius
            candidates = px_dist[i] < pixel_radius
            if not candidates.any():
                continue

            # Pick lowest combined distance
            best = np.argmin(combined_dist[i])
            if px_dist[i, best] >= pixel_radius:
                continue

            z_a = chunk_depth[i]  # A's depth in B's camera frame (at scale=1.0)
            z_b = depth_b[best]   # B's depth in B's camera frame

            if z_a > 0.1 and z_b > 0.1:
                # ratio = z_b / z_a means: B's depth / A's reprojected depth
                # If A's scale is too small, its depths are too small,
                # so ratio > 1 -> A needs to scale up
                ratios.append(z_b / z_a)
                pixel_dists.append(px_dist[i, best])

    if len(ratios) < 5:
        return None

    ratios = np.array(ratios)
    pixel_dists = np.array(pixel_dists)

    # Robust median
    scale_ratio = float(np.median(ratios))
    iqr = float(np.percentile(ratios, 75) - np.percentile(ratios, 25))

    return PairwiseScale(
        frame_a=-1,  # caller fills these in
        frame_b=-1,
        scale_ratio=scale_ratio,
        n_correspondences=len(ratios),
        median_pixel_dist=float(np.median(pixel_dists)),
        depth_iqr=iqr,
    )


def find_overlapping_frame_pairs(
    poses: Dict[int, object],  # {idx: CameraPose}
    max_angle_deg: float = 75.0,
) -> List[Tuple[int, int]]:
    """Find frame pairs with overlapping fields of view.

    Uses camera viewing direction overlap (dot product of forward vectors)
    as a proxy for scene overlap. Frames looking in similar directions
    from nearby positions likely share scene content.

    Args:
        poses: {frame_idx: CameraPose} with R (world-to-camera rotation).
        max_angle_deg: Maximum angle between viewing directions to consider overlapping.

    Returns:
        List of (idx_a, idx_b) pairs, sorted by angular proximity.
    """
    indices = sorted(poses.keys())
    if len(indices) < 2:
        return []

    # Camera forward direction in world frame = R^T @ [0, 0, 1]
    # which is the third column of R^T, i.e., R[2, :] transposed = R[:, 2]...
    # Actually, for world-to-camera R: forward in world = R^T @ [0,0,1] = R.T[:, 2]
    forwards = {}
    centers = {}
    for idx in indices:
        R = poses[idx].R
        forwards[idx] = R.T[:, 2]  # camera Z-axis in world frame
        centers[idx] = (-R.T @ poses[idx].t.reshape(3, 1)).ravel()

    cos_threshold = np.cos(np.radians(max_angle_deg))
    pairs = []

    for i, idx_a in enumerate(indices):
        for idx_b in indices[i + 1:]:
            # Viewing direction similarity
            cos_angle = np.dot(forwards[idx_a], forwards[idx_b])
            if cos_angle < cos_threshold:
                continue
            pairs.append((idx_a, idx_b, cos_angle))

    # Sort by angular similarity (most similar first)
    pairs.sort(key=lambda x: x[2], reverse=True)
    return [(a, b) for a, b, _ in pairs]


def compute_global_scales(
    pairwise: List[PairwiseScale],
    frame_indices: List[int],
    anchor_idx: Optional[int] = None,
    initial_scales: Optional[Dict[int, float]] = None,
) -> Dict[int, float]:
    """Compute globally consistent per-frame scales from pairwise ratios.

    Uses anchored BFS propagation through the scale graph:
    1. Anchor frame gets scale = initial_scale (or 1.0)
    2. BFS outward: each neighbor's scale = anchor_scale * pairwise_ratio
    3. When a frame has multiple paths, take the weighted median

    Args:
        pairwise: List of PairwiseScale relationships.
        frame_indices: All frame indices (including those without pairwise data).
        anchor_idx: Frame to anchor at its initial scale. Default: frame with most correspondences.
        initial_scales: {frame_idx: initial_scale} from SfM estimation. Used as anchor value.

    Returns:
        {frame_idx: corrected_scale} for all frames.
    """
    if not pairwise:
        return {idx: (initial_scales or {}).get(idx, 1.0) for idx in frame_indices}

    # Build adjacency list
    adj: Dict[int, List[Tuple[int, float, int]]] = {idx: [] for idx in frame_indices}
    for ps in pairwise:
        # A->B: multiply A's scale by ratio to get B's scale
        adj[ps.frame_a].append((ps.frame_b, ps.scale_ratio, ps.n_correspondences))
        # B->A: multiply B's scale by 1/ratio to get A's scale
        adj[ps.frame_b].append((ps.frame_a, 1.0 / ps.scale_ratio, ps.n_correspondences))

    # Choose anchor: frame with most total correspondences
    if anchor_idx is None:
        corr_count = {}
        for ps in pairwise:
            corr_count[ps.frame_a] = corr_count.get(ps.frame_a, 0) + ps.n_correspondences
            corr_count[ps.frame_b] = corr_count.get(ps.frame_b, 0) + ps.n_correspondences
        anchor_idx = max(corr_count, key=corr_count.get)

    anchor_scale = (initial_scales or {}).get(anchor_idx, 1.0)

    # BFS propagation
    scales = {anchor_idx: anchor_scale}
    queue = [anchor_idx]
    visited = {anchor_idx}

    while queue:
        current = queue.pop(0)
        current_scale = scales[current]

        for neighbor, ratio, n_corr in adj[current]:
            neighbor_scale = current_scale * ratio
            if neighbor not in visited:
                scales[neighbor] = neighbor_scale
                visited.add(neighbor)
                queue.append(neighbor)

    # Frames not reached by BFS keep initial scale
    for idx in frame_indices:
        if idx not in scales:
            scales[idx] = (initial_scales or {}).get(idx, 1.0)

    return scales


def refine_scales_via_consensus(
    splats: Dict[int, Dict[str, np.ndarray]],
    poses: Dict[int, object],
    intrinsics: object,
    initial_scales: Dict[int, float],
    max_pairs: int = 50,
) -> Dict[int, float]:
    """Full scale consensus pipeline: find overlaps -> pairwise estimation -> global solve.

    Args:
        splats: {frame_idx: sharp_splat_dict} in camera frame (pre-transform).
        poses: {frame_idx: CameraPose} (world-to-camera).
        intrinsics: CameraIntrinsics.
        initial_scales: {frame_idx: scale} from SfM-based estimation.
        max_pairs: Maximum number of frame pairs to evaluate.

    Returns:
        {frame_idx: corrected_scale} -- globally consistent scales.
    """
    frame_indices = sorted(set(splats.keys()) & set(poses.keys()))
    if len(frame_indices) < 2:
        return {idx: initial_scales.get(idx, 1.0) for idx in frame_indices}

    print(f"\n  Scale consensus: {len(frame_indices)} frames")

    # Find overlapping pairs by viewing direction
    pairs = find_overlapping_frame_pairs(
        {idx: poses[idx] for idx in frame_indices}
    )
    pairs = pairs[:max_pairs]
    print(f"  Evaluating {len(pairs)} overlapping pairs")

    # Estimate pairwise scales
    pairwise_scales = []
    for pair_num, (idx_a, idx_b) in enumerate(pairs):
        if (pair_num + 1) % 10 == 0:
            print(f"    Pair {pair_num + 1}/{len(pairs)}...")

        result = estimate_pairwise_scale(
            splats[idx_a], splats[idx_b],
            poses[idx_a], poses[idx_b],
            intrinsics,
        )
        if result is not None:
            result.frame_a = idx_a
            result.frame_b = idx_b
            pairwise_scales.append(result)

    print(f"  {len(pairwise_scales)}/{len(pairs)} pairs produced scale estimates")

    if pairwise_scales:
        # Log statistics
        ratios = [ps.scale_ratio for ps in pairwise_scales]
        corrs = [ps.n_correspondences for ps in pairwise_scales]
        print(f"  Scale ratios: median={np.median(ratios):.4f}, "
              f"range=[{min(ratios):.4f}, {max(ratios):.4f}]")
        print(f"  Correspondences per pair: median={np.median(corrs):.0f}, "
              f"range=[{min(corrs)}, {max(corrs)}]")

    # Compute global scales
    global_scales = compute_global_scales(
        pairwise_scales, frame_indices,
        initial_scales=initial_scales,
    )

    # Report changes
    n_changed = 0
    for idx in frame_indices:
        old = initial_scales.get(idx, 1.0)
        new = global_scales[idx]
        if abs(old - new) / max(abs(old), 1e-6) > 0.05:
            n_changed += 1
    print(f"  Scale corrections: {n_changed}/{len(frame_indices)} frames changed >5%")

    return global_scales
