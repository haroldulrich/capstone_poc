"""Pairwise and global splat alignment for multi-frame SHARP assembly.

After coarse SfM placement, refines per-frame transforms by aligning
overlapping Gaussian splat regions. Uses ICP on Gaussian centers,
weighted by opacity and color similarity.

The alignment pipeline:
1. Coarse placement via SfM poses + scale estimation (existing)
2. For each frame pair (i, j) with spatial overlap:
   a. Find overlapping region (spatial proximity of Gaussian centers)
   b. Run point-to-point ICP to estimate a correction transform
   c. Store the pairwise correction as an edge in a pose graph
3. Optimize the pose graph globally to distribute corrections
4. Apply corrected transforms to each frame's splat
"""

import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field


class _VoxelGrid:
    """Simple spatial hash for fast approximate nearest neighbor. No scipy needed.

    Bins target points into a voxel grid, then for each query point only
    searches the 27 neighboring voxels (3x3x3) instead of all targets.
    """

    def __init__(self, points: np.ndarray, voxel_size: float):
        self.points = points
        self.voxel_size = voxel_size
        # Compute voxel keys for each point
        self.keys = np.floor(points / voxel_size).astype(np.int64)
        # Build hash: voxel_key -> list of point indices
        self.grid: Dict[tuple, List[int]] = {}
        for i, key in enumerate(self.keys):
            k = tuple(key)
            if k not in self.grid:
                self.grid[k] = []
            self.grid[k].append(i)

    def query(self, query_points: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Find nearest neighbor in target for each query point.

        Returns (distances, indices) -- both shape (len(query_points),)
        """
        n = len(query_points)
        dists = np.full(n, np.inf, dtype=np.float64)
        indices = np.zeros(n, dtype=np.int64)

        query_keys = np.floor(query_points / self.voxel_size).astype(np.int64)

        for i in range(n):
            qk = query_keys[i]
            candidates = []
            # Search 3x3x3 neighborhood
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        k = (qk[0] + dx, qk[1] + dy, qk[2] + dz)
                        if k in self.grid:
                            candidates.extend(self.grid[k])

            if not candidates:
                continue

            cand_pts = self.points[candidates]
            d = np.linalg.norm(cand_pts - query_points[i], axis=1)
            best = np.argmin(d)
            dists[i] = d[best]
            indices[i] = candidates[best]

        return dists, indices


def _nearest_neighbor(query: np.ndarray, target: np.ndarray, voxel_size: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
    """Find nearest neighbor in target for each point in query.

    Uses voxel grid spatial hash when voxel_size > 0, otherwise chunked brute-force.

    Returns:
        (distances, indices) -- both shape (len(query),)
    """
    # Auto voxel size: use 5% of the target extent
    if voxel_size <= 0:
        extent = target.max(0) - target.min(0)
        voxel_size = float(np.max(extent)) * 0.05
        if voxel_size < 1e-6:
            voxel_size = 1.0

    # Use voxel grid for large inputs
    if len(target) > 500:
        grid = _VoxelGrid(target, voxel_size)
        return grid.query(query)

    # Brute force for small inputs
    n = len(query)
    dists = np.full(n, np.inf, dtype=np.float64)
    indices = np.zeros(n, dtype=np.int64)

    chunk_size = 500
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        q_chunk = query[start:end]
        diff = q_chunk[:, None, :] - target[None, :, :]
        d = np.sqrt(np.sum(diff ** 2, axis=2))
        min_idx = np.argmin(d, axis=1)
        min_dist = d[np.arange(len(q_chunk)), min_idx]
        dists[start:end] = min_dist
        indices[start:end] = min_idx

    return dists, indices


@dataclass
class AlignmentResult:
    """Result of pairwise ICP alignment between two splats."""
    source_idx: int
    target_idx: int
    R_correction: np.ndarray  # 3x3 rotation correction
    t_correction: np.ndarray  # 3x1 translation correction
    scale_correction: float  # scale correction factor
    n_correspondences: int
    mean_error_before: float
    mean_error_after: float
    converged: bool

    @property
    def improvement(self) -> float:
        if self.mean_error_before < 1e-10:
            return 0.0
        return 1.0 - self.mean_error_after / self.mean_error_before


def find_overlapping_pairs(
    frame_centers: Dict[int, np.ndarray],
    overlap_threshold: float = 0.3,
) -> List[Tuple[int, int]]:
    """Find pairs of frames whose Gaussian clouds overlap spatially.

    For each pair, computes the fraction of frame_i's points that have
    a neighbor within `overlap_threshold` distance in frame_j's cloud.

    Args:
        frame_centers: {frame_idx: (N, 3) Gaussian center positions in world frame}
        overlap_threshold: Distance threshold for overlap detection (world units)

    Returns:
        List of (i, j) pairs with significant overlap, sorted by overlap fraction.
    """
    indices = sorted(frame_centers.keys())
    pairs = []

    for a_pos, idx_a in enumerate(indices):
        pts_a = frame_centers[idx_a]
        if len(pts_a) == 0:
            continue

        for idx_b in indices[a_pos + 1:]:
            pts_b = frame_centers[idx_b]
            if len(pts_b) == 0:
                continue

            # Quick bounding box overlap check
            min_a, max_a = pts_a.min(0), pts_a.max(0)
            min_b, max_b = pts_b.min(0), pts_b.max(0)

            if np.any(min_a - overlap_threshold > max_b) or \
               np.any(min_b - overlap_threshold > max_a):
                continue

            # Subsample for overlap check -- SHARP splats can have ~1M points each
            src = pts_a if len(pts_a) <= 1000 else pts_a[np.random.choice(len(pts_a), 1000, replace=False)]
            tgt = pts_b if len(pts_b) <= 2000 else pts_b[np.random.choice(len(pts_b), 2000, replace=False)]

            dists, _ = _nearest_neighbor(src, tgt)
            n_overlap = np.sum(dists < overlap_threshold)
            frac = n_overlap / len(src)

            if n_overlap >= 50:
                pairs.append((idx_a, idx_b, frac))

    # Sort by overlap fraction descending
    pairs.sort(key=lambda x: x[2], reverse=True)
    return [(a, b) for a, b, _ in pairs]


def icp_align(
    source: np.ndarray,
    target: np.ndarray,
    max_iterations: int = 50,
    tolerance: float = 1e-6,
    max_correspondence_dist: float = 0.5,
    estimate_scale: bool = True,
) -> AlignmentResult:
    """Point-to-point ICP between source and target point clouds.

    Finds a rigid (+ optional uniform scale) transform that aligns
    source points to target points.

    Args:
        source: (N, 3) source points to transform
        target: (M, 3) target points (fixed)
        max_iterations: Maximum ICP iterations
        tolerance: Convergence threshold on mean error change
        max_correspondence_dist: Max distance to accept a correspondence
        estimate_scale: If True, estimate uniform scale in addition to R, t

    Returns:
        AlignmentResult with correction transform
    """
    if len(source) < 10 or len(target) < 10:
        return AlignmentResult(
            source_idx=-1, target_idx=-1,
            R_correction=np.eye(3), t_correction=np.zeros(3),
            scale_correction=1.0, n_correspondences=0,
            mean_error_before=float('inf'), mean_error_after=float('inf'),
            converged=False,
        )

    # Subsample aggressively -- SHARP splats can have ~1M points.
    # ICP converges fine on 2k points; more just wastes time.
    if len(source) > 2000:
        idx = np.random.choice(len(source), 2000, replace=False)
        src = source[idx].copy()
    else:
        src = source.copy()

    if len(target) > 3000:
        tgt = target[np.random.choice(len(target), 3000, replace=False)]
    else:
        tgt = target

    # Build voxel grid ONCE for target -- reuse across all ICP iterations
    extent = tgt.max(0) - tgt.min(0)
    voxel_size = float(np.max(extent)) * 0.05
    if voxel_size < 1e-6:
        voxel_size = 1.0
    tgt_grid = _VoxelGrid(tgt, voxel_size)

    # Initial error
    dists_init, _ = tgt_grid.query(src)
    mean_error_before = float(np.mean(dists_init))

    # Accumulated transform
    R_total = np.eye(3)
    t_total = np.zeros(3)
    s_total = 1.0

    prev_error = mean_error_before
    converged = False

    for iteration in range(max_iterations):
        # Find correspondences using cached grid
        dists, nn_indices = tgt_grid.query(src)

        # Filter by max distance
        valid = dists < max_correspondence_dist
        if valid.sum() < 10:
            valid = dists < np.percentile(dists, 80)
            if valid.sum() < 10:
                break

        src_matched = src[valid]
        tgt_matched = tgt[nn_indices[valid]]

        # Compute centroids
        src_centroid = src_matched.mean(axis=0)
        tgt_centroid = tgt_matched.mean(axis=0)

        # Center the points
        src_centered = src_matched - src_centroid
        tgt_centered = tgt_matched - tgt_centroid

        # Estimate scale if requested
        if estimate_scale:
            src_scale = np.sqrt(np.mean(np.sum(src_centered ** 2, axis=1)))
            tgt_scale = np.sqrt(np.mean(np.sum(tgt_centered ** 2, axis=1)))
            if src_scale > 1e-10:
                s = tgt_scale / src_scale
            else:
                s = 1.0
            s = 1.0 + 0.5 * (s - 1.0)  # Dampen
            src_centered *= s
        else:
            s = 1.0

        # SVD for rotation
        H = src_centered.T @ tgt_centered
        U, _, Vt = np.linalg.svd(H)
        R = Vt.T @ U.T

        if np.linalg.det(R) < 0:
            Vt[-1, :] *= -1
            R = Vt.T @ U.T

        # Translation
        t = tgt_centroid - s * (R @ src_centroid)

        # Apply to source points
        src = s * (R @ src.T).T + t

        # Accumulate
        R_total = R @ R_total
        t_total = s * (R @ t_total) + t
        s_total *= s

        # Check convergence
        dists_new, _ = tgt_grid.query(src)
        mean_error = float(np.mean(dists_new))

        if abs(prev_error - mean_error) < tolerance:
            converged = True
            break
        prev_error = mean_error

    # Final error
    dists_final, _ = tgt_grid.query(src)
    valid_final = dists_final < max_correspondence_dist
    mean_error_after = float(np.mean(dists_final[valid_final])) if valid_final.any() else float('inf')

    return AlignmentResult(
        source_idx=-1,
        target_idx=-1,
        R_correction=R_total,
        t_correction=t_total,
        scale_correction=s_total,
        n_correspondences=int(valid_final.sum()),
        mean_error_before=mean_error_before,
        mean_error_after=mean_error_after,
        converged=converged,
    )


def refine_splat_alignment(
    world_splats: Dict[int, Dict[str, np.ndarray]],
    overlap_threshold: float = 0.5,
    icp_max_dist: float = 0.3,
    icp_iterations: int = 30,
    estimate_scale: bool = True,
) -> Dict[int, Tuple[np.ndarray, np.ndarray, float]]:
    """Refine per-frame transforms via pairwise ICP on overlapping splats.

    Given coarsely-placed world-frame splats (from SfM poses + scale estimation),
    finds overlapping pairs and runs ICP to compute correction transforms.
    Then propagates corrections through a pose graph.

    Args:
        world_splats: {frame_idx: splat_dict} -- splats already in world frame
        overlap_threshold: Distance to consider points overlapping
        icp_max_dist: Max correspondence distance for ICP
        icp_iterations: Max ICP iterations per pair
        estimate_scale: Whether to estimate scale correction in ICP

    Returns:
        {frame_idx: (R_correction, t_correction, scale_correction)}
        Apply as: corrected_xyz = s * R @ xyz + t
    """
    # Extract Gaussian centers per frame
    frame_centers = {idx: splat["xyz"].astype(np.float64)
                     for idx, splat in world_splats.items()}

    print(f"\n  Splat alignment: {len(frame_centers)} frames")

    # Find overlapping pairs -- limit to the best N pairs to keep runtime
    # reasonable. With 26 frames, 2*N ICP runs is the budget.
    # Pairs are already sorted by overlap fraction (descending).
    max_pairs = min(len(frame_centers) * 2, 50)  # e.g. 26 frames -> max 50 pairs
    all_pairs = find_overlapping_pairs(frame_centers, overlap_threshold)
    pairs = all_pairs[:max_pairs]
    if len(all_pairs) > max_pairs:
        print(f"  Found {len(all_pairs)} overlapping pairs, using top {max_pairs}")
    else:
        print(f"  Found {len(pairs)} overlapping pairs")

    if not pairs:
        return {idx: (np.eye(3), np.zeros(3), 1.0) for idx in world_splats}

    # Run ICP on each pair in both directions
    alignments = []
    total_icp = len(pairs) * 2
    for pair_num, (src_idx, tgt_idx) in enumerate(pairs):
        if (pair_num + 1) % 10 == 0 or pair_num == 0:
            print(f"    ICP pair {pair_num + 1}/{len(pairs)}...")
        for a_idx, b_idx in [(src_idx, tgt_idx), (tgt_idx, src_idx)]:
            result = icp_align(
                source=frame_centers[a_idx],
                target=frame_centers[b_idx],
                max_iterations=icp_iterations,
                max_correspondence_dist=icp_max_dist,
                estimate_scale=estimate_scale,
            )
            result.source_idx = a_idx
            result.target_idx = b_idx

            if result.n_correspondences >= 50 and result.improvement > 0:
                alignments.append(result)

    # Log summary
    logged = set()
    n_improved = 0
    for a in alignments:
        key = (min(a.source_idx, a.target_idx), max(a.source_idx, a.target_idx))
        if key not in logged:
            logged.add(key)
            n_improved += 1
    print(f"  {n_improved}/{len(pairs)} pairs improved alignment")

    if not alignments:
        print("  No valid alignments found")
        return {idx: (np.eye(3), np.zeros(3), 1.0) for idx in world_splats}

    # Build correction graph: for each frame, accumulate corrections
    # from all pairs it participates in (as source).
    # Use the frame with the most correspondences total as the anchor (no correction).
    corr_count = {}
    for a in alignments:
        corr_count[a.source_idx] = corr_count.get(a.source_idx, 0) + a.n_correspondences
        corr_count[a.target_idx] = corr_count.get(a.target_idx, 0) + a.n_correspondences

    anchor_idx = max(corr_count, key=corr_count.get)
    print(f"  Anchor frame: {anchor_idx} ({corr_count[anchor_idx]} total correspondences)")

    # Simple propagation: for each frame, average the corrections from
    # all pairwise alignments where it's the source.
    corrections = {}
    for idx in world_splats:
        frame_alignments = [a for a in alignments if a.source_idx == idx]
        if not frame_alignments or idx == anchor_idx:
            corrections[idx] = (np.eye(3), np.zeros(3), 1.0)
            continue

        # Weight by number of correspondences
        total_weight = sum(a.n_correspondences for a in frame_alignments)
        R_avg = np.zeros((3, 3))
        t_avg = np.zeros(3)
        s_avg = 0.0

        for a in frame_alignments:
            w = a.n_correspondences / total_weight
            R_avg += w * a.R_correction
            t_avg += w * a.t_correction
            s_avg += w * a.scale_correction

        # Re-orthogonalize R_avg via SVD
        U, _, Vt = np.linalg.svd(R_avg)
        R_avg = U @ Vt
        if np.linalg.det(R_avg) < 0:
            U[:, -1] *= -1
            R_avg = U @ Vt

        corrections[idx] = (R_avg, t_avg, s_avg)

    n_corrected = sum(1 for _, (R, t, s) in corrections.items()
                      if not (np.allclose(R, np.eye(3)) and np.allclose(t, 0) and abs(s - 1.0) < 1e-6))
    print(f"  Corrections computed for {n_corrected}/{len(corrections)} frames")

    return corrections


def apply_correction(
    splat: Dict[str, np.ndarray],
    R: np.ndarray,
    t: np.ndarray,
    scale: float,
) -> Dict[str, np.ndarray]:
    """Apply a correction transform to an already-placed world-frame splat.

    This is a secondary transform on top of the initial SfM placement.
    corrected_xyz = scale * R @ xyz + t
    """
    from classical_cv.utils.sharp_io import transform_splat
    return transform_splat(splat, R=R, t=t, scale=scale)
