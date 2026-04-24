"""Phase 1b: Vanishing point detection + Manhattan frame estimation."""

import numpy as np
from typing import Dict, Tuple

# Import will be used by callers
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..'))


def detect_vanishing_points(
    lines: np.ndarray,
    K: np.ndarray,
    n_ransac: int = 2000,
    inlier_threshold: float = 2.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Detect 3 orthogonal vanishing points from line segments.

    Uses sequential RANSAC to find dominant VPs, then enforces
    orthogonality via the camera intrinsics.

    Args:
        lines: (N, 4) line segments (x1, y1, x2, y2).
        K: (3, 3) camera intrinsic matrix.
        n_ransac: Number of RANSAC iterations per VP.
        inlier_threshold: Max distance in pixels for a line to support a VP.

    Returns:
        vps: (3, 2) vanishing points in pixel coordinates.
        labels: (N,) line-to-VP assignment (-1 = outlier).
    """
    if len(lines) < 4:
        raise ValueError(f"Need at least 4 lines, got {len(lines)}")

    N = len(lines)
    labels = np.full(N, -1, dtype=np.int32)
    vps = []
    remaining = np.ones(N, dtype=bool)

    for vp_idx in range(3):
        active = np.where(remaining)[0]
        if len(active) < 2:
            break

        active_lines = lines[active]
        best_vp = None
        best_inliers = []
        best_score = 0

        rng = np.random.default_rng(42 + vp_idx)

        for _ in range(n_ransac):
            # Pick 2 random lines
            idx = rng.choice(len(active_lines), 2, replace=False)
            l1 = active_lines[idx[0]]
            l2 = active_lines[idx[1]]

            # Compute intersection
            vp = _line_intersection(l1, l2)
            if vp is None:
                continue

            # Count inliers: lines whose extension passes near this VP
            dists = _point_to_line_distances(vp, active_lines)

            # Weight by line length
            lengths = np.sqrt((active_lines[:, 2] - active_lines[:, 0]) ** 2 +
                              (active_lines[:, 3] - active_lines[:, 1]) ** 2)

            inlier_mask = dists < inlier_threshold
            score = np.sum(lengths[inlier_mask])

            if score > best_score:
                best_score = score
                best_vp = vp
                best_inliers = active[inlier_mask]

        if best_vp is not None and len(best_inliers) >= 2:
            # Refine VP as weighted least-squares intersection
            best_vp = _refine_vp(lines[best_inliers])
            vps.append(best_vp)
            labels[best_inliers] = vp_idx
            remaining[best_inliers] = False
        else:
            break

    if len(vps) < 3:
        # Pad with fallback VPs at infinity along image axes
        defaults = [
            np.array([1e6, K[1, 2]]),
            np.array([K[0, 2], 1e6]),
            np.array([K[0, 2], K[1, 2]]),
        ]
        while len(vps) < 3:
            vps.append(defaults[len(vps)])

    vps = np.array(vps[:3])

    # Enforce orthogonality using intrinsics
    vps = _enforce_orthogonality(vps, K)

    return vps, labels


def _line_intersection(l1: np.ndarray, l2: np.ndarray):
    """Compute intersection of two lines (each as x1,y1,x2,y2).

    Returns (x, y) or None if parallel.
    """
    # Convert to homogeneous line representations
    p1 = np.array([l1[0], l1[1], 1.0])
    p2 = np.array([l1[2], l1[3], 1.0])
    p3 = np.array([l2[0], l2[1], 1.0])
    p4 = np.array([l2[2], l2[3], 1.0])

    line1 = np.cross(p1, p2)
    line2 = np.cross(p3, p4)
    pt = np.cross(line1, line2)

    if abs(pt[2]) < 1e-12:
        return None  # parallel lines

    return np.array([pt[0] / pt[2], pt[1] / pt[2]])


def _point_to_line_distances(point: np.ndarray, lines: np.ndarray) -> np.ndarray:
    """Compute perpendicular distance from a point to each line segment's extension.

    Args:
        point: (2,) point (x, y).
        lines: (N, 4) line segments.

    Returns:
        (N,) distances.
    """
    x0, y0 = point
    x1, y1 = lines[:, 0], lines[:, 1]
    x2, y2 = lines[:, 2], lines[:, 3]

    # Line through (x1,y1)-(x2,y2): direction (dx, dy)
    dx = x2 - x1
    dy = y2 - y1
    length = np.sqrt(dx ** 2 + dy ** 2)
    length = np.maximum(length, 1e-8)

    # Perpendicular distance from point to line
    dist = np.abs(dy * (x0 - x1) - dx * (y0 - y1)) / length
    return dist


def _refine_vp(lines: np.ndarray) -> np.ndarray:
    """Refine VP as the least-squares intersection of lines.

    Minimizes sum of squared perpendicular distances weighted by line length.
    """
    # Each line defines a constraint: the VP lies on its extension.
    # In homogeneous coords: line_i^T @ vp_h = 0
    # Convert each segment to a homogeneous line, weighted by length.
    A = []
    for l in lines:
        p1 = np.array([l[0], l[1], 1.0])
        p2 = np.array([l[2], l[3], 1.0])
        line_h = np.cross(p1, p2)
        # Normalize
        norm = np.sqrt(line_h[0] ** 2 + line_h[1] ** 2)
        if norm < 1e-12:
            continue
        line_h /= norm
        # Weight by segment length
        seg_len = np.sqrt((l[2] - l[0]) ** 2 + (l[3] - l[1]) ** 2)
        A.append(line_h * np.sqrt(seg_len))

    if len(A) < 2:
        # Fallback: midpoint intersection
        return _line_intersection(lines[0], lines[-1]) or np.array([0.0, 0.0])

    A = np.array(A)
    _, _, Vt = np.linalg.svd(A)
    vp_h = Vt[-1]
    if abs(vp_h[2]) < 1e-12:
        return np.array([vp_h[0] * 1e6, vp_h[1] * 1e6])
    return np.array([vp_h[0] / vp_h[2], vp_h[1] / vp_h[2]])


def _enforce_orthogonality(vps: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Enforce mutual orthogonality of 3 VPs given camera intrinsics.

    Each VP corresponds to a 3D direction d = K^-1 @ [vp, 1].
    Three orthogonal directions form a rotation matrix.
    We find the closest rotation via SVD.
    """
    K_inv = np.linalg.inv(K)

    # Convert VPs to 3D directions
    dirs = []
    for vp in vps:
        vp_h = np.array([vp[0], vp[1], 1.0])
        d = K_inv @ vp_h
        d = d / np.linalg.norm(d)
        dirs.append(d)

    D = np.array(dirs).T  # 3x3, columns are directions

    # Closest rotation matrix via SVD
    U, _, Vt = np.linalg.svd(D)
    R = U @ Vt
    # Ensure proper rotation (det = +1)
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt

    # Convert back to VPs
    ortho_vps = []
    for i in range(3):
        d = R[:, i]
        vp_h = K @ d
        if abs(vp_h[2]) < 1e-12:
            ortho_vps.append(np.array([vp_h[0] * 1e6, vp_h[1] * 1e6]))
        else:
            ortho_vps.append(np.array([vp_h[0] / vp_h[2], vp_h[1] / vp_h[2]]))

    return np.array(ortho_vps)


def estimate_manhattan_frame(
    vps_per_image: Dict[int, np.ndarray],
    poses: dict,
    K: np.ndarray,
) -> np.ndarray:
    """Aggregate per-image VPs into a global Manhattan frame.

    Transforms each image's VP directions into world coordinates
    using SfM camera poses, then averages + SVD-orthogonalizes.

    Args:
        vps_per_image: {image_id: (3, 2) VPs in pixel coords}.
        poses: {image_id: CameraPose} with R (world-to-camera) and t.
        K: (3, 3) camera intrinsic matrix.

    Returns:
        R_manhattan: (3, 3) rotation from Manhattan axes to world frame.
            Columns are the 3 room directions.
    """
    K_inv = np.linalg.inv(K)
    all_dirs = [[], [], []]  # 3 lists of world-space directions

    for img_id, vps in vps_per_image.items():
        if img_id not in poses:
            continue
        pose = poses[img_id]
        R_cam = pose.R  # world-to-camera

        for axis_idx in range(3):
            vp = vps[axis_idx]
            vp_h = np.array([vp[0], vp[1], 1.0])
            d_cam = K_inv @ vp_h
            d_cam = d_cam / np.linalg.norm(d_cam)

            # Transform to world: d_world = R_cam^T @ d_cam
            d_world = R_cam.T @ d_cam

            # Ensure consistent sign (flip if pointing opposite to running average)
            if all_dirs[axis_idx]:
                avg = np.mean(all_dirs[axis_idx], axis=0)
                if np.dot(d_world, avg) < 0:
                    d_world = -d_world

            all_dirs[axis_idx].append(d_world)

    # Average directions
    avg_dirs = []
    for axis_idx in range(3):
        if not all_dirs[axis_idx]:
            # Fallback to canonical axis
            fallback = np.eye(3)[:, axis_idx]
            avg_dirs.append(fallback)
        else:
            avg = np.mean(all_dirs[axis_idx], axis=0)
            avg = avg / np.linalg.norm(avg)
            avg_dirs.append(avg)

    D = np.array(avg_dirs).T  # 3x3, columns are avg directions

    # Closest rotation via SVD
    U, _, Vt = np.linalg.svd(D)
    R_manhattan = U @ Vt
    if np.linalg.det(R_manhattan) < 0:
        U[:, -1] *= -1
        R_manhattan = U @ Vt

    return R_manhattan
