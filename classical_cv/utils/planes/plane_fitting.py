"""Phase 2: Fit axis-aligned planes to sparse 3D points using Manhattan constraints."""

import numpy as np
from dataclasses import dataclass
from typing import List, Tuple


@dataclass
class FittedPlane:
    """A plane detected in the scene."""
    normal: np.ndarray       # (3,) unit normal in world frame
    offset: float            # plane equation: normal . x = offset
    inlier_count: int
    manhattan_axis: int      # 0, 1, or 2
    confidence: float        # inlier_count / expected_count


def _find_peaks(data: np.ndarray, min_height: int = 3,
                min_distance: int = 1) -> np.ndarray:
    """Simple peak finder (replaces scipy.signal.find_peaks).

    Returns indices of local maxima above min_height, separated by at least
    min_distance bins.
    """
    # Find local maxima: data[i] > data[i-1] and data[i] > data[i+1]
    candidates = []
    for i in range(1, len(data) - 1):
        if data[i] >= data[i - 1] and data[i] >= data[i + 1] and data[i] >= min_height:
            candidates.append((i, data[i]))

    if not candidates:
        return np.array([], dtype=np.int64)

    # Sort by height descending, then enforce min_distance
    candidates.sort(key=lambda x: -x[1])
    selected = []
    for idx, height in candidates:
        if all(abs(idx - s) >= min_distance for s in selected):
            selected.append(idx)

    return np.array(sorted(selected), dtype=np.int64)


def identify_vertical_axis(R_manhattan: np.ndarray) -> int:
    """Identify which Manhattan axis is vertical (most aligned with world-up).

    Tries Y-up (0,1,0) and Z-up (0,0,1) conventions and returns the
    Manhattan axis index whose column has the largest absolute dot product
    with either candidate up vector.
    """
    best_axis = 2
    best_dot = 0.0
    for up in [np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])]:
        for axis in range(3):
            d = abs(np.dot(R_manhattan[:, axis], up))
            if d > best_dot:
                best_dot = d
                best_axis = axis
    return best_axis


def _cap_vertical_planes(
    planes: List[FittedPlane],
    vertical_axis: int,
    max_vertical: int = 2,
) -> List[FittedPlane]:
    """Keep only the outermost planes on the vertical axis (floor + ceiling).

    For the vertical Manhattan axis, retains only the min-offset (floor) and
    max-offset (ceiling) planes, discarding any interior horizontal planes.
    Non-vertical planes are passed through unchanged.
    """
    vertical = [p for p in planes if p.manhattan_axis == vertical_axis]
    others = [p for p in planes if p.manhattan_axis != vertical_axis]

    if len(vertical) <= max_vertical:
        return planes

    # Sort by offset -- first is floor (min), last is ceiling (max)
    vertical.sort(key=lambda p: p.offset)
    kept = [vertical[0], vertical[-1]]

    result = others + kept
    result.sort(key=lambda p: p.confidence, reverse=True)
    return result


def _cap_planes_per_axis(
    planes: List[FittedPlane],
    max_per_axis: int = 2,
) -> List[FittedPlane]:
    """Keep only the outermost planes on every Manhattan axis.

    For each axis, retains only the min-offset and max-offset planes,
    discarding any interior planes. This produces a clean box (6 planes
    max when max_per_axis=2 and all 3 axes have planes).
    """
    result = []
    for axis in range(3):
        axis_planes = [p for p in planes if p.manhattan_axis == axis]
        if len(axis_planes) <= max_per_axis:
            result.extend(axis_planes)
        else:
            axis_planes.sort(key=lambda p: p.offset)
            result.append(axis_planes[0])
            result.append(axis_planes[-1])

    result.sort(key=lambda p: p.confidence, reverse=True)
    return result


def ground_to_floor(
    planes: List[FittedPlane],
    R_manhattan: np.ndarray,
    vertical_axis: int,
) -> Tuple[List[FittedPlane], np.ndarray, float]:
    """Normalize the coordinate system so the floor plane is at offset 0.

    Identifies the floor as the min-offset plane on the vertical axis,
    shifts all plane offsets so the floor sits at 0, orients the vertical
    Manhattan column to point upward (away from floor toward ceiling),
    and returns the world-space translation needed to apply the shift.

    Args:
        planes: Fitted planes (already capped).
        R_manhattan: (3, 3) Manhattan-to-world rotation.
        vertical_axis: Which Manhattan column is vertical.

    Returns:
        planes: Updated planes with shifted offsets.
        R_manhattan: Updated rotation (vertical column guaranteed up).
        floor_offset_world: The original floor offset (for translating
            other data into the grounded frame).
    """
    vertical = [p for p in planes if p.manhattan_axis == vertical_axis]
    if not vertical:
        return planes, R_manhattan, 0.0

    vertical.sort(key=lambda p: p.offset)
    floor_plane = vertical[0]
    ceiling_plane = vertical[-1] if len(vertical) > 1 else None

    # Ensure the vertical axis normal points from floor toward ceiling (up).
    # If floor offset > ceiling offset along the current normal, the normal
    # points downward -- flip it.
    if ceiling_plane is not None and floor_plane.offset > ceiling_plane.offset:
        R_manhattan[:, vertical_axis] *= -1
        for p in planes:
            if p.manhattan_axis == vertical_axis:
                p.normal = -p.normal
                p.offset = -p.offset
        # Re-sort after flip
        vertical.sort(key=lambda p: p.offset)
        floor_plane = vertical[0]

    floor_offset = floor_plane.offset

    # Shift all planes on the vertical axis so floor = 0
    for p in planes:
        if p.manhattan_axis == vertical_axis:
            p.offset -= floor_offset

    return planes, R_manhattan, floor_offset


def fit_manhattan_planes(
    points_3d: np.ndarray,
    R_manhattan: np.ndarray,
    distance_threshold: float = 0.15,
    min_inliers: int = 15,
    max_planes: int = 12,
    histogram_bins: int = 100,
    vertical_max_planes: int = 2,
) -> List[FittedPlane]:
    """Fit axis-aligned planes to sparse 3D points.

    Algorithm:
    1. Transform points into Manhattan frame.
    2. For each Manhattan axis, project points and find histogram peaks.
    3. Each peak = a candidate plane. Verify with inlier count.

    Args:
        points_3d: (N, 3) world-space points.
        R_manhattan: (3, 3) Manhattan-to-world rotation.
        distance_threshold: Max distance for a point to be a plane inlier.
        min_inliers: Minimum inlier count to accept a plane.
        max_planes: Maximum total planes to return.
        histogram_bins: Number of bins for the 1D histogram.

    Returns:
        List of FittedPlane, sorted by confidence (descending).
    """
    if len(points_3d) < min_inliers:
        return []

    # Transform points into Manhattan frame
    pts_m = (R_manhattan.T @ points_3d.T).T  # (N, 3) in Manhattan coords

    planes = []

    for axis in range(3):
        # Project onto this axis
        coords = pts_m[:, axis]
        coord_range = coords.max() - coords.min()
        if coord_range < 1e-6:
            continue

        # Build histogram
        hist, bin_edges = np.histogram(coords, bins=histogram_bins)
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
        bin_width = bin_edges[1] - bin_edges[0]

        # Find peaks - simple local maxima detection
        min_height = max(min_inliers // 3, 3)
        min_distance = max(1, int(distance_threshold / bin_width))
        peaks = _find_peaks(hist, min_height=min_height, min_distance=min_distance)

        for peak_idx in peaks:
            candidate_depth = bin_centers[peak_idx]

            # Collect inliers: points within distance_threshold of this depth
            dists = np.abs(coords - candidate_depth)
            inlier_mask = dists < distance_threshold
            n_inliers = np.sum(inlier_mask)

            if n_inliers < min_inliers:
                continue

            # Refine offset as median of inlier projections (robust)
            refined_depth = np.median(coords[inlier_mask])

            # Normal in world frame: column of R_manhattan for this axis
            normal_world = R_manhattan[:, axis].copy()

            # Offset in world frame: normal . x = offset
            # In Manhattan frame, the plane is at coords[axis] = refined_depth
            # A point on the plane in Manhattan frame: [0,0,refined_depth] (for axis=2)
            point_on_plane_m = np.zeros(3)
            point_on_plane_m[axis] = refined_depth
            point_on_plane_w = R_manhattan @ point_on_plane_m
            offset = np.dot(normal_world, point_on_plane_w)

            confidence = n_inliers / max(len(points_3d) / 6, 1)

            planes.append(FittedPlane(
                normal=normal_world,
                offset=offset,
                inlier_count=n_inliers,
                manhattan_axis=axis,
                confidence=min(confidence, 1.0),
            ))

    # Sort by confidence
    planes.sort(key=lambda p: p.confidence, reverse=True)

    # Limit count
    planes = planes[:max_planes]

    # Fallback: if < 4 planes, try RANSAC
    if len(planes) < 4:
        ransac_planes = _ransac_fallback(
            points_3d, R_manhattan, distance_threshold, min_inliers,
            existing_planes=planes,
        )
        planes.extend(ransac_planes)
        planes.sort(key=lambda p: p.confidence, reverse=True)
        planes = planes[:max_planes]

    # Cap all axes to outermost planes only (clean box, no interior slicing)
    planes = _cap_planes_per_axis(planes, max_per_axis=vertical_max_planes)

    return planes


def _ransac_fallback(
    points_3d: np.ndarray,
    R_manhattan: np.ndarray,
    distance_threshold: float,
    min_inliers: int,
    existing_planes: List[FittedPlane],
    max_extra: int = 4,
) -> List[FittedPlane]:
    """RANSAC fallback when histogram approach finds too few planes."""
    # Remove points already claimed by existing planes
    remaining_mask = np.ones(len(points_3d), dtype=bool)
    for plane in existing_planes:
        dists = np.abs(points_3d @ plane.normal - plane.offset)
        remaining_mask &= dists >= distance_threshold

    remaining = points_3d[remaining_mask]
    if len(remaining) < min_inliers:
        return []

    extra_planes = []
    for _ in range(max_extra):
        if len(remaining) < min_inliers:
            break

        normal, offset, inlier_mask = ransac_plane_fit(
            remaining, distance_threshold, n_iterations=1000
        )
        n_inliers = np.sum(inlier_mask)
        if n_inliers < min_inliers:
            break

        # Snap normal to nearest Manhattan axis
        axis, snapped_normal = _snap_to_manhattan(normal, R_manhattan)

        # Recompute offset with snapped normal
        inlier_pts = remaining[inlier_mask]
        offset = np.median(inlier_pts @ snapped_normal)

        confidence = n_inliers / max(len(points_3d) / 6, 1)
        extra_planes.append(FittedPlane(
            normal=snapped_normal,
            offset=offset,
            inlier_count=n_inliers,
            manhattan_axis=axis,
            confidence=min(confidence, 1.0),
        ))

        remaining = remaining[~inlier_mask]

    return extra_planes


def ransac_plane_fit(
    points: np.ndarray,
    distance_threshold: float,
    n_iterations: int = 1000,
) -> Tuple[np.ndarray, float, np.ndarray]:
    """RANSAC plane fitting.

    Args:
        points: (N, 3) points.
        distance_threshold: Inlier threshold.
        n_iterations: Number of RANSAC iterations.

    Returns:
        normal: (3,) unit normal.
        offset: Scalar (normal . x = offset).
        inlier_mask: (N,) boolean.
    """
    N = len(points)
    best_inlier_mask = np.zeros(N, dtype=bool)
    best_count = 0
    best_normal = np.array([0.0, 0.0, 1.0])
    best_offset = 0.0

    rng = np.random.default_rng(123)

    for _ in range(n_iterations):
        # Sample 3 points
        idx = rng.choice(N, 3, replace=False)
        p1, p2, p3 = points[idx]

        # Compute normal
        v1 = p2 - p1
        v2 = p3 - p1
        normal = np.cross(v1, v2)
        norm = np.linalg.norm(normal)
        if norm < 1e-12:
            continue
        normal /= norm

        offset = np.dot(normal, p1)

        # Count inliers
        dists = np.abs(points @ normal - offset)
        inlier_mask = dists < distance_threshold
        count = np.sum(inlier_mask)

        if count > best_count:
            best_count = count
            best_normal = normal
            best_offset = offset
            best_inlier_mask = inlier_mask

    # Refine with all inliers
    if best_count >= 3:
        inlier_pts = points[best_inlier_mask]
        centroid = inlier_pts.mean(axis=0)
        _, _, Vt = np.linalg.svd(inlier_pts - centroid)
        best_normal = Vt[-1]
        if np.dot(best_normal, np.array([0, 0, 1])) < 0:
            best_normal = -best_normal
        best_offset = np.dot(best_normal, centroid)

        # Recompute inliers
        dists = np.abs(points @ best_normal - best_offset)
        best_inlier_mask = dists < distance_threshold

    return best_normal, best_offset, best_inlier_mask


def _snap_to_manhattan(
    normal: np.ndarray, R_manhattan: np.ndarray
) -> Tuple[int, np.ndarray]:
    """Snap a normal vector to the nearest Manhattan axis direction.

    Returns:
        axis: Manhattan axis index (0, 1, or 2).
        snapped: (3,) snapped unit normal.
    """
    dots = np.abs(R_manhattan.T @ normal)  # (3,) dot products
    axis = int(np.argmax(dots))
    snapped = R_manhattan[:, axis].copy()
    # Preserve sign
    if np.dot(snapped, normal) < 0:
        snapped = -snapped
    return axis, snapped
