"""Wall and corner detection from object point clouds via RANSAC line fitting.

Detects walls as linear clusters in the bird's eye (2D) projection of the
point cloud. Corners are where two wall lines intersect. This provides
independent wall position data that cross-validates with the depth-based
wall detection from wall_detection.py.

Pipeline:
    1. Project 3D points to floor plan (drop vertical axis)
    2. Bin points by azimuth from camera center
    3. For each azimuth bin: check depth scatter (low = wall-like)
    4. RANSAC fit lines to wall-like point clusters
    5. Find intersections of adjacent lines -> corners
    6. Build polygon from corners -> independent room estimate
"""

import cv2
import numpy as np
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


@dataclass
class DetectedWall:
    """A wall detected from the point cloud."""
    line_point: np.ndarray      # (2,) a point on the line
    line_direction: np.ndarray  # (2,) unit direction of the line
    n_inliers: int
    azimuth_range: Tuple[float, float]  # azimuth span this wall covers
    depth_median: float         # median distance from camera center
    depth_std: float            # depth scatter (low = confident wall)
    confidence: float           # 0-1


@dataclass
class DetectedCorner:
    """A corner where two walls meet."""
    position: np.ndarray        # (2,) corner position in floor plan
    wall_a_index: int
    wall_b_index: int
    angle_deg: float            # interior angle at the corner
    confidence: float


def _ransac_fit_line_2d(
    points: np.ndarray,
    n_iterations: int = 100,
    inlier_threshold: float = 0.3,
    min_inliers_fraction: float = 0.3,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Fit a 2D line to points using RANSAC.

    Args:
        points: (N, 2) 2D points.
        n_iterations: RANSAC iterations.
        inlier_threshold: Max distance from line to be an inlier.
        min_inliers_fraction: Min fraction of points that must be inliers.

    Returns:
        (line_point, line_dir, inlier_mask) or None.
    """
    if len(points) < 5:
        return None

    best_inliers = None
    best_count = 0
    n = len(points)
    min_inliers = int(n * min_inliers_fraction)

    for _ in range(n_iterations):
        # Random sample of 2 points
        idx = np.random.choice(n, 2, replace=False)
        p1, p2 = points[idx[0]], points[idx[1]]

        line_dir = p2 - p1
        line_len = np.linalg.norm(line_dir)
        if line_len < 1e-6:
            continue
        line_dir = line_dir / line_len

        # Normal to line
        normal = np.array([-line_dir[1], line_dir[0]])

        # Distance of all points from this line
        dists = np.abs((points - p1) @ normal)

        inlier_mask = dists < inlier_threshold
        count = inlier_mask.sum()

        if count > best_count:
            best_count = count
            best_inliers = inlier_mask

    if best_count < min_inliers:
        return None

    # Refit line to all inliers
    inlier_pts = points[best_inliers]
    centroid = inlier_pts.mean(axis=0)

    # PCA for line direction
    centered = inlier_pts - centroid
    cov = centered.T @ centered
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    line_dir = eigenvectors[:, -1]  # largest eigenvalue = line direction

    return centroid, line_dir, best_inliers


def detect_walls_from_points(
    points_2d: np.ndarray,
    camera_center: np.ndarray = None,
    n_azimuth_bins: int = 12,
    max_scatter_ratio: float = 0.35,
    ransac_threshold: float = 0.5,
    min_wall_points: int = 50,
    vertical_axis: int = 1,
) -> List[DetectedWall]:
    """Detect walls from 2D projected point cloud.

    Args:
        points_2d: (N, 2) floor-plan projected points.
        camera_center: (2,) camera position. None = median of points.
        n_azimuth_bins: Number of angular bins to check.
        max_scatter_ratio: Max depth_std/depth_median to be wall-like.
        ransac_threshold: RANSAC inlier distance threshold.
        min_wall_points: Min points per bin to consider.

    Returns:
        List of DetectedWall objects.
    """
    if len(points_2d) < 100:
        return []

    if camera_center is None:
        camera_center = np.median(points_2d, axis=0)

    # Compute azimuth and distance for each point
    relative = points_2d - camera_center
    azimuths = np.degrees(np.arctan2(relative[:, 1], relative[:, 0]))
    distances = np.linalg.norm(relative, axis=1)

    # Bin by azimuth
    bin_size = 360.0 / n_azimuth_bins
    walls = []

    for b in range(n_azimuth_bins):
        az_start = -180 + b * bin_size
        az_end = az_start + bin_size

        # Points in this azimuth bin
        mask = (azimuths >= az_start) & (azimuths < az_end)
        if mask.sum() < min_wall_points:
            continue

        bin_pts = points_2d[mask]
        bin_dists = distances[mask]
        depth_median = float(np.median(bin_dists))
        depth_std = float(np.std(bin_dists))

        scatter_ratio = depth_std / max(depth_median, 0.01)

        if scatter_ratio > max_scatter_ratio:
            continue  # too scattered -- not a wall

        # RANSAC line fit on wall-like points
        result = _ransac_fit_line_2d(bin_pts, inlier_threshold=ransac_threshold)
        if result is None:
            continue

        line_point, line_dir, inlier_mask = result

        confidence = (1.0 - scatter_ratio) * 0.5 + min(inlier_mask.sum() / 200, 1.0) * 0.5

        walls.append(DetectedWall(
            line_point=line_point,
            line_direction=line_dir,
            n_inliers=int(inlier_mask.sum()),
            azimuth_range=(az_start, az_end),
            depth_median=depth_median,
            depth_std=depth_std,
            confidence=confidence,
        ))

    # Sort by confidence
    walls.sort(key=lambda w: w.confidence, reverse=True)
    return walls


def find_corners(walls: List[DetectedWall], max_distance: float = 10.0) -> List[DetectedCorner]:
    """Find corners where adjacent walls intersect.

    Args:
        walls: Detected walls from detect_walls_from_points.
        max_distance: Max distance from wall midpoints to consider adjacent.

    Returns:
        List of DetectedCorner objects.
    """
    if len(walls) < 2:
        return []

    corners = []
    for i in range(len(walls)):
        for j in range(i + 1, len(walls)):
            wa, wb = walls[i], walls[j]

            # Check if walls are adjacent (nearby azimuth ranges)
            az_gap = abs(wa.azimuth_range[1] - wb.azimuth_range[0])
            if az_gap > 60:  # not adjacent
                # Check wrap-around
                az_gap = min(az_gap, 360 - az_gap)
                if az_gap > 60:
                    continue

            # Find intersection of the two lines
            intersection = _line_intersection(
                wa.line_point, wa.line_direction,
                wb.line_point, wb.line_direction,
            )
            if intersection is None:
                continue

            # Check distance from both wall midpoints
            dist_a = np.linalg.norm(intersection - wa.line_point)
            dist_b = np.linalg.norm(intersection - wb.line_point)
            if dist_a > max_distance or dist_b > max_distance:
                continue

            # Angle between walls
            cos_angle = abs(np.dot(wa.line_direction, wb.line_direction))
            angle = float(np.degrees(np.arccos(np.clip(cos_angle, 0, 1))))
            # Interior angle (supplement for perpendicular walls)
            interior_angle = 180 - angle if angle < 90 else angle

            confidence = (wa.confidence + wb.confidence) / 2

            corners.append(DetectedCorner(
                position=intersection,
                wall_a_index=i,
                wall_b_index=j,
                angle_deg=interior_angle,
                confidence=confidence,
            ))

    corners.sort(key=lambda c: c.confidence, reverse=True)
    return corners


def _line_intersection(
    p1: np.ndarray, d1: np.ndarray,
    p2: np.ndarray, d2: np.ndarray,
) -> Optional[np.ndarray]:
    """Find intersection of two 2D lines.

    Line 1: p1 + t * d1
    Line 2: p2 + s * d2

    Returns intersection point or None if parallel.
    """
    # Solve: p1 + t*d1 = p2 + s*d2
    # [d1 | -d2] * [t, s]^T = p2 - p1
    A = np.column_stack([d1, -d2])
    b = p2 - p1

    det = A[0, 0] * A[1, 1] - A[0, 1] * A[1, 0]
    if abs(det) < 1e-10:
        return None  # parallel lines

    t = (b[0] * A[1, 1] - b[1] * A[0, 1]) / det
    return p1 + t * d1


def cross_validate_with_depth(
    point_walls: List[DetectedWall],
    depth_walls: list,
    tolerance_deg: float = 20.0,
    tolerance_depth: float = 0.3,
) -> List[Dict]:
    """Cross-validate point cloud walls with depth-based walls.

    Finds matches between the two detection methods. Matched walls have
    higher confidence than either method alone.

    Args:
        point_walls: Walls from detect_walls_from_points.
        depth_walls: WallSegment list from wall_detection.py.
        tolerance_deg: Max azimuth difference to consider a match.
        tolerance_depth: Max relative depth difference for a match.

    Returns:
        List of cross-validation results.
    """
    results = []

    for pw in point_walls:
        pw_az_mid = (pw.azimuth_range[0] + pw.azimuth_range[1]) / 2

        best_match = None
        best_score = 0

        for dw in depth_walls:
            dw_az_mid = (dw.azimuth_start + dw.azimuth_end) / 2

            # Azimuth match
            az_diff = abs(pw_az_mid - dw_az_mid)
            az_diff = min(az_diff, 360 - az_diff)
            if az_diff > tolerance_deg:
                continue

            # Depth match
            depth_diff = abs(pw.depth_median - dw.depth) / max(dw.depth, 0.1)
            if depth_diff > tolerance_depth:
                continue

            score = (1 - az_diff / tolerance_deg) * 0.5 + (1 - depth_diff / tolerance_depth) * 0.5

            if score > best_score:
                best_score = score
                best_match = dw

        results.append({
            "point_wall_azimuth": pw.azimuth_range,
            "point_wall_depth": pw.depth_median,
            "point_wall_confidence": pw.confidence,
            "depth_match": best_match is not None,
            "match_score": best_score,
            "depth_wall_depth": best_match.depth if best_match else None,
            "combined_confidence": (pw.confidence + best_score) / 2 if best_match else pw.confidence * 0.5,
        })

    return results
