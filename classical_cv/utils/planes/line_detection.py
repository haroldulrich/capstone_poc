"""Phase 1a: Line segment detection via Canny + HoughLinesP."""

import cv2
import numpy as np
from typing import Optional


def detect_lines(gray: np.ndarray, min_length_ratio: float = 0.03) -> np.ndarray:
    """Detect line segments via Canny + HoughLinesP.

    Args:
        gray: Grayscale image (uint8).
        min_length_ratio: Min line length as fraction of image diagonal.

    Returns:
        (N, 4) array of (x1, y1, x2, y2) line segments.
        Empty (0, 4) array if no lines found.
    """
    if gray.dtype != np.uint8:
        gray = np.clip(gray, 0, 255).astype(np.uint8)

    h, w = gray.shape[:2]
    diag = np.sqrt(h * h + w * w)
    min_length = int(diag * min_length_ratio)

    # Canny edge detection with automatic thresholds
    median_val = np.median(gray)
    low = int(max(0, 0.66 * median_val))
    high = int(min(255, 1.33 * median_val))
    edges = cv2.Canny(gray, low, high, apertureSize=3)

    # HoughLinesP
    raw = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=50,
        minLineLength=min_length,
        maxLineGap=10,
    )

    if raw is None:
        return np.zeros((0, 4), dtype=np.float64)

    lines = raw.reshape(-1, 4).astype(np.float64)

    # Filter short lines
    lengths = np.sqrt((lines[:, 2] - lines[:, 0]) ** 2 +
                       (lines[:, 3] - lines[:, 1]) ** 2)
    lines = lines[lengths >= min_length]

    if len(lines) == 0:
        return np.zeros((0, 4), dtype=np.float64)

    # Merge near-collinear segments
    lines = _merge_collinear(lines, angle_thresh=5.0, dist_thresh=10.0)

    return lines


def _merge_collinear(lines: np.ndarray, angle_thresh: float = 5.0,
                     dist_thresh: float = 10.0) -> np.ndarray:
    """Merge near-collinear line segments.

    Two segments are merged if their angles differ by < angle_thresh degrees
    and their midpoints are within dist_thresh pixels of each other's
    supporting line.
    """
    if len(lines) <= 1:
        return lines

    # Compute angles and midpoints
    dx = lines[:, 2] - lines[:, 0]
    dy = lines[:, 3] - lines[:, 1]
    angles = np.arctan2(dy, dx)  # -pi to pi
    # Normalize to [0, pi) so opposite directions match
    angles = angles % np.pi
    midpoints = np.column_stack([
        (lines[:, 0] + lines[:, 2]) / 2,
        (lines[:, 1] + lines[:, 3]) / 2,
    ])

    merged = np.ones(len(lines), dtype=bool)  # track which lines survive
    result = []

    for i in range(len(lines)):
        if not merged[i]:
            continue

        group_indices = [i]

        for j in range(i + 1, len(lines)):
            if not merged[j]:
                continue

            # Check angle similarity
            angle_diff = abs(angles[i] - angles[j])
            angle_diff = min(angle_diff, np.pi - angle_diff)
            if np.degrees(angle_diff) > angle_thresh:
                continue

            # Check distance: midpoint of j to line through i
            # Line through i: direction (dx[i], dy[i]), point midpoints[i]
            li = np.sqrt(dx[i] ** 2 + dy[i] ** 2)
            if li < 1e-8:
                continue
            # Perpendicular distance
            diff = midpoints[j] - midpoints[i]
            perp_dist = abs(diff[0] * dy[i] - diff[1] * dx[i]) / li

            if perp_dist > dist_thresh:
                continue

            group_indices.append(j)
            merged[j] = False

        # Merge group: take endpoints that maximize length
        pts = []
        for idx in group_indices:
            pts.append(lines[idx, :2])
            pts.append(lines[idx, 2:])
        pts = np.array(pts)

        # Find the two most distant points
        best_dist = 0
        best_p1, best_p2 = pts[0], pts[1]
        for a in range(len(pts)):
            for b in range(a + 1, len(pts)):
                d = np.sum((pts[a] - pts[b]) ** 2)
                if d > best_dist:
                    best_dist = d
                    best_p1, best_p2 = pts[a], pts[b]

        result.append([best_p1[0], best_p1[1], best_p2[0], best_p2[1]])

    return np.array(result, dtype=np.float64) if result else np.zeros((0, 4), dtype=np.float64)
