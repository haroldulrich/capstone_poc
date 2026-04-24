"""Point triangulation utilities."""

import cv2
import numpy as np
from typing import List, Tuple


def triangulate_points(P1: np.ndarray, P2: np.ndarray,
                       pts1: np.ndarray, pts2: np.ndarray) -> np.ndarray:
    """Triangulate points from two views using OpenCV.

    Args:
        P1, P2: 3x4 projection matrices.
        pts1, pts2: Nx2 point correspondences.

    Returns:
        Nx3 array of 3D points.
    """
    pts4d = cv2.triangulatePoints(P1, P2, pts1.T, pts2.T)
    pts3d = pts4d[:3] / pts4d[3:4]
    return pts3d.T


def triangulate_multiview(projections: List[np.ndarray],
                          observations: List[np.ndarray]) -> np.ndarray:
    """Triangulate a single 3D point from multiple views using DLT (SVD).

    Args:
        projections: List of 3x4 projection matrices.
        observations: List of (x, y) image coordinates, one per view.

    Returns:
        3D point as (3,) array.
    """
    n = len(projections)
    A = np.zeros((2 * n, 4))
    for i, (P, pt) in enumerate(zip(projections, observations)):
        x, y = pt[0], pt[1]
        A[2 * i] = x * P[2] - P[0]
        A[2 * i + 1] = y * P[2] - P[1]
    _, _, Vt = np.linalg.svd(A)
    X = Vt[-1]
    return X[:3] / X[3]


def filter_triangulated_points(points_3d: np.ndarray, P1: np.ndarray, P2: np.ndarray,
                               max_reproj_error: float = 2.0,
                               pts1: np.ndarray = None, pts2: np.ndarray = None) -> np.ndarray:
    """Filter triangulated points by cheirality and reprojection error.

    Returns boolean mask of valid points.
    """
    n = len(points_3d)
    mask = np.ones(n, dtype=bool)

    # Cheirality: points must be in front of both cameras
    pts_h = np.hstack([points_3d, np.ones((n, 1))])
    cam1 = (P1 @ pts_h.T).T
    cam2 = (P2 @ pts_h.T).T
    mask &= (cam1[:, 2] > 0) & (cam2[:, 2] > 0)

    # Reprojection error
    if pts1 is not None and pts2 is not None:
        proj1 = cam1[:, :2] / cam1[:, 2:3]
        proj2 = cam2[:, :2] / cam2[:, 2:3]
        err1 = np.linalg.norm(proj1 - pts1, axis=1)
        err2 = np.linalg.norm(proj2 - pts2, axis=1)
        mask &= (err1 < max_reproj_error) & (err2 < max_reproj_error)

    return mask
