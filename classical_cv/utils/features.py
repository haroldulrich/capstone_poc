"""Feature detection, matching, and geometric estimation utilities."""

import cv2
import numpy as np
from typing import List, Optional, Tuple


def detect_and_describe(image: np.ndarray, method: str = "sift",
                        max_features: int = 5000) -> Tuple[List[cv2.KeyPoint], np.ndarray]:
    """Detect keypoints and compute descriptors.

    Args:
        image: Grayscale image.
        method: "sift" or "orb".
        max_features: Maximum number of features.

    Returns:
        (keypoints, descriptors)
    """
    if method == "sift":
        detector = cv2.SIFT_create(nfeatures=max_features)
    elif method == "orb":
        detector = cv2.ORB_create(nfeatures=max_features)
    else:
        raise ValueError(f"Unknown feature method: {method}")
    keypoints, descriptors = detector.detectAndCompute(image, None)
    return keypoints, descriptors


def match_features(desc1: np.ndarray, desc2: np.ndarray,
                   method: str = "sift",
                   ratio_threshold: float = 0.75) -> List[cv2.DMatch]:
    """Match descriptors using BFMatcher with Lowe's ratio test.

    Returns list of good matches.
    """
    if desc1 is None or desc2 is None:
        return []

    if method == "orb":
        norm = cv2.NORM_HAMMING
    else:
        norm = cv2.NORM_L2

    bf = cv2.BFMatcher(norm)
    raw_matches = bf.knnMatch(desc1, desc2, k=2)

    good = []
    for m_pair in raw_matches:
        if len(m_pair) == 2:
            m, n = m_pair
            if m.distance < ratio_threshold * n.distance:
                good.append(m)
    return good


def find_fundamental_matrix(pts1: np.ndarray, pts2: np.ndarray,
                            ransac_threshold: float = 1.0) -> Tuple[Optional[np.ndarray], np.ndarray]:
    """Estimate fundamental matrix from point correspondences.

    Args:
        pts1, pts2: Nx2 point arrays.
        ransac_threshold: RANSAC inlier threshold in pixels.

    Returns:
        (F, inlier_mask) or (None, empty_mask) if estimation fails.
    """
    if len(pts1) < 8:
        return None, np.array([])
    F, mask = cv2.findFundamentalMat(pts1, pts2, cv2.FM_RANSAC, ransac_threshold)
    if F is None:
        return None, np.array([])
    return F, mask.ravel().astype(bool)


def find_essential_matrix(pts1: np.ndarray, pts2: np.ndarray, K: np.ndarray,
                          ransac_threshold: float = 1.0) -> Tuple[Optional[np.ndarray], np.ndarray]:
    """Estimate essential matrix from point correspondences.

    Args:
        pts1, pts2: Nx2 point arrays.
        K: 3x3 intrinsic matrix.
        ransac_threshold: RANSAC threshold in pixels.

    Returns:
        (E, inlier_mask) or (None, empty_mask) if estimation fails.
    """
    if len(pts1) < 5:
        return None, np.array([])
    E, mask = cv2.findEssentialMat(pts1, pts2, K, method=cv2.RANSAC, threshold=ransac_threshold)
    if E is None:
        return None, np.array([])
    return E, mask.ravel().astype(bool)
