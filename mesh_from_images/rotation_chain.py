"""Rotation chain -- estimate per-frame camera rotations without SfM.

For stationary captures, SfM often fails because there's no translational
baseline. But the camera ROTATIONS can be recovered from sequential frame
matching alone -- each consecutive pair shares features, and the essential
matrix decomposition gives the relative rotation.

This module chains relative rotations to produce absolute rotations for
all frames, without needing SfM triangulation or point cloud registration.

Pipeline:
    1. For each consecutive frame pair (0->1, 1->2, ...):
       a. Detect + match features (ORB or SIFT)
       b. Compute essential matrix
       c. Decompose to relative rotation
    2. Chain: R_frame_n = R_rel_n @ R_rel_n-1 @ ... @ R_rel_1 @ R_frame_0
    3. Construct fake CameraPose objects (rotation only, translation=0)
    4. Return poses dict compatible with the pipeline

No SfM needed. No triangulation. No point cloud. Just feature matching
between consecutive frames -> rotation chain.
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass


@dataclass
class RotationEstimate:
    """Relative rotation between two frames."""
    frame_a: int
    frame_b: int
    R_relative: np.ndarray  # 3x3 rotation from A to B
    n_inliers: int
    n_matches: int
    confidence: float


def detect_and_match_features(
    img_a: np.ndarray,
    img_b: np.ndarray,
    max_features: int = 3000,
    ratio_threshold: float = 0.75,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Detect ORB features and match between two images.

    Args:
        img_a, img_b: Grayscale images.
        max_features: Max features to detect.
        ratio_threshold: Lowe's ratio test threshold.

    Returns:
        (pts_a, pts_b, n_matches): matched keypoint positions and count.
    """
    orb = cv2.ORB_create(nfeatures=max_features)

    kp_a, des_a = orb.detectAndCompute(img_a, None)
    kp_b, des_b = orb.detectAndCompute(img_b, None)

    if des_a is None or des_b is None or len(des_a) < 10 or len(des_b) < 10:
        return np.zeros((0, 2)), np.zeros((0, 2)), 0

    # BFMatcher with Hamming distance for ORB
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    matches = bf.knnMatch(des_a, des_b, k=2)

    # Lowe's ratio test
    good = []
    for m_pair in matches:
        if len(m_pair) == 2:
            m, n = m_pair
            if m.distance < ratio_threshold * n.distance:
                good.append(m)

    if len(good) < 8:
        return np.zeros((0, 2)), np.zeros((0, 2)), 0

    pts_a = np.array([kp_a[m.queryIdx].pt for m in good], dtype=np.float64)
    pts_b = np.array([kp_b[m.trainIdx].pt for m in good], dtype=np.float64)

    return pts_a, pts_b, len(good)


def estimate_relative_rotation(
    pts_a: np.ndarray,
    pts_b: np.ndarray,
    focal_length: float = 935.0,
    cx: float = 540.0,
    cy: float = 960.0,
) -> Optional[RotationEstimate]:
    """Estimate relative rotation from matched feature points.

    Uses the essential matrix decomposition. For stationary captures,
    the translation is near-zero, so only the rotation matters.

    Args:
        pts_a, pts_b: (N, 2) matched keypoint positions.
        focal_length: Camera focal length in pixels.
        cx, cy: Principal point.

    Returns:
        RotationEstimate or None if insufficient matches.
    """
    if len(pts_a) < 8:
        return None

    # Camera intrinsic matrix
    K = np.array([
        [focal_length, 0, cx],
        [0, focal_length, cy],
        [0, 0, 1],
    ], dtype=np.float64)

    # Essential matrix
    E, mask = cv2.findEssentialMat(pts_a, pts_b, K, method=cv2.RANSAC,
                                    prob=0.999, threshold=1.0)

    if E is None or mask is None:
        return None

    n_inliers = int(mask.sum())
    if n_inliers < 8:
        return None

    # Recover pose (R, t) from essential matrix
    _, R, t, pose_mask = cv2.recoverPose(E, pts_a, pts_b, K, mask=mask)

    if R is None:
        return None

    # Verify it's a proper rotation
    det = np.linalg.det(R)
    if abs(det - 1.0) > 0.01:
        return None

    confidence = n_inliers / max(len(pts_a), 1)

    return RotationEstimate(
        frame_a=-1,  # caller sets these
        frame_b=-1,
        R_relative=R,
        n_inliers=n_inliers,
        n_matches=len(pts_a),
        confidence=confidence,
    )


def build_rotation_chain(
    image_dir: str,
    focal_length: float = 935.0,
    cx: float = 540.0,
    cy: float = 960.0,
) -> Dict[int, object]:
    """Build a rotation chain from sequential frame matching.

    Loads images from a directory, matches consecutive pairs, chains
    relative rotations into absolute rotations, and returns fake
    CameraPose objects compatible with the pipeline.

    Args:
        image_dir: Directory with extracted frame images.
        focal_length: Camera focal length.
        cx, cy: Principal point.

    Returns:
        {frame_idx: CameraPose} with rotation only (translation=0).
    """
    from classical_cv.utils.camera import CameraPose

    img_path = Path(image_dir)
    img_files = sorted(
        list(img_path.glob("*.png"))
        + list(img_path.glob("*.jpg"))
        + list(img_path.glob("*.jpeg"))
    )

    if len(img_files) < 2:
        print(f"  Rotation chain: need at least 2 images, got {len(img_files)}")
        return {}

    print(f"  Rotation chain: {len(img_files)} frames")

    # Load all images as grayscale
    images = []
    for f in img_files:
        img = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
        if img is not None:
            images.append(img)
        else:
            images.append(None)

    # Estimate relative rotations between consecutive frames
    relative_rotations = []
    for i in range(len(images) - 1):
        if images[i] is None or images[i + 1] is None:
            relative_rotations.append(None)
            continue

        pts_a, pts_b, n_matches = detect_and_match_features(images[i], images[i + 1])

        if n_matches < 8:
            print(f"    Pair {i}->{i+1}: {n_matches} matches (insufficient)")
            relative_rotations.append(None)
            continue

        est = estimate_relative_rotation(pts_a, pts_b, focal_length, cx, cy)
        if est:
            est.frame_a = i
            est.frame_b = i + 1
            relative_rotations.append(est)
            print(f"    Pair {i}->{i+1}: {est.n_inliers}/{est.n_matches} inliers "
                  f"(conf={est.confidence:.2f})")
        else:
            print(f"    Pair {i}->{i+1}: essential matrix failed")
            relative_rotations.append(None)

    # Chain rotations: R_absolute[n] = R_rel[n-1] @ R_absolute[n-1]
    # Frame 0 gets identity rotation
    poses = {}
    R_current = np.eye(3, dtype=np.float64)
    t_zero = np.zeros((3, 1), dtype=np.float64)

    # Frame 0: identity
    poses[0] = CameraPose(R=R_current.copy(), t=t_zero.copy())
    n_chained = 1

    for i, est in enumerate(relative_rotations):
        if est is not None:
            R_current = est.R_relative @ R_current
            poses[i + 1] = CameraPose(R=R_current.copy(), t=t_zero.copy())
            n_chained += 1
        else:
            # Gap -- use last known rotation (assume camera didn't rotate much)
            poses[i + 1] = CameraPose(R=R_current.copy(), t=t_zero.copy())
            n_chained += 1

    print(f"  Rotation chain: {n_chained}/{len(img_files)} frames with rotations")

    # Count how many had actual rotation estimates vs gaps
    n_estimated = sum(1 for r in relative_rotations if r is not None)
    n_gaps = sum(1 for r in relative_rotations if r is None)
    print(f"  Estimated: {n_estimated}, Gaps (carried forward): {n_gaps}")

    return poses


def rotation_chain_to_sfm_json(
    poses: Dict[int, object],
    image_dir: str,
    output_path: str,
    focal_length: float = 935.0,
    cx: float = 540.0,
    cy: float = 960.0,
    width: int = 1080,
    height: int = 1920,
):
    """Save rotation-chain poses as sfm_cameras.json for pipeline compatibility.

    Args:
        poses: {frame_idx: CameraPose} from build_rotation_chain.
        image_dir: Image directory (for metadata).
        output_path: Path to write sfm_cameras.json.
    """
    import json

    img_path = Path(image_dir)
    img_files = sorted(
        list(img_path.glob("*.png"))
        + list(img_path.glob("*.jpg"))
    )

    cam_data = {
        "intrinsics": {
            "fx": focal_length, "fy": focal_length,
            "cx": cx, "cy": cy,
            "width": width, "height": height,
        },
        "poses": {
            str(k): poses[k].to_dict()
            for k in sorted(poses.keys())
        },
        "source": "rotation_chain",
        "n_frames": len(poses),
        "n_images": len(img_files),
    }

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(cam_data, f, indent=2)
    print(f"  Saved rotation chain poses -> {output_path}")
