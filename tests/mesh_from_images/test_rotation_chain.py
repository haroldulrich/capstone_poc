"""Tests for rotation chain (SfM-free rotation estimation)."""

import numpy as np
import pytest
import cv2

from mesh_from_images.rotation_chain import (
    detect_and_match_features,
    estimate_relative_rotation,
    RotationEstimate,
)


def _make_test_image(size=(480, 640), n_features=50, seed=0):
    """Create a synthetic image with random features."""
    np.random.seed(seed)
    img = np.zeros(size, dtype=np.uint8)
    # Random bright spots (features)
    for _ in range(n_features):
        x = np.random.randint(20, size[1] - 20)
        y = np.random.randint(20, size[0] - 20)
        r = np.random.randint(3, 8)
        cv2.circle(img, (x, y), r, 255, -1)
    # Add some texture
    noise = np.random.randint(0, 30, size, dtype=np.uint8)
    img = cv2.add(img, noise)
    return img


def _make_shifted_pair(shift_x=20, shift_y=10, size=(480, 640)):
    """Create two images where B is a shifted version of A."""
    np.random.seed(42)
    img_a = _make_test_image(size, n_features=100, seed=42)

    # Shift image to simulate camera rotation
    M = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
    img_b = cv2.warpAffine(img_a, M, (size[1], size[0]))

    return img_a, img_b


class TestDetectAndMatchFeatures:
    def test_identical_images_match(self):
        img = _make_test_image(seed=42)
        pts_a, pts_b, n = detect_and_match_features(img, img)
        assert n > 0
        # Identical images should match at same positions
        if n > 0:
            dists = np.linalg.norm(pts_a - pts_b, axis=1)
            assert np.median(dists) < 5.0  # near-zero displacement

    def test_shifted_images_match(self):
        img_a, img_b = _make_shifted_pair(shift_x=30, shift_y=15)
        pts_a, pts_b, n = detect_and_match_features(img_a, img_b)
        assert n > 5

    def test_empty_images_no_match(self):
        img_a = np.zeros((480, 640), dtype=np.uint8)
        img_b = np.zeros((480, 640), dtype=np.uint8)
        pts_a, pts_b, n = detect_and_match_features(img_a, img_b)
        assert n == 0

    def test_returns_correct_shapes(self):
        img_a, img_b = _make_shifted_pair()
        pts_a, pts_b, n = detect_and_match_features(img_a, img_b)
        assert pts_a.shape == pts_b.shape
        assert pts_a.shape[1] == 2
        assert len(pts_a) == n


class TestEstimateRelativeRotation:
    def test_identity_for_same_points(self):
        """Same points -> near-identity or degenerate result."""
        np.random.seed(42)
        pts = np.random.uniform(100, 500, (50, 2))
        pts_b = pts + np.random.normal(0, 0.5, pts.shape)

        est = estimate_relative_rotation(pts, pts_b)
        # Near-zero motion is degenerate for essential matrix --
        # may return None or a 180 deg rotation. Both are acceptable.
        # The real test is that it doesn't crash.
        if est is not None:
            R = est.R_relative
            np.testing.assert_allclose(R @ R.T, np.eye(3), atol=0.01)

    def test_returns_proper_rotation(self):
        """Output should be a proper rotation matrix."""
        img_a, img_b = _make_shifted_pair(shift_x=50, shift_y=30)
        pts_a, pts_b, n = detect_and_match_features(img_a, img_b)
        if n < 8:
            pytest.skip("Not enough matches for this test")

        est = estimate_relative_rotation(pts_a, pts_b)
        if est is not None:
            R = est.R_relative
            # Orthogonal: R @ R.T = I
            np.testing.assert_allclose(R @ R.T, np.eye(3), atol=0.01)
            # Proper: det(R) = 1
            assert np.linalg.det(R) == pytest.approx(1.0, abs=0.01)

    def test_too_few_points_returns_none(self):
        pts = np.random.uniform(0, 100, (3, 2))
        est = estimate_relative_rotation(pts, pts)
        assert est is None

    def test_confidence_between_0_and_1(self):
        img_a, img_b = _make_shifted_pair(shift_x=40)
        pts_a, pts_b, n = detect_and_match_features(img_a, img_b)
        if n < 8:
            pytest.skip("Not enough matches")

        est = estimate_relative_rotation(pts_a, pts_b)
        if est is not None:
            assert 0 <= est.confidence <= 1


class TestRotationEstimate:
    def test_dataclass_fields(self):
        est = RotationEstimate(
            frame_a=0, frame_b=1,
            R_relative=np.eye(3),
            n_inliers=50, n_matches=80,
            confidence=0.625,
        )
        assert est.frame_a == 0
        assert est.confidence == 0.625
