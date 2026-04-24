"""Tests for pairwise splat alignment via ICP."""

import numpy as np
import pytest

from mesh_from_images.splat_alignment import (
    find_overlapping_pairs,
    icp_align,
    refine_splat_alignment,
    AlignmentResult,
)


def _make_cube_points(center, size=1.0, n=500):
    """Generate random points inside a cube."""
    pts = np.random.uniform(-size / 2, size / 2, (n, 3)) + center
    return pts.astype(np.float64)


def _make_splat(xyz):
    """Create a minimal splat dict from xyz positions."""
    n = len(xyz)
    return {
        "xyz": xyz.astype(np.float32),
        "scale": np.zeros((n, 3), dtype=np.float32),
        "rotation": np.tile([1, 0, 0, 0], (n, 1)).astype(np.float32),
        "sh_dc": np.ones((n, 3), dtype=np.float32) * 0.5,
        "sh_rest": np.zeros((n, 45), dtype=np.float32),
        "opacity": np.ones(n, dtype=np.float32),
    }


class TestFindOverlappingPairs:
    def test_no_overlap(self):
        """Two distant point clouds should not overlap."""
        centers = {
            0: _make_cube_points([0, 0, 0], n=200),
            1: _make_cube_points([100, 100, 100], n=200),
        }
        pairs = find_overlapping_pairs(centers, overlap_threshold=1.0)
        assert len(pairs) == 0

    def test_full_overlap(self):
        """Two identical point clouds should overlap."""
        pts = _make_cube_points([0, 0, 0], n=500)
        centers = {0: pts, 1: pts + 0.01}
        pairs = find_overlapping_pairs(centers, overlap_threshold=0.5)
        assert len(pairs) == 1
        assert set(pairs[0]) == {0, 1}

    def test_partial_overlap(self):
        """Two shifted cubes should have partial overlap."""
        centers = {
            0: _make_cube_points([0, 0, 0], size=2.0, n=500),
            1: _make_cube_points([1, 0, 0], size=2.0, n=500),
        }
        pairs = find_overlapping_pairs(centers, overlap_threshold=0.5)
        assert len(pairs) == 1

    def test_multiple_frames(self):
        """Chain of overlapping frames."""
        centers = {
            0: _make_cube_points([0, 0, 0], size=2.0, n=300),
            1: _make_cube_points([1, 0, 0], size=2.0, n=300),
            2: _make_cube_points([2, 0, 0], size=2.0, n=300),
            3: _make_cube_points([10, 0, 0], size=2.0, n=300),  # isolated
        }
        pairs = find_overlapping_pairs(centers, overlap_threshold=0.5)
        # 0-1 and 1-2 should overlap, 3 is isolated
        pair_set = {frozenset(p) for p in pairs}
        assert frozenset({0, 1}) in pair_set
        assert frozenset({1, 2}) in pair_set
        assert frozenset({0, 3}) not in pair_set

    def test_empty_input(self):
        pairs = find_overlapping_pairs({})
        assert pairs == []


class TestICPAlign:
    def test_identity(self):
        """Same points should produce identity transform."""
        pts = _make_cube_points([0, 0, 0], n=500)
        result = icp_align(pts, pts, max_iterations=10, estimate_scale=False)
        np.testing.assert_allclose(result.R_correction, np.eye(3), atol=0.01)
        np.testing.assert_allclose(result.t_correction, [0, 0, 0], atol=0.01)
        assert result.mean_error_after < 0.01

    def test_pure_translation(self):
        """ICP should recover a pure translation."""
        np.random.seed(42)
        pts = _make_cube_points([0, 0, 0], size=2.0, n=1000)
        shift = np.array([0.3, -0.2, 0.1])
        result = icp_align(pts + shift, pts, max_iterations=50,
                          max_correspondence_dist=1.0, estimate_scale=False)
        assert result.converged or result.mean_error_after < 0.15
        # The correction should approximately undo the shift
        corrected = (result.R_correction @ (pts + shift).T).T + result.t_correction
        error = np.mean(np.linalg.norm(corrected - pts, axis=1))
        assert error < 0.2

    def test_small_rotation(self):
        """ICP should recover a small rotation."""
        pts = _make_cube_points([0, 0, 0], size=2.0, n=1000)
        # Small rotation around Z (5 degrees)
        angle = np.radians(5)
        R = np.array([
            [np.cos(angle), -np.sin(angle), 0],
            [np.sin(angle),  np.cos(angle), 0],
            [0, 0, 1],
        ])
        rotated = (R @ pts.T).T
        result = icp_align(rotated, pts, max_iterations=50,
                          max_correspondence_dist=1.0, estimate_scale=False)
        corrected = (result.R_correction @ rotated.T).T + result.t_correction
        error = np.mean(np.linalg.norm(corrected - pts, axis=1))
        assert error < 0.1

    def test_scale_estimation(self):
        """ICP with scale should recover uniform scale difference."""
        pts = _make_cube_points([0, 0, 0], size=2.0, n=1000)
        scaled = pts * 1.1  # 10% larger
        result = icp_align(scaled, pts, max_iterations=50,
                          max_correspondence_dist=1.0, estimate_scale=True)
        # Scale correction should be close to 1/1.1 ~= 0.909
        assert 0.85 < result.scale_correction < 0.98

    def test_too_few_points(self):
        """Should handle degenerate input gracefully."""
        result = icp_align(np.zeros((3, 3)), np.zeros((3, 3)))
        assert not result.converged
        assert result.n_correspondences == 0

    def test_improvement_positive(self):
        """Result should show positive improvement for misaligned input."""
        pts = _make_cube_points([0, 0, 0], size=2.0, n=500)
        shifted = pts + [0.2, 0.1, -0.1]
        result = icp_align(shifted, pts, max_iterations=30,
                          max_correspondence_dist=1.0, estimate_scale=False)
        assert result.improvement > 0


class TestRefineSplatAlignment:
    def test_overlapping_splats_get_corrections(self):
        """Overlapping splats should produce non-identity corrections."""
        pts_base = _make_cube_points([0, 0, 0], size=2.0, n=500)
        pts_shifted = pts_base + [0.15, -0.1, 0.05]

        world_splats = {
            0: _make_splat(pts_base),
            1: _make_splat(pts_shifted),
        }

        corrections = refine_splat_alignment(
            world_splats,
            overlap_threshold=1.0,
            icp_max_dist=0.5,
            icp_iterations=30,
        )

        assert 0 in corrections
        assert 1 in corrections
        # At least one frame should have a non-identity correction
        R0, t0, s0 = corrections[0]
        R1, t1, s1 = corrections[1]
        has_correction = (
            not np.allclose(t0, 0, atol=0.01) or
            not np.allclose(t1, 0, atol=0.01)
        )
        assert has_correction

    def test_isolated_splats_get_identity(self):
        """Non-overlapping splats should get identity corrections."""
        world_splats = {
            0: _make_splat(_make_cube_points([0, 0, 0], n=200)),
            1: _make_splat(_make_cube_points([100, 100, 100], n=200)),
        }

        corrections = refine_splat_alignment(
            world_splats,
            overlap_threshold=0.5,
        )

        for idx in corrections:
            R, t, s = corrections[idx]
            np.testing.assert_allclose(R, np.eye(3))
            np.testing.assert_allclose(t, [0, 0, 0])
            assert abs(s - 1.0) < 1e-6

    def test_empty_input(self):
        corrections = refine_splat_alignment({})
        assert corrections == {}
