"""Tests for inter-splat scale consensus."""

import numpy as np
import pytest

from mesh_from_images.scale_consensus import (
    PairwiseScale,
    compute_global_scales,
    estimate_pairwise_scale,
    find_overlapping_frame_pairs,
)


class FakePose:
    """Minimal CameraPose mock for testing."""
    def __init__(self, R, t):
        self.R = np.array(R, dtype=np.float64)
        self.t = np.array(t, dtype=np.float64).reshape(3, 1)


class FakeIntrinsics:
    """Minimal CameraIntrinsics mock for testing."""
    def __init__(self, fx=500, fy=500, cx=320, cy=240, width=640, height=480):
        self.fx = fx
        self.fy = fy
        self.cx = cx
        self.cy = cy
        self.width = width
        self.height = height

    @property
    def K(self):
        return np.array([
            [self.fx, 0, self.cx],
            [0, self.fy, self.cy],
            [0, 0, 1],
        ], dtype=np.float64)


def _make_wall_splat(z_depth=3.0, scale=1.0, n=1000):
    """Create a synthetic SHARP splat representing a flat wall at given depth.

    Points form a grid on a wall at z=z_depth in camera frame.
    Scale multiplies the depth to simulate different SHARP scale factors.
    """
    # Grid of points on a wall at depth z
    xs = np.linspace(-1, 1, int(np.sqrt(n)))
    ys = np.linspace(-1, 1, int(np.sqrt(n)))
    xx, yy = np.meshgrid(xs, ys)
    xyz = np.column_stack([
        xx.ravel(),
        yy.ravel(),
        np.full(xx.size, z_depth / scale),  # SHARP depth is z_depth / scale
    ]).astype(np.float32)

    n_pts = len(xyz)
    return {
        "xyz": xyz,
        "scale": np.zeros((n_pts, 3), dtype=np.float32),
        "rotation": np.tile([1, 0, 0, 0], (n_pts, 1)).astype(np.float32),
        "sh_dc": np.ones((n_pts, 3), dtype=np.float32) * 0.5,  # gray
        "sh_rest": np.zeros((n_pts, 45), dtype=np.float32),
        "opacity": np.ones(n_pts, dtype=np.float32) * 2.0,  # high opacity
    }


class TestFindOverlappingPairs:
    def test_parallel_cameras_overlap(self):
        """Two cameras looking in the same direction should overlap."""
        poses = {
            0: FakePose(np.eye(3), [0, 0, 0]),
            1: FakePose(np.eye(3), [0.5, 0, 0]),  # shifted right, same direction
        }
        pairs = find_overlapping_frame_pairs(poses)
        assert len(pairs) == 1
        assert set(pairs[0]) == {0, 1}

    def test_opposite_cameras_no_overlap(self):
        """Two cameras looking in opposite directions should not overlap."""
        R_forward = np.eye(3)
        R_backward = np.diag([1, -1, -1]).astype(np.float64)  # 180 deg rotation around X
        poses = {
            0: FakePose(R_forward, [0, 0, 0]),
            1: FakePose(R_backward, [0, 0, 0]),
        }
        pairs = find_overlapping_frame_pairs(poses, max_angle_deg=45)
        assert len(pairs) == 0

    def test_perpendicular_cameras(self):
        """90 deg angle should be filtered at 75 deg threshold."""
        R_forward = np.eye(3)
        # 90 deg rotation around Y
        R_right = np.array([
            [0, 0, 1],
            [0, 1, 0],
            [-1, 0, 0],
        ], dtype=np.float64)
        poses = {
            0: FakePose(R_forward, [0, 0, 0]),
            1: FakePose(R_right, [0, 0, 0]),
        }
        pairs = find_overlapping_frame_pairs(poses, max_angle_deg=75)
        assert len(pairs) == 0

    def test_empty_poses(self):
        pairs = find_overlapping_frame_pairs({})
        assert pairs == []


class TestComputeGlobalScales:
    def test_chain_of_three(self):
        """A->B at 2x, B->C at 0.5x -> C should equal A."""
        pairwise = [
            PairwiseScale(0, 1, scale_ratio=2.0, n_correspondences=100,
                         median_pixel_dist=5.0, depth_iqr=0.1),
            PairwiseScale(1, 2, scale_ratio=0.5, n_correspondences=100,
                         median_pixel_dist=5.0, depth_iqr=0.1),
        ]
        scales = compute_global_scales(pairwise, [0, 1, 2], anchor_idx=0,
                                       initial_scales={0: 1.0})
        assert scales[0] == pytest.approx(1.0)
        assert scales[1] == pytest.approx(2.0)
        assert scales[2] == pytest.approx(1.0)  # 2.0 * 0.5

    def test_anchor_preserves_scale(self):
        """Anchor frame should keep its initial scale."""
        pairwise = [
            PairwiseScale(0, 1, scale_ratio=1.5, n_correspondences=50,
                         median_pixel_dist=5.0, depth_iqr=0.1),
        ]
        scales = compute_global_scales(pairwise, [0, 1], anchor_idx=0,
                                       initial_scales={0: 3.0, 1: 1.0})
        assert scales[0] == pytest.approx(3.0)
        assert scales[1] == pytest.approx(4.5)  # 3.0 * 1.5

    def test_disconnected_frames_keep_initial(self):
        """Frames not connected to anchor keep their initial scale."""
        pairwise = [
            PairwiseScale(0, 1, scale_ratio=2.0, n_correspondences=50,
                         median_pixel_dist=5.0, depth_iqr=0.1),
        ]
        scales = compute_global_scales(pairwise, [0, 1, 2], anchor_idx=0,
                                       initial_scales={0: 1.0, 1: 1.0, 2: 0.5})
        assert scales[2] == pytest.approx(0.5)  # disconnected, keeps initial

    def test_empty_pairwise(self):
        scales = compute_global_scales([], [0, 1, 2],
                                       initial_scales={0: 1.0, 1: 2.0, 2: 3.0})
        assert scales[0] == pytest.approx(1.0)
        assert scales[1] == pytest.approx(2.0)
        assert scales[2] == pytest.approx(3.0)

    def test_bidirectional_consistency(self):
        """A->B at 2x should give same result as B->A at 0.5x."""
        pairwise_ab = [PairwiseScale(0, 1, 2.0, 100, 5.0, 0.1)]
        pairwise_ba = [PairwiseScale(1, 0, 0.5, 100, 5.0, 0.1)]

        scales_ab = compute_global_scales(pairwise_ab, [0, 1], anchor_idx=0,
                                          initial_scales={0: 1.0})
        scales_ba = compute_global_scales(pairwise_ba, [0, 1], anchor_idx=0,
                                          initial_scales={0: 1.0})

        assert scales_ab[1] == pytest.approx(scales_ba[1], abs=0.01)


class TestEstimatePairwiseScale:
    def test_same_scale_gives_ratio_one(self):
        """Two identical splats with same pose should give scale ratio ~= 1."""
        intrinsics = FakeIntrinsics()
        pose = FakePose(np.eye(3), [0, 0, 0])
        splat = _make_wall_splat(z_depth=3.0, scale=1.0, n=900)

        result = estimate_pairwise_scale(splat, splat, pose, pose, intrinsics)
        assert result is not None
        assert result.scale_ratio == pytest.approx(1.0, abs=0.1)

    def test_different_scale_detected(self):
        """Splat A at scale 1.0 vs splat B at scale 2.0 viewing same wall."""
        intrinsics = FakeIntrinsics()
        # Both cameras at same position, looking at wall at z=3
        pose = FakePose(np.eye(3), [0, 0, 0])

        splat_a = _make_wall_splat(z_depth=3.0, scale=1.0, n=900)
        splat_b = _make_wall_splat(z_depth=3.0, scale=2.0, n=900)
        # splat_b's xyz has z = 3.0/2.0 = 1.5 (SHARP thinks wall is closer)

        result = estimate_pairwise_scale(splat_a, splat_b, pose, pose, intrinsics)
        assert result is not None
        # ratio should be ~0.5 (B's depths are half of A's -> B's scale is 2x A's)
        assert result.scale_ratio == pytest.approx(0.5, abs=0.15)
        assert result.n_correspondences > 10

    def test_no_overlap_returns_none(self):
        """Non-overlapping views should return None."""
        intrinsics = FakeIntrinsics()
        pose_forward = FakePose(np.eye(3), [0, 0, 0])
        R_backward = np.diag([1, -1, -1]).astype(np.float64)
        pose_backward = FakePose(R_backward, [0, 0, 0])

        splat = _make_wall_splat(z_depth=3.0, n=900)
        result = estimate_pairwise_scale(splat, splat, pose_forward, pose_backward, intrinsics)
        assert result is None
