"""Tests for auto-generating Starting Mesh from SHARP probe frames."""

import numpy as np
import pytest

from mesh_from_images.probe_mesh import (
    select_probe_frames,
    _filter_splat,
    _transform_to_world,
)


class FakePose:
    def __init__(self, R, t):
        self.R = np.array(R, dtype=np.float64)
        self.t = np.array(t, dtype=np.float64).reshape(3, 1)


def _make_splat(n=1000, z_range=(1.0, 5.0), opacity_range=(0.0, 3.0)):
    """Create a synthetic SHARP splat with controlled depth and opacity."""
    xyz = np.column_stack([
        np.random.uniform(-1, 1, n),
        np.random.uniform(-1, 1, n),
        np.random.uniform(z_range[0], z_range[1], n),
    ]).astype(np.float32)

    return {
        "xyz": xyz,
        "opacity": np.random.uniform(opacity_range[0], opacity_range[1], n).astype(np.float32),
        "scale": np.zeros((n, 3), dtype=np.float32),
        "rotation": np.tile([1, 0, 0, 0], (n, 1)).astype(np.float32),
        "sh_dc": np.ones((n, 3), dtype=np.float32) * 0.5,
        "sh_rest": np.zeros((n, 45), dtype=np.float32),
    }


class TestSelectProbeFrames:
    def test_returns_requested_count(self):
        poses = {i: FakePose(np.eye(3), [i * 0.5, 0, 0]) for i in range(10)}
        probes = select_probe_frames(poses, n_probes=3)
        assert len(probes) == 3

    def test_returns_all_if_fewer_than_requested(self):
        poses = {0: FakePose(np.eye(3), [0, 0, 0]),
                 1: FakePose(np.eye(3), [1, 0, 0])}
        probes = select_probe_frames(poses, n_probes=5)
        assert len(probes) == 2

    def test_selects_diverse_directions(self):
        """Frames looking in different directions should be preferred."""
        R_forward = np.eye(3)
        R_right = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], dtype=np.float64)
        R_back = np.diag([-1, 1, -1]).astype(np.float64)

        poses = {
            0: FakePose(R_forward, [0, 0, 0]),
            1: FakePose(R_forward, [0.1, 0, 0]),  # same direction as 0
            2: FakePose(R_right, [0, 0, 0]),       # 90 deg from 0
            3: FakePose(R_back, [0, 0, 0]),        # 180 deg from 0
        }
        probes = select_probe_frames(poses, n_probes=3)
        # Should pick diverse frames: 0 (or 1), 2, 3
        assert 2 in probes  # right-looking
        assert 3 in probes  # backward-looking


class TestFilterSplat:
    def test_opacity_filter(self):
        splat = _make_splat(n=1000, opacity_range=(0.0, 3.0))
        xyz = _filter_splat(splat, min_opacity=0.8, depth_percentile=100.0)
        # Only high-opacity points should survive
        assert len(xyz) < 1000

    def test_depth_filter(self):
        splat = _make_splat(n=1000, z_range=(1.0, 100.0))
        # Set all opacity high so only depth filter matters
        splat["opacity"] = np.ones(1000, dtype=np.float32) * 5.0
        xyz = _filter_splat(splat, min_opacity=0.0, depth_percentile=50.0)
        # Should clip at ~50th percentile depth
        assert xyz[:, 2].max() < 60.0

    def test_max_samples(self):
        splat = _make_splat(n=5000, opacity_range=(2.0, 3.0))
        xyz = _filter_splat(splat, min_opacity=0.0, depth_percentile=100.0, n_max=500)
        assert len(xyz) <= 500

    def test_returns_float64(self):
        splat = _make_splat(n=100)
        xyz = _filter_splat(splat, min_opacity=0.0)
        assert xyz.dtype == np.float64


class TestTransformToWorld:
    def test_identity_pose(self):
        xyz_cam = np.array([[1, 2, 3]], dtype=np.float64)
        pose = FakePose(np.eye(3), [0, 0, 0])
        xyz_world = _transform_to_world(xyz_cam, pose, scale=1.0)
        np.testing.assert_allclose(xyz_world, [[1, 2, 3]], atol=1e-10)

    def test_scale_applied(self):
        xyz_cam = np.array([[1, 0, 0]], dtype=np.float64)
        pose = FakePose(np.eye(3), [0, 0, 0])
        xyz_world = _transform_to_world(xyz_cam, pose, scale=2.0)
        np.testing.assert_allclose(xyz_world, [[2, 0, 0]], atol=1e-10)

    def test_translation(self):
        xyz_cam = np.array([[0, 0, 0]], dtype=np.float64)
        # World-to-camera: X_cam = R @ X_world + t
        # Camera at world position [5, 0, 0]: t = -R @ [5,0,0] = [-5,0,0]
        pose = FakePose(np.eye(3), [-5, 0, 0])
        xyz_world = _transform_to_world(xyz_cam, pose, scale=1.0)
        # Origin in camera frame -> should map to camera center = [5, 0, 0]
        np.testing.assert_allclose(xyz_world, [[5, 0, 0]], atol=1e-10)
