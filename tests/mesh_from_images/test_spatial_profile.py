"""Tests for SHARP spatial profiling."""

import numpy as np
import pytest

from mesh_from_images.spatial_profile import (
    SpatialProfile,
    compute_spatial_profile,
    _convex_hull_2d,
    _polygon_area,
)


class FakePose:
    def __init__(self, R, t):
        self.R = np.array(R, dtype=np.float64)
        self.t = np.array(t, dtype=np.float64).reshape(3, 1)


def _make_splat(n=1000, z_range=(1.0, 5.0), opacity=2.0):
    """Create a synthetic SHARP splat."""
    xyz = np.column_stack([
        np.random.uniform(-1, 1, n),
        np.random.uniform(-1, 1, n),
        np.random.uniform(z_range[0], z_range[1], n),
    ]).astype(np.float32)
    return {
        "xyz": xyz,
        "opacity": np.full(n, opacity, dtype=np.float32),
        "scale": np.tile([0.0, 0.0, -3.0], (n, 1)).astype(np.float32),
        "rotation": np.tile([1, 0, 0, 0], (n, 1)).astype(np.float32),
        "sh_dc": np.ones((n, 3), dtype=np.float32) * 0.5,
        "sh_rest": np.zeros((n, 45), dtype=np.float32),
    }


class TestConvexHull2D:
    def test_triangle(self):
        pts = np.array([[0, 0], [1, 0], [0.5, 1]], dtype=np.float64)
        hull = _convex_hull_2d(pts)
        assert len(hull) == 3

    def test_square_with_interior(self):
        pts = np.array([
            [0, 0], [1, 0], [1, 1], [0, 1],  # corners
            [0.5, 0.5],  # interior point
        ], dtype=np.float64)
        hull = _convex_hull_2d(pts)
        assert len(hull) == 4  # interior point excluded

    def test_collinear(self):
        pts = np.array([[0, 0], [1, 0]], dtype=np.float64)
        hull = _convex_hull_2d(pts)
        assert len(hull) == 2


class TestPolygonArea:
    def test_unit_square(self):
        verts = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float64)
        assert _polygon_area(verts) == pytest.approx(1.0, abs=0.01)

    def test_triangle(self):
        verts = np.array([[0, 0], [2, 0], [0, 2]], dtype=np.float64)
        assert _polygon_area(verts) == pytest.approx(2.0, abs=0.01)

    def test_empty(self):
        assert _polygon_area(np.zeros((0, 2))) == 0.0


class TestSpatialProfile:
    def test_basic_profile(self):
        np.random.seed(42)
        splat = _make_splat(n=500, z_range=(1.0, 5.0), opacity=2.0)
        pose = FakePose(np.eye(3), [0, 0, 0])

        profile = compute_spatial_profile(
            splat, pose, scale=1.0,
            frame_idx=0, frame_name="test_frame",
        )

        assert profile.frame_idx == 0
        assert profile.n_total == 500
        assert profile.depth_min > 0
        assert profile.depth_median > 0
        assert profile.depth_p85 > profile.depth_median
        assert profile.high_opacity_fraction > 0.5  # opacity=2.0 -> sigmoid > 0.5

    def test_camera_position_from_pose(self):
        # Camera at world position [5, 0, 0]
        pose = FakePose(np.eye(3), [-5, 0, 0])
        splat = _make_splat(n=100)
        profile = compute_spatial_profile(splat, pose, scale=1.0, frame_idx=0)
        np.testing.assert_allclose(profile.camera_position, [5, 0, 0], atol=1e-10)

    def test_scale_affects_world_depth(self):
        splat = _make_splat(n=200, z_range=(2.0, 4.0))
        pose = FakePose(np.eye(3), [0, 0, 0])

        p1 = compute_spatial_profile(splat, pose, scale=1.0, frame_idx=0)
        p2 = compute_spatial_profile(splat, pose, scale=3.0, frame_idx=0)

        assert p2.world_depth_median == pytest.approx(p1.world_depth_median * 3.0, rel=0.01)

    def test_low_opacity_reduces_boldness(self):
        splat_bold = _make_splat(n=200, opacity=3.0)
        splat_weak = _make_splat(n=200, opacity=-1.0)
        pose = FakePose(np.eye(3), [0, 0, 0])

        p_bold = compute_spatial_profile(splat_bold, pose, scale=1.0, frame_idx=0)
        p_weak = compute_spatial_profile(splat_weak, pose, scale=1.0, frame_idx=1)

        assert p_bold.total_weight > p_weak.total_weight
        assert p_bold.mean_opacity > p_weak.mean_opacity

    def test_footprint_has_area(self):
        np.random.seed(42)
        splat = _make_splat(n=500, opacity=2.0)
        pose = FakePose(np.eye(3), [0, 0, 0])
        profile = compute_spatial_profile(splat, pose, scale=1.0, frame_idx=0)
        assert profile.footprint_area > 0
        assert len(profile.footprint_vertices) >= 3

    def test_to_dict_roundtrip(self):
        np.random.seed(42)
        splat = _make_splat(n=100)
        pose = FakePose(np.eye(3), [0, 0, 0])
        profile = compute_spatial_profile(splat, pose, scale=1.0, frame_idx=0)
        d = profile.to_dict()
        assert d["frame_idx"] == 0
        assert "footprint_area" in d
        assert "total_weight" in d
        assert "mean_opacity" in d

    def test_fov_computed(self):
        np.random.seed(42)
        splat = _make_splat(n=500, z_range=(1.0, 5.0))
        pose = FakePose(np.eye(3), [0, 0, 0])
        profile = compute_spatial_profile(splat, pose, scale=1.0, frame_idx=0)
        assert profile.fov_horizontal_deg > 0
        assert profile.fov_vertical_deg > 0
