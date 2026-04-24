"""Tests for angular stitching (stationary capture assembly)."""

import numpy as np
import pytest

from mesh_from_images.angular_stitching import (
    CaptureMode,
    AngularFrame,
    detect_capture_mode,
    compute_angular_frames,
    find_angular_overlaps,
    _angular_overlap,
    _total_angular_coverage,
)


class FakePose:
    def __init__(self, R, t):
        self.R = np.array(R, dtype=np.float64)
        self.t = np.array(t, dtype=np.float64).reshape(3, 1)


class FakeProfile:
    def __init__(self, camera_position, world_depth_median=5.0):
        self.camera_position = list(camera_position)
        self.world_depth_median = world_depth_median


def _rotation_around_y(angle_deg):
    """Create a rotation matrix around Y axis."""
    a = np.radians(angle_deg)
    return np.array([
        [np.cos(a), 0, np.sin(a)],
        [0, 1, 0],
        [-np.sin(a), 0, np.cos(a)],
    ], dtype=np.float64)


def _make_splat(n=500, z_range=(1.0, 5.0)):
    xyz = np.column_stack([
        np.random.uniform(-1, 1, n),
        np.random.uniform(-1, 1, n),
        np.random.uniform(z_range[0], z_range[1], n),
    ]).astype(np.float32)
    return {
        "xyz": xyz,
        "opacity": np.ones(n, dtype=np.float32) * 2.0,
        "scale": np.zeros((n, 3), dtype=np.float32),
        "rotation": np.tile([1, 0, 0, 0], (n, 1)).astype(np.float32),
        "sh_dc": np.ones((n, 3), dtype=np.float32) * 0.5,
        "sh_rest": np.zeros((n, 45), dtype=np.float32),
    }


class TestDetectCaptureMode:
    def test_stationary_capture(self):
        """All cameras at the same position -> stationary."""
        profiles = {
            i: FakeProfile([0.01 * i, 0, 0], world_depth_median=5.0)
            for i in range(10)
        }
        mode = detect_capture_mode(profiles)
        assert mode.mode == "stationary"
        assert mode.confidence > 0.5

    def test_walking_capture(self):
        """Cameras spread across a room -> walking."""
        profiles = {
            i: FakeProfile([i * 0.5, 0, 0], world_depth_median=3.0)
            for i in range(10)
        }
        mode = detect_capture_mode(profiles)
        assert mode.mode == "walking"

    def test_empty(self):
        mode = detect_capture_mode({})
        assert mode.mode == "unknown"


class TestComputeAngularFrames:
    def test_frames_sorted_by_azimuth(self):
        """Frames should be sorted by azimuth angle."""
        np.random.seed(42)
        poses = {}
        splats = {}
        scales = {}

        # 4 cameras rotated 0 deg, 90 deg, 180 deg, 270 deg around Y axis
        for i, angle in enumerate([0, 90, 180, 270]):
            R = _rotation_around_y(angle)
            poses[i] = FakePose(R, [0, 0, 0])
            splats[i] = _make_splat(n=200)
            scales[i] = 1.0

        frames = compute_angular_frames(splats, poses, scales, vertical_axis=1)
        assert len(frames) == 4

        # Should be sorted by azimuth
        azimuths = [f.azimuth_deg for f in frames]
        assert azimuths == sorted(azimuths)

    def test_fov_positive(self):
        np.random.seed(42)
        poses = {0: FakePose(np.eye(3), [0, 0, 0])}
        splats = {0: _make_splat(n=500)}
        scales = {0: 1.0}

        frames = compute_angular_frames(splats, poses, scales)
        assert frames[0].fov_h_deg > 0
        assert frames[0].fov_v_deg > 0


class TestAngularOverlap:
    def test_full_overlap(self):
        assert _angular_overlap(0, 30, 0, 30) == pytest.approx(30.0)

    def test_partial_overlap(self):
        assert _angular_overlap(0, 30, 20, 50) == pytest.approx(10.0)

    def test_no_overlap(self):
        assert _angular_overlap(0, 30, 40, 70) == pytest.approx(0.0)

    def test_containment(self):
        assert _angular_overlap(0, 50, 10, 30) == pytest.approx(20.0)


class TestFindAngularOverlaps:
    def test_adjacent_cones_overlap(self):
        frames = [
            AngularFrame(0, 0.0, 0.0, 30.0, 30.0, (-15, 15), 1.0, 100),
            AngularFrame(1, 25.0, 0.0, 30.0, 30.0, (10, 40), 1.0, 100),
        ]
        overlaps = find_angular_overlaps(frames)
        assert len(overlaps) == 1
        assert overlaps[0][2] == pytest.approx(5.0)

    def test_no_overlap_between_distant_cones(self):
        frames = [
            AngularFrame(0, 0.0, 0.0, 30.0, 30.0, (-15, 15), 1.0, 100),
            AngularFrame(1, 90.0, 0.0, 30.0, 30.0, (75, 105), 1.0, 100),
        ]
        overlaps = find_angular_overlaps(frames)
        assert len(overlaps) == 0

    def test_multiple_overlaps(self):
        frames = [
            AngularFrame(0, 0.0, 0.0, 30.0, 30.0, (-15, 15), 1.0, 100),
            AngularFrame(1, 10.0, 0.0, 30.0, 30.0, (-5, 25), 1.0, 100),
            AngularFrame(2, 20.0, 0.0, 30.0, 30.0, (5, 35), 1.0, 100),
        ]
        overlaps = find_angular_overlaps(frames)
        # 0-1, 0-2, 1-2 all overlap
        assert len(overlaps) == 3


class TestTotalAngularCoverage:
    def test_non_overlapping(self):
        ranges = [(0, 30), (40, 70), (80, 110)]
        assert _total_angular_coverage(ranges) == pytest.approx(90.0)

    def test_overlapping(self):
        ranges = [(0, 30), (20, 50)]
        assert _total_angular_coverage(ranges) == pytest.approx(50.0)

    def test_full_circle(self):
        ranges = [(-180, 180)]
        assert _total_angular_coverage(ranges) == pytest.approx(360.0)

    def test_empty(self):
        assert _total_angular_coverage([]) == 0.0

    def test_single(self):
        assert _total_angular_coverage([(10, 40)]) == pytest.approx(30.0)
