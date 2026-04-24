"""Tests for SHARP depth analysis."""

import numpy as np
import pytest

from mesh_from_images.depth_analysis import (
    analyze_depth,
    find_common_walls,
    _find_peaks_1d,
    _find_constant_segments,
    _find_discontinuities,
)


def _make_wall_splat(wall_depth=5.0, n=5000, spread=0.2, opacity=2.0):
    """Synthetic splat: flat wall at given depth, covering the image."""
    # Points spread across image plane at a consistent depth
    xyz = np.column_stack([
        np.random.uniform(-2, 2, n),     # x spread
        np.random.uniform(-3, 3, n),     # y spread
        np.random.normal(wall_depth, spread, n),  # z clustered at wall_depth
    ]).astype(np.float32)
    xyz[:, 2] = np.clip(xyz[:, 2], 0.5, 50)
    return {
        "xyz": xyz,
        "opacity": np.full(n, opacity, dtype=np.float32),
        "scale": np.zeros((n, 3), dtype=np.float32),
        "rotation": np.tile([1, 0, 0, 0], (n, 1)).astype(np.float32),
        "sh_dc": np.ones((n, 3), dtype=np.float32) * 0.5,
        "sh_rest": np.zeros((n, 45), dtype=np.float32),
    }


def _make_two_wall_splat(depth_a=3.0, depth_b=6.0, n=5000):
    """Synthetic splat with two walls at different depths."""
    half = n // 2
    # Left half at depth_a, right half at depth_b
    xyz_a = np.column_stack([
        np.random.uniform(-2, 0, half),
        np.random.uniform(-3, 3, half),
        np.random.normal(depth_a, 0.15, half),
    ])
    xyz_b = np.column_stack([
        np.random.uniform(0, 2, half),
        np.random.uniform(-3, 3, half),
        np.random.normal(depth_b, 0.15, half),
    ])
    xyz = np.concatenate([xyz_a, xyz_b]).astype(np.float32)
    xyz[:, 2] = np.clip(xyz[:, 2], 0.5, 50)
    return {
        "xyz": xyz,
        "opacity": np.full(n, 2.0, dtype=np.float32),
        "scale": np.zeros((n, 3), dtype=np.float32),
        "rotation": np.tile([1, 0, 0, 0], (n, 1)).astype(np.float32),
        "sh_dc": np.ones((n, 3), dtype=np.float32) * 0.5,
        "sh_rest": np.zeros((n, 45), dtype=np.float32),
    }


class TestFindPeaks:
    def test_single_peak(self):
        signal = np.array([0, 0.1, 0.2, 0.8, 0.9, 0.3, 0.1, 0])
        peaks, proms = _find_peaks_1d(signal, min_prominence=0.1)
        assert len(peaks) == 1
        assert peaks[0] == 4  # index of 0.9

    def test_two_peaks(self):
        signal = np.array([0, 0.5, 0.1, 0.1, 0.8, 0.1, 0])
        peaks, proms = _find_peaks_1d(signal, min_prominence=0.1)
        assert len(peaks) == 2

    def test_no_peaks_flat(self):
        signal = np.ones(10) * 0.5
        peaks, _ = _find_peaks_1d(signal)
        assert len(peaks) == 0


class TestFindConstantSegments:
    def test_single_wall(self):
        profile = np.concatenate([
            np.full(50, 5.0),
            np.full(50, np.nan),
        ])
        segments = _find_constant_segments(profile, tolerance=0.1, min_length=10)
        assert len(segments) >= 1
        assert segments[0]["depth"] == pytest.approx(5.0, abs=0.1)

    def test_two_walls(self):
        profile = np.concatenate([
            np.full(40, 3.0),
            np.full(10, np.nan),
            np.full(40, 6.0),
        ])
        segments = _find_constant_segments(profile, tolerance=0.1, min_length=10)
        assert len(segments) == 2
        depths = sorted(s["depth"] for s in segments)
        assert depths[0] == pytest.approx(3.0, abs=0.1)
        assert depths[1] == pytest.approx(6.0, abs=0.1)


class TestFindDiscontinuities:
    def test_depth_jump(self):
        # Use a wider jump to survive the 5-sample smoothing kernel
        profile = np.concatenate([np.full(50, 3.0), np.full(50, 8.0)])
        disconts = _find_discontinuities(profile, min_jump=0.3)
        assert len(disconts) >= 1

    def test_smooth_no_discontinuity(self):
        profile = np.linspace(3.0, 3.5, 100)
        disconts = _find_discontinuities(profile, min_jump=0.3)
        assert len(disconts) == 0


class TestAnalyzeDepth:
    def test_single_wall_detects_peak(self):
        np.random.seed(42)
        splat = _make_wall_splat(wall_depth=5.0, n=5000)
        profile = analyze_depth(splat, frame_idx=0)

        assert profile.n_valid > 100
        assert profile.depth_median == pytest.approx(5.0, abs=0.5)
        # Should detect a peak near 5.0
        assert len(profile.depth_peaks) >= 1
        closest_peak = min(profile.depth_peaks, key=lambda p: abs(p - 5.0))
        assert closest_peak == pytest.approx(5.0, abs=0.5)

    def test_two_walls_detect_two_peaks(self):
        np.random.seed(42)
        splat = _make_two_wall_splat(depth_a=3.0, depth_b=7.0, n=8000)
        profile = analyze_depth(splat, frame_idx=0)

        assert len(profile.depth_peaks) >= 2

    def test_wall_segments_detected(self):
        np.random.seed(42)
        splat = _make_wall_splat(wall_depth=4.0, n=5000, spread=0.1)
        profile = analyze_depth(splat, frame_idx=0)

        # Should find at least one constant-depth wall segment
        assert len(profile.wall_segments) >= 1

    def test_to_dict(self):
        np.random.seed(42)
        splat = _make_wall_splat(n=1000)
        profile = analyze_depth(splat, frame_idx=0, frame_name="test")
        d = profile.to_dict()
        assert d["frame_idx"] == 0
        assert "depth_peaks" in d
        assert "wall_segments" in d


class TestFindCommonWalls:
    def test_shared_wall_across_frames(self):
        np.random.seed(42)
        splats = {
            0: _make_wall_splat(wall_depth=4.0, n=3000),
            1: _make_wall_splat(wall_depth=4.0, n=3000),
            2: _make_wall_splat(wall_depth=4.0, n=3000),
        }
        profiles = {
            idx: analyze_depth(splat, frame_idx=idx)
            for idx, splat in splats.items()
        }
        common = find_common_walls(profiles, min_frames=2)
        assert len(common) >= 1
        # The shared wall at depth ~4.0 should be found
        best = common[0]
        assert best["depth"] == pytest.approx(4.0, abs=0.5)
        assert best["n_frames"] >= 2

    def test_different_walls_not_merged(self):
        np.random.seed(42)
        splats = {
            0: _make_wall_splat(wall_depth=3.0, n=3000),
            1: _make_wall_splat(wall_depth=8.0, n=3000),
        }
        profiles = {
            idx: analyze_depth(splat, frame_idx=idx)
            for idx, splat in splats.items()
        }
        common = find_common_walls(profiles, min_frames=2, depth_tolerance=0.1)
        # Two very different depths should not cluster together
        # Each appears in only 1 frame, so min_frames=2 filters them out
        assert len(common) == 0

    def test_empty_input(self):
        assert find_common_walls({}) == []
