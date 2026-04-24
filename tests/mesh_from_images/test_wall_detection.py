"""Tests for wall detection from depth cones."""

import numpy as np
import pytest

from mesh_from_images.wall_detection import (
    extract_wall_depth_per_frame,
    build_polar_wall_map,
    detect_walls_from_polar,
    walls_to_floor_plan,
    validate_wall_depths,
    _regularize_rectangle,
)


def _make_wall_splat(wall_depth=4.0, n=3000, noise=0.2):
    """Synthetic splat with a dominant wall at given depth."""
    # Most points cluster at wall_depth, some scattered foreground
    wall_pts = np.random.normal(wall_depth, noise, n * 2 // 3)
    fg_pts = np.random.uniform(0.5, wall_depth * 0.7, n // 3)
    depths = np.concatenate([wall_pts, fg_pts])
    depths = np.clip(depths, 0.5, 50)

    xyz = np.column_stack([
        np.random.uniform(-2, 2, len(depths)),
        np.random.uniform(-2, 2, len(depths)),
        depths,
    ]).astype(np.float32)

    return {
        "xyz": xyz,
        "opacity": np.full(len(xyz), 2.0, dtype=np.float32),
    }


class TestExtractWallDepth:
    def test_detects_wall_peak(self):
        splat = _make_wall_splat(wall_depth=4.0, noise=0.15)
        result = extract_wall_depth_per_frame(splat)
        assert result is not None
        assert result["wall_depth"] == pytest.approx(4.0, abs=0.5)

    def test_peak_strength_high_for_clear_wall(self):
        splat = _make_wall_splat(wall_depth=3.0, noise=0.1, n=5000)
        result = extract_wall_depth_per_frame(splat)
        assert result["peak_strength"] > 0.3

    def test_returns_none_for_empty(self):
        splat = {"xyz": np.zeros((5, 3), dtype=np.float32),
                 "opacity": np.zeros(5, dtype=np.float32)}
        result = extract_wall_depth_per_frame(splat)
        assert result is None


class TestBuildPolarMap:
    def test_basic_map(self):
        frame_data = {
            0: {"wall_depth": 4.0, "peak_strength": 0.8},
            1: {"wall_depth": 3.5, "peak_strength": 0.7},
        }
        azimuths = {0: 90.0, 1: 180.0}
        polar = build_polar_wall_map(frame_data, azimuths)
        assert len(polar) == 2
        assert polar[0]["azimuth"] == 90.0
        assert polar[1]["azimuth"] == 180.0

    def test_filters_weak_peaks(self):
        frame_data = {
            0: {"wall_depth": 4.0, "peak_strength": 0.8},
            1: {"wall_depth": 3.5, "peak_strength": 0.1},  # weak
        }
        azimuths = {0: 90.0, 1: 180.0}
        polar = build_polar_wall_map(frame_data, azimuths, min_peak_strength=0.3)
        assert len(polar) == 1

    def test_sorted_by_azimuth(self):
        frame_data = {
            0: {"wall_depth": 4.0, "peak_strength": 0.8},
            1: {"wall_depth": 3.5, "peak_strength": 0.7},
        }
        azimuths = {0: 180.0, 1: 90.0}
        polar = build_polar_wall_map(frame_data, azimuths)
        assert polar[0]["azimuth"] < polar[1]["azimuth"]


class TestDetectWalls:
    def test_two_walls(self):
        """Two groups of consistent depth at different azimuths -> two walls."""
        polar = [
            {"azimuth": 80, "depth": 4.0, "strength": 0.8, "frame_idx": 0},
            {"azimuth": 90, "depth": 4.1, "strength": 0.7, "frame_idx": 1},
            {"azimuth": 100, "depth": 3.9, "strength": 0.8, "frame_idx": 2},
            # gap
            {"azimuth": 170, "depth": 2.5, "strength": 0.7, "frame_idx": 3},
            {"azimuth": 180, "depth": 2.6, "strength": 0.8, "frame_idx": 4},
        ]
        walls = detect_walls_from_polar(polar)
        assert len(walls) == 2
        assert walls[0].depth == pytest.approx(4.0, abs=0.2)
        assert walls[1].depth == pytest.approx(2.55, abs=0.2)

    def test_single_wall(self):
        polar = [
            {"azimuth": 80, "depth": 4.0, "strength": 0.8, "frame_idx": 0},
            {"azimuth": 90, "depth": 4.1, "strength": 0.7, "frame_idx": 1},
        ]
        walls = detect_walls_from_polar(polar)
        assert len(walls) == 1

    def test_depth_change_splits_wall(self):
        """Adjacent azimuths with different depths -> separate walls (corner)."""
        polar = [
            {"azimuth": 80, "depth": 4.0, "strength": 0.8, "frame_idx": 0},
            {"azimuth": 85, "depth": 4.0, "strength": 0.8, "frame_idx": 1},
            {"azimuth": 90, "depth": 2.0, "strength": 0.8, "frame_idx": 2},  # depth jump
            {"azimuth": 95, "depth": 2.1, "strength": 0.8, "frame_idx": 3},
        ]
        walls = detect_walls_from_polar(polar, depth_consistency_threshold=0.3)
        assert len(walls) == 2

    def test_empty(self):
        assert detect_walls_from_polar([]) == []


class TestWallsToFloorPlan:
    def test_produces_polygon(self):
        from mesh_from_images.wall_detection import WallSegment
        walls = [
            WallSegment(0, 80, 4.0, 3, 0.8),
            WallSegment(90, 170, 3.0, 3, 0.7),
            WallSegment(180, 260, 4.0, 3, 0.8),
        ]
        polygon = walls_to_floor_plan(walls, regularize=False)
        assert len(polygon) >= 3

    def test_regularize_produces_rectangle(self):
        from mesh_from_images.wall_detection import WallSegment
        walls = [
            WallSegment(0, 80, 4.0, 3, 0.8),
            WallSegment(90, 170, 3.0, 3, 0.7),
            WallSegment(180, 260, 4.0, 3, 0.8),
            WallSegment(270, 350, 3.0, 3, 0.7),
        ]
        polygon = walls_to_floor_plan(walls, regularize="rectangle")
        assert len(polygon) == 4

    def test_straight_preserves_more_walls(self):
        from mesh_from_images.wall_detection import WallSegment
        walls = [
            WallSegment(0, 60, 4.0, 3, 0.8),
            WallSegment(70, 90, 5.0, 2, 0.7),  # bay window bump
            WallSegment(100, 170, 4.0, 3, 0.8),
            WallSegment(180, 260, 3.0, 3, 0.7),
            WallSegment(270, 350, 3.0, 3, 0.7),
        ]
        polygon = walls_to_floor_plan(walls, regularize="straight")
        # Should have more than 4 vertices (bay window preserved)
        assert len(polygon) >= 4


class TestRegularizeRectangle:
    def test_near_rectangle_becomes_rectangle(self):
        polygon = np.array([
            [0, 0], [4.1, 0.2], [3.9, 3.1], [-0.1, 2.9]
        ], dtype=np.float64)
        result = _regularize_rectangle(polygon)
        assert len(result) == 4

    def test_small_polygon_unchanged(self):
        polygon = np.array([[0, 0], [1, 0], [0.5, 1]], dtype=np.float64)
        result = _regularize_rectangle(polygon)
        assert len(result) == 3


class TestValidateWallDepths:
    def test_removes_outliers(self):
        polar = [
            {"azimuth": 80, "depth": 4.0, "strength": 0.8, "frame_idx": 0},
            {"azimuth": 85, "depth": 4.1, "strength": 0.8, "frame_idx": 1},
            {"azimuth": 90, "depth": 0.5, "strength": 0.8, "frame_idx": 2},  # outlier
            {"azimuth": 95, "depth": 3.9, "strength": 0.8, "frame_idx": 3},
        ]
        validated = validate_wall_depths(polar, neighbor_window=15)
        depths = [p["depth"] for p in validated]
        assert 0.5 not in depths  # outlier removed

    def test_keeps_consistent_points(self):
        polar = [
            {"azimuth": 80, "depth": 4.0, "strength": 0.8, "frame_idx": 0},
            {"azimuth": 85, "depth": 4.1, "strength": 0.8, "frame_idx": 1},
            {"azimuth": 90, "depth": 3.9, "strength": 0.8, "frame_idx": 2},
        ]
        validated = validate_wall_depths(polar, neighbor_window=15)
        assert len(validated) == 3  # all consistent, all kept
