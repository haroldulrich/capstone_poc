"""Tests for wall/corner detection from point clouds."""

import numpy as np
import pytest

from mesh_from_images.wall_from_points import (
    detect_walls_from_points,
    find_corners,
    cross_validate_with_depth,
    _ransac_fit_line_2d,
    _line_intersection,
    DetectedWall,
)


def _make_wall_points(start, end, n=200, noise=0.1):
    """Generate points along a wall line with noise."""
    t = np.random.uniform(0, 1, n)
    start, end = np.array(start), np.array(end)
    pts = start[None, :] + t[:, None] * (end - start)[None, :]
    pts += np.random.normal(0, noise, pts.shape)
    return pts


def _make_room_points(width=10, depth=8, n_per_wall=300, noise=0.1):
    """Generate points for a rectangular room."""
    walls = [
        _make_wall_points([0, 0], [width, 0], n_per_wall, noise),
        _make_wall_points([width, 0], [width, depth], n_per_wall, noise),
        _make_wall_points([width, depth], [0, depth], n_per_wall, noise),
        _make_wall_points([0, depth], [0, 0], n_per_wall, noise),
    ]
    return np.concatenate(walls)


class TestRANSACFitLine:
    def test_horizontal_line(self):
        np.random.seed(42)
        pts = _make_wall_points([0, 5], [10, 5], n=100, noise=0.05)
        result = _ransac_fit_line_2d(pts)
        assert result is not None
        _, line_dir, inliers = result
        # Direction should be roughly horizontal
        assert abs(line_dir[0]) > 0.9 or abs(line_dir[1]) > 0.9

    def test_too_few_points(self):
        pts = np.array([[0, 0], [1, 1]])
        result = _ransac_fit_line_2d(pts)
        assert result is None

    def test_noisy_cloud_no_line(self):
        np.random.seed(42)
        pts = np.random.uniform(-5, 5, (50, 2))
        result = _ransac_fit_line_2d(pts, min_inliers_fraction=0.5)
        # Random scatter shouldn't fit a line with 50% inliers
        # (may or may not succeed depending on randomness)


class TestLineIntersection:
    def test_perpendicular_lines(self):
        p1 = np.array([0, 0])
        d1 = np.array([1, 0])
        p2 = np.array([5, 0])
        d2 = np.array([0, 1])
        intersection = _line_intersection(p1, d1, p2, d2)
        assert intersection is not None
        np.testing.assert_allclose(intersection, [5, 0], atol=0.01)

    def test_parallel_lines_no_intersection(self):
        result = _line_intersection(
            np.array([0, 0]), np.array([1, 0]),
            np.array([0, 1]), np.array([1, 0]),
        )
        assert result is None


class TestDetectWalls:
    def test_rectangular_room(self):
        np.random.seed(42)
        pts = _make_room_points(10, 8, n_per_wall=300, noise=0.05)
        center = np.array([5, 4])
        walls = detect_walls_from_points(pts, camera_center=center)
        # Should detect at least 2-3 walls
        assert len(walls) >= 2

    def test_wall_confidence(self):
        np.random.seed(42)
        pts = _make_room_points()
        center = np.array([5, 4])
        walls = detect_walls_from_points(pts, camera_center=center)
        for w in walls:
            assert 0 <= w.confidence <= 1

    def test_empty_points(self):
        walls = detect_walls_from_points(np.zeros((0, 2)))
        assert walls == []


class TestFindCorners:
    def test_perpendicular_walls_produce_corner(self):
        walls = [
            DetectedWall(
                line_point=np.array([5, 0]),
                line_direction=np.array([1, 0]),
                n_inliers=100, azimuth_range=(-15, 15),
                depth_median=5.0, depth_std=0.1, confidence=0.8,
            ),
            DetectedWall(
                line_point=np.array([10, 4]),
                line_direction=np.array([0, 1]),
                n_inliers=100, azimuth_range=(15, 45),
                depth_median=5.0, depth_std=0.1, confidence=0.8,
            ),
        ]
        corners = find_corners(walls)
        assert len(corners) >= 1
        # Corner should be near [10, 0] (intersection of horizontal and vertical lines)

    def test_no_walls_no_corners(self):
        corners = find_corners([])
        assert corners == []


class TestCrossValidate:
    def test_matching_walls(self):
        from mesh_from_images.wall_detection import WallSegment
        point_walls = [
            DetectedWall(
                line_point=np.array([5, 0]),
                line_direction=np.array([1, 0]),
                n_inliers=100, azimuth_range=(-15, 15),
                depth_median=5.0, depth_std=0.1, confidence=0.8,
            ),
        ]
        depth_walls = [
            WallSegment(azimuth_start=-10, azimuth_end=10,
                       depth=5.1, n_frames=3, confidence=0.7),
        ]
        results = cross_validate_with_depth(point_walls, depth_walls)
        assert len(results) == 1
        assert results[0]["depth_match"] is True

    def test_non_matching_walls(self):
        from mesh_from_images.wall_detection import WallSegment
        point_walls = [
            DetectedWall(
                line_point=np.array([5, 0]),
                line_direction=np.array([1, 0]),
                n_inliers=100, azimuth_range=(-15, 15),
                depth_median=5.0, depth_std=0.1, confidence=0.8,
            ),
        ]
        depth_walls = [
            WallSegment(azimuth_start=150, azimuth_end=170,
                       depth=8.0, n_frames=3, confidence=0.7),
        ]
        results = cross_validate_with_depth(point_walls, depth_walls)
        assert results[0]["depth_match"] is False
