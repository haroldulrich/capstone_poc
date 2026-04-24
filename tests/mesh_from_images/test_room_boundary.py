"""Tests for room boundary extraction (grid-based and hull-based)."""

import numpy as np
import pytest

from mesh_from_images.room_boundary import (
    extract_room_boundary,
    extract_room_boundary_grid,
    extract_room_boundary_hull,
    extrude_boundary_to_3d,
)


def _make_rect_points(width=10, depth=8, n=5000):
    """Random points filling a rectangle."""
    pts = np.column_stack([
        np.random.uniform(0, width, n),
        np.random.uniform(0, depth, n),
    ])
    return pts


def _make_l_shape_points(n=8000):
    """Points filling an L-shaped room.

    Main rect: (0,0) to (10,8)
    Arm rect: (10,0) to (15,4)
    """
    n1 = n * 2 // 3
    n2 = n - n1
    main = np.column_stack([
        np.random.uniform(0, 10, n1),
        np.random.uniform(0, 8, n1),
    ])
    arm = np.column_stack([
        np.random.uniform(10, 15, n2),
        np.random.uniform(0, 4, n2),
    ])
    return np.concatenate([main, arm])


class TestGridBoundary:
    def test_rectangle_detected(self):
        np.random.seed(42)
        pts = _make_rect_points(10, 8, 5000)
        poly, info = extract_room_boundary_grid(pts, grid_resolution=0.5, simplify_pct=3)
        assert len(poly) >= 4
        assert info["area"] > 50  # should be close to 80 (10x8)
        assert info["method"] == "grid"

    def test_l_shape_concave(self):
        np.random.seed(42)
        pts = _make_l_shape_points(8000)
        poly, info = extract_room_boundary_grid(pts, grid_resolution=0.5, simplify_pct=2)
        # L-shape should have more than 4 vertices (not just a rectangle)
        assert len(poly) >= 5
        # Area should be less than bounding box (15x8=120) but more than main rect (80)
        assert 60 < info["area"] < 130

    def test_simplification_reduces_vertices(self):
        np.random.seed(42)
        pts = _make_rect_points(10, 8, 5000)
        poly_raw, _ = extract_room_boundary_grid(pts, simplify_pct=0)
        poly_simplified, _ = extract_room_boundary_grid(pts, simplify_pct=3)
        assert len(poly_simplified) <= len(poly_raw)

    def test_empty_input(self):
        pts = np.zeros((0, 2))
        poly, info = extract_room_boundary_grid(pts)
        assert "error" in info


class TestHullBoundary:
    def test_rectangle(self):
        np.random.seed(42)
        pts = _make_rect_points(10, 8, 3000)
        poly, info = extract_room_boundary_hull(pts, simplify_pct=3)
        assert len(poly) >= 4
        assert info["method"] == "hull"

    def test_l_shape_becomes_convex(self):
        """Hull method should fill in the L corner (known limitation)."""
        np.random.seed(42)
        pts = _make_l_shape_points(5000)
        poly, info = extract_room_boundary_hull(pts, simplify_pct=2)
        # Convex hull fills the L -> area closer to bounding box
        assert info["area"] > 80


class TestExtractRoomBoundary:
    def test_grid_method(self):
        np.random.seed(42)
        pts = _make_rect_points()
        poly, info = extract_room_boundary(pts, method="grid")
        assert info["method"] == "grid"

    def test_hull_method(self):
        np.random.seed(42)
        pts = _make_rect_points()
        poly, info = extract_room_boundary(pts, method="hull")
        assert info["method"] == "hull"


class TestExtrude:
    def test_produces_mesh(self):
        poly = np.array([[0, 0], [10, 0], [10, 8], [0, 8]], dtype=np.float64)
        verts, faces = extrude_boundary_to_3d(poly, floor_height=0, ceiling_height=3)
        assert len(verts) == 8  # 4 floor + 4 ceiling
        assert len(faces) > 0

    def test_floor_ceiling_heights(self):
        poly = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float64)
        verts, faces = extrude_boundary_to_3d(poly, floor_height=-1, ceiling_height=2, vertical_axis=1)
        # Floor vertices at Y=-1, ceiling at Y=2
        assert verts[:4, 1].min() == pytest.approx(-1)
        assert verts[4:, 1].max() == pytest.approx(2)

    def test_triangle_room(self):
        poly = np.array([[0, 0], [5, 0], [2.5, 4]], dtype=np.float64)
        verts, faces = extrude_boundary_to_3d(poly, 0, 3)
        assert len(verts) == 6  # 3 floor + 3 ceiling

    def test_empty_returns_empty(self):
        poly = np.zeros((0, 2))
        verts, faces = extrude_boundary_to_3d(poly, 0, 3)
        assert len(verts) == 0
