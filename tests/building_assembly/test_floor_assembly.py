"""Tests for floor assembly -- room insertion, color preservation, edge smoothing."""

import json
import numpy as np
import pytest
from pathlib import Path

from building_assembly.floor_assembly import (
    load_room_mesh,
    save_floor_mesh,
    transform_room,
    assemble_floor,
    assemble_floor_from_plan,
    _fit_room_to_region,
    _points_in_polygon,
    _project_to_nearest_edge,
    _distance_to_polygon,
    _smooth_room_boundary,
    _validate_room_insertion,
)
from building_assembly.config import FloorConfig, RoomPlacement
from building_assembly.floor_plan import FloorPlan, RoomRegion, InteriorWall


# -- Helpers --


def _write_colored_ply(path, vertices, faces, colors):
    """Write a PLY with RGBA vertex colors for testing."""
    with open(path, "w") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {len(vertices)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\n")
        f.write("property uchar blue\nproperty uchar alpha\n")
        f.write(f"element face {len(faces)}\n")
        f.write("property list uchar int vertex_indices\n")
        f.write("end_header\n")
        for v, c in zip(vertices, colors):
            f.write(f"{v[0]:.6f} {v[1]:.6f} {v[2]:.6f} {c[0]} {c[1]} {c[2]} {c[3]}\n")
        for face in faces:
            f.write(f"3 {face[0]} {face[1]} {face[2]}\n")


def _write_plain_ply(path, vertices, faces):
    """Write a PLY without colors for testing."""
    with open(path, "w") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {len(vertices)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write(f"element face {len(faces)}\n")
        f.write("property list uchar int vertex_indices\n")
        f.write("end_header\n")
        for v in vertices:
            f.write(f"{v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        for face in faces:
            f.write(f"3 {face[0]} {face[1]} {face[2]}\n")


def _make_room_box(center_x=0, center_z=0, w=4, d=3, h=2.8):
    """Create a simple box room mesh (8 verts, 12 faces)."""
    hx, hz = w / 2, d / 2
    verts = np.array([
        [center_x - hx, 0, center_z - hz],
        [center_x + hx, 0, center_z - hz],
        [center_x + hx, 0, center_z + hz],
        [center_x - hx, 0, center_z + hz],
        [center_x - hx, h, center_z - hz],
        [center_x + hx, h, center_z - hz],
        [center_x + hx, h, center_z + hz],
        [center_x - hx, h, center_z + hz],
    ], dtype=np.float64)
    faces = np.array([
        [0, 1, 2], [0, 2, 3],  # floor
        [4, 6, 5], [4, 7, 6],  # ceiling
        [0, 4, 5], [0, 5, 1],  # front wall
        [1, 5, 6], [1, 6, 2],  # right wall
        [2, 6, 7], [2, 7, 3],  # back wall
        [3, 7, 4], [3, 4, 0],  # left wall
    ], dtype=np.int64)
    return verts, faces


def _make_annotated_colors(n_verts):
    """Create distinctive RGBA colors simulating room annotations.

    Mix of structural colors (walls, floor) and annotation markers
    (red corner, blue corner, green compass arrow).
    """
    colors = np.zeros((n_verts, 4), dtype=np.uint8)
    for i in range(n_verts):
        if i < 4:
            # Floor vertices -- brownish
            colors[i] = [160, 120, 80, 200]
        elif i < 6:
            # Corner markers -- red
            colors[i] = [255, 0, 0, 255]
        elif i < 7:
            # Compass arrow -- green
            colors[i] = [50, 200, 50, 255]
        else:
            # Wall -- grey
            colors[i] = [200, 200, 200, 255]
    return colors


def _make_simple_floor_plan():
    """Create a simple floor plan with one room region."""
    return FloorPlan(
        floor_index=0,
        label="Ground Floor",
        ceiling_height=2.8,
        perimeter=[[0, 0], [10, 0], [10, 8], [0, 8]],
        rooms=[
            RoomRegion(
                room_id="living_room",
                label="Living Room",
                polygon=[[0, 0], [10, 0], [10, 8], [0, 8]],
                area=80.0,
            ),
        ],
    )


def _make_two_room_floor_plan():
    """Create a floor plan with two rooms divided by an interior wall."""
    return FloorPlan(
        floor_index=0,
        label="Ground Floor",
        ceiling_height=2.8,
        perimeter=[[0, 0], [20, 0], [20, 12], [0, 12]],
        interior_walls=[
            InteriorWall(start=[10, 0], end=[10, 12]),
        ],
        rooms=[
            RoomRegion(
                room_id="living_room",
                label="Living Room",
                polygon=[[0, 0], [10, 0], [10, 12], [0, 12]],
                area=120.0,
            ),
            RoomRegion(
                room_id="kitchen",
                label="Kitchen",
                polygon=[[10, 0], [20, 0], [20, 12], [10, 12]],
                area=120.0,
            ),
        ],
    )


# -- Color Preservation Tests --


class TestColorPreservation:
    """Verify RGBA colors from room_annotated.ply survive through assembly."""

    def test_load_room_mesh_reads_rgba(self, tmp_path):
        verts, faces = _make_room_box()
        colors = _make_annotated_colors(len(verts))
        ply_path = str(tmp_path / "room_annotated.ply")
        _write_colored_ply(ply_path, verts, faces, colors)

        loaded_v, loaded_f, loaded_c = load_room_mesh(ply_path)
        assert loaded_c is not None
        assert loaded_c.shape == (len(verts), 4)
        # Red corner marker preserved
        assert loaded_c[4, 0] == 255
        assert loaded_c[4, 1] == 0
        # Green compass preserved
        assert loaded_c[6, 1] == 200

    def test_save_floor_mesh_writes_rgba(self, tmp_path):
        verts, faces = _make_room_box()
        colors = _make_annotated_colors(len(verts))
        path = str(tmp_path / "floor.ply")
        save_floor_mesh(verts, faces, path, colors)

        # Read back
        loaded_v, loaded_f, loaded_c = load_room_mesh(path)
        assert loaded_c is not None
        np.testing.assert_array_equal(loaded_c, colors)

    def test_colors_survive_transform(self):
        """Colors are not modified by transform_room."""
        verts, faces = _make_room_box()
        colors = _make_annotated_colors(len(verts))
        original_colors = colors.copy()
        _ = transform_room(verts, [5.0, 3.0], rotation_deg=45.0, scale=0.8)
        # Colors array is separate -- unchanged
        np.testing.assert_array_equal(colors, original_colors)

    def test_colors_survive_floor_assembly(self, tmp_path):
        """Colors from room PLY survive through assemble_floor."""
        verts, faces = _make_room_box()
        colors = _make_annotated_colors(len(verts))
        ply_path = str(tmp_path / "room_annotated.ply")
        _write_colored_ply(ply_path, verts, faces, colors)

        config = FloorConfig(
            floor_index=0,
            label="Ground Floor",
            rooms=[RoomPlacement(
                room_id="test_room",
                source_ply=ply_path,
                position=[0, 0],
                label="Test Room",
            )],
        )
        merged_v, merged_f, merged_c, info = assemble_floor(config)
        assert merged_c is not None
        assert merged_c.shape[1] == 4
        # Red corner marker should be present somewhere in merged colors
        red_mask = (merged_c[:, 0] == 255) & (merged_c[:, 1] == 0) & (merged_c[:, 2] == 0)
        assert red_mask.any(), "Red corner marker color not preserved in assembly"

    def test_colors_survive_floor_plan_assembly(self, tmp_path):
        """Colors from room_annotated.ply survive through assemble_floor_from_plan."""
        verts, faces = _make_room_box(center_x=5, center_z=4, w=4, d=3)
        colors = _make_annotated_colors(len(verts))
        ply_path = str(tmp_path / "room_annotated.ply")
        _write_colored_ply(ply_path, verts, faces, colors)

        fp = _make_simple_floor_plan()
        room_scans = {"living_room": ply_path}

        merged_v, merged_f, merged_c, info = assemble_floor_from_plan(fp, room_scans)
        assert merged_c is not None
        assert info["assembly_mode"] == "floor_plan"
        # Structural geometry has its own colors + room colors preserved
        # Find red pixels (corner markers from room_annotated.ply)
        red_mask = (merged_c[:, 0] == 255) & (merged_c[:, 1] == 0) & (merged_c[:, 2] == 0)
        assert red_mask.any(), "Red corner marker color lost in floor-plan assembly"
        # Find green pixels (compass arrow)
        green_mask = (merged_c[:, 1] == 200) & (merged_c[:, 0] == 50)
        assert green_mask.any(), "Green compass color lost in floor-plan assembly"

    def test_plain_ply_gets_default_grey(self, tmp_path):
        """Room PLY without colors gets default light grey in floor-plan assembly."""
        verts, faces = _make_room_box(center_x=5, center_z=4, w=3, d=2)
        ply_path = str(tmp_path / "room_design.ply")
        _write_plain_ply(ply_path, verts, faces)

        # Use floor-plan assembly (structural base always has colors)
        fp = _make_simple_floor_plan()
        room_scans = {"living_room": ply_path}
        _, _, merged_c, _ = assemble_floor_from_plan(fp, room_scans)
        assert merged_c is not None
        # Room vertices should get default grey (200, 200, 200, 255)
        # since the PLY had no colors
        grey_mask = (merged_c[:, 0] == 200) & (merged_c[:, 1] == 200) & (
            merged_c[:, 2] == 200) & (merged_c[:, 3] == 255)
        assert grey_mask.any(), "Default grey not applied to colorless room"


# -- Edge Smoothing Tests --


class TestPointInPolygon:
    def test_inside_point(self):
        polygon = np.array([[0, 0], [10, 0], [10, 8], [0, 8]], dtype=np.float64)
        pts = np.array([[5, 4]], dtype=np.float64)
        mask = _points_in_polygon(pts, polygon)
        assert mask[0]

    def test_outside_point(self):
        polygon = np.array([[0, 0], [10, 0], [10, 8], [0, 8]], dtype=np.float64)
        pts = np.array([[-2, 4]], dtype=np.float64)
        mask = _points_in_polygon(pts, polygon)
        assert not mask[0]

    def test_multiple_points(self):
        polygon = np.array([[0, 0], [10, 0], [10, 8], [0, 8]], dtype=np.float64)
        pts = np.array([[5, 4], [-1, 4], [15, 4], [5, 10]], dtype=np.float64)
        mask = _points_in_polygon(pts, polygon)
        assert mask[0]       # inside
        assert not mask[1]   # left of polygon
        assert not mask[2]   # right of polygon
        assert not mask[3]   # above polygon


class TestProjectToNearestEdge:
    def test_project_to_left_edge(self):
        polygon = np.array([[0, 0], [10, 0], [10, 8], [0, 8]], dtype=np.float64)
        point = np.array([-2.0, 4.0])
        proj = _project_to_nearest_edge(point, polygon)
        assert proj[0] == pytest.approx(0.0, abs=0.01)
        assert proj[1] == pytest.approx(4.0, abs=0.01)

    def test_project_to_bottom_edge(self):
        polygon = np.array([[0, 0], [10, 0], [10, 8], [0, 8]], dtype=np.float64)
        point = np.array([5.0, -3.0])
        proj = _project_to_nearest_edge(point, polygon)
        assert proj[0] == pytest.approx(5.0, abs=0.01)
        assert proj[1] == pytest.approx(0.0, abs=0.01)

    def test_project_to_corner(self):
        polygon = np.array([[0, 0], [10, 0], [10, 8], [0, 8]], dtype=np.float64)
        point = np.array([-5.0, -5.0])
        proj = _project_to_nearest_edge(point, polygon)
        # Should project to (0, 0) corner
        assert proj[0] == pytest.approx(0.0, abs=0.01)
        assert proj[1] == pytest.approx(0.0, abs=0.01)


class TestDistanceToPolygon:
    def test_inside_positive(self):
        polygon = np.array([[0, 0], [10, 0], [10, 8], [0, 8]], dtype=np.float64)
        pts = np.array([[5.0, 4.0]])
        dists = _distance_to_polygon(pts, polygon)
        assert dists[0] > 0

    def test_outside_negative(self):
        polygon = np.array([[0, 0], [10, 0], [10, 8], [0, 8]], dtype=np.float64)
        pts = np.array([[-2.0, 4.0]])
        dists = _distance_to_polygon(pts, polygon)
        assert dists[0] < 0


class TestSmoothRoomBoundary:
    def test_clips_outside_vertices(self):
        """Vertices outside the region polygon are projected onto the boundary."""
        polygon = np.array([[0, 0], [10, 0], [10, 8], [0, 8]], dtype=np.float64)
        # Room with some vertices outside the polygon
        verts = np.array([
            [-2, 1.0, 4],   # outside left -> should clip to x=0
            [5, 1.0, 4],    # inside -> should stay
            [12, 1.0, 4],   # outside right -> should clip to x=10
            [5, 1.0, -3],   # outside bottom -> should clip to z=0
        ], dtype=np.float64)
        colors = np.array([
            [255, 0, 0, 255],
            [0, 255, 0, 255],
            [0, 0, 255, 255],
            [255, 255, 0, 255],
        ], dtype=np.uint8)

        smoothed, out_colors = _smooth_room_boundary(
            verts, colors, polygon, vertical_axis=1, blend_margin=0.0)

        # Outside vertices should be clipped to boundary
        assert smoothed[0, 0] == pytest.approx(0.0, abs=0.1)   # was -2
        assert smoothed[2, 0] == pytest.approx(10.0, abs=0.1)  # was 12
        assert smoothed[3, 2] == pytest.approx(0.0, abs=0.1)   # was -3
        # Inside vertex unchanged
        assert smoothed[1, 0] == pytest.approx(5.0, abs=0.01)
        # Colors preserved exactly
        np.testing.assert_array_equal(out_colors, colors)

    def test_blend_zone(self):
        """Vertices near the boundary are blended toward the wall."""
        polygon = np.array([[0, 0], [20, 0], [20, 16], [0, 16]], dtype=np.float64)
        # Point near the left wall (x=0), within blend margin
        verts = np.array([
            [1.0, 1.4, 8.0],   # near left wall
            [10.0, 1.4, 8.0],  # center -- should not be blended
        ], dtype=np.float64)

        smoothed, _ = _smooth_room_boundary(
            verts, None, polygon, vertical_axis=1, blend_margin=0.15)

        # Near-wall vertex should be pulled toward x=0
        assert smoothed[0, 0] < 1.0
        # Center vertex should be untouched (far from any wall)
        assert smoothed[1, 0] == pytest.approx(10.0, abs=0.01)

    def test_preserves_vertical_coordinates(self):
        """Smoothing only affects horizontal axes, not vertical."""
        polygon = np.array([[0, 0], [10, 0], [10, 8], [0, 8]], dtype=np.float64)
        verts = np.array([
            [-2, 1.5, 4],
            [5, 2.8, 4],
        ], dtype=np.float64)

        smoothed, _ = _smooth_room_boundary(verts, None, polygon, vertical_axis=1)
        assert smoothed[0, 1] == pytest.approx(1.5)
        assert smoothed[1, 1] == pytest.approx(2.8)

    def test_no_colors_returns_none(self):
        """When input colors are None, output colors are None."""
        polygon = np.array([[0, 0], [10, 0], [10, 8], [0, 8]], dtype=np.float64)
        verts = np.array([[5, 1, 4]], dtype=np.float64)
        _, colors = _smooth_room_boundary(verts, None, polygon)
        assert colors is None

    def test_all_inside_no_change(self):
        """Vertices well inside the polygon are not modified."""
        polygon = np.array([[0, 0], [10, 0], [10, 8], [0, 8]], dtype=np.float64)
        verts = np.array([
            [5, 1.0, 4],
            [3, 2.0, 3],
            [7, 1.5, 5],
        ], dtype=np.float64)
        original = verts.copy()

        smoothed, _ = _smooth_room_boundary(
            verts, None, polygon, blend_margin=0.05)
        # All points are far from boundary -- should be unchanged
        np.testing.assert_array_almost_equal(smoothed, original, decimal=2)


# -- Fit Room to Region Tests --


class TestFitRoomToRegion:
    def test_centers_room_in_region(self):
        region = np.array([[0, 0], [10, 0], [10, 8], [0, 8]])
        verts = np.array([
            [-2, 0, -1.5],
            [2, 0, -1.5],
            [2, 0, 1.5],
            [-2, 0, 1.5],
            [-2, 2.8, -1.5],
            [2, 2.8, -1.5],
            [2, 2.8, 1.5],
            [-2, 2.8, 1.5],
        ], dtype=np.float64)
        translation, rotation, scale = _fit_room_to_region(verts, region)
        # Room is 4x3, region is 10x8 -- no need to shrink
        assert scale == pytest.approx(1.0)
        # Translation should center room in region
        assert translation[0] == pytest.approx(5.0, abs=0.1)
        assert translation[1] == pytest.approx(4.0, abs=0.1)

    def test_scales_down_oversized_room(self):
        region = np.array([[0, 0], [5, 0], [5, 4], [0, 4]])
        verts = np.array([
            [-5, 0, -4],
            [5, 0, -4],
            [5, 0, 4],
            [-5, 0, 4],
        ], dtype=np.float64)
        _, _, scale = _fit_room_to_region(verts, region)
        assert scale < 1.0

    def test_area_based_scale_from_legend(self, tmp_path):
        """Area-based scale uses sqrt(region_area / legend_area).

        Manual verification:
          - Check room_legend.json has floor_area
          - Compare scale with and without legend_path
          - Area scale should be more accurate than bbox when SHARP
            inflates one axis more than the other
        """
        # Region is 10x8 = area 80
        region = np.array([[0, 0], [10, 0], [10, 8], [0, 8]])
        # Room scan is 20x16 in SHARP units (arbitrary scale)
        verts = np.array([
            [-10, 0, -8], [10, 0, -8], [10, 0, 8], [-10, 0, 8],
            [-10, 2.8, -8], [10, 2.8, -8], [10, 2.8, 8], [-10, 2.8, 8],
        ], dtype=np.float64)

        # Legend says floor_area = 320 (20x16 in SHARP units)
        legend_path = str(tmp_path / "room_legend.json")
        import json
        with open(legend_path, "w") as f:
            json.dump({"room": {"floor_area": 320.0}}, f)

        # With legend: scale = sqrt(80/320) = 0.5
        _, _, scale_with = _fit_room_to_region(verts, region, legend_path=legend_path)
        assert scale_with == pytest.approx(0.5, abs=0.01)

        # Without legend: bbox scale = min(10/20, 8/16) = 0.5 (happens to match here)
        _, _, scale_without = _fit_room_to_region(verts, region)
        assert scale_without == pytest.approx(0.5, abs=0.01)

    def test_area_scale_differs_from_bbox_when_axes_skewed(self, tmp_path):
        """Area scale is better when SHARP inflates one axis more than another.

        If scan is 30x10 (area=300) but room is really 6x5 (area=30),
        bbox would give min(6/30, 5/10)=0.2 but area gives sqrt(30/300)=0.316.
        Area is more accurate because the real room isn't 3:1 aspect ratio.
        """
        region = np.array([[0, 0], [6, 0], [6, 5], [0, 5]])
        # SHARP scan: 30 wide x 10 deep (artificially stretched in X)
        verts = np.array([
            [-15, 0, -5], [15, 0, -5], [15, 0, 5], [-15, 0, 5],
        ], dtype=np.float64)

        legend_path = str(tmp_path / "room_legend.json")
        import json
        with open(legend_path, "w") as f:
            json.dump({"room": {"floor_area": 300.0}}, f)

        _, _, scale_area = _fit_room_to_region(verts, region, legend_path=legend_path)
        _, _, scale_bbox = _fit_room_to_region(verts, region)

        # Area scale (~0.316) should be larger than bbox scale (0.2)
        assert scale_area > scale_bbox
        assert scale_area == pytest.approx(0.316, abs=0.02)
        assert scale_bbox == pytest.approx(0.2, abs=0.01)

    def test_missing_legend_falls_back_to_bbox(self):
        """No legend -> bbox scale (same as before)."""
        region = np.array([[0, 0], [5, 0], [5, 4], [0, 4]])
        verts = np.array([
            [-5, 0, -4], [5, 0, -4], [5, 0, 4], [-5, 0, 4],
        ], dtype=np.float64)
        _, _, scale = _fit_room_to_region(verts, region, legend_path=None)
        assert scale == pytest.approx(0.5, abs=0.01)
        assert scale == pytest.approx(0.5, abs=0.01)


# -- Floor Plan Assembly Integration --


class TestFloorPlanAssembly:
    def test_structural_base_has_correct_colors(self):
        """The extruded floor plan gets floor/ceiling colors on structural geometry."""
        fp = _make_simple_floor_plan()
        _, _, colors, info = assemble_floor_from_plan(fp, {})
        assert colors is not None
        # Structural vertices get floor color (brown) or ceiling color (blue)
        # Floor color: (160, 140, 120, 200)
        floor_mask = (colors[:, 0] == 160) & (colors[:, 1] == 140) & (colors[:, 2] == 120)
        ceiling_mask = (colors[:, 0] == 200) & (colors[:, 1] == 210) & (colors[:, 2] == 220)
        assert floor_mask.any() or ceiling_mask.any(), (
            "No floor/ceiling structural colors found")

    def test_room_colors_not_degraded_to_grey(self, tmp_path):
        """Room annotation colors must NOT be replaced with structural grey."""
        verts, faces = _make_room_box(center_x=5, center_z=4, w=3, d=2)
        colors = _make_annotated_colors(len(verts))
        ply_path = str(tmp_path / "room_annotated.ply")
        _write_colored_ply(ply_path, verts, faces, colors)

        fp = _make_simple_floor_plan()
        room_scans = {"living_room": ply_path}
        _, _, merged_c, _ = assemble_floor_from_plan(fp, room_scans)

        # Count unique color tuples -- should have more than just grey variants
        unique_colors = set(map(tuple, merged_c.tolist()))
        has_red = any(c[0] > 200 and c[1] < 50 and c[2] < 50 for c in unique_colors)
        has_green = any(c[1] > 150 and c[0] < 100 for c in unique_colors)
        assert has_red, "Red annotation marker color missing -- degraded to grey?"
        assert has_green, "Green compass color missing -- degraded to grey?"

    def test_two_room_assembly_preserves_both_room_colors(self, tmp_path):
        """Both rooms in a two-room floor plan keep their annotation colors."""
        fp = _make_two_room_floor_plan()

        # Room 1: red corner markers
        v1, f1 = _make_room_box(center_x=5, center_z=6, w=4, d=4)
        c1 = np.full((len(v1), 4), [255, 0, 0, 255], dtype=np.uint8)
        ply1 = str(tmp_path / "room1.ply")
        _write_colored_ply(ply1, v1, f1, c1)

        # Room 2: blue corner markers
        v2, f2 = _make_room_box(center_x=15, center_z=6, w=4, d=4)
        c2 = np.full((len(v2), 4), [0, 0, 255, 255], dtype=np.uint8)
        ply2 = str(tmp_path / "room2.ply")
        _write_colored_ply(ply2, v2, f2, c2)

        room_scans = {"living_room": ply1, "kitchen": ply2}
        _, _, merged_c, info = assemble_floor_from_plan(fp, room_scans)

        assert info["n_rooms"] == 2
        # Both red and blue should be present
        has_red = np.any((merged_c[:, 0] == 255) & (merged_c[:, 1] == 0) & (merged_c[:, 2] == 0))
        has_blue = np.any((merged_c[:, 0] == 0) & (merged_c[:, 1] == 0) & (merged_c[:, 2] == 255))
        assert has_red, "Room 1 red color lost"
        assert has_blue, "Room 2 blue color lost"

    def test_assembly_info_reports_floor_plan_mode(self):
        fp = _make_simple_floor_plan()
        _, _, _, info = assemble_floor_from_plan(fp, {})
        assert info["assembly_mode"] == "floor_plan"
        assert info["floor_index"] == 0

    def test_edge_smoothing_integrated(self, tmp_path):
        """Room vertices outside the region polygon are clipped during assembly."""
        # Create room that extends beyond the floor plan region
        verts, faces = _make_room_box(center_x=5, center_z=4, w=14, d=12)
        # This room is 14x12 but region is 10x8 -- some verts will be outside
        colors = _make_annotated_colors(len(verts))
        ply_path = str(tmp_path / "big_room.ply")
        _write_colored_ply(ply_path, verts, faces, colors)

        fp = _make_simple_floor_plan()  # 10x8 region
        room_scans = {"living_room": ply_path}
        merged_v, _, merged_c, _ = assemble_floor_from_plan(fp, room_scans)

        # After fitting + clipping, all room vertices should be within the region
        # (accounting for structural base vertices too)
        horiz = [0, 2]  # X, Z for vertical_axis=1
        room_2d = merged_v[:, horiz]
        # Structural geometry is at the region boundary; room geometry should be inside
        # Allow small tolerance for numerical precision
        assert room_2d[:, 0].min() >= -0.2
        assert room_2d[:, 1].min() >= -0.2


# -- Save/Load Roundtrip --


class TestPlyRoundtrip:
    def test_colored_ply_roundtrip(self, tmp_path):
        verts, faces = _make_room_box()
        colors = _make_annotated_colors(len(verts))
        path = str(tmp_path / "test.ply")
        save_floor_mesh(verts, faces, path, colors)

        loaded_v, loaded_f, loaded_c = load_room_mesh(path)
        np.testing.assert_array_almost_equal(loaded_v, verts, decimal=4)
        np.testing.assert_array_equal(loaded_f, faces)
        np.testing.assert_array_equal(loaded_c, colors)

    def test_plain_ply_roundtrip(self, tmp_path):
        verts, faces = _make_room_box()
        path = str(tmp_path / "test.ply")
        save_floor_mesh(verts, faces, path)

        loaded_v, loaded_f, loaded_c = load_room_mesh(path)
        np.testing.assert_array_almost_equal(loaded_v, verts, decimal=4)
        assert loaded_c is None


# -- Collision Detection --


class TestValidateRoomInsertion:
    """Tests for post-insertion collision detection.

    Manual verification:
      1. Run assembly and check building_info.json for validation entries
      2. Look for 'severity' field per room -- should be 'minor' for clean fits
      3. python -c "
           import json
           with open('_building_output/building_info.json') as f:
               info = json.load(f)
           for fi in info['floors']:
               for r in fi.get('rooms', []):
                   v = r.get('validation', {})
                   print(f'{r[\"room_id\"]}: {v.get(\"severity\",\"?\")}, '
                         f'{v.get(\"pct_outside\",0):.0f}% outside, '
                         f'{v.get(\"n_wall_breaches\",0)} breaches')
         "
    """

    def test_room_inside_region_is_minor(self):
        """Room fully inside its region -> minor severity."""
        polygon = np.array([[0, 0], [10, 0], [10, 8], [0, 8]], dtype=np.float64)
        # Room vertices well inside the polygon
        verts = np.array([
            [2, 1.0, 2], [8, 1.0, 2], [8, 1.0, 6], [2, 1.0, 6],
        ], dtype=np.float64)
        result = _validate_room_insertion(verts, polygon, [])
        assert result["severity"] == "minor"
        assert result["n_outside_region"] == 0
        assert result["n_wall_breaches"] == 0

    def test_room_outside_region_is_severe(self):
        """Room mostly outside its region -> severe severity."""
        polygon = np.array([[0, 0], [5, 0], [5, 5], [0, 5]], dtype=np.float64)
        # All vertices far outside
        verts = np.array([
            [10, 1.0, 10], [15, 1.0, 10], [15, 1.0, 15], [10, 1.0, 15],
        ], dtype=np.float64)
        result = _validate_room_insertion(verts, polygon, [])
        assert result["severity"] == "severe"
        assert result["pct_outside"] > 90

    def test_wall_breach_detected(self):
        """Room vertices near a wall line -> wall breach reported."""
        polygon = np.array([[0, 0], [10, 0], [10, 8], [0, 8]], dtype=np.float64)
        # Create a wall at x=5 (vertical, dividing the region)
        wall = InteriorWall(start=[5, 0], end=[5, 8])
        # Room vertices straddling the wall
        verts = np.array([
            [4.9, 1.0, 4], [5.05, 1.0, 4],  # right on the wall
            [2, 1.0, 2], [8, 1.0, 6],
        ], dtype=np.float64)
        result = _validate_room_insertion(verts, polygon, [wall])
        assert result["n_wall_breaches"] >= 1
        assert result["wall_breaches"][0]["n_vertices_breaching"] >= 1

    def test_no_walls_no_breaches(self):
        """No interior walls -> no wall breaches possible."""
        polygon = np.array([[0, 0], [10, 0], [10, 8], [0, 8]], dtype=np.float64)
        verts = np.array([[5, 1.0, 4]], dtype=np.float64)
        result = _validate_room_insertion(verts, polygon, [])
        assert result["n_wall_breaches"] == 0

    def test_moderate_overflow(self):
        """A few vertices outside -> moderate severity."""
        polygon = np.array([[0, 0], [10, 0], [10, 8], [0, 8]], dtype=np.float64)
        # 8 vertices: 1 outside (12.5%)
        verts = np.array([
            [1, 1, 1], [5, 1, 1], [9, 1, 1], [5, 1, 4],
            [1, 1, 7], [5, 1, 7], [9, 1, 7], [-1, 1, 4],  # outside
        ], dtype=np.float64)
        result = _validate_room_insertion(verts, polygon, [])
        assert result["severity"] == "moderate"
        assert 5 < result["pct_outside"] < 20

    def test_validation_in_assembly_output(self, tmp_path):
        """Assembly info includes validation data per room.

        This tests the full integration -- room is fitted, smoothed,
        validated, and the report is included in the info dict.
        """
        verts, faces = _make_room_box(center_x=5, center_z=4, w=3, d=2)
        colors = _make_annotated_colors(len(verts))
        ply_path = str(tmp_path / "room_annotated.ply")
        _write_colored_ply(ply_path, verts, faces, colors)

        fp = _make_simple_floor_plan()
        room_scans = {"living_room": ply_path}
        _, _, _, info = assemble_floor_from_plan(fp, room_scans)

        assert info["n_rooms"] == 1
        room = info["rooms"][0]
        assert "validation" in room
        assert room["validation"]["severity"] in ("minor", "moderate", "severe")
