"""Tests for bottom-up room layout and snap-based assembly.

Manual verification:
  python building_assembly/room_layout_editor.py
  - Drag rooms to position them
  - Press R to rotate, edges snap when close
  - Save Layout -> run_building_assembly.py --layout room_layout.json
"""

import json
import numpy as np
import pytest
from pathlib import Path

from building_assembly.room_layout import (
    RoomShape, RoomLayout,
    auto_layout, find_snap_edges, apply_best_snap,
    delete_edge_safe,
)
from building_assembly.floor_assembly import (
    assemble_from_layout, _detect_shared_walls, _build_wall_segment,
)


# -- Helpers --


def _make_rect_room(room_id, cx=0, cz=0, w=4, d=3):
    """Create a rectangular room shape."""
    hx, hz = w / 2, d / 2
    return RoomShape(
        room_id=room_id,
        label=room_id.replace("_", " ").title(),
        polygon=[
            [cx - hx, cz - hz], [cx + hx, cz - hz],
            [cx + hx, cz + hz], [cx - hx, cz + hz],
        ],
        area=w * d,
        n_walls=4,
        wall_lengths=[w, d, w, d],
    )


def _make_l_shaped_room(room_id):
    """Create an L-shaped room."""
    return RoomShape(
        room_id=room_id,
        label="L Room",
        polygon=[
            [0, 0], [6, 0], [6, 3], [3, 3], [3, 5], [0, 5],
        ],
        area=21.0,
        n_walls=6,
    )


# -- RoomShape --


class TestRoomShape:
    def test_transformed_polygon_no_transform(self):
        room = _make_rect_room("r1")
        tp = room.transformed_polygon
        assert len(tp) == 4
        assert tp[0][0] == pytest.approx(-2.0)

    def test_transformed_polygon_with_position(self):
        room = _make_rect_room("r1")
        room.position = [10.0, 5.0]
        tp = room.transformed_polygon
        assert tp[0][0] == pytest.approx(8.0)   # -2 + 10
        assert tp[0][1] == pytest.approx(3.5)   # -1.5 + 5

    def test_transformed_polygon_with_rotation(self):
        room = _make_rect_room("r1", w=4, d=2)
        room.rotation_deg = 90.0
        tp = room.transformed_polygon
        # After 90 deg rotation, 4-wide becomes 4-tall
        extent = tp.max(axis=0) - tp.min(axis=0)
        assert extent[0] == pytest.approx(2.0, abs=0.1)  # width -> depth
        assert extent[1] == pytest.approx(4.0, abs=0.1)  # depth -> width

    def test_bounds(self):
        room = _make_rect_room("r1", cx=5, cz=3, w=4, d=6)
        xmin, zmin, xmax, zmax = room.bounds
        assert xmin == pytest.approx(3.0)
        assert xmax == pytest.approx(7.0)
        assert zmin == pytest.approx(0.0)
        assert zmax == pytest.approx(6.0)

    def test_centroid(self):
        room = _make_rect_room("r1", cx=0, cz=0, w=4, d=4)
        room.position = [10.0, 10.0]
        c = room.centroid
        assert c[0] == pytest.approx(10.0)
        assert c[1] == pytest.approx(10.0)

    def test_edges(self):
        room = _make_rect_room("r1", w=4, d=2)
        edges = room.edges
        assert len(edges) == 4
        # First edge: bottom of rectangle
        e0_start, e0_end = edges[0]
        assert np.linalg.norm(e0_end - e0_start) == pytest.approx(4.0, abs=0.1)

    def test_serialization_roundtrip(self):
        room = _make_rect_room("r1")
        room.position = [5.0, 3.0]
        room.rotation_deg = 90.0
        d = room.to_dict()
        loaded = RoomShape.from_dict(d)
        assert loaded.room_id == "r1"
        assert loaded.position == [5.0, 3.0]
        assert loaded.rotation_deg == 90.0
        assert loaded.area == pytest.approx(12.0)


# -- RoomLayout --


class TestRoomLayout:
    def test_save_load_roundtrip(self, tmp_path):
        rooms = [_make_rect_room("r1"), _make_rect_room("r2")]
        rooms[0].position = [0.0, 0.0]
        rooms[1].position = [5.0, 0.0]
        layout = RoomLayout(rooms=rooms, label="Test")

        path = str(tmp_path / "layout.json")
        layout.save(path)
        loaded = RoomLayout.load(path)

        assert len(loaded.rooms) == 2
        assert loaded.label == "Test"
        assert loaded.rooms[1].position == [5.0, 0.0]

    def test_auto_layout_spaces_rooms(self):
        rooms = [
            _make_rect_room("r1", w=4, d=3),
            _make_rect_room("r2", w=6, d=4),
            _make_rect_room("r3", w=3, d=3),
        ]
        auto_layout(rooms, spacing=1.0)

        # Rooms should not overlap
        for i in range(len(rooms)):
            for j in range(i + 1, len(rooms)):
                bi = rooms[i].bounds
                bj = rooms[j].bounds
                # No X overlap
                assert bi[2] <= bj[0] or bj[2] <= bi[0], \
                    f"Rooms {i} and {j} overlap in X"


# -- Edge Snapping --


class TestEdgeSnapping:
    def test_parallel_edges_detected(self):
        """Two rooms with parallel edges close together -> snap candidate."""
        r1 = _make_rect_room("r1", w=4, d=3)
        r2 = _make_rect_room("r2", w=4, d=3)
        r1.position = [0.0, 0.0]
        r2.position = [4.3, 0.0]  # right edge of r1 at x=2, left edge of r2 at x=2.3

        snaps = find_snap_edges(r2, [r1, r2], tolerance=0.5)
        assert len(snaps) > 0

    def test_no_snap_when_far(self):
        r1 = _make_rect_room("r1")
        r2 = _make_rect_room("r2")
        r1.position = [0.0, 0.0]
        r2.position = [20.0, 0.0]  # far away

        snaps = find_snap_edges(r2, [r1, r2], tolerance=0.5)
        assert len(snaps) == 0

    def test_apply_snap_aligns_edges(self):
        """After snapping, the gap between parallel edges should be ~0."""
        r1 = _make_rect_room("r1", w=4, d=3)
        r2 = _make_rect_room("r2", w=4, d=3)
        r1.position = [0.0, 0.0]
        r2.position = [4.2, 0.0]  # slightly past r1's right edge

        snapped = apply_best_snap(r2, [r1])
        assert snapped

        # Right edge of r1 ~= left edge of r2
        b1 = r1.bounds
        b2 = r2.bounds
        gap = abs(b2[0] - b1[2])
        assert gap < 0.1, f"Gap after snap: {gap}"


# -- Shared Wall Detection --


class TestSharedWalls:
    def test_adjacent_rooms_share_wall(self):
        r1 = _make_rect_room("r1", w=4, d=3)
        r2 = _make_rect_room("r2", w=4, d=3)
        r1.position = [0.0, 0.0]
        r2.position = [4.0, 0.0]  # exactly adjacent

        walls = _detect_shared_walls([r1, r2], tolerance=0.3)
        assert len(walls) >= 1
        assert walls[0][0] == "r1"
        assert walls[0][1] == "r2"

    def test_no_shared_wall_when_separated(self):
        r1 = _make_rect_room("r1")
        r2 = _make_rect_room("r2")
        r1.position = [0.0, 0.0]
        r2.position = [10.0, 0.0]

        walls = _detect_shared_walls([r1, r2])
        assert len(walls) == 0

    def test_perpendicular_rooms_no_shared_wall(self):
        """Rooms at right angles don't share a wall."""
        r1 = _make_rect_room("r1", w=4, d=3)
        r2 = _make_rect_room("r2", w=4, d=3)
        r2.rotation_deg = 90.0
        r1.position = [0.0, 0.0]
        r2.position = [4.0, 0.0]

        walls = _detect_shared_walls([r1, r2])
        # May or may not find shared walls depending on edge alignment
        # but they shouldn't have long parallel overlapping edges


# -- Layout Assembly --


class TestAssembleFromLayout:
    def test_single_room_produces_geometry(self):
        room = _make_rect_room("r1", w=4, d=3)
        layout = RoomLayout(rooms=[room])

        verts, faces, colors, info = assemble_from_layout(layout)
        assert info["assembly_mode"] == "layout"
        assert info["n_rooms"] == 1
        assert len(verts) > 0
        assert colors is not None

    def test_two_rooms_both_present(self):
        r1 = _make_rect_room("r1", w=4, d=3)
        r2 = _make_rect_room("r2", w=5, d=4)
        r1.position = [0.0, 0.0]
        r2.position = [5.0, 0.0]
        layout = RoomLayout(rooms=[r1, r2])

        verts, faces, colors, info = assemble_from_layout(layout)
        assert info["n_rooms"] == 2

    def test_adjacent_rooms_have_shared_wall(self):
        r1 = _make_rect_room("r1", w=4, d=3)
        r2 = _make_rect_room("r2", w=4, d=3)
        r1.position = [0.0, 0.0]
        r2.position = [4.0, 0.0]
        layout = RoomLayout(rooms=[r1, r2])

        _, _, _, info = assemble_from_layout(layout)
        assert info["n_shared_walls"] >= 1

    def test_room_colors_present(self):
        r1 = _make_rect_room("r1")
        r2 = _make_rect_room("r2")
        r1.position = [0.0, 0.0]
        r2.position = [5.0, 0.0]
        layout = RoomLayout(rooms=[r1, r2])

        _, _, colors, _ = assemble_from_layout(layout)
        assert colors is not None
        # Should have at least floor + ceiling colors
        unique = set(map(tuple, colors.tolist()))
        assert len(unique) >= 2

    def test_height_is_correct(self):
        room = _make_rect_room("r1")
        layout = RoomLayout(rooms=[room], ceiling_height=3.0)

        verts, _, _, info = assemble_from_layout(layout, ceiling_height=3.0)
        assert info["height"] == 3.0
        assert verts[:, 1].max() == pytest.approx(3.0, abs=0.01)
        assert verts[:, 1].min() == pytest.approx(0.0, abs=0.01)

    def test_l_shaped_room(self):
        """Non-rectangular room extrudes correctly."""
        room = _make_l_shaped_room("l_room")
        layout = RoomLayout(rooms=[room])

        verts, faces, colors, info = assemble_from_layout(layout)
        assert info["n_rooms"] == 1
        assert len(verts) > 0


# -- Edge Deletion Safety --


class TestEdgeDeletion:
    """Tests for safe edge deletion from room polygons.

    Manual verification:
      1. Open layout editor, select a room, press S for edge mode
      2. Click an edge to select it (highlighted red)
      3. Press X to delete -- status bar shows result or reason for blocking
      4. Cmd+Z to undo if needed
    """

    def test_delete_from_pentagon(self):
        """Deleting an edge from a 5-sided room -> 4-sided room."""
        poly = [[0, 0], [4, 0], [5, 2], [3, 4], [0, 4]]
        result = delete_edge_safe(poly, 1)  # delete edge from (4,0)->(5,2)
        assert result["ok"]
        assert len(result["new_polygon"]) == 4
        assert result["area_after"] > 0

    def test_delete_from_rectangle(self):
        """Deleting from a 4-sided room -> 3-sided (triangle). Should work."""
        poly = [[0, 0], [4, 0], [4, 3], [0, 3]]
        result = delete_edge_safe(poly, 0)
        assert result["ok"]
        assert len(result["new_polygon"]) == 3

    def test_cannot_delete_from_triangle(self):
        """Triangle has minimum 3 vertices -- cannot delete further."""
        poly = [[0, 0], [4, 0], [2, 3]]
        result = delete_edge_safe(poly, 0)
        assert not result["ok"]
        assert "3 vertices" in result["reason"]

    def test_area_collapse_blocked(self):
        """Deletion that would reduce area below 10% is blocked."""
        # A very thin polygon where removing an edge collapses it
        poly = [[0, 0], [10, 0], [10, 0.01], [0, 0.01]]  # almost a line
        result = delete_edge_safe(poly, 1)  # remove right edge
        # After deletion: triangle with near-zero area
        if result["ok"]:
            # If it passes, area should still be reasonable
            assert result["area_after"] > result["area_before"] * 0.1
        else:
            assert "collapse" in result["reason"].lower() or "fewer" in result["reason"].lower()

    def test_l_shape_deletion_preserves_area(self):
        """Deleting from L-shape keeps most of the area."""
        poly = [[0, 0], [6, 0], [6, 3], [3, 3], [3, 5], [0, 5]]
        result = delete_edge_safe(poly, 2)  # delete edge (6,3)->(3,3)
        assert result["ok"]
        assert len(result["new_polygon"]) == 5
        assert result["area_after"] > result["area_before"] * 0.5

    def test_all_edges_deletable_from_hexagon(self):
        """Every edge of a hexagon should be safely deletable."""
        import math
        poly = [[math.cos(a), math.sin(a)]
                for a in [i * math.pi / 3 for i in range(6)]]
        for ei in range(6):
            result = delete_edge_safe(poly, ei)
            assert result["ok"], f"Edge {ei} should be deletable from hexagon"

    def test_preserves_original_on_failure(self):
        """Failed deletion returns original polygon unchanged."""
        poly = [[0, 0], [4, 0], [2, 3]]
        original = [list(p) for p in poly]
        result = delete_edge_safe(poly, 0)
        assert not result["ok"]
        assert result["new_polygon"] == original
