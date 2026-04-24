"""Tests for floor plan data structure and operations.

Manual verification guide:
  1. Run: python building_assembly/floor_plan_editor.py
  2. Draw a perimeter, add interior walls, click to label rooms
  3. Save -> _building_output/floor_plan_0.json
  4. Verify: python -c "
       from building_assembly.floor_plan import FloorPlan
       fp = FloorPlan.load('_building_output/floor_plan_0.json')
       for w in fp.interior_walls:
           print(f'Wall {w.start}->{w.end}: {w.n_openings} openings')
       for r in fp.rooms:
           print(f'Room {r.room_id}: entry={r.entry_opening}')
     "
"""

import json
import numpy as np
import pytest
from pathlib import Path

from building_assembly.floor_plan import (
    FloorPlan, RoomRegion, InteriorWall, WallOpening,
)


def _make_simple_floor():
    """Create a simple rectangular floor with 2 rooms."""
    return FloorPlan(
        floor_index=0,
        label="Ground Floor",
        ceiling_height=2.8,
        perimeter=[[0, 0], [20, 0], [20, 12], [0, 12]],
        interior_walls=[
            InteriorWall(start=[12, 0], end=[12, 12]),
        ],
        rooms=[
            RoomRegion(
                room_id="living_room",
                label="Living Room",
                polygon=[[0, 0], [12, 0], [12, 12], [0, 12]],
                area=144.0,
            ),
            RoomRegion(
                room_id="kitchen",
                label="Kitchen",
                polygon=[[12, 0], [20, 0], [20, 12], [12, 12]],
                area=96.0,
            ),
        ],
    )


class TestFloorPlan:
    def test_basic_properties(self):
        fp = _make_simple_floor()
        assert fp.floor_index == 0
        assert fp.n_rooms == 2
        assert fp.ceiling_height == 2.8
        assert fp.perimeter_area > 200  # 20x12 = 240

    def test_get_room(self):
        fp = _make_simple_floor()
        room = fp.get_room("living_room")
        assert room is not None
        assert room.label == "Living Room"
        assert fp.get_room("nonexistent") is None

    def test_serialization_roundtrip(self, tmp_path):
        fp = _make_simple_floor()
        path = str(tmp_path / "floor_plan.json")
        fp.save(path)

        loaded = FloorPlan.load(path)
        assert loaded.floor_index == 0
        assert loaded.n_rooms == 2
        assert loaded.ceiling_height == 2.8
        assert len(loaded.perimeter) == 4
        assert len(loaded.interior_walls) == 1
        assert loaded.rooms[0].room_id == "living_room"

    def test_to_dict(self):
        fp = _make_simple_floor()
        d = fp.to_dict()
        assert d["floor_index"] == 0
        assert len(d["rooms"]) == 2
        assert d["rooms"][0]["id"] == "living_room"

    def test_extrude_produces_geometry(self):
        fp = _make_simple_floor()
        verts, faces = fp.extrude_to_3d()
        assert len(verts) > 0
        assert len(faces) > 0
        # Should have floor and ceiling vertices
        y_vals = verts[:, 1]
        assert y_vals.min() == pytest.approx(0.0, abs=0.01)
        assert y_vals.max() == pytest.approx(2.8, abs=0.01)

    def test_extrude_includes_interior_walls(self):
        fp = _make_simple_floor()
        # Get vertex/face count with interior wall
        verts_with, faces_with = fp.extrude_to_3d()

        # Remove interior walls and extrude again
        fp_no_walls = FloorPlan(
            floor_index=0, perimeter=fp.perimeter,
            ceiling_height=fp.ceiling_height,
        )
        verts_without, faces_without = fp_no_walls.extrude_to_3d()

        # With interior walls should have MORE geometry
        assert len(verts_with) > len(verts_without)
        assert len(faces_with) > len(faces_without)

    def test_render_2d(self):
        fp = _make_simple_floor()
        img = fp.render_2d(resolution=400)
        assert img.shape == (400, 400, 3)
        # Should not be all white (has drawn elements)
        assert img.min() < 240


class TestRoomRegion:
    def test_centroid(self):
        room = RoomRegion(
            room_id="test",
            label="Test",
            polygon=[[0, 0], [10, 0], [10, 8], [0, 8]],
        )
        centroid = room.centroid
        assert centroid[0] == pytest.approx(5.0)
        assert centroid[1] == pytest.approx(4.0)

    def test_dimensions(self):
        room = RoomRegion(
            room_id="test",
            label="Test",
            polygon=[[0, 0], [10, 0], [10, 8], [0, 8]],
        )
        w, d = room.dimensions
        assert w == pytest.approx(10.0)
        assert d == pytest.approx(8.0)

    def test_empty_polygon(self):
        room = RoomRegion(room_id="empty", label="Empty", polygon=[])
        assert room.centroid == [0, 0]
        assert room.dimensions == (0, 0)


class TestInteriorWall:
    def test_default_values(self):
        wall = InteriorWall(start=[0, 0], end=[10, 0])
        assert wall.thickness == 0.15
        assert wall.has_doorway is False
        assert wall.n_openings == 0

    def test_with_doorway(self):
        wall = InteriorWall(
            start=[0, 0], end=[10, 0],
            has_doorway=True, doorway_width=0.9,
        )
        assert wall.has_doorway is True
        assert wall.doorway_width == 0.9

    def test_wall_length(self):
        wall = InteriorWall(start=[0, 0], end=[3, 4])
        assert wall.wall_length == pytest.approx(5.0)

    def test_wall_length_horizontal(self):
        wall = InteriorWall(start=[0, 0], end=[10, 0])
        assert wall.wall_length == pytest.approx(10.0)

    def test_legacy_doorway_migrates_to_opening(self):
        """Legacy has_doorway=True should auto-create a WallOpening."""
        wall = InteriorWall(
            start=[0, 0], end=[10, 0],
            has_doorway=True, doorway_width=0.85, doorway_position=0.3,
        )
        assert wall.n_openings == 1
        assert wall.openings[0].opening_type == "door"
        assert wall.openings[0].width == 0.85
        assert wall.openings[0].position == 0.3
        assert wall.has_passage  # door is a passage

    def test_legacy_no_doorway_no_migration(self):
        wall = InteriorWall(start=[0, 0], end=[10, 0], has_doorway=False)
        assert wall.n_openings == 0
        assert not wall.has_passage

    def test_explicit_openings_not_overwritten_by_legacy(self):
        """If openings are already set, legacy migration doesn't duplicate."""
        wall = InteriorWall(
            start=[0, 0], end=[10, 0],
            has_doorway=True,
            openings=[WallOpening(opening_type="arch", width=1.5)],
        )
        assert wall.n_openings == 1
        assert wall.openings[0].opening_type == "arch"


class TestWallOpening:
    """Tests for the WallOpening data model.

    Manual verification: when you add openings in the floor plan editor,
    check that the JSON output contains the correct opening_type, position,
    sill_height, and head_height for each door/window.
    """

    def test_door_defaults(self):
        opening = WallOpening()
        assert opening.opening_type == "door"
        assert opening.sill_height == 0.0
        assert opening.head_height == 2.1
        assert opening.is_full_height
        assert opening.is_passage

    def test_window(self):
        opening = WallOpening(
            opening_type="window",
            sill_height=0.9,
            head_height=2.1,
            width=1.2,
        )
        assert not opening.is_full_height  # sill > 0.1
        assert not opening.is_passage       # can't walk through window
        assert opening.width == 1.2

    def test_pass_through(self):
        opening = WallOpening(
            opening_type="pass_through",
            sill_height=0.0,
            head_height=2.5,
            width=2.0,
        )
        assert opening.is_full_height
        assert opening.is_passage

    def test_low_window_not_passage(self):
        """A low window (sill at floor) is full-height but too short to walk through."""
        opening = WallOpening(
            opening_type="window",
            sill_height=0.0,
            head_height=0.5,  # too low
        )
        assert opening.is_full_height
        assert not opening.is_passage  # head_height < 1.8

    def test_arch(self):
        opening = WallOpening(opening_type="arch", width=1.8, head_height=2.4)
        assert opening.is_passage

    def test_opening_world_positions(self):
        """Opening positions are computed correctly from wall endpoints."""
        wall = InteriorWall(
            start=[0, 0], end=[10, 0],
            openings=[
                WallOpening(position=0.3),  # at [3, 0]
                WallOpening(position=0.7),  # at [7, 0]
            ],
        )
        positions = wall.opening_positions_world()
        assert len(positions) == 2
        assert positions[0][0] == pytest.approx(3.0)
        assert positions[0][1] == pytest.approx(0.0)
        assert positions[1][0] == pytest.approx(7.0)

    def test_opening_world_positions_diagonal_wall(self):
        wall = InteriorWall(
            start=[0, 0], end=[6, 8],
            openings=[WallOpening(position=0.5)],
        )
        positions = wall.opening_positions_world()
        assert positions[0][0] == pytest.approx(3.0)
        assert positions[0][1] == pytest.approx(4.0)

    def test_multiple_openings_sorted_by_position(self):
        """Wall with door + two windows."""
        wall = InteriorWall(
            start=[0, 0], end=[10, 0],
            openings=[
                WallOpening(opening_type="window", position=0.2, sill_height=0.9),
                WallOpening(opening_type="door", position=0.5),
                WallOpening(opening_type="window", position=0.8, sill_height=0.9),
            ],
        )
        assert wall.n_openings == 3
        assert wall.has_passage  # has a door
        types = [o.opening_type for o in wall.openings]
        assert types == ["window", "door", "window"]


class TestRoomRegionEntry:
    """Tests for room entry_opening field (orientation anchor)."""

    def test_entry_opening_default_none(self):
        room = RoomRegion(room_id="r1", label="Room 1", polygon=[[0,0],[5,0],[5,5],[0,5]])
        assert room.entry_opening is None

    def test_entry_opening_set(self):
        room = RoomRegion(
            room_id="r1", label="Room 1",
            polygon=[[0,0],[5,0],[5,5],[0,5]],
            entry_opening=[5.0, 2.5],
        )
        assert room.entry_opening == [5.0, 2.5]


class TestOpeningsSerialization:
    """Verify openings and entry_opening survive JSON roundtrip.

    Manual verification:
      1. Create a floor plan with openings in the editor
      2. Save to JSON
      3. Load and check: python -c "
           from building_assembly.floor_plan import FloorPlan
           fp = FloorPlan.load('_building_output/floor_plan_0.json')
           for w in fp.interior_walls:
               for o in w.openings:
                   print(f'{o.opening_type} at {o.position}, sill={o.sill_height}')
         "
    """

    def test_openings_roundtrip(self, tmp_path):
        fp = FloorPlan(
            floor_index=0,
            label="Test",
            perimeter=[[0,0],[10,0],[10,8],[0,8]],
            interior_walls=[
                InteriorWall(start=[5,0], end=[5,8], openings=[
                    WallOpening(opening_type="door", position=0.3, width=0.9),
                    WallOpening(opening_type="window", position=0.7, width=1.2,
                                sill_height=0.9, head_height=2.1),
                ]),
            ],
            rooms=[
                RoomRegion(room_id="r1", label="Room 1",
                           polygon=[[0,0],[5,0],[5,8],[0,8]],
                           entry_opening=[5.0, 2.4]),
            ],
        )

        path = str(tmp_path / "fp.json")
        fp.save(path)
        loaded = FloorPlan.load(path)

        # Wall openings preserved
        w = loaded.interior_walls[0]
        assert w.n_openings == 2
        assert w.openings[0].opening_type == "door"
        assert w.openings[0].width == 0.9
        assert w.openings[1].opening_type == "window"
        assert w.openings[1].sill_height == pytest.approx(0.9)

        # Entry opening preserved
        r = loaded.rooms[0]
        assert r.entry_opening == [5.0, 2.4]

    def test_legacy_json_loads_without_openings(self, tmp_path):
        """Old JSON files without openings/entry_opening still load fine."""
        legacy_json = {
            "floor_index": 0,
            "label": "Old",
            "ceiling_height": 2.8,
            "perimeter": [[0,0],[10,0],[10,8],[0,8]],
            "interior_walls": [{
                "start": [5, 0], "end": [5, 8],
                "thickness": 0.15,
                "has_doorway": True,
                "doorway_width": 0.85,
            }],
            "rooms": [{
                "id": "old_room",
                "label": "Old Room",
                "polygon": [[0,0],[5,0],[5,8],[0,8]],
            }],
        }
        path = str(tmp_path / "legacy.json")
        with open(path, "w") as f:
            json.dump(legacy_json, f)

        fp = FloorPlan.load(path)
        # Legacy doorway migrated to opening
        w = fp.interior_walls[0]
        assert w.n_openings == 1
        assert w.openings[0].opening_type == "door"
        assert w.openings[0].width == 0.85

        # Missing entry_opening defaults to None
        assert fp.rooms[0].entry_opening is None

    def test_to_dict_includes_openings(self):
        fp = FloorPlan(
            floor_index=0,
            perimeter=[[0,0],[10,0],[10,8],[0,8]],
            interior_walls=[
                InteriorWall(start=[5,0], end=[5,8], openings=[
                    WallOpening(opening_type="arch", width=2.0),
                ]),
            ],
            rooms=[
                RoomRegion(room_id="r1", label="R1",
                           polygon=[[0,0],[5,0],[5,8],[0,8]],
                           entry_opening=[5.0, 4.0]),
            ],
        )
        d = fp.to_dict()

        # Openings in wall dict
        wall_d = d["interior_walls"][0]
        assert len(wall_d["openings"]) == 1
        assert wall_d["openings"][0]["type"] == "arch"
        assert wall_d["openings"][0]["width"] == 2.0

        # Entry opening in room dict
        assert d["rooms"][0]["entry_opening"] == [5.0, 4.0]


class TestFitWithRotation:
    """Test that _fit_room_to_region rotates rooms to match aspect ratio.

    Manual verification:
      1. Run assembly with a tall-narrow scan into a wide-short region
      2. Check that the room is rotated 90 deg to fit better
      3. python runners/run_building_assembly.py --assign --floor-plan _building_output/floor_plan_0.json
    """

    def test_rotation_improves_fit(self):
        """A 2x10 room fits better in a 10x3 region when rotated 90 deg."""
        from building_assembly.floor_assembly import _fit_room_to_region

        # Room is 2 wide x 10 deep (tall and narrow)
        verts = np.array([
            [-1, 0, -5], [1, 0, -5], [1, 0, 5], [-1, 0, 5],
            [-1, 2.8, -5], [1, 2.8, -5], [1, 2.8, 5], [-1, 2.8, 5],
        ], dtype=np.float64)

        # Region is 10 wide x 3 deep (short and wide)
        region = [[0, 0], [10, 0], [10, 3], [0, 3]]

        _, rotation, scale = _fit_room_to_region(verts, region)
        # Should rotate 90 deg so the 10-unit axis aligns with the 10-unit region
        assert rotation == pytest.approx(90.0)
        # Scale should be ~1.0 (10 fits in 10) rather than 0.2 (2 fits in 10 unrotated)
        assert scale > 0.25

    def test_no_rotation_when_already_aligned(self):
        """A 10x3 room in a 10x3 region should not rotate."""
        from building_assembly.floor_assembly import _fit_room_to_region

        verts = np.array([
            [0, 0, 0], [10, 0, 0], [10, 0, 3], [0, 0, 3],
            [0, 2.8, 0], [10, 2.8, 0], [10, 2.8, 3], [0, 2.8, 3],
        ], dtype=np.float64)
        region = [[0, 0], [10, 0], [10, 3], [0, 3]]

        _, rotation, scale = _fit_room_to_region(verts, region)
        assert rotation == pytest.approx(0.0)
        assert scale == pytest.approx(1.0)

    def test_square_room_no_rotation(self):
        """A square room in a square region -- rotation doesn't matter."""
        from building_assembly.floor_assembly import _fit_room_to_region

        verts = np.array([
            [-2, 0, -2], [2, 0, -2], [2, 0, 2], [-2, 0, 2],
        ], dtype=np.float64)
        region = [[0, 0], [5, 0], [5, 5], [0, 5]]

        _, rotation, scale = _fit_room_to_region(verts, region)
        assert rotation == pytest.approx(0.0)  # no benefit to rotating
