"""Tests for wall openings (doors / windows / insets / cutouts).

Covers the data model, overlap enforcement, and round-trip through
`room_layout.json`. Wall-edit interactions and the assembly decal pass
are covered in dedicated test modules elsewhere.
"""

import json
import numpy as np
import pytest

from building_assembly.room_layout import (
    RoomShape, RoomLayout,
    Opening, OPENING_KINDS, OPENING_DEFAULTS,
    can_place_opening,
)


# -- Opening.make_default --


class TestMakeDefault:
    @pytest.mark.parametrize("kind", OPENING_KINDS)
    def test_all_kinds_have_defaults(self, kind):
        opn = Opening.make_default(kind, wall_idx=0, t_center=0.5)
        assert opn.kind == kind
        assert opn.width > 0
        assert opn.height > 0

    def test_door_is_through_and_floor_level(self):
        door = Opening.make_default("door", 0, 0.5)
        assert door.through is True
        assert door.sill_height == 0.0
        assert door.depth == 0.0

    def test_window_has_sill_height(self):
        w = Opening.make_default("window", 0, 0.5)
        assert w.through is True
        assert w.sill_height > 0.5  # real windows sit above floor level

    def test_inset_is_not_through_and_has_depth(self):
        ins = Opening.make_default("inset", 0, 0.5)
        assert ins.through is False
        assert ins.depth > 0.0

    def test_unknown_kind_rejected(self):
        with pytest.raises(ValueError, match="Unknown opening kind"):
            Opening.make_default("trapdoor", 0, 0.5)


# -- Opening.to_dict / from_dict / span_on_wall --


class TestOpeningDataModel:
    def test_round_trip_to_dict(self):
        opn = Opening(kind="door", wall_idx=2, t_center=0.3,
                      width=0.9, height=2.1, sill_height=0.0,
                      depth=0.0, through=True)
        d = opn.to_dict()
        opn2 = Opening.from_dict(d)
        assert opn2 == opn

    def test_span_centered_at_t_half(self):
        opn = Opening(kind="door", wall_idx=0, t_center=0.5,
                      width=1.0, height=2.1)
        start, end = opn.span_on_wall(wall_length=4.0)
        # half = 0.125; span = [0.375, 0.625]
        assert start == pytest.approx(0.375)
        assert end == pytest.approx(0.625)

    def test_span_with_zero_wall_length(self):
        opn = Opening(kind="door", wall_idx=0, t_center=0.5,
                      width=1.0, height=2.1)
        start, end = opn.span_on_wall(wall_length=0.0)
        assert start == end == 0.5


# -- can_place_opening --


class TestCanPlaceOpening:
    def test_empty_wall_accepts(self):
        ok, reason = can_place_opening(
            wall_length=4.0, existing=[], wall_idx=0,
            new_t_center=0.5, new_width=0.9)
        assert ok is True

    def test_too_wide_rejected(self):
        ok, reason = can_place_opening(
            wall_length=0.5, existing=[], wall_idx=0,
            new_t_center=0.5, new_width=0.9)
        assert ok is False
        assert "exceeds wall length" in reason

    def test_extends_past_wall_rejected(self):
        # t_center too close to an end for the given width
        ok, reason = can_place_opening(
            wall_length=4.0, existing=[], wall_idx=0,
            new_t_center=0.05, new_width=0.9)
        assert ok is False
        assert "past the wall end" in reason

    def test_overlap_rejected(self):
        existing = [Opening(kind="door", wall_idx=0, t_center=0.5,
                            width=1.0, height=2.1)]
        ok, reason = can_place_opening(
            wall_length=4.0, existing=existing, wall_idx=0,
            new_t_center=0.55, new_width=0.5)
        assert ok is False
        assert "overlaps" in reason

    def test_gap_below_min_rejected(self):
        # Wall 4 m; door at t=0.5 (span 0.375..0.625).
        # Next opening span needs gap >= 0.01/4 = 0.0025 normalized.
        existing = [Opening(kind="door", wall_idx=0, t_center=0.5,
                            width=1.0, height=2.1)]
        # Place a 0.5 m opening ending just 1 mm after the door -- rejected.
        # door ends at t=0.625; new span [t_center - 0.0625, t_center + 0.0625]
        # For gap = 1 mm normalized = 0.00025, the new span starts at 0.625 + 0.00025
        # -> t_center = 0.625 + 0.00025 + 0.0625 = 0.68775
        ok, reason = can_place_opening(
            wall_length=4.0, existing=existing, wall_idx=0,
            new_t_center=0.68775, new_width=0.5, min_gap=0.01)
        assert ok is False
        assert "gap to existing" in reason

    def test_gap_exactly_at_min_accepted(self):
        existing = [Opening(kind="door", wall_idx=0, t_center=0.5,
                            width=1.0, height=2.1)]
        # Place a 0.5 m opening with gap of exactly 0.01 m after the door.
        # door ends at t=0.625; gap 0.01 m normalized = 0.0025
        # new t_start = 0.625 + 0.0025 = 0.6275; t_center = 0.6275 + 0.0625 = 0.69
        ok, reason = can_place_opening(
            wall_length=4.0, existing=existing, wall_idx=0,
            new_t_center=0.69, new_width=0.5, min_gap=0.01)
        assert ok is True

    def test_different_wall_ignored(self):
        # Existing opening on wall 0 shouldn't conflict with placement on wall 1.
        existing = [Opening(kind="door", wall_idx=0, t_center=0.5,
                            width=1.0, height=2.1)]
        ok, _ = can_place_opening(
            wall_length=4.0, existing=existing, wall_idx=1,
            new_t_center=0.5, new_width=0.9)
        assert ok is True


# -- RoomShape.openings round-trip --


class TestRoomShapeWithOpenings:
    def _room(self):
        return RoomShape(
            room_id="r1", label="R1",
            polygon=[[0, 0], [4, 0], [4, 3], [0, 3]],
            area=12.0, n_walls=4, wall_lengths=[4, 3, 4, 3],
        )

    def test_default_is_empty_list(self):
        r = self._room()
        assert r.openings == []

    def test_round_trip_preserves_openings(self):
        r = self._room()
        r.openings.append(Opening.make_default("door", 0, 0.3))
        r.openings.append(Opening.make_default("window", 2, 0.5))

        d = r.to_dict()
        assert len(d["openings"]) == 2
        assert d["openings"][0]["kind"] == "door"

        r2 = RoomShape.from_dict(d)
        assert len(r2.openings) == 2
        assert r2.openings[0].kind == "door"
        assert r2.openings[1].kind == "window"
        assert r2.openings[1].t_center == pytest.approx(0.5)

    def test_layout_save_load_with_openings(self, tmp_path):
        r = self._room()
        r.openings.append(Opening.make_default("door", 0, 0.4))
        layout = RoomLayout(rooms=[r], label="L")

        path = tmp_path / "layout.json"
        layout.save(str(path))
        loaded = RoomLayout.load(str(path))
        assert loaded.rooms[0].openings[0].kind == "door"
        assert loaded.rooms[0].openings[0].t_center == pytest.approx(0.4)

    def test_older_json_without_openings_loads_empty(self):
        # Simulate a pre-feature JSON file.
        old = {
            "label": "Old",
            "ceiling_height": 2.8,
            "rooms": [{
                "room_id": "r1", "label": "R1",
                "polygon": [[0, 0], [4, 0], [4, 3], [0, 3]],
                "area": 12.0, "n_walls": 4, "wall_lengths": [4, 3, 4, 3],
                "position": [0, 0], "rotation_deg": 0,
            }],
        }
        loaded = RoomLayout.from_dict(old)
        assert loaded.rooms[0].openings == []


# -- Assembly: openings cut through walls --


def _wall_material_present_at(verts, faces, x, y, z, tol=0.05):
    """Heuristic: does any vertical wall triangle cover (x, y, z)?

    Probes whether the axis-aligned bounding box of a triangle (inflated by
    `tol`) contains the point AND the triangle is near-vertical (flat in
    x or z). Near-horizontal floor/ceiling triangles are filtered out so
    they don't false-positive when probed at wall z coordinates.
    """
    pt = np.array([x, y, z])
    for tri in faces:
        tri_verts = verts[list(tri)]
        raw_min = tri_verts.min(axis=0)
        raw_max = tri_verts.max(axis=0)
        mn = raw_min - tol
        mx = raw_max + tol
        if not ((mn <= pt).all() and (pt <= mx).all()):
            continue
        # Keep only near-vertical wall faces: at least one horizontal
        # dimension (x or z) must be tiny, which is true for axis-aligned
        # walls extruded along the room polygon.
        ext = raw_max - raw_min
        if min(ext[0], ext[2]) < tol:
            return True
    return False


class TestAssemblyOpeningCutsThrough:
    def _make_layout_with_door(self):
        room = RoomShape(
            room_id="r", label="R",
            polygon=[[0, 0], [4, 0], [4, 3], [0, 3]],
            area=12.0, n_walls=4, wall_lengths=[4, 3, 4, 3],
        )
        # Door on wall 0 (edge from (0,0)->(4,0)) at t=0.5 (center x=2).
        room.openings.append(Opening.make_default("door", 0, 0.5))
        return RoomLayout(rooms=[room], ceiling_height=2.8)

    def test_n_openings_tracked(self):
        from building_assembly.floor_assembly import assemble_from_layout
        layout = self._make_layout_with_door()
        v, f, c, info = assemble_from_layout(layout, 2.8)
        assert info["n_openings"] == 1

    def test_door_creates_hole_in_wall(self):
        """A door cut should leave no wall material in the door's region."""
        from building_assembly.floor_assembly import assemble_from_layout
        layout = self._make_layout_with_door()
        v, f, c, info = assemble_from_layout(layout, 2.8)
        # Wall 0 is at z=0; door spans x  [1.55, 2.45], y  [0, 2.1].
        # Probe a point inside the door -- wall should NOT be there.
        present = _wall_material_present_at(v, f, x=2.0, y=1.0, z=0.0)
        assert present is False, "door region should be empty"

    def test_wall_material_remains_around_door(self):
        from building_assembly.floor_assembly import assemble_from_layout
        layout = self._make_layout_with_door()
        v, f, c, info = assemble_from_layout(layout, 2.8)
        # Above the door (y between 2.1 and 2.8) at the door's x -- should
        # have wall material since door height is 2.1 < ceiling 2.8.
        present_above = _wall_material_present_at(v, f, x=2.0, y=2.5, z=0.0)
        assert present_above is True
        # Beside the door (x = 0.5, well outside door span) -- wall present.
        present_left = _wall_material_present_at(v, f, x=0.5, y=1.0, z=0.0)
        assert present_left is True

    def test_window_keeps_sill_and_header(self):
        """A window cut should leave sill material below and header above."""
        from building_assembly.floor_assembly import assemble_from_layout
        layout = self._make_layout_with_door()
        layout.rooms[0].openings = [Opening.make_default("window", 0, 0.5)]
        v, f, c, info = assemble_from_layout(layout, 2.8)
        # Window: sill 0.9 m, height 1.0 m -> spans y  [0.9, 1.9].
        # Below sill (y = 0.4): wall present.
        assert _wall_material_present_at(v, f, x=2.0, y=0.4, z=0.0)
        # Above header (y = 2.4): wall present.
        assert _wall_material_present_at(v, f, x=2.0, y=2.4, z=0.0)
        # Inside the window (y = 1.4): wall NOT present.
        assert not _wall_material_present_at(v, f, x=2.0, y=1.4, z=0.0)

    def test_multiple_openings_on_one_wall(self):
        from building_assembly.floor_assembly import assemble_from_layout
        layout = self._make_layout_with_door()
        layout.rooms[0].openings = [
            Opening.make_default("window", 0, 0.25),
            Opening.make_default("window", 0, 0.75),
        ]
        v, f, c, info = assemble_from_layout(layout, 2.8)
        assert info["n_openings"] == 2
        # Both window centers (x=1, x=3) at y=1.4 (inside window) -> no wall
        assert not _wall_material_present_at(v, f, x=1.0, y=1.4, z=0.0)
        assert not _wall_material_present_at(v, f, x=3.0, y=1.4, z=0.0)
        # Between the two windows (x=2) -> wall present
        assert _wall_material_present_at(v, f, x=2.0, y=1.4, z=0.0)

    def test_no_openings_produces_baseline_geometry(self):
        from building_assembly.floor_assembly import assemble_from_layout
        layout = self._make_layout_with_door()
        layout.rooms[0].openings = []
        v, f, c, info = assemble_from_layout(layout, 2.8)
        assert info["n_openings"] == 0
        # All four wall midpoints should have wall material.
        for (x, z) in [(2.0, 0.0), (4.0, 1.5), (2.0, 3.0), (0.0, 1.5)]:
            assert _wall_material_present_at(v, f, x=x, y=1.4, z=z)

    def test_opening_adds_geometry_compared_to_baseline(self):
        """Cutting an opening should produce more vertices than the plain
        room (extra vertices for the wall segments around the cut)."""
        from building_assembly.floor_assembly import assemble_from_layout
        layout = self._make_layout_with_door()
        layout.rooms[0].openings = []
        v_plain, f_plain, *_ = assemble_from_layout(layout, 2.8)
        layout.rooms[0].openings = [Opening.make_default("door", 0, 0.5)]
        v_cut, f_cut, *_ = assemble_from_layout(layout, 2.8)
        assert len(v_cut) > len(v_plain)
