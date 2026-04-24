"""Pipeline integration tests -- data handoff from mesh output to building assembly.

Tests the chain: room PLY + floor plan JSON -> assemble_single_floor -> building
with color preservation, multi-room handling, and fallback behavior.
"""

import json
import numpy as np
import pytest
from pathlib import Path

from building_assembly.config import BuildingConfig, FloorConfig, RoomPlacement
from building_assembly.floor_plan import FloorPlan, RoomRegion, InteriorWall
from building_assembly.floor_assembly import load_room_mesh, assemble_floor_from_plan
from building_assembly.building import assemble_building


# -- Helpers --


def _write_colored_ply(path, vertices, faces, colors):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        f.write("ply\nformat ascii 1.0\n")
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


def _make_room_box(cx=0, cz=0, w=4, d=3, h=2.8):
    hx, hz = w / 2, d / 2
    verts = np.array([
        [cx-hx, 0, cz-hz], [cx+hx, 0, cz-hz],
        [cx+hx, 0, cz+hz], [cx-hx, 0, cz+hz],
        [cx-hx, h, cz-hz], [cx+hx, h, cz-hz],
        [cx+hx, h, cz+hz], [cx-hx, h, cz+hz],
    ], dtype=np.float64)
    faces = np.array([
        [0,1,2],[0,2,3],[4,6,5],[4,7,6],
        [0,4,5],[0,5,1],[1,5,6],[1,6,2],
        [2,6,7],[2,7,3],[3,7,4],[3,4,0],
    ], dtype=np.int64)
    return verts, faces


def _make_annotation_colors(n):
    """Simulate room_annotated.ply colors: floor brown + red markers + green compass."""
    c = np.full((n, 4), [200, 200, 200, 255], dtype=np.uint8)
    if n >= 2:
        c[0] = [255, 0, 0, 255]     # red corner
        c[1] = [50, 200, 50, 255]   # green compass
    if n >= 4:
        c[2] = [160, 120, 80, 200]  # floor brown
        c[3] = [0, 0, 0, 255]       # scale bar black
    return c


def _make_floor_plan(rooms_spec):
    """Create a floor plan from a list of (room_id, label, polygon) tuples."""
    # Compute bounding perimeter
    all_pts = []
    for _, _, poly in rooms_spec:
        all_pts.extend(poly)
    pts = np.array(all_pts)
    xmin, zmin = pts.min(axis=0)
    xmax, zmax = pts.max(axis=0)

    return FloorPlan(
        floor_index=0,
        label="Ground Floor",
        ceiling_height=2.8,
        perimeter=[[xmin, zmin], [xmax, zmin], [xmax, zmax], [xmin, zmax]],
        rooms=[
            RoomRegion(room_id=rid, label=label, polygon=poly)
            for rid, label, poly in rooms_spec
        ],
    )


# -- Single room: full chain --


class TestSingleRoomChain:
    """End-to-end: one room scan -> floor plan -> building with colors."""

    def test_single_room_produces_colored_building(self, tmp_path):
        # Simulate mesh_from_images output
        mesh_out = tmp_path / "mesh_output"
        mesh_out.mkdir()
        v, f = _make_room_box(cx=5, cz=4, w=3, d=2)
        c = _make_annotation_colors(len(v))
        _write_colored_ply(mesh_out / "room_annotated.ply", v, f, c)

        # Create floor plan
        fp = _make_floor_plan([
            ("living_room", "Living Room", [[0,0],[10,0],[10,8],[0,8]]),
        ])
        fp_path = str(tmp_path / "floor_plan_0.json")
        fp.save(fp_path)

        # Assemble
        config = BuildingConfig(
            name="Test House",
            n_floors=1,
            floors=[FloorConfig(
                floor_index=0,
                label="Ground Floor",
                height=2.8,
                rooms=[RoomPlacement(
                    room_id="living_room",
                    source_ply=str(mesh_out / "room_annotated.ply"),
                    label="Living Room",
                )],
                floor_plan_path=fp_path,
            )],
        )

        bld_out = str(tmp_path / "building_output")
        bv, bf, info = assemble_building(config, bld_out)

        # Verify building produced
        assert info["n_floors"] == 1
        assert len(bv) > 0
        assert Path(bld_out, "building.ply").exists()
        assert Path(bld_out, "building_annotated.ply").exists()

        # Verify colors survived
        _, _, bc = load_room_mesh(str(Path(bld_out) / "building.ply"))
        assert bc is not None
        # Red marker should be present
        red = (bc[:, 0] == 255) & (bc[:, 1] == 0) & (bc[:, 2] == 0)
        assert red.any(), "Red annotation color lost in building pipeline"

    def test_floor_plan_substrate_present(self, tmp_path):
        """Building should contain both structural floor plan AND room scan geometry."""
        mesh_out = tmp_path / "mesh_output"
        mesh_out.mkdir()
        v, f = _make_room_box(cx=5, cz=4, w=2, d=2)
        c = np.full((len(v), 4), [255, 0, 0, 255], dtype=np.uint8)  # all red room
        _write_colored_ply(mesh_out / "room_annotated.ply", v, f, c)

        fp = _make_floor_plan([
            ("room", "Room", [[0,0],[10,0],[10,8],[0,8]]),
        ])
        fp_path = str(tmp_path / "fp.json")
        fp.save(fp_path)

        room_scans = {"room": str(mesh_out / "room_annotated.ply")}
        mv, mf, mc, info = assemble_floor_from_plan(fp, room_scans)

        # Should have both structural (floor/ceiling/wall colors) and room (red) verts
        has_red = np.any((mc[:, 0] == 255) & (mc[:, 1] == 0))
        has_structural = np.any(
            ((mc[:, 0] == 160) & (mc[:, 1] == 140)) |  # floor brown
            ((mc[:, 0] == 200) & (mc[:, 1] == 210))     # ceiling blue
        )
        assert has_red, "Room scan geometry missing from assembly"
        assert has_structural, "Floor plan structural geometry missing from assembly"


# -- Multi-room handling --


class TestMultiRoomHandling:
    """Test behavior with multiple rooms in a floor plan."""

    def test_two_rooms_with_scans(self, tmp_path):
        """Two rooms, each with their own colored scan."""
        mesh_out = tmp_path / "scans"

        # Room 1: red
        r1_dir = mesh_out / "living_room"
        r1_dir.mkdir(parents=True)
        v1, f1 = _make_room_box(cx=5, cz=6, w=3, d=3)
        c1 = np.full((len(v1), 4), [255, 0, 0, 255], dtype=np.uint8)
        _write_colored_ply(r1_dir / "room_annotated.ply", v1, f1, c1)

        # Room 2: blue
        r2_dir = mesh_out / "kitchen"
        r2_dir.mkdir(parents=True)
        v2, f2 = _make_room_box(cx=15, cz=6, w=3, d=3)
        c2 = np.full((len(v2), 4), [0, 0, 255, 255], dtype=np.uint8)
        _write_colored_ply(r2_dir / "room_annotated.ply", v2, f2, c2)

        fp = _make_floor_plan([
            ("living_room", "Living Room", [[0,0],[10,0],[10,12],[0,12]]),
            ("kitchen", "Kitchen", [[10,0],[20,0],[20,12],[10,12]]),
        ])

        room_scans = {
            "living_room": str(r1_dir / "room_annotated.ply"),
            "kitchen": str(r2_dir / "room_annotated.ply"),
        }
        _, _, mc, info = assemble_floor_from_plan(fp, room_scans)

        assert info["n_rooms"] == 2
        has_red = np.any((mc[:, 0] == 255) & (mc[:, 1] == 0) & (mc[:, 2] == 0))
        has_blue = np.any((mc[:, 0] == 0) & (mc[:, 1] == 0) & (mc[:, 2] == 255))
        assert has_red, "Room 1 red color lost"
        assert has_blue, "Room 2 blue color lost"

    def test_multi_room_missing_scans_still_produces_structure(self, tmp_path):
        """Multi-room floor plan with no scans still produces structural geometry."""
        fp = _make_floor_plan([
            ("a", "Room A", [[0,0],[5,0],[5,5],[0,5]]),
            ("b", "Room B", [[5,0],[10,0],[10,5],[5,5]]),
        ])

        _, _, mc, info = assemble_floor_from_plan(fp, {})
        assert info["n_rooms"] == 0  # no room scans inserted
        assert mc is not None
        assert len(mc) > 0  # structural geometry exists

    def test_partial_scan_coverage(self, tmp_path):
        """Two rooms in plan, only one has a scan. Other gets structural only."""
        mesh_out = tmp_path / "scans"
        mesh_out.mkdir()
        v, f = _make_room_box(cx=2.5, cz=2.5, w=2, d=2)
        c = np.full((len(v), 4), [255, 128, 0, 255], dtype=np.uint8)  # orange
        _write_colored_ply(mesh_out / "room_a.ply", v, f, c)

        fp = _make_floor_plan([
            ("room_a", "Room A", [[0,0],[5,0],[5,5],[0,5]]),
            ("room_b", "Room B", [[5,0],[10,0],[10,5],[5,5]]),
        ])

        # Only room_a has a scan; room_b's file doesn't exist
        room_scans = {
            "room_a": str(mesh_out / "room_a.ply"),
            "room_b": str(mesh_out / "room_b.ply"),  # doesn't exist
        }
        _, _, mc, info = assemble_floor_from_plan(fp, room_scans)

        assert info["n_rooms"] == 1  # only room_a inserted
        has_orange = np.any((mc[:, 0] == 255) & (mc[:, 1] == 128))
        assert has_orange, "Room A orange color lost"


# -- Fallback behavior --


class TestFallbackBehavior:
    """Test pipeline when room_annotated.ply is missing."""

    def test_room_design_ply_works_as_source(self, tmp_path):
        """room_design.ply (no colors) can be used -- gets default grey."""
        mesh_out = tmp_path / "mesh"
        mesh_out.mkdir()
        v, f = _make_room_box(cx=5, cz=4, w=3, d=2)
        # Write without colors (simulating room_design.ply)
        with open(mesh_out / "room_design.ply", "w") as fh:
            fh.write("ply\nformat ascii 1.0\n")
            fh.write(f"element vertex {len(v)}\n")
            fh.write("property float x\nproperty float y\nproperty float z\n")
            fh.write(f"element face {len(f)}\n")
            fh.write("property list uchar int vertex_indices\nend_header\n")
            for vert in v:
                fh.write(f"{vert[0]:.6f} {vert[1]:.6f} {vert[2]:.6f}\n")
            for face in f:
                fh.write(f"3 {face[0]} {face[1]} {face[2]}\n")

        fp = _make_floor_plan([
            ("room", "Room", [[0,0],[10,0],[10,8],[0,8]]),
        ])
        room_scans = {"room": str(mesh_out / "room_design.ply")}

        _, _, mc, info = assemble_floor_from_plan(fp, room_scans)
        assert info["n_rooms"] == 1
        # Should have default grey for the uncolored room
        grey = (mc[:, 0] == 200) & (mc[:, 1] == 200) & (mc[:, 2] == 200)
        assert grey.any(), "Default grey not applied for colorless PLY"

    def test_empty_room_polygon_places_at_origin(self, tmp_path):
        """Room with empty polygon in floor plan gets placed at original coords."""
        mesh_out = tmp_path / "mesh"
        mesh_out.mkdir()
        v, f = _make_room_box(cx=0, cz=0, w=2, d=2)
        c = np.full((len(v), 4), [128, 128, 255, 255], dtype=np.uint8)
        _write_colored_ply(mesh_out / "room.ply", v, f, c)

        fp = FloorPlan(
            floor_index=0,
            label="Ground Floor",
            ceiling_height=2.8,
            perimeter=[[0,0],[10,0],[10,8],[0,8]],
            rooms=[RoomRegion(room_id="room", label="Room", polygon=[])],
        )

        room_scans = {"room": str(mesh_out / "room.ply")}
        mv, _, mc, info = assemble_floor_from_plan(fp, room_scans)

        assert info["n_rooms"] == 1
        # Room should be present (placed at original coords)
        has_blue = np.any((mc[:, 2] == 255) & (mc[:, 0] == 128))
        assert has_blue, "Room geometry not placed in assembly"


# -- Floor plan JSON roundtrip --


class TestFloorPlanHandoff:
    """Test that floor plan editor output is consumed correctly by assembly."""

    def test_floor_plan_json_roundtrip(self, tmp_path):
        """Save floor plan -> load -> assemble works end-to-end."""
        fp = FloorPlan(
            floor_index=0,
            label="Ground Floor",
            ceiling_height=2.8,
            perimeter=[[0,0],[15,0],[15,10],[0,10]],
            interior_walls=[InteriorWall(start=[8,0], end=[8,10])],
            rooms=[
                RoomRegion(room_id="lounge", label="Lounge",
                           polygon=[[0,0],[8,0],[8,10],[0,10]]),
                RoomRegion(room_id="study", label="Study",
                           polygon=[[8,0],[15,0],[15,10],[8,10]]),
            ],
        )

        fp_path = str(tmp_path / "floor_plan_0.json")
        fp.save(fp_path)

        loaded = FloorPlan.load(fp_path)
        assert loaded.n_rooms == 2
        assert loaded.get_room("lounge") is not None
        assert loaded.get_room("study") is not None

        # Assemble with the loaded floor plan (no room scans)
        _, _, mc, info = assemble_floor_from_plan(loaded, {})
        assert len(mc) > 0  # structural geometry produced
        assert info["assembly_mode"] == "floor_plan"
