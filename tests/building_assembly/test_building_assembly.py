"""Tests for building assembly -- multi-floor stacking, color preservation."""

import json
import numpy as np
import pytest
from pathlib import Path

from building_assembly.config import BuildingConfig, FloorConfig, RoomPlacement
from building_assembly.building import assemble_building


def _write_colored_ply(path, vertices, faces, colors):
    """Write a PLY with RGBA vertex colors for testing."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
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


def _make_room_box(h=2.8):
    """Create a simple box room mesh."""
    verts = np.array([
        [-2, 0, -1.5], [2, 0, -1.5], [2, 0, 1.5], [-2, 0, 1.5],
        [-2, h, -1.5], [2, h, -1.5], [2, h, 1.5], [-2, h, 1.5],
    ], dtype=np.float64)
    faces = np.array([
        [0, 1, 2], [0, 2, 3],
        [4, 6, 5], [4, 7, 6],
        [0, 4, 5], [0, 5, 1],
        [1, 5, 6], [1, 6, 2],
        [2, 6, 7], [2, 7, 3],
        [3, 7, 4], [3, 4, 0],
    ], dtype=np.int64)
    return verts, faces


class TestBuildingAssembly:
    def test_single_floor_default(self, tmp_path):
        """Default config is 1 floor."""
        verts, faces = _make_room_box()
        colors = np.full((len(verts), 4), [255, 100, 50, 255], dtype=np.uint8)
        ply_path = str(tmp_path / "room_annotated.ply")
        _write_colored_ply(ply_path, verts, faces, colors)

        config = BuildingConfig(
            name="Test House",
            n_floors=1,
            floors=[FloorConfig(
                floor_index=0,
                label="Ground Floor",
                rooms=[RoomPlacement(
                    room_id="room1",
                    source_ply=ply_path,
                    position=[0, 0],
                )],
            )],
        )
        assert config.n_floors == 1

        out_dir = str(tmp_path / "output")
        bv, bf, info = assemble_building(config, out_dir)

        assert info["n_floors"] == 1
        assert len(bv) > 0
        # Output files exist
        assert Path(out_dir, "building.ply").exists()
        assert Path(out_dir, "building_annotated.ply").exists()
        assert Path(out_dir, "building_info.json").exists()

    def test_colors_preserved_in_building_output(self, tmp_path):
        """RGBA colors from room_annotated.ply survive through to building.ply."""
        verts, faces = _make_room_box()
        # Distinctive orange color
        colors = np.full((len(verts), 4), [255, 128, 0, 255], dtype=np.uint8)
        ply_path = str(tmp_path / "room_annotated.ply")
        _write_colored_ply(ply_path, verts, faces, colors)

        config = BuildingConfig(
            name="Color Test",
            n_floors=1,
            floors=[FloorConfig(
                floor_index=0,
                rooms=[RoomPlacement(
                    room_id="room1",
                    source_ply=ply_path,
                    position=[0, 0],
                )],
            )],
        )

        out_dir = str(tmp_path / "output")
        assemble_building(config, out_dir)

        # Read building.ply and check colors
        from building_assembly.floor_assembly import load_room_mesh
        bv, bf, bc = load_room_mesh(str(Path(out_dir) / "building.ply"))
        assert bc is not None
        # Orange color should be present
        orange_mask = (bc[:, 0] == 255) & (bc[:, 1] == 128) & (bc[:, 2] == 0)
        assert orange_mask.any(), "Orange room color not found in building.ply"

    def test_annotated_building_preserves_room_colors(self, tmp_path):
        """building_annotated.ply should have room colors + annotation markers."""
        verts, faces = _make_room_box()
        # Red room
        colors = np.full((len(verts), 4), [255, 0, 0, 255], dtype=np.uint8)
        ply_path = str(tmp_path / "room.ply")
        _write_colored_ply(ply_path, verts, faces, colors)

        config = BuildingConfig(
            name="Annotated Test",
            n_floors=1,
            floors=[FloorConfig(
                floor_index=0,
                rooms=[RoomPlacement(
                    room_id="room1",
                    source_ply=ply_path,
                    position=[0, 0],
                )],
            )],
        )

        out_dir = str(tmp_path / "output")
        assemble_building(config, out_dir)

        from building_assembly.floor_assembly import load_room_mesh
        av, af, ac = load_room_mesh(str(Path(out_dir) / "building_annotated.ply"))
        assert ac is not None
        # Original red room colors should be present
        red_mask = (ac[:, 0] == 255) & (ac[:, 1] == 0) & (ac[:, 2] == 0)
        assert red_mask.any(), "Room red color not in building_annotated.ply"
        # Plus annotation colors (compass blue, green, scale bar black)
        unique_colors = set(map(tuple, ac.tolist()))
        assert len(unique_colors) > 2, "Building annotations should add extra colors"

    def test_building_config_default_one_floor(self):
        """BuildingConfig defaults to 1 floor."""
        config = BuildingConfig()
        assert config.n_floors == 1
