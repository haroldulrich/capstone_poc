"""Tests for RoomVolume protocol, RoomMesh, and RoomCube protocol methods."""

import json
import numpy as np
import pytest
from pathlib import Path

from room_cube import RoomCube
from room_volume import RoomMesh, RoomVolume, room_cube_to_room_mesh

# RoomMesh operations require trimesh (not available on system Python 3.14)
try:
    import trimesh
    HAS_TRIMESH = True
except ImportError:
    HAS_TRIMESH = False

requires_trimesh = pytest.mark.skipif(not HAS_TRIMESH, reason="trimesh not installed")


def _make_unit_cube_mesh():
    """Create a RoomMesh from a unit cube centered at origin."""
    vertices = np.array([
        [-0.5, -0.5, -0.5],
        [ 0.5, -0.5, -0.5],
        [ 0.5,  0.5, -0.5],
        [-0.5,  0.5, -0.5],
        [-0.5, -0.5,  0.5],
        [ 0.5, -0.5,  0.5],
        [ 0.5,  0.5,  0.5],
        [-0.5,  0.5,  0.5],
    ], dtype=np.float64)

    faces = np.array([
        [0, 2, 1], [0, 3, 2],  # -Z
        [4, 5, 6], [4, 6, 7],  # +Z
        [0, 1, 5], [0, 5, 4],  # -Y
        [2, 3, 7], [2, 7, 6],  # +Y
        [0, 4, 7], [0, 7, 3],  # -X
        [1, 2, 6], [1, 6, 5],  # +X
    ], dtype=np.int64)

    return RoomMesh(vertices=vertices, faces=faces, vertical_axis=1)


def _make_l_shaped_mesh():
    """Create an L-shaped room mesh (two overlapping boxes).

    Layout (top-down, Y is up):
        Z: -1 to 1 for X in [-1, 1]
        Z: -1 to 0 for X in [1, 2]   (the short arm)
    Height: Y from 0 to 1
    """
    # 12 vertices for L-shape floor plan extruded vertically
    verts = np.array([
        # Floor (Y=0)
        [-1, 0, -1],  # 0
        [ 1, 0, -1],  # 1
        [ 2, 0, -1],  # 2
        [ 2, 0,  0],  # 3
        [ 1, 0,  0],  # 4
        [ 1, 0,  1],  # 5
        [-1, 0,  1],  # 6
        [-1, 0,  0],  # 7 (not needed for simple version, but keeps it clean)
        # Ceiling (Y=1) -- same XZ, Y=1
        [-1, 1, -1],  # 8
        [ 1, 1, -1],  # 9
        [ 2, 1, -1],  # 10
        [ 2, 1,  0],  # 11
        [ 1, 1,  0],  # 12
        [ 1, 1,  1],  # 13
        [-1, 1,  1],  # 14
        [-1, 1,  0],  # 15
    ], dtype=np.float64)

    # Triangulate the L-shape faces
    faces = []

    # Floor (Y=0) -- L-shape polygon: 0,1,4,5,6  and  1,2,3,4
    # Main rect: 0,1,4,5,6
    faces += [[0, 1, 4], [0, 4, 5], [0, 5, 6]]
    # Arm rect: 1,2,3,4
    faces += [[1, 2, 3], [1, 3, 4]]

    # Ceiling (Y=1) -- same but reversed winding, offset by 8
    faces += [[8, 12, 9], [8, 13, 12], [8, 14, 13]]
    faces += [[9, 11, 10], [9, 12, 11]]

    # Walls -- connect floor to ceiling edges
    # Outer wall segments (going around the L perimeter)
    wall_edges = [(0,1), (1,2), (2,3), (3,4), (4,5), (5,6), (6,0)]
    for a, b in wall_edges:
        a2, b2 = a + 8, b + 8
        faces += [[a, b, b2], [a, b2, a2]]

    faces = np.array(faces, dtype=np.int64)
    return RoomMesh(vertices=verts, faces=faces, vertical_axis=1)


@requires_trimesh
class TestRoomMeshContainment:
    """Test point-in-mesh containment via RoomMesh.is_inside."""

    @pytest.fixture
    def cube_mesh(self):
        return _make_unit_cube_mesh()

    def test_center_is_inside(self, cube_mesh):
        pts = np.array([[0, 0, 0]], dtype=np.float64)
        assert cube_mesh.is_inside(pts)[0]

    def test_outside_is_outside(self, cube_mesh):
        pts = np.array([[2, 2, 2]], dtype=np.float64)
        assert not cube_mesh.is_inside(pts)[0]

    def test_multiple_points(self, cube_mesh):
        pts = np.array([
            [0, 0, 0],       # inside
            [0.4, 0.4, 0.4], # inside (near corner)
            [1.0, 0, 0],     # outside
            [-1.0, 0, 0],    # outside
        ], dtype=np.float64)
        result = cube_mesh.is_inside(pts)
        assert result[0]  # center
        assert result[1]  # near corner
        assert not result[2]  # outside +X
        assert not result[3]  # outside -X

    def test_l_shaped_room(self):
        mesh = _make_l_shaped_mesh()
        pts = np.array([
            [0, 0.5, 0],      # inside main body
            [1.5, 0.5, -0.5], # inside arm
            [1.5, 0.5, 0.5],  # outside (corner of L)
            [3, 0.5, 0],      # far outside
        ], dtype=np.float64)
        result = mesh.is_inside(pts)
        assert result[0], "Main body should be inside"
        assert result[1], "Arm should be inside"
        assert not result[2], "L corner should be outside"
        assert not result[3], "Far point should be outside"


@requires_trimesh
class TestRoomMeshSurfaceDistance:
    """Test distance_to_surface for RoomMesh."""

    @pytest.fixture
    def cube_mesh(self):
        return _make_unit_cube_mesh()

    def test_point_on_face_zero_distance(self, cube_mesh):
        # Point on the +X face
        pts = np.array([[0.5, 0, 0]], dtype=np.float64)
        dists, face_idx = cube_mesh.distance_to_surface(pts)
        assert dists[0] < 0.01

    def test_point_inside_positive_distance(self, cube_mesh):
        pts = np.array([[0, 0, 0]], dtype=np.float64)
        dists, face_idx = cube_mesh.distance_to_surface(pts)
        assert dists[0] == pytest.approx(0.5, abs=0.01)  # center to any face

    def test_point_outside_positive_distance(self, cube_mesh):
        pts = np.array([[1.0, 0, 0]], dtype=np.float64)
        dists, face_idx = cube_mesh.distance_to_surface(pts)
        assert dists[0] == pytest.approx(0.5, abs=0.01)  # 1.0 - 0.5 face


@requires_trimesh
class TestRoomMeshProjection:
    """Test project_onto_surface for RoomMesh."""

    @pytest.fixture
    def cube_mesh(self):
        return _make_unit_cube_mesh()

    def test_projects_onto_nearest_face(self, cube_mesh):
        # Point above +Y face
        pts = np.array([[0, 1.0, 0]], dtype=np.float64)
        dists, face_idx = cube_mesh.distance_to_surface(pts)
        projected, normals = cube_mesh.project_onto_surface(pts, face_idx)
        # Should project to Y=0.5
        assert projected[0, 1] == pytest.approx(0.5, abs=0.05)


class TestRoomCubeProtocol:
    """Test that RoomCube satisfies the RoomVolume protocol methods."""

    @pytest.fixture
    def cube(self):
        return RoomCube(
            bounds_min=np.array([-1, -1, -1], dtype=np.float64),
            bounds_max=np.array([1, 1, 1], dtype=np.float64),
            R_manhattan=np.eye(3, dtype=np.float64),
            vertical_axis=1,
        )

    def test_distance_to_surface_center(self, cube):
        pts = np.array([[0, 0, 0]], dtype=np.float64)
        dists, face_idx = cube.distance_to_surface(pts)
        assert dists[0] == pytest.approx(1.0, abs=0.01)  # center to any face of [-1,1]^3

    def test_distance_to_surface_near_face(self, cube):
        pts = np.array([[0.9, 0, 0]], dtype=np.float64)
        dists, face_idx = cube.distance_to_surface(pts)
        assert dists[0] == pytest.approx(0.1, abs=0.01)  # 0.1 from +X face

    def test_project_onto_surface(self, cube):
        pts = np.array([[1.5, 0, 0]], dtype=np.float64)
        dists, face_idx = cube.distance_to_surface(pts)
        projected, normals = cube.project_onto_surface(pts, face_idx)
        # Should project to X=1.0 (the +X face)
        assert projected[0, 0] == pytest.approx(1.0, abs=0.01)

    def test_bounding_planes_count(self, cube):
        normals, offsets = cube._bounding_planes()
        assert normals.shape == (6, 3)
        assert offsets.shape == (6,)


@requires_trimesh
class TestRoomCubeToMesh:
    """Test conversion from RoomCube to RoomMesh."""

    def test_equivalence_containment(self):
        cube = RoomCube(
            bounds_min=np.array([-2, -1, -3], dtype=np.float64),
            bounds_max=np.array([2, 1, 3], dtype=np.float64),
            R_manhattan=np.eye(3, dtype=np.float64),
            vertical_axis=1,
        )
        mesh = room_cube_to_room_mesh(cube)

        # Random test points
        np.random.seed(42)
        pts = np.random.uniform(-4, 4, (1000, 3))

        cube_inside = cube.is_inside(pts)
        mesh_inside = mesh.is_inside(pts)

        # Should agree on almost all points (boundary cases may differ slightly)
        agreement = np.mean(cube_inside == mesh_inside)
        assert agreement > 0.95, f"Only {agreement:.1%} agreement between cube and mesh containment"

    def test_mesh_has_correct_geometry(self):
        cube = RoomCube(
            bounds_min=np.array([0, 0, 0], dtype=np.float64),
            bounds_max=np.array([1, 1, 1], dtype=np.float64),
            R_manhattan=np.eye(3, dtype=np.float64),
        )
        mesh = room_cube_to_room_mesh(cube)
        assert len(mesh.vertices) == 8
        assert len(mesh.faces) == 12


@requires_trimesh
class TestRoomMeshSerialization:
    """Test RoomMesh serialization round-trip."""

    def test_inline_roundtrip(self):
        mesh = _make_unit_cube_mesh()
        d = mesh.to_dict()
        assert d["type"] == "mesh"
        assert "vertices" in d

        restored = RoomMesh.from_dict(d)
        assert len(restored.vertices) == len(mesh.vertices)
        assert len(restored.faces) == len(mesh.faces)
        np.testing.assert_allclose(restored.vertices, mesh.vertices)

    def test_summary(self):
        mesh = _make_unit_cube_mesh()
        s = mesh.summary()
        assert "RoomMesh" in s
        assert "8 vertices" in s
        assert "12 faces" in s

    def test_ply_roundtrip(self, tmp_path):
        """Save to PLY and reload."""
        import trimesh
        mesh = _make_unit_cube_mesh()
        ply_path = str(tmp_path / "test_room.ply")
        tm = trimesh.Trimesh(vertices=mesh.vertices, faces=mesh.faces)
        tm.export(ply_path)

        loaded = RoomMesh.from_ply(ply_path, vertical_axis=1)
        assert len(loaded.vertices) == 8
        assert loaded.mesh_path == ply_path


class TestRoomVolumeProtocol:
    """Test that both RoomCube and RoomMesh satisfy the RoomVolume protocol."""

    def test_room_cube_is_room_volume(self):
        cube = RoomCube(
            bounds_min=np.zeros(3),
            bounds_max=np.ones(3),
            R_manhattan=np.eye(3),
        )
        assert isinstance(cube, RoomVolume)

    @requires_trimesh
    def test_room_mesh_is_room_volume(self):
        mesh = _make_unit_cube_mesh()
        assert isinstance(mesh, RoomVolume)
