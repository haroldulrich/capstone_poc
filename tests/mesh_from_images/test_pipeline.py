"""Tests for the mesh_from_images pipeline modules."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from mesh_from_images.config import MeshFromImagesConfig
from mesh_from_images.classifier import classify_gaussians
from mesh_from_images.flattener import flatten_structural
from mesh_from_images.room_bounds import compute_room_bounds, is_inside_room
from mesh_from_images.quality_gate import FrameQuality, evaluate_frame
from mesh_from_images.io_utils import save_colored_point_cloud, load_ply_points, save_ply_mesh
from mesh_from_images.pipeline import GroundingState, MeshFromImages


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_planes():
    """Three orthogonal planes forming a room corner."""
    return [
        {"normal": np.array([1.0, 0.0, 0.0]), "offset": 0.0, "manhattan_axis": 0},
        {"normal": np.array([1.0, 0.0, 0.0]), "offset": 5.0, "manhattan_axis": 0},
        {"normal": np.array([0.0, 1.0, 0.0]), "offset": 0.0, "manhattan_axis": 1},
        {"normal": np.array([0.0, 1.0, 0.0]), "offset": 4.0, "manhattan_axis": 1},
        {"normal": np.array([0.0, 0.0, 1.0]), "offset": 0.0, "manhattan_axis": 2},
        {"normal": np.array([0.0, 0.0, 1.0]), "offset": 3.0, "manhattan_axis": 2},
    ]


@pytest.fixture
def R_identity():
    return np.eye(3)


@pytest.fixture
def sample_splat():
    """Minimal Gaussian splat dict for testing."""
    n = 100
    rng = np.random.default_rng(42)
    return {
        "xyz": rng.uniform(-1, 6, (n, 3)).astype(np.float32),
        "scale": rng.normal(-3, 1, (n, 3)).astype(np.float32),
        "rotation": np.tile(np.array([1, 0, 0, 0], dtype=np.float32), (n, 1)),
        "sh_dc": rng.uniform(-1, 1, (n, 3)).astype(np.float32),
        "sh_rest": np.zeros((n, 0), dtype=np.float32),
        "opacity": rng.uniform(-3, 3, n).astype(np.float32),
    }


# ---------------------------------------------------------------------------
# Classifier tests
# ---------------------------------------------------------------------------

class TestClassifier:
    def test_points_on_plane_are_structural(self, sample_planes):
        """Points exactly on a plane should be classified as structural."""
        # Points on the x=0 plane
        xyz = np.array([
            [0.0, 1.0, 1.0],
            [0.0, 2.0, 2.0],
            [0.0, 3.0, 1.5],
        ])
        is_struct, nearest, min_dist = classify_gaussians(xyz, sample_planes, 0.3)
        assert is_struct.all()
        np.testing.assert_array_equal(nearest, [0, 0, 0])
        np.testing.assert_array_almost_equal(min_dist, [0.0, 0.0, 0.0])

    def test_points_far_from_planes_are_objects(self, sample_planes):
        """Points in the middle of the room should be objects."""
        xyz = np.array([
            [2.5, 2.0, 1.5],  # center of room
            [2.0, 2.0, 1.5],
        ])
        is_struct, _, min_dist = classify_gaussians(xyz, sample_planes, 0.3)
        assert not is_struct.any()
        assert (min_dist > 0.3).all()

    def test_threshold_boundary(self, sample_planes):
        """Points just inside/outside threshold should classify correctly."""
        xyz = np.array([
            [0.29, 2.0, 1.5],  # 0.29 from x=0 plane -> structural
            [0.31, 2.0, 1.5],  # 0.31 from x=0 plane -> object
        ])
        is_struct, _, _ = classify_gaussians(xyz, sample_planes, 0.3)
        assert is_struct[0] == True
        assert is_struct[1] == False

    def test_nearest_plane_assignment(self, sample_planes):
        """Each point should be assigned to its closest plane."""
        xyz = np.array([
            [0.1, 2.0, 1.5],   # closest to plane 0 (x=0)
            [4.9, 2.0, 1.5],   # closest to plane 1 (x=5)
            [2.5, 0.1, 1.5],   # closest to plane 2 (y=0)
            [2.5, 3.9, 1.5],   # closest to plane 3 (y=4)
        ])
        _, nearest, _ = classify_gaussians(xyz, sample_planes, 0.3)
        assert nearest[0] == 0
        assert nearest[1] == 1
        assert nearest[2] == 2
        assert nearest[3] == 3

    def test_empty_input(self, sample_planes):
        """Should handle empty point arrays."""
        xyz = np.zeros((0, 3))
        is_struct, nearest, min_dist = classify_gaussians(xyz, sample_planes, 0.3)
        assert len(is_struct) == 0
        assert len(nearest) == 0
        assert len(min_dist) == 0


# ---------------------------------------------------------------------------
# Flattener tests
# ---------------------------------------------------------------------------

class TestFlattener:
    def test_structural_points_projected_onto_plane(self, sample_planes):
        """Structural points should be moved exactly onto their nearest plane."""
        n = 5
        # Points near x=0 plane but slightly off
        xyz = np.array([
            [0.1, 1.0, 1.0],
            [-0.05, 2.0, 2.0],
            [0.2, 3.0, 1.5],
            [4.85, 2.0, 1.0],  # near x=5 plane
            [2.5, 0.15, 1.5],  # near y=0 plane
        ], dtype=np.float32)

        splat = {
            "xyz": xyz,
            "scale": np.zeros((n, 3), dtype=np.float32),
            "rotation": np.tile(np.array([1, 0, 0, 0], dtype=np.float32), (n, 1)),
            "sh_dc": np.ones((n, 3), dtype=np.float32),
            "sh_rest": np.zeros((n, 0), dtype=np.float32),
            "opacity": np.zeros(n, dtype=np.float32),
        }

        is_struct, nearest, _ = classify_gaussians(xyz, sample_planes, 0.3)
        result = flatten_structural(splat, is_struct, nearest, sample_planes)

        # Points that were structural should now lie exactly on their plane
        for i in range(n):
            if is_struct[i]:
                plane = sample_planes[nearest[i]]
                normal = np.array(plane["normal"])
                offset = plane["offset"]
                dist = abs(np.dot(result["xyz"][i], normal) - offset)
                assert dist < 1e-5, f"Point {i} not on plane: dist={dist}"

    def test_object_points_unchanged(self, sample_planes):
        """Non-structural points should not be modified."""
        n = 3
        xyz = np.array([
            [2.5, 2.0, 1.5],
            [2.0, 2.0, 1.5],
            [3.0, 2.0, 1.5],
        ], dtype=np.float32)

        splat = {
            "xyz": xyz.copy(),
            "scale": np.zeros((n, 3), dtype=np.float32),
            "rotation": np.tile(np.array([1, 0, 0, 0], dtype=np.float32), (n, 1)),
            "sh_dc": np.ones((n, 3), dtype=np.float32),
            "sh_rest": np.zeros((n, 0), dtype=np.float32),
            "opacity": np.zeros(n, dtype=np.float32),
        }

        is_struct = np.array([False, False, False])
        nearest = np.array([0, 0, 0])

        result = flatten_structural(splat, is_struct, nearest, sample_planes)
        np.testing.assert_array_equal(result["xyz"], xyz)

    def test_color_preserved(self, sample_planes):
        """SH DC coefficients should be preserved after flattening."""
        n = 3
        xyz = np.array([[0.1, 1.0, 1.0], [0.2, 2.0, 2.0], [2.5, 2.0, 1.5]], dtype=np.float32)
        sh_dc = np.array([[0.5, 0.3, 0.1], [0.2, 0.7, 0.4], [0.9, 0.1, 0.3]], dtype=np.float32)

        splat = {
            "xyz": xyz,
            "scale": np.zeros((n, 3), dtype=np.float32),
            "rotation": np.tile(np.array([1, 0, 0, 0], dtype=np.float32), (n, 1)),
            "sh_dc": sh_dc.copy(),
            "sh_rest": np.zeros((n, 0), dtype=np.float32),
            "opacity": np.zeros(n, dtype=np.float32),
        }

        is_struct = np.array([True, True, False])
        nearest = np.array([0, 0, 0])

        result = flatten_structural(splat, is_struct, nearest, sample_planes)
        np.testing.assert_array_equal(result["sh_dc"], sh_dc)

    def test_scale_dampened(self, sample_planes):
        """Structural Gaussians should have dampened scales."""
        n = 2
        xyz = np.array([[0.1, 1.0, 1.0], [2.5, 2.0, 1.5]], dtype=np.float32)
        original_scale = np.array([[-3.0, -3.0, -3.0], [-3.0, -3.0, -3.0]], dtype=np.float32)

        splat = {
            "xyz": xyz,
            "scale": original_scale.copy(),
            "rotation": np.tile(np.array([1, 0, 0, 0], dtype=np.float32), (n, 1)),
            "sh_dc": np.zeros((n, 3), dtype=np.float32),
            "sh_rest": np.zeros((n, 0), dtype=np.float32),
            "opacity": np.zeros(n, dtype=np.float32),
        }

        is_struct = np.array([True, False])
        nearest = np.array([0, 0])

        result = flatten_structural(splat, is_struct, nearest, sample_planes, scale_dampen=0.5)

        # Structural point should have dampened scale
        expected_dampen = np.log(0.5).astype(np.float32)
        np.testing.assert_array_almost_equal(
            result["scale"][0], original_scale[0] + expected_dampen, decimal=5
        )
        # Object point unchanged
        np.testing.assert_array_equal(result["scale"][1], original_scale[1])


# ---------------------------------------------------------------------------
# Room bounds tests
# ---------------------------------------------------------------------------

class TestRoomBounds:
    def test_bounds_from_planes(self, sample_planes, R_identity):
        """Bounds should span plane offsets plus margin."""
        bounds_min, bounds_max = compute_room_bounds(sample_planes, R_identity, margin=0.5)
        # axis 0: offsets 0, 5 -> bounds [-0.5, 5.5]
        assert bounds_min[0] == pytest.approx(-0.5)
        assert bounds_max[0] == pytest.approx(5.5)
        # axis 1: offsets 0, 4 -> bounds [-0.5, 4.5]
        assert bounds_min[1] == pytest.approx(-0.5)
        assert bounds_max[1] == pytest.approx(4.5)
        # axis 2: offsets 0, 3 -> bounds [-0.5, 3.5]
        assert bounds_min[2] == pytest.approx(-0.5)
        assert bounds_max[2] == pytest.approx(3.5)

    def test_inside_room(self, sample_planes, R_identity):
        """Points inside room should be True, outside False."""
        bounds_min, bounds_max = compute_room_bounds(sample_planes, R_identity, margin=0.5)

        xyz = np.array([
            [2.5, 2.0, 1.5],   # inside
            [10.0, 2.0, 1.5],  # outside x
            [2.5, -5.0, 1.5],  # outside y
            [0.0, 0.0, 0.0],   # on edge, inside (>= -0.5)
        ])

        inside = is_inside_room(xyz, R_identity, bounds_min, bounds_max)
        assert inside[0] == True
        assert inside[1] == False
        assert inside[2] == False
        assert inside[3] == True

    def test_margin_zero(self, sample_planes, R_identity):
        """With zero margin, bounds should exactly match plane offsets."""
        bounds_min, bounds_max = compute_room_bounds(sample_planes, R_identity, margin=0.0)
        assert bounds_min[0] == pytest.approx(0.0)
        assert bounds_max[0] == pytest.approx(5.0)


# ---------------------------------------------------------------------------
# Quality gate tests
# ---------------------------------------------------------------------------

class TestQualityGate:
    def test_accept_good_frame(self, sample_planes, R_identity):
        """Frame with enough Gaussians inside room should be accepted."""
        bounds_min, bounds_max = compute_room_bounds(sample_planes, R_identity, margin=0.5)
        # All points inside room
        xyz = np.array([
            [2.5, 2.0, 1.5],
            [1.0, 1.0, 1.0],
            [3.0, 3.0, 2.0],
        ])
        is_struct = np.array([True, False, False])

        fq = evaluate_frame(
            xyz, is_struct, R_identity, bounds_min, bounds_max,
            frame_idx=0, n_correspondences=50, min_inside_count=1,
        )
        assert fq.accepted
        assert fq.n_inside == 3
        assert fq.n_outside == 0

    def test_accept_despite_many_outside(self, sample_planes, R_identity):
        """Frame should be accepted if enough Gaussians are inside, even with many outside."""
        bounds_min, bounds_max = compute_room_bounds(sample_planes, R_identity, margin=0.5)
        # 3 inside, 7 outside -- 70% outside but 3 inside meets min_inside_count=2
        inside_pts = np.array([[2.5, 2.0, 1.5], [1.0, 1.0, 1.0], [3.0, 3.0, 2.0]])
        outside_pts = np.array([[100, 100, 100]] * 7)
        xyz = np.vstack([inside_pts, outside_pts])
        is_struct = np.zeros(10, dtype=bool)

        fq = evaluate_frame(
            xyz, is_struct, R_identity, bounds_min, bounds_max,
            frame_idx=0, n_correspondences=50, min_inside_count=2,
        )
        assert fq.accepted
        assert fq.n_inside == 3

    def test_reject_hard_outside_threshold(self, sample_planes, R_identity):
        """Frame with virtually 100% outside should be hard rejected (bad pose)."""
        bounds_min, bounds_max = compute_room_bounds(sample_planes, R_identity, margin=0.5)
        # 1 inside, 99 outside = 99% outside, exceeds 0.99 threshold
        inside_pts = np.array([[2.5, 2.0, 1.5]])
        outside_pts = np.array([[100, 100, 100]] * 99)
        xyz = np.vstack([inside_pts, outside_pts])
        is_struct = np.zeros(100, dtype=bool)

        fq = evaluate_frame(
            xyz, is_struct, R_identity, bounds_min, bounds_max,
            frame_idx=0, n_correspondences=50, outside_room_reject=0.98,
        )
        assert not fq.accepted
        assert "outside" in fq.reason

    def test_reject_too_few_inside(self, sample_planes, R_identity):
        """Frame should be rejected if too few Gaussians inside room."""
        bounds_min, bounds_max = compute_room_bounds(sample_planes, R_identity, margin=0.5)
        # 2 inside, 3 outside -- but min_inside_count=5
        xyz = np.array([
            [2.5, 2.0, 1.5],
            [1.0, 1.0, 1.0],
            [100, 100, 100],
            [-50, -50, -50],
            [200, 0, 0],
        ])
        is_struct = np.zeros(5, dtype=bool)

        fq = evaluate_frame(
            xyz, is_struct, R_identity, bounds_min, bounds_max,
            frame_idx=0, n_correspondences=50, min_inside_count=5,
        )
        assert not fq.accepted
        assert "too few inside" in fq.reason

    def test_reject_low_correspondences(self, sample_planes, R_identity):
        """Frame with too few correspondences should be rejected."""
        bounds_min, bounds_max = compute_room_bounds(sample_planes, R_identity, margin=0.5)
        xyz = np.array([[2.5, 2.0, 1.5]])
        is_struct = np.array([False])

        fq = evaluate_frame(
            xyz, is_struct, R_identity, bounds_min, bounds_max,
            frame_idx=0, n_correspondences=5, min_inside_count=1,
            min_correspondences=20,
        )
        assert not fq.accepted
        assert "correspondences" in fq.reason

    def test_to_dict(self, sample_planes, R_identity):
        """FrameQuality should serialize to dict."""
        bounds_min, bounds_max = compute_room_bounds(sample_planes, R_identity, margin=0.5)
        xyz = np.array([[2.5, 2.0, 1.5]])
        is_struct = np.array([False])

        fq = evaluate_frame(
            xyz, is_struct, R_identity, bounds_min, bounds_max,
            frame_idx=0, n_correspondences=50,
        )
        d = fq.to_dict()
        assert "frame_idx" in d
        assert "accepted" in d
        assert "outside_ratio" in d


# ---------------------------------------------------------------------------
# IO utils tests
# ---------------------------------------------------------------------------

class TestIOUtils:
    def test_save_and_load_point_cloud(self, tmp_path):
        """Round-trip save/load of point cloud."""
        pts = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float64)
        path = str(tmp_path / "test.ply")
        save_colored_point_cloud(path, pts)

        loaded = load_ply_points(path)
        np.testing.assert_array_almost_equal(loaded, pts, decimal=5)

    def test_save_colored_point_cloud(self, tmp_path):
        """Colored point cloud should include RGB in header."""
        pts = np.array([[1.0, 2.0, 3.0]], dtype=np.float64)
        colors = np.array([[255, 0, 128]], dtype=np.uint8)
        path = str(tmp_path / "colored.ply")
        save_colored_point_cloud(path, pts, colors)

        with open(path) as f:
            content = f.read()
        assert "property uchar red" in content
        assert "255 0 128" in content

    def test_save_mesh(self, tmp_path):
        """Mesh PLY should have vertex and face elements."""
        verts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float64)
        faces = np.array([[0, 1, 2]], dtype=np.int32)
        path = str(tmp_path / "mesh.ply")
        save_ply_mesh(path, verts, faces)

        with open(path) as f:
            content = f.read()
        assert "element vertex 3" in content
        assert "element face 1" in content
        assert "3 0 1 2" in content


# ---------------------------------------------------------------------------
# Config tests
# ---------------------------------------------------------------------------

class TestConfig:
    def test_defaults(self):
        """Config should have sensible defaults."""
        cfg = MeshFromImagesConfig()
        assert cfg.plane_distance_threshold == 0.3
        assert cfg.min_opacity == -2.0
        assert cfg.flatten_scale_dampen == 0.5
        assert cfg.room_margin == 0.5
        assert cfg.max_frames == 0
        assert cfg.min_correspondences == 20
        assert cfg.min_inside_count == 500
        assert cfg.outside_room_reject == 0.99
        assert cfg.dedup_voxel_size == -1

    def test_custom_values(self):
        """Config should accept custom values."""
        cfg = MeshFromImagesConfig(
            plane_distance_threshold=0.5,
            max_frames=10,
            output_dir="/custom/path",
        )
        assert cfg.plane_distance_threshold == 0.5
        assert cfg.max_frames == 10
        assert cfg.output_dir == "/custom/path"


# ---------------------------------------------------------------------------
# GroundingState tests
# ---------------------------------------------------------------------------

class TestGroundingState:
    def test_default_ungrounded(self):
        g = GroundingState()
        assert not g.is_grounded
        assert g.vertical_axis is None
        assert g.floor_plane_idx is None
        assert g.ceiling_plane_idx is None

    def test_grounded_with_roles(self):
        g = GroundingState(
            vertical_axis=1,
            floor_offset_world=5.0,
            plane_roles=["wall", "wall", "floor", "ceiling"],
        )
        assert g.is_grounded
        assert g.vertical_axis == 1
        assert g.floor_offset_world == 5.0
        assert g.floor_plane_idx == 2
        assert g.ceiling_plane_idx == 3

    def test_no_floor_role(self):
        g = GroundingState(
            vertical_axis=2,
            floor_offset_world=0.0,
            plane_roles=["wall", "wall", "wall", "ceiling"],
        )
        assert g.is_grounded
        assert g.floor_plane_idx is None
        assert g.ceiling_plane_idx == 3

    def test_load_planes_populates_grounding(self, tmp_path):
        planes_data = {
            "manhattan_frame": np.eye(3).tolist(),
            "vertical_axis": 1,
            "floor_offset_world": 3.5,
            "planes": [
                {"normal": [1, 0, 0], "offset": -2.0, "manhattan_axis": 0,
                 "inlier_count": 50, "confidence": 0.8, "role": "wall"},
                {"normal": [0, 1, 0], "offset": 0.0, "manhattan_axis": 1,
                 "inlier_count": 60, "confidence": 0.9, "role": "floor"},
                {"normal": [0, 1, 0], "offset": 2.8, "manhattan_axis": 1,
                 "inlier_count": 40, "confidence": 0.7, "role": "ceiling"},
                {"normal": [0, 0, 1], "offset": 5.0, "manhattan_axis": 2,
                 "inlier_count": 55, "confidence": 0.85, "role": "wall"},
            ],
        }
        planes_json = str(tmp_path / "planes.json")
        with open(planes_json, "w") as f:
            json.dump(planes_data, f)

        pipeline = MeshFromImages()
        planes, R = pipeline._load_planes(planes_json)

        assert len(planes) == 4
        g = pipeline.grounding
        assert g.is_grounded
        assert g.vertical_axis == 1
        assert g.floor_offset_world == 3.5
        assert g.floor_plane_idx == 1
        assert g.ceiling_plane_idx == 2
        assert g.plane_roles == ["wall", "floor", "ceiling", "wall"]

    def test_load_planes_without_grounding_fields(self, tmp_path):
        """Backwards compatible: old planes.json without grounding fields."""
        planes_data = {
            "manhattan_frame": np.eye(3).tolist(),
            "planes": [
                {"normal": [1, 0, 0], "offset": 2.0, "manhattan_axis": 0,
                 "inlier_count": 50, "confidence": 0.8},
                {"normal": [0, 1, 0], "offset": 1.0, "manhattan_axis": 1,
                 "inlier_count": 60, "confidence": 0.9},
            ],
        }
        planes_json = str(tmp_path / "planes.json")
        with open(planes_json, "w") as f:
            json.dump(planes_data, f)

        pipeline = MeshFromImages()
        planes, R = pipeline._load_planes(planes_json)

        assert len(planes) == 2
        assert not pipeline.grounding.is_grounded
        assert pipeline.grounding.plane_roles == [None, None]
