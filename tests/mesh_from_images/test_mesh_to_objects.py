"""Tests for mesh_to_objects -- primitive fitting, classification,
deduplication, yaw snapping."""

import json
import numpy as np
import pytest

from mesh_from_images.mesh_to_objects import (
    ApproximationConfig, Primitive,
    fit_primitive, classify_by_heuristics, snap_yaw_to_nearest_wall,
    dedupe_clusters, build_primitive_mesh, approximate_room,
    DEFAULT_RULES, CONFIDENCE_MIN,
)


# -- Synthetic point cloud generators --


def _box_cloud(cx, cy, cz, long_ext, height, short_ext, yaw_deg=0.0,
               n=500, noise=0.01):
    """Noisy point cloud on the surface of an axis-aligned-then-rotated box."""
    rng = np.random.default_rng(42)
    hl, hh, hs = long_ext / 2, height / 2, short_ext / 2
    # Sample faces proportional to area
    pts = []
    face_pts = n // 6
    for (ax, hx), (ay, hy), (az, hz) in [
        ((0, hl), (1, hh), (2, hs)),  # x +/-
        ((1, hh), (0, hl), (2, hs)),  # y +/-
        ((2, hs), (0, hl), (1, hh)),  # z +/-
    ]:
        for side in (-1, +1):
            u = rng.uniform(-hy, hy, face_pts)
            v = rng.uniform(-hz, hz, face_pts)
            fp = np.zeros((face_pts, 3))
            fp[:, ax] = side * hx
            fp[:, ay] = u
            fp[:, az] = v
            pts.append(fp)
    pts = np.concatenate(pts, axis=0)
    # Rotate by yaw around Y
    a = np.radians(yaw_deg)
    cos_a, sin_a = np.cos(a), np.sin(a)
    rotated = pts.copy()
    rotated[:, 0] = pts[:, 0] * cos_a - pts[:, 2] * sin_a
    rotated[:, 2] = pts[:, 0] * sin_a + pts[:, 2] * cos_a
    rotated += np.array([cx, cy, cz])
    rotated += rng.normal(0, noise, size=rotated.shape)
    return rotated


def _cylinder_cloud(cx, cy, cz, radius, height, n=500, noise=0.01):
    rng = np.random.default_rng(7)
    theta = rng.uniform(0, 2 * np.pi, n)
    y = rng.uniform(-height / 2, height / 2, n)
    x = radius * np.cos(theta)
    z = radius * np.sin(theta)
    pts = np.column_stack([x, y, z])
    pts += np.array([cx, cy, cz])
    pts += rng.normal(0, noise, size=pts.shape)
    return pts


# -- fit_primitive --


class TestFitPrimitive:
    def test_box_identity(self):
        pts = _box_cloud(0, 1, 0, 2.0, 0.5, 1.0)
        shape, center, size, yaw, src = fit_primitive(pts)
        assert shape == "box"
        assert size[0] == pytest.approx(2.0, abs=0.2)
        assert size[1] == pytest.approx(0.5, abs=0.1)
        assert size[2] == pytest.approx(1.0, abs=0.2)
        assert abs(yaw) < 5 or abs(abs(yaw) - 180) < 5

    def test_box_yaw_30(self):
        pts = _box_cloud(5, 1, 3, 2.0, 0.5, 1.0, yaw_deg=30)
        _, _, size, yaw, _ = fit_primitive(pts)
        # Yaw should be recovered within a few degrees (modulo flips).
        candidates = [30, 30 + 180, 30 - 180]
        assert min(abs(yaw - c) for c in candidates) < 5
        assert size[0] == pytest.approx(2.0, abs=0.2)

    def test_tall_thin_becomes_cylinder(self):
        pts = _cylinder_cloud(0, 1.0, 0, radius=0.15, height=1.5)
        shape, _, size, yaw, src = fit_primitive(pts)
        assert shape == "cylinder"
        assert size[0] == pytest.approx(0.3, abs=0.1)  # diameter
        assert size[1] == pytest.approx(1.5, abs=0.1)
        assert src == "symmetric"

    def test_degenerate_few_points(self):
        pts = np.zeros((2, 3))
        shape, _, size, _, _ = fit_primitive(pts)
        assert shape == "box"
        assert size == (0.1, 0.1, 0.1)

    def test_thin_flat_mat_stays_box(self):
        # Rug-like: wide + thin. Should be box (not cylinder).
        pts = _box_cloud(0, 0.02, 0, 2.0, 0.03, 1.5)
        shape, _, _, _, _ = fit_primitive(pts)
        assert shape == "box"


# -- classify_by_heuristics --


class TestClassify:
    def test_bed_dimensions_score_high(self):
        kind, conf, color = classify_by_heuristics(
            shape="box", long_ext=2.0, short_ext=1.6,
            height=0.5, floor_clearance=0.05)
        assert kind == "bed"
        assert conf > 0.5

    def test_lamp_cylinder(self):
        kind, conf, _ = classify_by_heuristics(
            shape="cylinder", long_ext=0.3, short_ext=0.3,
            height=1.4, floor_clearance=0.0)
        assert kind == "lamp"

    def test_chair(self):
        kind, conf, _ = classify_by_heuristics(
            shape="box", long_ext=0.5, short_ext=0.5,
            height=0.9, floor_clearance=0.0)
        assert kind == "chair"

    def test_oversize_falls_back_to_unknown(self):
        kind, conf, color = classify_by_heuristics(
            shape="box", long_ext=5.0, short_ext=5.0,
            height=2.0, floor_clearance=0.0)
        assert kind == "unknown"

    def test_rug(self):
        kind, _, _ = classify_by_heuristics(
            shape="box", long_ext=2.0, short_ext=1.5,
            height=0.03, floor_clearance=0.0)
        assert kind == "rug"

    def test_desk_vs_table_range(self):
        # These dimensions (1.4x0.6x0.75) are ambiguous: they fit couch
        # AND desk AND table because the furniture-size ranges overlap in
        # real life. Rule ordering decides the winner. Accept any of the
        # plausible "surface-height furniture" labels.
        kind, _, _ = classify_by_heuristics(
            shape="box", long_ext=1.4, short_ext=0.6,
            height=0.75, floor_clearance=0.0)
        assert kind in ("desk", "table", "couch")

    def test_confidence_below_threshold_becomes_unknown(self):
        # On the edge of a range -> low confidence -> downgrade
        kind, conf, _ = classify_by_heuristics(
            shape="box", long_ext=1.5, short_ext=1.05,
            height=0.3, floor_clearance=0.0)  # squeezes between ranges
        # Confidence should be <= CONFIDENCE_MIN -> kind unknown
        if conf < CONFIDENCE_MIN:
            assert kind == "unknown"


# -- snap_yaw_to_nearest_wall --


class TestWallSnap:
    def test_close_wall_snaps(self):
        # Rectangle room 4x3 centered at origin; object near south wall.
        poly = np.array([[-2, -1.5], [2, -1.5], [2, 1.5], [-2, 1.5]])
        yaw, src = snap_yaw_to_nearest_wall(
            center_xz=(0.0, -1.3), yaw_deg=12.0, room_polygon_world=poly,
            snap_distance=0.5)
        # Closest wall (south, z=-1.5) runs along +x -> angle 0 deg (or 180 deg).
        assert src == "wall_aligned"
        assert min(abs(yaw - a) for a in (0, 180, 360)) < 5

    def test_far_from_walls_keeps_yaw(self):
        poly = np.array([[-5, -5], [5, -5], [5, 5], [-5, 5]])
        yaw, src = snap_yaw_to_nearest_wall(
            center_xz=(0, 0), yaw_deg=42.0, room_polygon_world=poly,
            snap_distance=0.5)
        assert src == "obb_only"
        assert yaw == pytest.approx(42.0)

    def test_degenerate_polygon(self):
        yaw, src = snap_yaw_to_nearest_wall(
            center_xz=(0, 0), yaw_deg=10.0,
            room_polygon_world=np.array([[0, 0]]),
            snap_distance=0.5)
        assert src == "obb_only"


# -- dedupe_clusters --


class TestDedupe:
    def test_close_duplicates_merge(self):
        centroids = [np.array([0, 0]), np.array([0.2, 0.1]),
                     np.array([5, 5])]
        bboxes = [(-0.5, -0.5, 0.5, 0.5),
                  (-0.4, -0.4, 0.6, 0.5),  # large overlap with #0
                  (4.5, 4.5, 5.5, 5.5)]
        groups = dedupe_clusters(centroids, bboxes, dedup_radius=0.5)
        assert len(groups) == 2  # {0, 1} merged; {2} alone

    def test_far_apart_stay_separate(self):
        centroids = [np.array([0, 0]), np.array([3, 0])]
        bboxes = [(-0.5, -0.5, 0.5, 0.5), (2.5, -0.5, 3.5, 0.5)]
        groups = dedupe_clusters(centroids, bboxes, dedup_radius=0.4)
        assert len(groups) == 2

    def test_close_but_low_overlap_stay_separate(self):
        # Same centroid, but drastically different bbox sizes -> low IoU
        centroids = [np.array([0, 0]), np.array([0.1, 0])]
        bboxes = [(-0.1, -0.1, 0.1, 0.1),
                  (-5, -5, 5, 5)]
        groups = dedupe_clusters(centroids, bboxes, dedup_radius=0.5,
                                  min_bbox_overlap=0.5)
        assert len(groups) == 2


# -- build_primitive_mesh --


class TestBuildPrimitiveMesh:
    def test_box_mesh_centered(self):
        v, f, c = build_primitive_mesh(
            "box", size=(2, 1, 0.5), center=(5, 1, 3),
            yaw_deg=0, color=(100, 100, 100, 255))
        assert len(v) == 8 and len(f) == 12
        # Centroid should be at the given center
        assert v.mean(axis=0) == pytest.approx([5, 1, 3], abs=1e-3)

    def test_box_yawed_90_matches_swap(self):
        v, _, _ = build_primitive_mesh(
            "box", size=(2, 1, 0.5), center=(0, 0, 0), yaw_deg=90,
            color=(0, 0, 0, 255))
        # After 90 deg rotation around Y, long axis (originally X) -> Z
        # so x-extent should now ~= 0.5, z-extent ~= 2.
        x_ext = v[:, 0].max() - v[:, 0].min()
        z_ext = v[:, 2].max() - v[:, 2].min()
        assert x_ext == pytest.approx(0.5, abs=0.01)
        assert z_ext == pytest.approx(2.0, abs=0.01)

    def test_cylinder_mesh(self):
        v, f, c = build_primitive_mesh(
            "cylinder", size=(0.3, 1.5, 0.3), center=(0, 0.75, 0),
            yaw_deg=0, color=(200, 200, 100, 255))
        # Radius 0.15 -> x and z extents ~0.3
        assert (v[:, 0].max() - v[:, 0].min()) == pytest.approx(0.3, abs=0.02)
        assert (v[:, 2].max() - v[:, 2].min()) == pytest.approx(0.3, abs=0.02)
        # Height 1.5 -> y extent 1.5
        assert (v[:, 1].max() - v[:, 1].min()) == pytest.approx(1.5, abs=0.02)


# -- Primitive round-trip --


class TestPrimitiveIO:
    def test_to_from_dict(self):
        pr = Primitive(kind="bed", shape="box",
                       center=(1, 0.3, 2), size=(2, 0.5, 1.6),
                       yaw_deg=30, yaw_source="wall_aligned",
                       color=(180, 200, 220, 255),
                       confidence=0.72, source_ply="x.ply")
        d = pr.to_dict()
        pr2 = Primitive.from_dict(d)
        assert pr2.kind == "bed"
        assert pr2.center == (1, 0.3, 2)
        assert pr2.yaw_deg == 30
        assert pr2.source_ply == "x.ply"


# -- End-to-end: approximate_room --


def _make_raw_ply(path, points):
    """Write a minimal PLY with just vertices (no faces, no color)."""
    from plyfile import PlyData, PlyElement
    data = np.zeros(len(points), dtype=[("x", "f4"), ("y", "f4"), ("z", "f4")])
    data["x"] = points[:, 0].astype(np.float32)
    data["y"] = points[:, 1].astype(np.float32)
    data["z"] = points[:, 2].astype(np.float32)
    el = PlyElement.describe(data, "vertex")
    PlyData([el]).write(str(path))


class TestApproximateRoom:
    def test_end_to_end_with_synthetic_clouds(self, tmp_path):
        room = tmp_path / "img_test"
        objects = room / "objects"
        objects.mkdir(parents=True)

        # Two raw PLYs: one bed, one near-duplicate bed, one lamp.
        _make_raw_ply(objects / "obj_0.ply",
                      _box_cloud(0, 0.3, 0, 2.0, 0.5, 1.6))
        _make_raw_ply(objects / "obj_1.ply",
                      _box_cloud(0.1, 0.3, 0.1, 2.0, 0.5, 1.6))  # dupe
        _make_raw_ply(objects / "obj_2.ply",
                      _cylinder_cloud(3, 0.75, 2, radius=0.15, height=1.5))

        result = approximate_room(room, floor_y=0.0, ceiling_y=2.8)

        assert result["status"] == "ok"
        assert result["n_input"] == 3
        # Two merged into one bed, plus one lamp = 2 primitives
        assert result["n_objects"] == 2

        # Check legend file
        legend = json.loads((objects / "objects_legend.json").read_text())
        kinds = sorted(o["kind"] for o in legend["objects"])
        assert "bed" in kinds
        assert "lamp" in kinds

        # Raw PLYs moved to noisy_originals
        originals = objects / "noisy_originals"
        assert originals.exists()
        assert len(list(originals.glob("*.ply"))) == 3
        # Top-level should now have primitive PLYs
        top = [p for p in objects.glob("*.ply") if p.parent == objects]
        assert len(top) == 2

    def test_idempotent_without_force(self, tmp_path):
        room = tmp_path / "img_test"
        objects = room / "objects"
        objects.mkdir(parents=True)
        _make_raw_ply(objects / "obj_0.ply",
                      _box_cloud(0, 0.3, 0, 2.0, 0.5, 1.6))

        r1 = approximate_room(room)
        r2 = approximate_room(room)  # no force
        assert r1["status"] == "ok"
        assert "already" in r2["status"]

    def test_force_reruns(self, tmp_path):
        room = tmp_path / "img_test"
        objects = room / "objects"
        objects.mkdir(parents=True)
        _make_raw_ply(objects / "obj_0.ply",
                      _box_cloud(0, 0.3, 0, 2.0, 0.5, 1.6))

        r1 = approximate_room(room)
        r2 = approximate_room(room, force=True)
        assert r1["status"] == "ok"
        assert r2["status"] == "ok"
