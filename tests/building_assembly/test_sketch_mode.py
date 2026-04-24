"""Tests for sketch-mode data model + scan-to-sketch fit algorithm."""

import json
import numpy as np
import pytest

from building_assembly.room_layout import (
    RoomShape, RoomLayout,
    make_sketch_rectangle,
    fit_scan_to_sketch,
    apply_fit_to_sketch,
    match_sketches_to_scans,
)


# -- make_sketch_rectangle --


class TestMakeSketchRectangle:
    def test_produces_4_vertex_closed_polygon(self):
        sk = make_sketch_rectangle("r1", "Room 1", (0, 0), (4, 3))
        assert len(sk.polygon) == 4
        assert sk.is_sketch is True
        assert sk.sketch_size == [4.0, 3.0]
        assert sk.n_walls == 4

    def test_polygon_is_local_coords_centered_at_origin(self):
        sk = make_sketch_rectangle("r1", "R", (10, 5), (4, 3))
        pts = np.array(sk.polygon)
        # Local polygon should be centered at (0, 0) regardless of world center
        assert np.allclose(pts.mean(axis=0), [0, 0], atol=1e-9)
        # World center goes into position
        assert sk.position == [10.0, 5.0]

    def test_size_matches_bounds(self):
        sk = make_sketch_rectangle("r", "R", (0, 0), (6, 2.5))
        pts = np.array(sk.polygon)
        w = pts[:, 0].max() - pts[:, 0].min()
        d = pts[:, 1].max() - pts[:, 1].min()
        assert w == pytest.approx(6.0)
        assert d == pytest.approx(2.5)

    def test_area_and_wall_lengths(self):
        sk = make_sketch_rectangle("r", "R", (0, 0), (4, 3))
        assert sk.area == pytest.approx(12.0)
        assert sk.wall_lengths == [4, 3, 4, 3]

    def test_transformed_polygon_respects_position_and_rotation(self):
        sk = make_sketch_rectangle("r", "R", (10, 5), (4, 3), rotation_deg=90.0)
        tp = sk.transformed_polygon
        # Rotated 90 deg CCW around (0,0) then translated to (10, 5): a 4x3 rectangle
        # becomes a 3x4 footprint.
        w = tp[:, 0].max() - tp[:, 0].min()
        d = tp[:, 1].max() - tp[:, 1].min()
        assert w == pytest.approx(3.0, abs=1e-6)
        assert d == pytest.approx(4.0, abs=1e-6)
        assert tp.mean(axis=0)[0] == pytest.approx(10.0, abs=1e-6)
        assert tp.mean(axis=0)[1] == pytest.approx(5.0, abs=1e-6)


# -- fit_scan_to_sketch --


def _rotate(pts: np.ndarray, deg: float, center=(0, 0)) -> np.ndarray:
    c = np.asarray(center, dtype=np.float64)
    a = np.radians(deg)
    cos_a, sin_a = np.cos(a), np.sin(a)
    rel = pts - c
    out = np.column_stack([
        rel[:, 0] * cos_a - rel[:, 1] * sin_a,
        rel[:, 0] * sin_a + rel[:, 1] * cos_a,
    ])
    return out + c


class TestFitScanToSketch:
    def test_identity_fit_exact_match(self):
        sk = make_sketch_rectangle("r", "R", (0, 0), (4, 3))
        # Scan polygon is identical to sketch polygon (both in local coords).
        result = fit_scan_to_sketch(sk, sk.polygon)
        assert result["ok"] is True
        assert result["residual"] == pytest.approx(0.0, abs=1e-6)
        assert result["scale"] == pytest.approx(1.0, abs=1e-6)

    def test_rotated_scan_recovers_zero_residual(self):
        sk = make_sketch_rectangle("r", "R", (0, 0), (4, 3))
        scan = _rotate(np.array(sk.polygon), 37.0).tolist()
        result = fit_scan_to_sketch(sk, scan)
        assert result["ok"] is True
        assert result["residual"] < 1e-6

    def test_translated_scan_recovers_zero_residual(self):
        sk = make_sketch_rectangle("r", "R", (0, 0), (4, 3))
        # Scan with its centroid offset by (100, 50) in its own local frame.
        scan_arr = np.array(sk.polygon) + np.array([100.0, 50.0])
        result = fit_scan_to_sketch(sk, scan_arr.tolist())
        assert result["ok"] is True
        assert result["residual"] < 1e-6
        # new_position should equal the sketch's world position (unchanged).
        assert result["new_position"] == sk.position

    def test_scaled_scan_uniform_scale_recovered(self):
        sk = make_sketch_rectangle("r", "R", (0, 0), (4, 3))
        scan = (np.array(sk.polygon) * 2.5).tolist()
        result = fit_scan_to_sketch(sk, scan, allow_scale=True)
        assert result["ok"] is True
        # scale factor is sketch_diam / scan_diam = 1/2.5 = 0.4
        assert result["scale"] == pytest.approx(0.4, abs=1e-6)
        assert result["residual"] < 1e-6

    def test_rotated_scaled_translated_scan(self):
        sk = make_sketch_rectangle("r", "R", (0, 0), (4, 3))
        pts = np.array(sk.polygon) * 1.3
        pts = _rotate(pts, 55.0)
        pts = pts + np.array([20.0, -10.0])
        result = fit_scan_to_sketch(sk, pts.tolist(), allow_scale=True)
        assert result["ok"] is True
        assert result["scale"] == pytest.approx(1.0 / 1.3, abs=1e-6)
        assert result["residual"] < 1e-6

    def test_extreme_scale_reports_not_ok(self):
        sk = make_sketch_rectangle("r", "R", (0, 0), (4, 3))
        # Scan 10x larger -> scale factor 0.1, outside [1/3, 3] window.
        scan = (np.array(sk.polygon) * 10.0).tolist()
        result = fit_scan_to_sketch(sk, scan, allow_scale=True)
        assert result["ok"] is False
        assert "scale" in result["reason"]

    def test_no_allow_scale_keeps_scale_one(self):
        sk = make_sketch_rectangle("r", "R", (0, 0), (4, 3))
        scan = (np.array(sk.polygon) * 1.5).tolist()
        result = fit_scan_to_sketch(sk, scan, allow_scale=False)
        assert result["scale"] == 1.0
        # With no scale adjustment, the residual is nonzero because the
        # rectangles differ in size.
        assert result["residual"] > 0.0

    def test_l_shaped_scan_returns_residual_and_does_not_crash(self):
        sk = make_sketch_rectangle("r", "R", (0, 0), (6, 5))
        # L-shaped scan that does not perfectly match the sketch rectangle.
        scan = [[0, 0], [6, 0], [6, 3], [3, 3], [3, 5], [0, 5]]
        result = fit_scan_to_sketch(sk, scan, allow_scale=True)
        # Should not crash, returns finite residual.
        assert np.isfinite(result["residual"])
        assert len(result["new_polygon"]) == len(scan)

    def test_sketch_without_size_returns_not_ok(self):
        sk = RoomShape(room_id="r", label="R", polygon=[[0, 0], [1, 0], [1, 1], [0, 1]])
        # Not a sketch -- no sketch_size.
        result = fit_scan_to_sketch(sk, sk.polygon)
        assert result["ok"] is False

    def test_180_degree_ambiguity_both_work(self):
        sk = make_sketch_rectangle("r", "R", (0, 0), (4, 3))
        # Rotate 180 deg: a rectangle rotated 180 deg is identical to itself
        # (up to vertex ordering) -- the best-fit should pick whichever
        # branch has the smaller residual.
        scan = _rotate(np.array(sk.polygon), 180.0).tolist()
        result = fit_scan_to_sketch(sk, scan)
        assert result["residual"] < 1e-6


# -- apply_fit_to_sketch --


class TestApplyFitToSketch:
    def test_clears_sketch_flag_and_records_residual(self):
        sk = make_sketch_rectangle("r", "R", (5, 5), (4, 3))
        scan = (np.array(sk.polygon) * 1.2).tolist()
        result = fit_scan_to_sketch(sk, scan)
        apply_fit_to_sketch(sk, result, scan_path="x.ply", legend_path="x.json")
        assert sk.is_sketch is False
        assert sk.scan_path == "x.ply"
        assert sk.legend_path == "x.json"
        assert sk.fit_residual == pytest.approx(result["residual"], abs=1e-9)

    def test_preserves_world_position(self):
        sk = make_sketch_rectangle("r", "R", (10, 5), (4, 3), rotation_deg=45)
        pos_before = list(sk.position)
        rot_before = sk.rotation_deg
        scan = np.array(sk.polygon).tolist()
        result = fit_scan_to_sketch(sk, scan)
        apply_fit_to_sketch(sk, result)
        assert sk.position == pos_before
        assert sk.rotation_deg == rot_before


# -- match_sketches_to_scans --


class TestMatchSketchesToScans:
    def test_exact_id_match(self):
        sketches = [make_sketch_rectangle("kitchen", "Kitchen", (0, 0), (4, 3))]
        scans = [RoomShape(room_id="kitchen", label="k", polygon=[[0, 0], [1, 0], [1, 1], [0, 1]])]
        matched, un_sk, un_sc = match_sketches_to_scans(sketches, scans)
        assert len(matched) == 1
        assert un_sk == [] and un_sc == []

    def test_fuzzy_label_match(self):
        sketches = [make_sketch_rectangle("r1", "Living Room", (0, 0), (4, 3))]
        scans = [RoomShape(room_id="scan_a", label="livingroom",
                           polygon=[[0, 0], [1, 0], [1, 1], [0, 1]])]
        matched, un_sk, un_sc = match_sketches_to_scans(sketches, scans)
        assert len(matched) == 1
        assert matched[0][0].room_id == "r1"
        assert matched[0][1].room_id == "scan_a"

    def test_unmatched_reported(self):
        sketches = [make_sketch_rectangle("a", "A", (0, 0), (4, 3))]
        scans = [RoomShape(room_id="b", label="B", polygon=[[0, 0], [1, 0], [1, 1], [0, 1]])]
        matched, un_sk, un_sc = match_sketches_to_scans(sketches, scans)
        assert matched == []
        assert len(un_sk) == 1 and len(un_sc) == 1


# -- Round-trip JSON --


class TestJSONRoundTrip:
    def test_sketch_fields_round_trip_through_to_dict(self):
        sk = make_sketch_rectangle("r", "R", (1, 2), (4, 3), rotation_deg=30)
        sk.fit_residual = 0.12
        d = sk.to_dict()
        assert d["is_sketch"] is True
        assert d["sketch_size"] == [4.0, 3.0]
        assert d["fit_residual"] == pytest.approx(0.12)

        sk2 = RoomShape.from_dict(d)
        assert sk2.is_sketch is True
        assert sk2.sketch_size == [4.0, 3.0]
        assert sk2.fit_residual == pytest.approx(0.12)

    def test_layout_save_and_load_preserves_sketch_fields(self, tmp_path):
        layout = RoomLayout(
            rooms=[
                make_sketch_rectangle("a", "A", (0, 0), (4, 3)),
                make_sketch_rectangle("b", "B", (5, 0), (3, 3)),
            ],
            label="SketchLayout",
        )
        path = tmp_path / "sketch.json"
        layout.save(str(path))

        loaded = RoomLayout.load(str(path))
        assert loaded.label == "SketchLayout"
        assert all(r.is_sketch for r in loaded.rooms)
        assert loaded.rooms[0].sketch_size == [4.0, 3.0]
        assert loaded.rooms[1].room_id == "b"

    def test_headless_fit_end_to_end(self, tmp_path):
        """--fit --no-gui path: sketch -> scan dir -> fitted layout."""
        from building_assembly.room_layout_editor import headless_fit

        # Build a sketch layout and save it.
        sketch_layout = RoomLayout(
            rooms=[make_sketch_rectangle("kitchen", "Kitchen", (0, 0), (4, 3))],
            label="Sketch",
        )
        sketch_path = tmp_path / "sketch.json"
        sketch_layout.save(str(sketch_path))

        # Build a fake scans directory with one matching room_legend.json.
        scans_root = tmp_path / "scans"
        kitchen_dir = scans_root / "kitchen"
        kitchen_dir.mkdir(parents=True)
        # Rotated 30 deg scan polygon (still a 4x3 rectangle).
        rect = np.array([[-2, -1.5], [2, -1.5], [2, 1.5], [-2, 1.5]])
        rotated = _rotate(rect, 30.0).tolist()
        legend = {
            "room": {
                "polygon_2d": rotated,
                "floor_area": 12.0,
                "n_walls": 4,
                "wall_lengths": [4, 3, 4, 3],
            }
        }
        with open(kitchen_dir / "room_legend.json", "w") as f:
            json.dump(legend, f)
        # The scan_path doesn't have to exist on disk for fit purposes.

        output_path = tmp_path / "fitted.json"
        summary = headless_fit(
            str(sketch_path), str(scans_root), str(output_path), verbose=False)

        assert summary["n_matched"] == 1
        assert summary["n_fit"] == 1
        assert summary["n_unmatched_sketches"] == 0
        assert summary["flagged"] == []

        fitted = RoomLayout.load(str(output_path))
        assert len(fitted.rooms) == 1
        assert fitted.rooms[0].is_sketch is False
        assert fitted.rooms[0].fit_residual == pytest.approx(0.0, abs=1e-6)

    def test_older_json_without_sketch_fields_loads_with_defaults(self):
        """Backwards-compat: JSON files saved before sketch mode should still load."""
        old_dict = {
            "label": "Old",
            "ceiling_height": 2.8,
            "rooms": [{
                "room_id": "r1",
                "label": "Room 1",
                "polygon": [[0, 0], [4, 0], [4, 3], [0, 3]],
                "area": 12.0,
                "n_walls": 4,
                "wall_lengths": [4, 3, 4, 3],
                "position": [0, 0],
                "rotation_deg": 0,
            }],
        }
        loaded = RoomLayout.from_dict(old_dict)
        assert loaded.rooms[0].is_sketch is False
        assert loaded.rooms[0].sketch_size is None
        assert loaded.rooms[0].fit_residual is None
