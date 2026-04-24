"""Tests for scale normalization -- per-room scale_to_meters computation,
legend attachment, and the CLI override parser."""

import json
import numpy as np
import pytest

from mesh_from_images.scale_normalization import (
    ScaleBlock, compute_scale_to_meters, add_scale_to_legend,
    read_scale_from_legend, scale_override_from_cli,
    DEFAULT_CEILING_PRIOR, CEILING_PLAUSIBLE_RANGE,
)


# -- compute_scale_to_meters --


class TestComputeScale:
    def test_prior_based_scale(self):
        # Detected 2.0 m, prior 2.7 m -> scale = 1.35
        b = compute_scale_to_meters(detected_ceiling=2.0)
        assert b.method == "prior_ceiling"
        assert b.confidence == "medium"
        assert b.scale_to_meters == pytest.approx(1.35, abs=0.001)
        assert b.reference_value == DEFAULT_CEILING_PRIOR
        assert b.reference_what == "ceiling_height"
        assert b.detected_value == pytest.approx(2.0)

    def test_user_ceiling_takes_priority(self):
        b = compute_scale_to_meters(detected_ceiling=2.0, user_ceiling=2.5)
        assert b.method == "user_ceiling"
        assert b.confidence == "high"
        assert b.scale_to_meters == pytest.approx(1.25, abs=0.001)

    def test_zero_detected_returns_none_method(self):
        b = compute_scale_to_meters(detected_ceiling=0.0)
        assert b.method == "none"
        assert b.scale_to_meters == 1.0
        assert b.warning is not None

    def test_negative_detected_returns_none(self):
        b = compute_scale_to_meters(detected_ceiling=-1.0)
        assert b.method == "none"

    def test_implausible_ceiling_flagged(self):
        # 5 m ceiling is outside [1.8, 4.5]
        b = compute_scale_to_meters(detected_ceiling=5.0)
        assert b.confidence == "low"
        assert b.warning is not None
        assert "plausible range" in b.warning

    def test_too_short_ceiling_flagged(self):
        b = compute_scale_to_meters(detected_ceiling=1.0)
        assert b.confidence == "low"
        assert b.warning is not None

    def test_extreme_scale_flagged(self):
        # Detected 0.2 m with user 2.7 -> scale = 13.5x -- way past the cap
        b = compute_scale_to_meters(detected_ceiling=0.2, user_ceiling=2.7)
        assert b.confidence == "low"

    def test_prior_override(self):
        # User says 3.0 m is the prior (vaulted ceilings)
        b = compute_scale_to_meters(detected_ceiling=2.0, prior_ceiling=3.0)
        assert b.reference_value == 3.0
        assert b.scale_to_meters == pytest.approx(1.5)


# -- ScaleBlock round-trip --


class TestScaleBlockIO:
    def test_round_trip(self):
        b = ScaleBlock(
            scale_to_meters=1.35, method="prior_ceiling", confidence="medium",
            reference_value=2.7, reference_what="ceiling_height",
            detected_value=2.0, warning=None)
        d = b.to_dict()
        b2 = ScaleBlock.from_dict(d)
        assert b2.scale_to_meters == pytest.approx(1.35)
        assert b2.method == "prior_ceiling"
        assert b2.confidence == "medium"

    def test_round_trip_with_warning(self):
        b = ScaleBlock(
            scale_to_meters=0.5, method="user_ceiling", confidence="low",
            reference_value=2.0, reference_what="ceiling_height",
            detected_value=4.0, warning="suspicious height")
        d = b.to_dict()
        assert d["warning"] == "suspicious height"
        b2 = ScaleBlock.from_dict(d)
        assert b2.warning == "suspicious height"

    def test_no_warning_is_absent(self):
        """ScaleBlock with no warning should omit the key."""
        b = ScaleBlock(
            scale_to_meters=1.0, method="none", confidence="high",
            reference_value=0.0, reference_what="ceiling_height",
            detected_value=0.0)
        d = b.to_dict()
        assert "warning" not in d


# -- add_scale_to_legend --


def _legend(ceiling_height: float) -> dict:
    return {
        "timestamp": "now",
        "room": {
            "n_walls": 4,
            "polygon_2d": [[0, 0], [4, 0], [4, 3], [0, 3]],
            "room_height": ceiling_height,
            "ceiling_height": ceiling_height,
            "floor_height": 0.0,
            "wall_lengths": [4, 3, 4, 3],
            "floor_area": 12.0,
        },
    }


class TestAddScaleToLegend:
    def test_adds_scale_block(self):
        legend = _legend(2.0)
        add_scale_to_legend(legend)
        assert "scale" in legend
        assert legend["scale"]["scale_to_meters"] == pytest.approx(1.35, abs=0.001)
        assert legend["scale"]["method"] == "prior_ceiling"

    def test_user_ceiling_respected(self):
        legend = _legend(2.0)
        add_scale_to_legend(legend, user_ceiling=2.5)
        assert legend["scale"]["method"] == "user_ceiling"
        assert legend["scale"]["scale_to_meters"] == pytest.approx(1.25, abs=0.001)

    def test_normalize_false_emits_none_method(self):
        legend = _legend(2.0)
        add_scale_to_legend(legend, normalize=False)
        assert legend["scale"]["method"] == "none"
        assert legend["scale"]["scale_to_meters"] == 1.0

    def test_missing_room_height_handled(self):
        legend = {"room": {}}
        add_scale_to_legend(legend)
        assert legend["scale"]["method"] == "none"


# -- read_scale_from_legend --


class TestReadScale:
    def test_reads_from_dict(self):
        legend = {"scale": {"scale_to_meters": 1.25, "method": "user_ceiling"}}
        assert read_scale_from_legend(legend) == pytest.approx(1.25)

    def test_missing_scale_returns_one(self):
        assert read_scale_from_legend({}) == 1.0
        assert read_scale_from_legend({"room": {}}) == 1.0

    def test_reads_from_file(self, tmp_path):
        path = tmp_path / "legend.json"
        path.write_text(json.dumps({
            "scale": {"scale_to_meters": 0.7, "method": "user_ceiling"},
        }))
        assert read_scale_from_legend(str(path)) == pytest.approx(0.7)

    def test_missing_file_returns_one(self):
        assert read_scale_from_legend("/does/not/exist.json") == 1.0


# -- scale_override_from_cli --


class TestScaleOverrideCli:
    def test_parses_valid(self):
        room, scale = scale_override_from_cli("kitchen=1.25")
        assert room == "kitchen"
        assert scale == pytest.approx(1.25)

    def test_strips_whitespace(self):
        room, scale = scale_override_from_cli(" bedroom = 0.9 ")
        assert room == "bedroom"
        assert scale == pytest.approx(0.9)

    def test_rejects_no_equals(self):
        with pytest.raises(ValueError, match="room_id=VALUE"):
            scale_override_from_cli("kitchen")

    def test_rejects_non_numeric(self):
        with pytest.raises(ValueError):
            scale_override_from_cli("kitchen=abc")


# -- End-to-end: layout editor applies scale --


class TestLayoutImport:
    def _write_room_dir(self, root, room_id, polygon, scale_to_meters=None):
        """Create a minimal room directory with a legend + fake PLY."""
        d = root / room_id
        d.mkdir(parents=True)
        legend = {
            "room": {
                "n_walls": len(polygon),
                "polygon_2d": polygon,
                "room_height": 2.0,
                "wall_lengths": [1.0] * len(polygon),
                "floor_area": 10.0,
            },
        }
        if scale_to_meters is not None:
            legend["scale"] = {
                "scale_to_meters": scale_to_meters,
                "method": "prior_ceiling",
                "confidence": "medium",
                "reference_value": 2.7,
                "reference_what": "ceiling_height",
                "detected_value": 2.0,
            }
        (d / "room_legend.json").write_text(json.dumps(legend))
        # Fake PLY (required for RoomShape.scan_path assignment)
        (d / "room_design.ply").write_text("ply\n")
        return d

    def test_applies_scale_to_polygon(self, tmp_path):
        from building_assembly.room_layout import import_rooms_from_scans
        self._write_room_dir(
            tmp_path, "r1",
            polygon=[[0, 0], [4, 0], [4, 3], [0, 3]],
            scale_to_meters=1.5,
        )
        rooms = import_rooms_from_scans(str(tmp_path))
        assert len(rooms) == 1
        pts = np.array(rooms[0].polygon)
        # Original 4x3 room scaled by 1.5 -> 6x4.5
        assert pts[:, 0].max() - pts[:, 0].min() == pytest.approx(6.0)
        assert pts[:, 1].max() - pts[:, 1].min() == pytest.approx(4.5)
        # area scaled by 1.5^2 = 2.25
        assert rooms[0].area == pytest.approx(22.5, abs=0.01)

    def test_legacy_legend_without_scale_unchanged(self, tmp_path):
        from building_assembly.room_layout import import_rooms_from_scans
        self._write_room_dir(
            tmp_path, "legacy",
            polygon=[[0, 0], [4, 0], [4, 3], [0, 3]],
            scale_to_meters=None,  # no scale block
        )
        rooms = import_rooms_from_scans(str(tmp_path))
        pts = np.array(rooms[0].polygon)
        assert pts[:, 0].max() - pts[:, 0].min() == pytest.approx(4.0)
        assert rooms[0].area == pytest.approx(10.0)

    def test_apply_scale_false_disables(self, tmp_path):
        from building_assembly.room_layout import import_rooms_from_scans
        self._write_room_dir(
            tmp_path, "r1",
            polygon=[[0, 0], [4, 0], [4, 3], [0, 3]],
            scale_to_meters=1.5,
        )
        rooms = import_rooms_from_scans(str(tmp_path), apply_scale=False)
        pts = np.array(rooms[0].polygon)
        assert pts[:, 0].max() - pts[:, 0].min() == pytest.approx(4.0)
