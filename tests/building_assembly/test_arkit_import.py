"""Tests for the ARKit session ingestion path.

These run end-to-end in Python only -- no iOS required. A synthetic
ARKit-shaped JSON is generated, validated, normalized, and verified
to have the right schema for the pipeline's --sfm-json flag.
"""

import json
import numpy as np
import pytest

from building_assembly.arkit_import import (
    validate_arkit_export, invert_c2w_to_w2c, normalize_arkit_export,
    load_arkit_json, write_pipeline_sfm_json,
)


def _fake_export(n_poses: int = 3, convention: str = "w2c") -> dict:
    """Synthetic ARKit export with identity-ish poses for testing."""
    poses = {}
    for i in range(n_poses):
        # Simple translation + small rotation per frame
        ang = 0.1 * i
        R = np.array([[np.cos(ang), -np.sin(ang), 0],
                      [np.sin(ang),  np.cos(ang), 0],
                      [0,             0,           1]], dtype=np.float64)
        t = np.array([0.5 * i, 1.5, 0.2 * i], dtype=np.float64)
        poses[str(i)] = {"R": R.tolist(), "t": t.tolist()}

    return {
        "intrinsics": {"fx": 1450.2, "fy": 1450.2, "cx": 960, "cy": 540,
                        "width": 1920, "height": 1080},
        "poses": poses,
        "source": "arkit",
        "arkit": {
            "sessionId": "test",
            "device": "iPhone 15 Pro",
            "hasLidar": True,
            "convention": convention,
            "perImage": {
                str(i): {"filename": f"photo_{i:03d}.jpg",
                         "timestamp": 1745000000.0 + i,
                         "arTrackingState": "normal"}
                for i in range(n_poses)
            },
        },
    }


# -- validate_arkit_export --


class TestValidate:
    def test_valid_export_passes(self):
        ok, reason = validate_arkit_export(_fake_export())
        assert ok is True, reason

    def test_missing_intrinsics_rejected(self):
        data = _fake_export()
        del data["intrinsics"]
        ok, reason = validate_arkit_export(data)
        assert ok is False
        assert "intrinsics" in reason

    def test_missing_fx_rejected(self):
        data = _fake_export()
        del data["intrinsics"]["fx"]
        ok, reason = validate_arkit_export(data)
        assert ok is False
        assert "fx" in reason

    def test_no_poses_rejected(self):
        data = _fake_export()
        data["poses"] = {}
        ok, reason = validate_arkit_export(data)
        assert ok is False
        assert "empty" in reason.lower()

    def test_wrong_R_shape_rejected(self):
        data = _fake_export()
        data["poses"]["0"]["R"] = [[1, 0], [0, 1]]  # 2x2 instead of 3x3
        ok, reason = validate_arkit_export(data)
        assert ok is False
        assert "3x3" in reason or "3x3" in reason or "3" in reason

    def test_wrong_t_length_rejected(self):
        data = _fake_export()
        data["poses"]["0"]["t"] = [1.0, 2.0]
        ok, reason = validate_arkit_export(data)
        assert ok is False


# -- invert_c2w_to_w2c --


class TestInvert:
    def test_identity_stays_identity(self):
        R, t = invert_c2w_to_w2c(np.eye(3), np.zeros(3))
        assert np.allclose(R, np.eye(3))
        assert np.allclose(t, np.zeros(3))

    def test_pure_translation(self):
        # Camera at (5, 0, 0) facing the world origin with no rotation.
        # In c2w: R = I, t_c2w = (5, 0, 0). Inverting:
        # R_w2c = I, t_w2c = -I @ (5, 0, 0) = (-5, 0, 0).
        R, t = invert_c2w_to_w2c(np.eye(3), [5, 0, 0])
        assert np.allclose(R, np.eye(3))
        assert np.allclose(t, [-5, 0, 0])

    def test_round_trip(self):
        """Applying inversion twice should return the original."""
        R_orig = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=np.float64)
        t_orig = np.array([1.0, 2.0, 3.0])
        R1, t1 = invert_c2w_to_w2c(R_orig, t_orig)
        R2, t2 = invert_c2w_to_w2c(R1, t1)
        assert np.allclose(R2, R_orig)
        assert np.allclose(t2, t_orig)


# -- normalize_arkit_export --


class TestNormalize:
    def test_w2c_passthrough(self):
        data = _fake_export(convention="w2c")
        norm = normalize_arkit_export(data)
        # Poses unchanged
        assert norm["poses"]["0"]["t"] == data["poses"]["0"]["t"]
        assert "converted_from_c2w" not in (norm.get("arkit") or {})

    def test_c2w_is_inverted(self):
        data = _fake_export(convention="c2w")
        norm = normalize_arkit_export(data, convention="c2w")
        # Translation should flip sign for identity rotations
        # (first pose is identity rotation, t=(0, 1.5, 0))
        t0_original = data["poses"]["0"]["t"]
        t0_inverted = norm["poses"]["0"]["t"]
        assert np.allclose(np.array(t0_inverted), -np.array(t0_original))
        # Should be marked in the arkit metadata
        assert norm["arkit"]["converted_from_c2w"] is True

    def test_auto_respects_convention_field(self):
        data = _fake_export(convention="c2w")
        norm = normalize_arkit_export(data, convention="auto")
        t0 = norm["poses"]["0"]["t"]
        assert np.allclose(np.array(t0), -np.array(data["poses"]["0"]["t"]))

    def test_invalid_convention_raises(self):
        with pytest.raises(ValueError):
            normalize_arkit_export(_fake_export(), convention="bogus")


# -- load_arkit_json + write_pipeline_sfm_json --


class TestFileIO:
    def test_load_and_write(self, tmp_path):
        path = tmp_path / "arkit.json"
        path.write_text(json.dumps(_fake_export()))

        data = load_arkit_json(str(path))
        assert len(data["poses"]) == 3

        out = tmp_path / "pipeline_sfm.json"
        write_pipeline_sfm_json(data, str(out))

        loaded = json.loads(out.read_text())
        # Pipeline-compatible schema
        assert "intrinsics" in loaded
        assert "poses" in loaded
        assert "source" in loaded
        assert loaded["source"] == "arkit"
        assert set(loaded["poses"].keys()) == {"0", "1", "2"}

    def test_load_invalid_raises(self, tmp_path):
        path = tmp_path / "bad.json"
        path.write_text(json.dumps({"nonsense": True}))
        with pytest.raises(ValueError, match="invalid"):
            load_arkit_json(str(path))

    def test_load_c2w_session_inverts(self, tmp_path):
        path = tmp_path / "arkit_c2w.json"
        data = _fake_export(convention="c2w")
        path.write_text(json.dumps(data))

        normalized = load_arkit_json(str(path))
        # t should be flipped from original
        orig_t0 = np.array(data["poses"]["0"]["t"])
        new_t0 = np.array(normalized["poses"]["0"]["t"])
        assert np.allclose(new_t0, -orig_t0)
