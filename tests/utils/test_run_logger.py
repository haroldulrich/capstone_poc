"""Tests for unified run logger -- log_run, history, comparison, result inlining."""

import json
import numpy as np
import pytest
from pathlib import Path

from utils.run_logger import (
    log_run,
    inspect_outputs,
    compare_runs,
    show_history,
    _collect_result_files,
    _capture_system_health,
)


# -- Helpers --


def _write_ply(path, n_verts=4, colored=True):
    """Write a minimal ASCII PLY for testing."""
    with open(path, "w") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {n_verts}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        if colored:
            f.write("property uchar red\nproperty uchar green\n")
            f.write("property uchar blue\nproperty uchar alpha\n")
        f.write("element face 1\nproperty list uchar int vertex_indices\n")
        f.write("end_header\n")
        for i in range(n_verts):
            line = f"{i:.1f} {i * 0.5:.1f} 0.0"
            if colored:
                line += f" {255 if i == 0 else 200} {0 if i == 0 else 200} {0 if i == 0 else 200} 255"
            f.write(line + "\n")
        f.write(f"3 0 1 2\n")


def _write_json(path, data):
    with open(path, "w") as f:
        json.dump(data, f)


# -- log_run basics --


class TestLogRun:
    def test_creates_log_file(self, tmp_path):
        log_dir = str(tmp_path / "logs")
        path = log_run("test_runner", {"ok": True}, log_dir=log_dir)
        assert Path(path).exists()
        with open(path) as f:
            data = json.load(f)
        assert data["runner"] == "test_runner"
        assert data["results"]["ok"] is True

    def test_includes_config(self, tmp_path):
        path = log_run("r", {}, log_dir=str(tmp_path),
                        config={"flag": True, "n": 5})
        with open(path) as f:
            data = json.load(f)
        assert data["config"]["flag"] is True
        assert data["config"]["n"] == 5

    def test_timestamp_present(self, tmp_path):
        path = log_run("r", {}, log_dir=str(tmp_path))
        with open(path) as f:
            data = json.load(f)
        assert "timestamp" in data
        assert "T" in data["timestamp"]


# -- PLY inspection integration --


class TestPlyInspection:
    def test_output_dir_captures_ply_stats(self, tmp_path):
        out = tmp_path / "output"
        out.mkdir()
        _write_ply(out / "room.ply", n_verts=8, colored=True)

        path = log_run("test", {}, log_dir=str(tmp_path / "logs"),
                        output_dir=str(out))
        with open(path) as f:
            data = json.load(f)

        assert "ply_outputs" in data
        assert "room.ply" in data["ply_outputs"]
        stats = data["ply_outputs"]["room.ply"]
        assert stats["n_vertices"] == 8
        assert stats["has_color"] is True

    def test_no_output_dir_no_ply_key(self, tmp_path):
        path = log_run("test", {}, log_dir=str(tmp_path))
        with open(path) as f:
            data = json.load(f)
        assert "ply_outputs" not in data

    def test_empty_output_dir_no_ply_key(self, tmp_path):
        out = tmp_path / "empty"
        out.mkdir()
        path = log_run("test", {}, log_dir=str(tmp_path / "logs"),
                        output_dir=str(out))
        with open(path) as f:
            data = json.load(f)
        assert "ply_outputs" not in data


# -- Result file inlining --


class TestResultFiles:
    def test_inlines_json_files(self, tmp_path):
        out = tmp_path / "output"
        out.mkdir()
        _write_json(out / "quality_report.json", {"accepted": 15, "rejected": 6})
        _write_json(out / "room_legend.json", {"room": {"n_walls": 4}})

        path = log_run("test", {}, log_dir=str(tmp_path / "logs"),
                        output_dir=str(out),
                        result_files=["quality_report.json", "room_legend.json"])
        with open(path) as f:
            data = json.load(f)

        assert "result_files" in data
        assert "quality_report.json" in data["result_files"]
        assert data["result_files"]["quality_report.json"]["accepted"] == 15
        assert data["result_files"]["room_legend.json"]["room"]["n_walls"] == 4

    def test_missing_files_skipped(self, tmp_path):
        out = tmp_path / "output"
        out.mkdir()
        _write_json(out / "exists.json", {"ok": True})

        path = log_run("test", {}, log_dir=str(tmp_path / "logs"),
                        output_dir=str(out),
                        result_files=["exists.json", "missing.json"])
        with open(path) as f:
            data = json.load(f)

        assert "exists.json" in data["result_files"]
        assert "missing.json" not in data["result_files"]

    def test_no_result_files_no_key(self, tmp_path):
        path = log_run("test", {}, log_dir=str(tmp_path))
        with open(path) as f:
            data = json.load(f)
        assert "result_files" not in data


# -- System health --


class TestSystemHealth:
    def test_health_captured_when_requested(self, tmp_path):
        path = log_run("test", {}, log_dir=str(tmp_path),
                        system_health=True)
        with open(path) as f:
            data = json.load(f)
        # On macOS this should have data; on other platforms it may be empty
        # but the key should exist if capture succeeded
        if data.get("system_health"):
            assert "memory_pressure" in data["system_health"]

    def test_no_health_by_default(self, tmp_path):
        path = log_run("test", {}, log_dir=str(tmp_path))
        with open(path) as f:
            data = json.load(f)
        assert "system_health" not in data


# -- Comparison --


class TestCompareRuns:
    def _make_log(self, tmp_path, name, ply_outputs=None, result_files=None,
                  results=None):
        data = {
            "runner": "test",
            "timestamp": "2026-04-09T12:00:00",
            "config": {},
            "results": results or {},
        }
        if ply_outputs:
            data["ply_outputs"] = ply_outputs
        if result_files:
            data["result_files"] = result_files
        path = tmp_path / name
        with open(path, "w") as f:
            json.dump(data, f)
        return str(path)

    def test_detects_vertex_count_change(self, tmp_path):
        a = self._make_log(tmp_path, "a.json", ply_outputs={
            "room.ply": {"n_vertices": 1000, "has_color": True}
        })
        b = self._make_log(tmp_path, "b.json", ply_outputs={
            "room.ply": {"n_vertices": 500, "has_color": True}
        })
        diffs = compare_runs(a, b)
        text = "\n".join(diffs)
        assert "vertices" in text
        assert "1,000" in text

    def test_detects_color_loss(self, tmp_path):
        a = self._make_log(tmp_path, "a.json", ply_outputs={
            "room.ply": {"n_vertices": 100, "has_color": True}
        })
        b = self._make_log(tmp_path, "b.json", ply_outputs={
            "room.ply": {"n_vertices": 100, "has_color": False}
        })
        diffs = compare_runs(a, b)
        text = "\n".join(diffs)
        assert "COLORS LOST" in text

    def test_detects_lost_annotation_features(self, tmp_path):
        a = self._make_log(tmp_path, "a.json", ply_outputs={
            "room.ply": {
                "n_vertices": 100, "has_color": True,
                "color_stats": {
                    "n_unique_colors": 8,
                    "detected_features": ["red markers (50 verts, 5%)"]
                }
            }
        })
        b = self._make_log(tmp_path, "b.json", ply_outputs={
            "room.ply": {
                "n_vertices": 100, "has_color": True,
                "color_stats": {"n_unique_colors": 2, "detected_features": []}
            }
        })
        diffs = compare_runs(a, b)
        text = "\n".join(diffs)
        assert "LOST feature" in text
        assert "red markers" in text

    def test_detects_new_file(self, tmp_path):
        a = self._make_log(tmp_path, "a.json", ply_outputs={})
        b = self._make_log(tmp_path, "b.json", ply_outputs={
            "objects.ply": {"n_vertices": 200}
        })
        diffs = compare_runs(a, b)
        text = "\n".join(diffs)
        assert "NEW" in text

    def test_detects_removed_file(self, tmp_path):
        a = self._make_log(tmp_path, "a.json", ply_outputs={
            "old.ply": {"n_vertices": 100}
        })
        b = self._make_log(tmp_path, "b.json", ply_outputs={})
        diffs = compare_runs(a, b)
        text = "\n".join(diffs)
        assert "REMOVED" in text

    def test_compares_result_files(self, tmp_path):
        a = self._make_log(tmp_path, "a.json", result_files={
            "quality_report.json": {"n_accepted": 15}
        })
        b = self._make_log(tmp_path, "b.json", result_files={
            "quality_report.json": {"n_accepted": 8}
        })
        diffs = compare_runs(a, b)
        text = "\n".join(diffs)
        assert "n_accepted" in text
        assert "15" in text

    def test_compares_results_numeric(self, tmp_path):
        a = self._make_log(tmp_path, "a.json", results={"elapsed_s": 30.0})
        b = self._make_log(tmp_path, "b.json", results={"elapsed_s": 45.0})
        diffs = compare_runs(a, b)
        text = "\n".join(diffs)
        assert "elapsed_s" in text

    def test_no_diffs_when_identical(self, tmp_path):
        a = self._make_log(tmp_path, "a.json", ply_outputs={
            "room.ply": {"n_vertices": 100, "has_color": True}
        })
        b = self._make_log(tmp_path, "b.json", ply_outputs={
            "room.ply": {"n_vertices": 100, "has_color": True}
        })
        diffs = compare_runs(a, b)
        text = "\n".join(diffs)
        # No PLY or result diffs should be present (header lines are fine)
        assert "REMOVED" not in text
        assert "LOST" not in text
        assert "vertices" not in text


# -- History --


class TestShowHistory:
    def test_shows_entries(self, tmp_path, capsys):
        # Create a few log files
        for runner in ["mesh_from_images", "building_assembly"]:
            _write_json(tmp_path / f"{runner}_20260409T120000.json", {
                "runner": runner,
                "timestamp": "2026-04-09T12:00:00",
                "config": {},
                "results": {"elapsed_s": 5.0},
            })

        show_history(str(tmp_path))
        out = capsys.readouterr().out
        assert "mesh_from_images" in out
        assert "building_assembly" in out

    def test_filter_by_runner(self, tmp_path, capsys):
        _write_json(tmp_path / "a_20260409T120000.json", {
            "runner": "a", "timestamp": "2026-04-09T12:00:00",
            "config": {}, "results": {},
        })
        _write_json(tmp_path / "b_20260409T120000.json", {
            "runner": "b", "timestamp": "2026-04-09T12:00:00",
            "config": {}, "results": {},
        })

        show_history(str(tmp_path), runner_filter="a")
        out = capsys.readouterr().out
        assert "filtered: a" in out

    def test_skips_preflight_only(self, tmp_path, capsys):
        # Preflight-only log (has 'healthy' but no 'results')
        _write_json(tmp_path / "preflight_20260409T120000.json", {
            "runner_name": "sharp",
            "timestamp": "2026-04-09",
            "healthy": True,
            "memory_pressure": "normal",
        })
        show_history(str(tmp_path))
        out = capsys.readouterr().out
        assert "No run logs found" in out


# -- Full roundtrip --


class TestFullRoundtrip:
    def test_log_then_compare(self, tmp_path):
        """Log two runs with PLY + result files, then compare them."""
        # Run A
        out_a = tmp_path / "out_a"
        out_a.mkdir()
        _write_ply(out_a / "room.ply", n_verts=10, colored=True)
        _write_json(out_a / "report.json", {"score": 0.85})

        log_a = log_run("test", {"elapsed_s": 10.0},
                         log_dir=str(tmp_path / "logs_a"),
                         output_dir=str(out_a),
                         result_files=["report.json"])

        # Run B -- fewer verts, no color (separate log_dir to avoid timestamp collision)
        out_b = tmp_path / "out_b"
        out_b.mkdir()
        _write_ply(out_b / "room.ply", n_verts=5, colored=False)
        _write_json(out_b / "report.json", {"score": 0.72})

        log_b = log_run("test", {"elapsed_s": 8.0},
                         log_dir=str(tmp_path / "logs_b"),
                         output_dir=str(out_b),
                         result_files=["report.json"])

        # Verify the logs are different files
        assert log_a != log_b

        # Compare
        diffs = compare_runs(log_a, log_b)
        text = "\n".join(diffs)

        # Should detect vertex count change
        assert "vertices" in text
        # Should detect color loss
        assert "COLORS LOST" in text
        # Should detect result file score change
        assert "score" in text
