"""Tests for coverage_analysis module."""

import json
import numpy as np
import pytest
from pathlib import Path

from sharp_assembly.coverage_analysis import (
    analyze_coverage,
    CoverageReport,
    CoverageGap,
)


def _make_cameras_json(tmp_path, poses_dict):
    """Write a minimal sfm_cameras.json for testing."""
    data = {
        "intrinsics": {"fx": 500, "fy": 500, "cx": 320, "cy": 240,
                        "width": 640, "height": 480},
        "poses": poses_dict,
    }
    path = str(tmp_path / "sfm_cameras.json")
    with open(path, "w") as f:
        json.dump(data, f)
    return path


def _make_pose(azimuth_deg, distance=2.0):
    """Create a camera pose looking inward from a position on a circle."""
    az = np.radians(azimuth_deg)
    # Camera position on circle
    cx, cz = distance * np.cos(az), distance * np.sin(az)
    # Camera looks toward origin
    forward = np.array([-np.cos(az), 0, -np.sin(az)])
    forward /= np.linalg.norm(forward)
    # Build rotation matrix (camera Z = forward)
    up = np.array([0, 1, 0])
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    R = np.array([right, up, forward])  # world-to-camera
    t = (-R @ np.array([cx, 0, cz])).reshape(3, 1)
    return {
        "R": R.tolist(),
        "t": t.tolist(),
    }


class TestCoverageAnalysis:
    def test_no_cameras(self, tmp_path):
        path = _make_cameras_json(tmp_path, {})
        report = analyze_coverage(path, num_input_frames=10)
        assert report.num_cameras == 0
        assert report.coverage_pct == 0.0
        assert report.largest_gap_deg == 360.0

    def test_single_camera(self, tmp_path):
        poses = {"0": _make_pose(0)}
        path = _make_cameras_json(tmp_path, poses)
        report = analyze_coverage(path, num_input_frames=10)
        assert report.num_cameras == 1
        assert report.coverage_pct > 0
        assert report.coverage_pct < 50  # one camera can't cover half

    def test_four_cameras_good_coverage(self, tmp_path):
        """4 cameras at 90 deg intervals should cover most of 360 deg."""
        poses = {str(i): _make_pose(i * 90) for i in range(4)}
        path = _make_cameras_json(tmp_path, poses)
        report = analyze_coverage(path, num_input_frames=10)
        assert report.num_cameras == 4
        assert report.coverage_pct > 70

    def test_two_opposite_cameras(self, tmp_path):
        """2 cameras at 0 deg and 180 deg should cover ~50%."""
        poses = {"0": _make_pose(0), "1": _make_pose(180)}
        path = _make_cameras_json(tmp_path, poses)
        report = analyze_coverage(path, num_input_frames=10)
        assert report.num_cameras == 2
        assert 30 < report.coverage_pct < 70

    def test_registration_rate(self, tmp_path):
        poses = {"0": _make_pose(0), "1": _make_pose(90)}
        path = _make_cameras_json(tmp_path, poses)
        report = analyze_coverage(path, num_input_frames=20)
        assert report.registration_rate == 0.1

    def test_summary_dict(self, tmp_path):
        poses = {"0": _make_pose(0)}
        path = _make_cameras_json(tmp_path, poses)
        report = analyze_coverage(path, num_input_frames=5)
        s = report.summary()
        assert "coverage_pct" in s
        assert "num_gaps" in s
        assert "gaps" in s
        assert "largest_gap_deg" in s


class TestCoverageGap:
    def test_gap_fields(self):
        gap = CoverageGap(start_deg=90, end_deg=270, span_deg=180)
        assert gap.span_deg == 180
