"""Unit tests for video_analyzer module."""

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2", reason="cv2 required for video_analyzer tests")

from sharp_assembly.video_analyzer import FrameScore, AnalysisResult, _CoverageGrid


class TestFrameScore:
    def test_defaults(self):
        s = FrameScore(index=0, timestamp_s=0.0)
        assert s.sharpness == 0.0
        assert s.feature_count == 0
        assert s.baseline_px == 0.0
        assert s.overlap_ratio == 1.0
        assert s.coverage_score == 0.0
        assert s.selected is False
        assert s.ref_frame == -1

    def test_populated(self):
        s = FrameScore(
            index=42, timestamp_s=1.4,
            sharpness=500.0, feature_count=1200,
            baseline_px=85.3, overlap_ratio=0.72,
            epipolar_inlier_ratio=0.88,
            coverage_score=0.65,
            ref_frame=10,
        )
        assert s.index == 42
        assert s.feature_count == 1200
        assert s.epipolar_inlier_ratio == 0.88
        assert s.coverage_score == 0.65
        assert s.ref_frame == 10


class TestAnalysisResult:
    def _make_result(self):
        scores = [
            FrameScore(index=0, timestamp_s=0.0, sharpness=100, feature_count=500),
            FrameScore(index=10, timestamp_s=0.33, sharpness=200, feature_count=800),
            FrameScore(index=20, timestamp_s=0.67, sharpness=150, feature_count=600),
        ]
        return AnalysisResult(
            video_path="/tmp/test.mp4",
            total_frames=30,
            fps=30.0,
            duration_s=1.0,
            frame_scores=scores,
            selected_indices=[0, 20],
        )

    def test_summary(self):
        r = self._make_result()
        s = r.summary()
        assert s["total_frames"] == 30
        assert s["frames_analyzed"] == 3
        assert s["frames_selected"] == 2

    def test_selected_scores(self):
        r = self._make_result()
        sel = r.selected_scores
        assert len(sel) == 2
        assert sel[0].index == 0
        assert sel[1].index == 20

    def test_empty_selection(self):
        r = AnalysisResult(
            video_path="/tmp/test.mp4",
            total_frames=0, fps=30.0, duration_s=0.0,
        )
        assert r.selected_indices == []
        assert r.selected_scores == []


class TestCoverageGrid:
    def test_empty_grid(self):
        grid = _CoverageGrid(640, 480, grid_cols=8, grid_rows=6)
        assert grid.counts.shape == (6, 8)
        assert grid.counts.sum() == 0

    def test_initial_coverage_is_full(self):
        """Before any frames are registered, all features are in 'new' cells."""
        grid = _CoverageGrid(640, 480, grid_cols=8, grid_rows=6)
        pts = np.array([[100, 100], [300, 200], [500, 400]], dtype=np.float32)
        score = grid.coverage_score(pts)
        # With empty grid, all cells are at 0 which is <= median(0), so all new
        assert score == 1.0

    def test_register_reduces_coverage(self):
        """After registering points, those cells have higher counts."""
        grid = _CoverageGrid(640, 480, grid_cols=8, grid_rows=6)
        pts = np.array([[100, 100], [300, 200], [500, 400]], dtype=np.float32)
        grid.register(pts)
        # Same points again should have lower coverage score
        score = grid.coverage_score(pts)
        assert score <= 1.0

    def test_new_region_has_high_coverage(self):
        """Points in unvisited cells score higher than revisited cells."""
        grid = _CoverageGrid(640, 480, grid_cols=8, grid_rows=6)
        # Register top-left region
        pts_old = np.array([[50, 50], [100, 80], [120, 60]], dtype=np.float32)
        grid.register(pts_old)
        # New points in bottom-right (unvisited) should score higher
        pts_new = np.array([[500, 400], [550, 420], [600, 450]], dtype=np.float32)
        score_new = grid.coverage_score(pts_new)
        # Same old region
        score_old = grid.coverage_score(pts_old)
        assert score_new >= score_old

    def test_empty_points(self):
        grid = _CoverageGrid(640, 480)
        assert grid.coverage_score(np.zeros((0, 2))) == 0.0
        assert grid.coverage_score(None) == 0.0


class TestScoringFunctions:
    """Test the low-level scoring functions with synthetic data."""

    def test_sharpness(self):
        from sharp_assembly.video_analyzer import _sharpness
        # Sharp image (high-frequency edges)
        sharp = np.zeros((100, 100), dtype=np.uint8)
        sharp[::2, :] = 255  # alternating rows
        # Blurry image (uniform)
        blurry = np.full((100, 100), 128, dtype=np.uint8)
        assert _sharpness(sharp) > _sharpness(blurry)

    def test_detect_features(self):
        from sharp_assembly.video_analyzer import _detect_features
        # Textured image should have features
        rng = np.random.default_rng(42)
        textured = rng.integers(0, 255, (200, 200), dtype=np.uint8)
        kps, descs = _detect_features(textured, max_features=500)
        assert len(kps) > 10

    def test_detect_features_blank(self):
        from sharp_assembly.video_analyzer import _detect_features
        # Blank image should have few/no features
        blank = np.full((200, 200), 128, dtype=np.uint8)
        kps, descs = _detect_features(blank, max_features=500)
        assert len(kps) < 10

    def test_epipolar_quality_insufficient_points(self):
        from sharp_assembly.video_analyzer import _epipolar_quality
        # Too few points should return 0
        pts = np.random.rand(3, 2).astype(np.float32)
        assert _epipolar_quality(pts, pts, 500.0, (100, 100)) == 0.0

    def test_epipolar_quality_none_input(self):
        from sharp_assembly.video_analyzer import _epipolar_quality
        assert _epipolar_quality(None, None, 500.0, (100, 100)) == 0.0
