"""Video frame analysis and selection for SfM-based reconstruction.

Analyzes an MP4 (or any OpenCV-readable video) and scores every frame on
metrics that predict SfM usefulness.  The caller can then select the best
subset without hard-coding an FPS extraction rate.

Metrics per frame
-----------------
1. **Sharpness** -- Laplacian variance (higher = sharper)
2. **Feature density** -- number of ORB keypoints detected
3. **Baseline score** -- median feature displacement from the last selected
   frame (too small = redundant, too large = lost overlap)
4. **Overlap ratio** -- fraction of tracked features still visible from the
   last selected frame
5. **Epipolar inlier ratio** -- ratio of RANSAC inliers when fitting the
   essential matrix against the last selected frame.  Low ratio signals
   a degenerate (pure-rotation) segment.
6. **Scene coverage** -- what fraction of the frame's features land in
   spatial grid cells not yet well-covered by previously selected frames.

Selection strategy
------------------
Greedy scan with scene-coverage awareness.  For each candidate frame:
- Check quality gates (sharpness, feature count)
- Compare against ALL previously selected frames (not just the last one)
  to find the best reference (highest overlap).  This handles pans that
  reverse direction -- the camera revisits earlier content but from a
  slightly different angle.
- Require sufficient baseline from the best-matching reference AND
  sufficient new scene coverage.
- A frame that covers new spatial regions can pass with lower baseline
  if it adds coverage the selected set is missing.
"""

from __future__ import annotations

import cv2
import numpy as np
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class FrameScore:
    """Per-frame quality metrics."""
    index: int                          # 0-based frame number
    timestamp_s: float                  # seconds into the video
    sharpness: float = 0.0             # Laplacian variance
    feature_count: int = 0             # ORB keypoints detected
    baseline_px: float = 0.0           # median feature displacement from ref
    overlap_ratio: float = 1.0         # fraction of ref features still tracked
    epipolar_inlier_ratio: float = 0.0 # essential-matrix RANSAC inlier %
    coverage_score: float = 0.0        # fraction of features in new grid cells
    combined_score: float = 0.0        # weighted aggregate (computed later)
    selected: bool = False             # whether the greedy selector picked it
    ref_frame: int = -1                # which selected frame was used as reference


@dataclass
class AnalysisResult:
    """Full analysis output for a video."""
    video_path: str
    total_frames: int
    fps: float
    duration_s: float
    frame_scores: List[FrameScore] = field(default_factory=list)
    selected_indices: List[int] = field(default_factory=list)

    @property
    def selected_scores(self) -> List[FrameScore]:
        idx_to_pos = {s.index: i for i, s in enumerate(self.frame_scores)}
        return [self.frame_scores[idx_to_pos[i]] for i in self.selected_indices
                if i in idx_to_pos]

    def summary(self) -> dict:
        return {
            "video": self.video_path,
            "total_frames": self.total_frames,
            "fps": self.fps,
            "duration_s": round(self.duration_s, 2),
            "frames_analyzed": len(self.frame_scores),
            "frames_selected": len(self.selected_indices),
        }


# ---------------------------------------------------------------------------
# Scoring functions
# ---------------------------------------------------------------------------

def _sharpness(gray: np.ndarray) -> float:
    """Laplacian variance -- higher means sharper."""
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    return float(lap.var())


def _detect_features(gray: np.ndarray, max_features: int = 2000) -> tuple:
    """Detect ORB keypoints and descriptors."""
    orb = cv2.ORB_create(nfeatures=max_features)
    kps, descs = orb.detectAndCompute(gray, None)
    return kps, descs


def _track_features(prev_gray: np.ndarray, curr_gray: np.ndarray,
                    prev_pts: np.ndarray) -> tuple:
    """Lucas-Kanade optical flow tracking.

    Returns (matched_prev, matched_curr, num_tracked).
    """
    if prev_pts is None or len(prev_pts) == 0:
        return None, None, 0

    pts = prev_pts.reshape(-1, 1, 2).astype(np.float32)
    curr_pts, status, _ = cv2.calcOpticalFlowPyrLK(
        prev_gray, curr_gray, pts, None,
        winSize=(21, 21), maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
    )

    if curr_pts is None:
        return None, None, 0

    status = status.ravel().astype(bool)
    matched_prev = pts.reshape(-1, 2)[status]
    matched_curr = curr_pts.reshape(-1, 2)[status]
    return matched_prev, matched_curr, int(status.sum())


def _epipolar_quality(pts1: np.ndarray, pts2: np.ndarray,
                      focal: float, pp: tuple) -> float:
    """Fit essential matrix via RANSAC, return inlier ratio.

    Low ratio means degenerate geometry (pure rotation or too few matches).
    """
    if pts1 is None or len(pts1) < 8:
        return 0.0

    E, mask = cv2.findEssentialMat(
        pts1, pts2, focal=focal, pp=pp,
        method=cv2.RANSAC, prob=0.999, threshold=1.0,
    )
    if mask is None:
        return 0.0
    return float(mask.ravel().sum()) / len(mask)


# ---------------------------------------------------------------------------
# Scene coverage grid
# ---------------------------------------------------------------------------

class _CoverageGrid:
    """Tracks which spatial regions of the video have been covered.

    Divides each frame into an NxM grid of cells.  Each cell accumulates
    a count of how many selected frames have features landing in it.
    New frames score higher if their features fall in low-count cells.
    """

    def __init__(self, width: int, height: int, grid_cols: int = 12, grid_rows: int = 8):
        self.width = width
        self.height = height
        self.grid_cols = grid_cols
        self.grid_rows = grid_rows
        self.cell_w = width / grid_cols
        self.cell_h = height / grid_rows
        # Count of selected frames contributing features to each cell
        self.counts = np.zeros((grid_rows, grid_cols), dtype=np.int32)

    def _pts_to_cells(self, pts: np.ndarray) -> np.ndarray:
        """Convert (N,2) pixel coordinates to (N,2) grid cell indices."""
        cols = np.clip((pts[:, 0] / self.cell_w).astype(int), 0, self.grid_cols - 1)
        rows = np.clip((pts[:, 1] / self.cell_h).astype(int), 0, self.grid_rows - 1)
        return np.column_stack([rows, cols])

    def coverage_score(self, pts: np.ndarray) -> float:
        """Score how much new coverage these feature points add.

        Returns fraction of the frame's features that land in cells with
        below-median coverage.  Higher = this frame covers new territory.
        """
        if pts is None or len(pts) == 0:
            return 0.0
        cells = self._pts_to_cells(pts)
        cell_counts = self.counts[cells[:, 0], cells[:, 1]]
        median_count = max(np.median(self.counts[self.counts > 0]), 1) if self.counts.any() else 0
        # Features in cells at or below median coverage count as "new"
        new_features = np.sum(cell_counts <= median_count)
        return float(new_features) / len(pts)

    def register(self, pts: np.ndarray):
        """Mark cells covered by a selected frame's features."""
        if pts is None or len(pts) == 0:
            return
        cells = self._pts_to_cells(pts)
        unique_cells = np.unique(cells, axis=0)
        for r, c in unique_cells:
            self.counts[r, c] += 1


# ---------------------------------------------------------------------------
# Core analysis
# ---------------------------------------------------------------------------

def analyze_video(
    video_path: str,
    *,
    sample_every: int = 1,
    max_features: int = 2000,
    progress_fn=None,
) -> AnalysisResult:
    """Score every Nth frame in a video for SfM usefulness.

    Args:
        video_path: Path to MP4 or other OpenCV-readable video.
        sample_every: Analyze every Nth frame (1 = every frame, 5 = every 5th).
                      Skipped frames get no score and cannot be selected.
        max_features: Max ORB features per frame.
        progress_fn: Optional callback(frame_index, total_frames) for progress.

    Returns:
        AnalysisResult with per-frame scores (selection not yet applied).
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    duration_s = total_frames / fps

    result = AnalysisResult(
        video_path=str(video_path),
        total_frames=total_frames,
        fps=fps,
        duration_s=duration_s,
    )

    # Estimate focal length and principal point from frame size
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    focal = max(width, height) * 0.85  # rough estimate
    pp = (width / 2.0, height / 2.0)

    prev_gray = None
    prev_pts = None
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % sample_every != 0:
            frame_idx += 1
            continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        timestamp = frame_idx / fps

        score = FrameScore(index=frame_idx, timestamp_s=timestamp)

        # 1. Sharpness
        score.sharpness = _sharpness(gray)

        # 2. Feature density
        kps, descs = _detect_features(gray, max_features)
        score.feature_count = len(kps) if kps else 0

        # 3-5. Baseline, overlap, epipolar quality (relative to previous analyzed frame)
        if prev_gray is not None and prev_pts is not None:
            matched_prev, matched_curr, n_tracked = _track_features(
                prev_gray, gray, prev_pts,
            )

            if n_tracked > 0 and matched_prev is not None:
                displacements = np.linalg.norm(matched_curr - matched_prev, axis=1)
                score.baseline_px = float(np.median(displacements))
                score.overlap_ratio = n_tracked / max(len(prev_pts), 1)
                score.epipolar_inlier_ratio = _epipolar_quality(
                    matched_prev, matched_curr, focal, pp,
                )

        result.frame_scores.append(score)

        # Update reference
        prev_gray = gray
        if kps:
            prev_pts = np.array([kp.pt for kp in kps], dtype=np.float32)
        else:
            prev_pts = None

        if progress_fn:
            progress_fn(frame_idx, total_frames)

        frame_idx += 1

    cap.release()
    return result


# ---------------------------------------------------------------------------
# Frame selection
# ---------------------------------------------------------------------------

def select_frames(
    result: AnalysisResult,
    *,
    min_sharpness_pct: float = 10.0,
    min_baseline_px: float = 30.0,
    max_baseline_px: float = 300.0,
    min_overlap: float = 0.3,
    min_epipolar_ratio: float = 0.3,
    min_coverage_boost: float = 0.2,
    max_frames: int = 200,
    max_refs_to_check: int = 8,
    score_weights: Optional[dict] = None,
) -> AnalysisResult:
    """Greedily select the best frame subset with scene-coverage awareness.

    For each candidate frame, compares against ALL previously selected frames
    (up to max_refs_to_check most recent) to find the best reference -- the one
    with highest overlap.  This handles bidirectional pans: when the camera
    reverses, earlier selected frames become the best reference, not the last one.

    A frame is accepted if it passes quality gates AND either:
      (a) has sufficient baseline from the best reference, OR
      (b) adds significant new scene coverage (coverage_score > min_coverage_boost)
          even with a smaller baseline.

    Args:
        result: AnalysisResult from analyze_video (modified in-place).
        min_sharpness_pct: Reject frames below this sharpness percentile.
        min_baseline_px: Minimum median displacement from best reference (px).
        max_baseline_px: Maximum displacement (too far = lost overlap).
        min_overlap: Minimum feature overlap ratio with best reference.
        min_epipolar_ratio: Minimum essential-matrix inlier ratio.
        min_coverage_boost: Accept frames with lower baseline if they add this
                            much new scene coverage (0-1 scale).
        max_frames: Hard cap on selected frames.
        max_refs_to_check: How many recent selected frames to compare against.
        score_weights: Optional dict of weights for combined score.

    Returns:
        The same AnalysisResult with selected_indices populated.
    """
    scores = result.frame_scores
    if not scores:
        return result

    weights = score_weights or {
        "sharpness": 0.10,
        "features": 0.10,
        "baseline": 0.20,
        "overlap": 0.15,
        "epipolar": 0.20,
        "coverage": 0.25,
    }

    # Compute sharpness threshold
    sharpness_vals = [s.sharpness for s in scores]
    sharpness_thresh = float(np.percentile(sharpness_vals, min_sharpness_pct))

    # Open video for reading frames during selection
    cap = cv2.VideoCapture(result.video_path)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    focal = max(width, height) * 0.85
    pp = (width / 2.0, height / 2.0)

    def _read_gray(idx):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            return None
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Coverage grid
    coverage = _CoverageGrid(width, height)

    # State for each selected frame: (frame_index, gray_image, feature_points)
    selected_refs = []

    # --- Pick anchor frame ---
    selected = []
    for s in scores:
        if s.sharpness >= sharpness_thresh and s.feature_count > 0:
            gray = _read_gray(s.index)
            if gray is None:
                continue
            kps, _ = _detect_features(gray)
            if not kps:
                continue
            pts = np.array([kp.pt for kp in kps], dtype=np.float32)

            s.selected = True
            s.coverage_score = 1.0  # anchor always has full new coverage
            selected.append(s.index)
            selected_refs.append((s.index, gray, pts))
            coverage.register(pts)
            break

    if not selected:
        cap.release()
        result.selected_indices = []
        return result

    # --- Greedy selection with stall recovery ---
    # If we skip too many consecutive frames, the scene has drifted beyond
    # all references.  Force a re-anchor so the selector keeps advancing.
    stall_limit = 15  # max consecutive skips before forcing a new anchor
    skips_since_last_select = 0

    for s in scores:
        if s.index == selected[0]:
            continue
        if len(selected) >= max_frames:
            break
        if s.sharpness < sharpness_thresh:
            skips_since_last_select += 1
            # Still check for stall even on blurry frames
            if skips_since_last_select >= stall_limit:
                skips_since_last_select = 0
            continue
        if s.feature_count == 0:
            skips_since_last_select += 1
            continue

        curr_gray = _read_gray(s.index)
        if curr_gray is None:
            skips_since_last_select += 1
            continue

        curr_kps, _ = _detect_features(curr_gray)
        if not curr_kps:
            skips_since_last_select += 1
            continue
        curr_pts = np.array([kp.pt for kp in curr_kps], dtype=np.float32)

        # --- Stall recovery: force re-anchor ---
        # The scene has drifted so far that no reference can track to it.
        # Accept this frame as a new anchor to resume selection.
        if skips_since_last_select >= stall_limit:
            s.selected = True
            s.coverage_score = coverage.coverage_score(curr_pts)
            s.ref_frame = -2  # sentinel: re-anchor
            selected.append(s.index)
            selected_refs.append((s.index, curr_gray, curr_pts))
            coverage.register(curr_pts)
            skips_since_last_select = 0
            continue

        # Compare against recent selected frames to find best reference
        best_ref_idx = -1
        best_overlap = -1.0
        best_baseline = 0.0
        best_epi = 0.0
        best_matched_curr = None

        # Check the most recent N selected refs (reverse order = most recent first)
        refs_to_check = selected_refs[-max_refs_to_check:]
        for ref_idx, ref_gray, ref_pts in reversed(refs_to_check):
            matched_prev, matched_curr, n_tracked = _track_features(
                ref_gray, curr_gray, ref_pts,
            )
            if n_tracked == 0 or matched_prev is None:
                continue

            overlap = n_tracked / max(len(ref_pts), 1)
            if overlap > best_overlap:
                displacements = np.linalg.norm(matched_curr - matched_prev, axis=1)
                baseline = float(np.median(displacements))
                epi = _epipolar_quality(matched_prev, matched_curr, focal, pp)
                best_ref_idx = ref_idx
                best_overlap = overlap
                best_baseline = baseline
                best_epi = epi
                best_matched_curr = matched_curr

        if best_ref_idx < 0:
            skips_since_last_select += 1
            continue  # no reference had trackable features

        # Scene coverage score
        cov_score = coverage.coverage_score(curr_pts)

        # --- Acceptance criteria ---
        # Standard path: sufficient baseline + overlap + epipolar quality
        standard_pass = (
            best_baseline >= min_baseline_px
            and best_baseline <= max_baseline_px
            and best_overlap >= min_overlap
            and best_epi >= min_epipolar_ratio
        )

        # Coverage path: frame adds significant new scene coverage,
        # accept with relaxed baseline (half the minimum) but still need
        # some overlap and non-degenerate geometry
        coverage_pass = (
            cov_score >= min_coverage_boost
            and best_baseline >= min_baseline_px * 0.5
            and best_baseline <= max_baseline_px * 1.5
            and best_overlap >= min_overlap * 0.5
            and best_epi >= min_epipolar_ratio * 0.5
        )

        if not standard_pass and not coverage_pass:
            skips_since_last_select += 1
            continue

        # Accept this frame
        s.selected = True
        s.baseline_px = best_baseline
        s.overlap_ratio = best_overlap
        s.epipolar_inlier_ratio = best_epi
        s.coverage_score = cov_score
        s.ref_frame = best_ref_idx
        selected.append(s.index)
        selected_refs.append((s.index, curr_gray, curr_pts))
        coverage.register(curr_pts)
        skips_since_last_select = 0

    cap.release()

    # Compute combined scores for reporting
    if selected:
        sel_scores = [scores[i] for i, sc in enumerate(scores) if sc.selected]
        max_sharp = max(s.sharpness for s in sel_scores) or 1.0
        max_feat = max(s.feature_count for s in sel_scores) or 1
        for s in scores:
            if not s.selected:
                continue
            norm_sharp = s.sharpness / max_sharp
            norm_feat = s.feature_count / max_feat
            if s.baseline_px < min_baseline_px:
                norm_base = s.baseline_px / max(min_baseline_px, 1.0)
            elif s.baseline_px > max_baseline_px:
                norm_base = max(0, 1.0 - (s.baseline_px - max_baseline_px) / max_baseline_px)
            else:
                norm_base = 1.0

            s.combined_score = (
                weights.get("sharpness", 0.1) * norm_sharp
                + weights.get("features", 0.1) * norm_feat
                + weights.get("baseline", 0.2) * norm_base
                + weights.get("overlap", 0.15) * s.overlap_ratio
                + weights.get("epipolar", 0.2) * s.epipolar_inlier_ratio
                + weights.get("coverage", 0.25) * s.coverage_score
            )

    result.selected_indices = selected
    return result


# ---------------------------------------------------------------------------
# Frame export
# ---------------------------------------------------------------------------

def export_frames(
    result: AnalysisResult,
    output_dir: str,
    *,
    fmt: str = "png",
) -> List[str]:
    """Extract selected frames to disk as images.

    Args:
        result: AnalysisResult with selected_indices populated.
        output_dir: Directory to write frames into.
        fmt: Image format (png or jpg).

    Returns:
        List of saved file paths.
    """
    out = Path(output_dir)
    # Clear previous frames to avoid mixing old and new selections
    if out.exists():
        for old in out.glob("frame_*"):
            old.unlink()
    out.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(result.video_path)
    saved = []

    for i, frame_idx in enumerate(result.selected_indices):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret:
            continue
        name = f"frame_{i:04d}_idx{frame_idx:06d}.{fmt}"
        path = str(out / name)
        cv2.imwrite(path, frame)
        saved.append(path)

    cap.release()
    print(f"Exported {len(saved)} frames to {output_dir}/")
    return saved


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def print_report(result: AnalysisResult) -> None:
    """Print a human-readable analysis report."""
    print(f"\nVideo: {result.video_path}")
    print(f"Duration: {result.duration_s:.1f}s ({result.total_frames} frames at {result.fps:.1f} FPS)")
    print(f"Frames analyzed: {len(result.frame_scores)}")
    print(f"Frames selected: {len(result.selected_indices)}")

    if not result.selected_indices:
        print("  No frames selected.")
        return

    sel = result.selected_scores
    if not sel:
        print("  No frame scores available for selected frames.")
        return

    print(f"\nSelected frame stats:")
    print(f"  Sharpness   -- min: {min(s.sharpness for s in sel):.0f}, "
          f"max: {max(s.sharpness for s in sel):.0f}, "
          f"median: {np.median([s.sharpness for s in sel]):.0f}")
    print(f"  Features    -- min: {min(s.feature_count for s in sel)}, "
          f"max: {max(s.feature_count for s in sel)}, "
          f"median: {int(np.median([s.feature_count for s in sel]))}")
    print(f"  Baseline px -- min: {min(s.baseline_px for s in sel):.1f}, "
          f"max: {max(s.baseline_px for s in sel):.1f}, "
          f"median: {np.median([s.baseline_px for s in sel]):.1f}")
    print(f"  Overlap     -- min: {min(s.overlap_ratio for s in sel):.2f}, "
          f"max: {max(s.overlap_ratio for s in sel):.2f}")
    print(f"  Epipolar    -- min: {min(s.epipolar_inlier_ratio for s in sel):.2f}, "
          f"max: {max(s.epipolar_inlier_ratio for s in sel):.2f}")
    print(f"  Coverage    -- min: {min(s.coverage_score for s in sel):.2f}, "
          f"max: {max(s.coverage_score for s in sel):.2f}, "
          f"median: {np.median([s.coverage_score for s in sel]):.2f}")

    print(f"\nTimeline of selected frames:")
    for s in sel:
        bar = "#" * int(s.combined_score * 40)
        if s.ref_frame == -2:
            ref = "RE-ANCHOR"
        elif s.ref_frame >= 0:
            ref = f"ref={s.ref_frame}"
        else:
            ref = "anchor"
        print(f"  {s.timestamp_s:6.1f}s  frame {s.index:5d}  "
              f"sharp={s.sharpness:6.0f}  feat={s.feature_count:4d}  "
              f"base={s.baseline_px:5.1f}px  ovlp={s.overlap_ratio:.2f}  "
              f"epi={s.epipolar_inlier_ratio:.2f}  cov={s.coverage_score:.2f}  "
              f"{ref}  [{bar}]")
