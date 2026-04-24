"""SHARP depth analysis for room structure detection.

Analyzes SHARP splat depth patterns in image space to detect room structure
(walls, floor, ceiling, openings) without SfM. Each SHARP frame contains
dense depth information -- walls appear as histogram peaks, floors as depth
gradients, doors as depth discontinuities.

This module works in 2D image space (no 3D transforms needed), making it
independent of SfM pose quality. It's the foundation for deriving room
architecture directly from SHARP outputs.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass
class DepthProfile:
    """Depth analysis of a single SHARP frame in image space."""

    frame_idx: int
    frame_name: str

    # Depth histogram
    depth_histogram: np.ndarray       # (n_bins,) counts
    depth_bin_centers: np.ndarray     # (n_bins,) bin center values
    depth_peaks: List[float]          # detected peak depths (likely wall distances)
    depth_peak_strengths: List[float] # relative strength of each peak

    # Horizontal depth profile (mean depth per image column)
    horizontal_profile: np.ndarray    # (n_cols,) average depth
    horizontal_std: np.ndarray        # (n_cols,) depth std per column

    # Vertical depth profile (mean depth per image row)
    vertical_profile: np.ndarray      # (n_rows,) average depth
    floor_gradient: float             # depth change rate in lower rows (positive = floor recedes)
    ceiling_gradient: float           # depth change rate in upper rows

    # Wall segments detected from horizontal profile
    wall_segments: List[dict]         # [{col_start, col_end, depth, confidence}]

    # Depth discontinuities (potential doors/openings)
    discontinuities: List[dict]       # [{col, depth_left, depth_right, magnitude}]

    # Statistics
    n_valid: int                      # Gaussians used for analysis
    depth_median: float
    depth_iqr: float

    def to_dict(self) -> dict:
        return {
            "frame_idx": self.frame_idx,
            "frame_name": self.frame_name,
            "depth_peaks": self.depth_peaks,
            "depth_peak_strengths": self.depth_peak_strengths,
            "wall_segments": self.wall_segments,
            "discontinuities": self.discontinuities,
            "n_valid": self.n_valid,
            "depth_median": self.depth_median,
            "depth_iqr": self.depth_iqr,
            "floor_gradient": self.floor_gradient,
            "ceiling_gradient": self.ceiling_gradient,
        }


def _find_peaks_1d(signal: np.ndarray, min_prominence: float = 0.05) -> Tuple[List[int], List[float]]:
    """Find peaks in a 1D signal. Simple prominence-based detection, no scipy.

    Args:
        signal: 1D array (e.g., histogram counts, normalized to [0, 1]).
        min_prominence: Minimum relative height above neighbors to qualify as peak.

    Returns:
        (peak_indices, prominences)
    """
    if len(signal) < 3:
        return [], []

    peaks = []
    prominences = []

    for i in range(1, len(signal) - 1):
        if signal[i] > signal[i - 1] and signal[i] > signal[i + 1]:
            # Find prominence: how much higher than the surrounding valleys
            left_min = np.min(signal[max(0, i - 10):i])
            right_min = np.min(signal[i + 1:min(len(signal), i + 11)])
            prominence = signal[i] - max(left_min, right_min)

            if prominence >= min_prominence:
                peaks.append(i)
                prominences.append(float(prominence))

    return peaks, prominences


def _find_constant_segments(
    profile: np.ndarray,
    tolerance: float = 0.1,
    min_length: int = 5,
) -> List[dict]:
    """Find runs of approximately constant values in a 1D profile.

    Used to detect wall segments (constant depth across horizontal pixels).

    Args:
        profile: 1D array of depths per pixel column.
        tolerance: Max relative deviation from segment mean to stay in segment.
        min_length: Minimum segment length in pixels.

    Returns:
        List of {start, end, mean_value, std, length}
    """
    segments = []
    n = len(profile)
    valid = np.isfinite(profile) & (profile > 0)

    i = 0
    while i < n:
        if not valid[i]:
            i += 1
            continue

        # Start a new segment
        seg_start = i
        seg_values = [profile[i]]
        i += 1

        while i < n and valid[i]:
            seg_mean = np.mean(seg_values)
            if abs(profile[i] - seg_mean) / max(seg_mean, 0.01) <= tolerance:
                seg_values.append(profile[i])
                i += 1
            else:
                break

        if len(seg_values) >= min_length:
            segments.append({
                "col_start": seg_start,
                "col_end": seg_start + len(seg_values) - 1,
                "depth": float(np.mean(seg_values)),
                "std": float(np.std(seg_values)),
                "length": len(seg_values),
                "confidence": float(1.0 - np.std(seg_values) / max(np.mean(seg_values), 0.01)),
            })

    return segments


def _find_discontinuities(
    profile: np.ndarray,
    min_jump: float = 0.3,
) -> List[dict]:
    """Find depth discontinuities in a horizontal profile.

    Large jumps in depth indicate boundaries -- doors, openings, wall edges.

    Args:
        profile: 1D array of depths per pixel column.
        min_jump: Minimum relative depth change to flag as discontinuity.

    Returns:
        List of {col, depth_left, depth_right, magnitude, direction}
    """
    disconts = []
    valid = np.isfinite(profile) & (profile > 0)

    # Smooth slightly to avoid noise-triggered jumps
    kernel = np.ones(5) / 5
    smoothed = np.convolve(profile, kernel, mode='same')

    for i in range(2, len(smoothed) - 2):
        if not (valid[i] and valid[i - 1]):
            continue

        left = smoothed[i - 1]
        right = smoothed[i]
        if left < 0.1:
            continue

        relative_jump = abs(right - left) / left
        if relative_jump >= min_jump:
            disconts.append({
                "col": i,
                "depth_left": float(left),
                "depth_right": float(right),
                "magnitude": float(abs(right - left)),
                "direction": "deeper" if right > left else "shallower",
            })

    return disconts


def analyze_depth(
    splat: Dict[str, np.ndarray],
    frame_idx: int = 0,
    frame_name: str = "",
    image_width: int = 1080,
    image_height: int = 1920,
    focal_length: float = 935.0,
    n_depth_bins: int = 100,
    opacity_threshold: float = 0.5,
    depth_percentile: float = 95.0,
) -> DepthProfile:
    """Analyze a SHARP splat's depth structure in image space.

    Projects Gaussians to the image plane and computes depth statistics
    per pixel column (horizontal profile) and per pixel row (vertical profile).

    Args:
        splat: SHARP splat dict in camera frame.
        frame_idx: Frame index.
        frame_name: Frame filename stem.
        image_width: Image width in pixels.
        image_height: Image height in pixels.
        focal_length: Approximate focal length in pixels.
        n_depth_bins: Number of bins for depth histogram.
        opacity_threshold: Minimum sigmoid opacity to include.
        depth_percentile: Clip depth at this percentile.

    Returns:
        DepthProfile with all depth analysis results.
    """
    xyz = splat["xyz"].astype(np.float64)
    opacity = splat["opacity"].astype(np.float64)

    # Filter to high-opacity, in-front-of-camera Gaussians
    sigmoid_op = 1.0 / (1.0 + np.exp(-opacity))
    z = xyz[:, 2]
    valid = (sigmoid_op > opacity_threshold) & (z > 0.1)

    if valid.sum() < 100:
        return _empty_profile(frame_idx, frame_name)

    xyz_valid = xyz[valid]
    z_valid = z[valid]

    # Clip depth outliers
    z_cutoff = np.percentile(z_valid, depth_percentile)
    depth_mask = z_valid < z_cutoff
    xyz_fg = xyz_valid[depth_mask]
    z_fg = z_valid[depth_mask]

    if len(z_fg) < 50:
        return _empty_profile(frame_idx, frame_name)

    # Project to image plane
    K = np.array([
        [focal_length, 0, image_width / 2],
        [0, focal_length, image_height / 2],
        [0, 0, 1],
    ])
    projected = (K @ xyz_fg.T).T
    px = projected[:, 0] / projected[:, 2]
    py = projected[:, 1] / projected[:, 2]

    # Clip to image bounds
    in_bounds = (px >= 0) & (px < image_width) & (py >= 0) & (py < image_height)
    px = px[in_bounds]
    py = py[in_bounds]
    depths = z_fg[in_bounds]

    if len(depths) < 50:
        return _empty_profile(frame_idx, frame_name)

    col_idx = np.clip(px.astype(int), 0, image_width - 1)
    row_idx = np.clip(py.astype(int), 0, image_height - 1)

    # Depth histogram
    hist, bin_edges = np.histogram(depths, bins=n_depth_bins,
                                    range=(depths.min(), depths.max()))
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    hist_norm = hist / max(hist.max(), 1)

    # Find peaks in histogram
    peak_indices, peak_prominences = _find_peaks_1d(hist_norm, min_prominence=0.05)
    depth_peaks = [float(bin_centers[i]) for i in peak_indices]
    depth_peak_strengths = peak_prominences

    # Horizontal profile (mean depth per column, binned to ~100 columns)
    n_cols = min(image_width, 200)
    col_bins = np.linspace(0, image_width, n_cols + 1)
    col_bin_idx = np.digitize(px, col_bins) - 1
    col_bin_idx = np.clip(col_bin_idx, 0, n_cols - 1)

    h_profile = np.full(n_cols, np.nan)
    h_std = np.full(n_cols, np.nan)
    for c in range(n_cols):
        mask = col_bin_idx == c
        if mask.sum() > 3:
            h_profile[c] = np.median(depths[mask])
            h_std[c] = np.std(depths[mask])

    # Vertical profile (mean depth per row, binned to ~100 rows)
    n_rows = min(image_height, 200)
    row_bins = np.linspace(0, image_height, n_rows + 1)
    row_bin_idx = np.digitize(py, row_bins) - 1
    row_bin_idx = np.clip(row_bin_idx, 0, n_rows - 1)

    v_profile = np.full(n_rows, np.nan)
    for r in range(n_rows):
        mask = row_bin_idx == r
        if mask.sum() > 3:
            v_profile[r] = np.median(depths[mask])

    # Floor gradient (lower half of image -- rows n_rows//2 to n_rows)
    lower_half = v_profile[n_rows // 2:]
    valid_lower = np.isfinite(lower_half)
    if valid_lower.sum() > 5:
        x_lower = np.arange(len(lower_half))[valid_lower]
        y_lower = lower_half[valid_lower]
        if len(x_lower) > 1:
            floor_gradient = float(np.polyfit(x_lower, y_lower, 1)[0])
        else:
            floor_gradient = 0.0
    else:
        floor_gradient = 0.0

    # Ceiling gradient (upper half -- rows 0 to n_rows//2)
    upper_half = v_profile[:n_rows // 2]
    valid_upper = np.isfinite(upper_half)
    if valid_upper.sum() > 5:
        x_upper = np.arange(len(upper_half))[valid_upper]
        y_upper = upper_half[valid_upper]
        if len(x_upper) > 1:
            ceiling_gradient = float(np.polyfit(x_upper, y_upper, 1)[0])
        else:
            ceiling_gradient = 0.0
    else:
        ceiling_gradient = 0.0

    # Wall segments from horizontal profile
    valid_h = np.where(np.isfinite(h_profile))[0]
    if len(valid_h) > 10:
        wall_segments = _find_constant_segments(h_profile, tolerance=0.15, min_length=5)
    else:
        wall_segments = []

    # Depth discontinuities
    if len(valid_h) > 10:
        discontinuities = _find_discontinuities(h_profile, min_jump=0.3)
    else:
        discontinuities = []

    return DepthProfile(
        frame_idx=frame_idx,
        frame_name=frame_name,
        depth_histogram=hist,
        depth_bin_centers=bin_centers,
        depth_peaks=depth_peaks,
        depth_peak_strengths=depth_peak_strengths,
        horizontal_profile=h_profile,
        horizontal_std=h_std,
        vertical_profile=v_profile,
        floor_gradient=floor_gradient,
        ceiling_gradient=ceiling_gradient,
        wall_segments=wall_segments,
        discontinuities=discontinuities,
        n_valid=len(depths),
        depth_median=float(np.median(depths)),
        depth_iqr=float(np.percentile(depths, 75) - np.percentile(depths, 25)),
    )


def _empty_profile(frame_idx: int, frame_name: str) -> DepthProfile:
    """Return an empty DepthProfile for frames with insufficient data."""
    return DepthProfile(
        frame_idx=frame_idx,
        frame_name=frame_name,
        depth_histogram=np.zeros(1),
        depth_bin_centers=np.zeros(1),
        depth_peaks=[],
        depth_peak_strengths=[],
        horizontal_profile=np.zeros(1),
        horizontal_std=np.zeros(1),
        vertical_profile=np.zeros(1),
        floor_gradient=0.0,
        ceiling_gradient=0.0,
        wall_segments=[],
        discontinuities=[],
        n_valid=0,
        depth_median=0.0,
        depth_iqr=0.0,
    )


def analyze_all_frames(
    splats: Dict[int, Dict[str, np.ndarray]],
    frame_names: Optional[Dict[int, str]] = None,
    image_width: int = 1080,
    image_height: int = 1920,
) -> Dict[int, DepthProfile]:
    """Analyze depth profiles for all SHARP frames.

    Args:
        splats: {frame_idx: splat_dict} in camera frame.
        frame_names: {frame_idx: filename stem}.

    Returns:
        {frame_idx: DepthProfile}
    """
    profiles = {}
    for idx in sorted(splats.keys()):
        name = (frame_names or {}).get(idx, f"frame_{idx:04d}")
        profiles[idx] = analyze_depth(
            splats[idx], frame_idx=idx, frame_name=name,
            image_width=image_width, image_height=image_height,
        )
    return profiles


def find_common_walls(
    depth_profiles: Dict[int, DepthProfile],
    depth_tolerance: float = 0.15,
    min_frames: int = 2,
) -> List[dict]:
    """Find wall depths that appear consistently across multiple frames.

    If multiple frames see a wall at approximately the same depth, that's
    a real structural surface -- not noise or a one-off object.

    Args:
        depth_profiles: {frame_idx: DepthProfile}.
        depth_tolerance: Relative tolerance for matching wall depths across frames.
        min_frames: Minimum number of frames that must agree on a wall depth.

    Returns:
        List of {depth, n_frames, frame_indices, confidence}.
    """
    # Collect all depth peaks across all frames
    all_peaks = []
    for idx, profile in depth_profiles.items():
        for peak, strength in zip(profile.depth_peaks, profile.depth_peak_strengths):
            all_peaks.append((peak, strength, idx))

    if not all_peaks:
        return []

    # Sort by depth
    all_peaks.sort(key=lambda x: x[0])

    # Cluster peaks by proximity
    clusters = []
    used = set()

    for i, (depth_i, str_i, idx_i) in enumerate(all_peaks):
        if i in used:
            continue

        cluster = [(depth_i, str_i, idx_i)]
        used.add(i)

        for j in range(i + 1, len(all_peaks)):
            if j in used:
                continue
            depth_j, str_j, idx_j = all_peaks[j]

            cluster_mean = np.mean([d for d, _, _ in cluster])
            if abs(depth_j - cluster_mean) / max(cluster_mean, 0.01) <= depth_tolerance:
                cluster.append((depth_j, str_j, idx_j))
                used.add(j)

        frame_indices = list(set(idx for _, _, idx in cluster))
        if len(frame_indices) >= min_frames:
            depths = [d for d, _, _ in cluster]
            strengths = [s for _, s, _ in cluster]
            clusters.append({
                "depth": float(np.mean(depths)),
                "depth_std": float(np.std(depths)),
                "n_frames": len(frame_indices),
                "frame_indices": sorted(frame_indices),
                "mean_strength": float(np.mean(strengths)),
                "confidence": float(len(frame_indices) / len(depth_profiles)),
            })

    # Sort by confidence (most frames agreeing = most confident)
    clusters.sort(key=lambda c: c["confidence"], reverse=True)
    return clusters
