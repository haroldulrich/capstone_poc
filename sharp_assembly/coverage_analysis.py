"""Angular coverage analysis for SfM camera registrations.

After SfM registers cameras, this module computes which angular regions
of the scene are covered and where gaps remain.  Each camera is assumed
to contribute useful SHARP coverage within +/-40 deg of its viewing direction.

The analysis projects camera viewing directions onto a 360 deg azimuthal ring
and reports covered vs uncovered sectors.
"""

from __future__ import annotations

import json
import numpy as np
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional


# SHARP produces useful geometry within roughly +/-40 deg of the camera center
CAMERA_HALF_FOV_DEG = 40.0


@dataclass
class CoverageGap:
    """A contiguous angular gap in coverage."""
    start_deg: float      # gap starts at this azimuth
    end_deg: float        # gap ends at this azimuth
    span_deg: float       # angular width of the gap


@dataclass
class CoverageReport:
    """Angular coverage analysis result."""
    num_cameras: int
    num_input_frames: int
    registration_rate: float          # num_cameras / num_input_frames

    covered_deg: float                # total degrees covered (out of 360)
    coverage_pct: float               # covered_deg / 360 * 100
    num_gaps: int
    gaps: List[CoverageGap] = field(default_factory=list)
    largest_gap_deg: float = 0.0

    camera_azimuths_deg: List[float] = field(default_factory=list)
    centroid: Optional[List[float]] = None

    # Per-camera details
    camera_details: List[dict] = field(default_factory=list)

    def summary(self) -> dict:
        return {
            "num_cameras": self.num_cameras,
            "num_input_frames": self.num_input_frames,
            "registration_rate": round(self.registration_rate, 2),
            "coverage_pct": round(self.coverage_pct, 1),
            "covered_deg": round(self.covered_deg, 1),
            "num_gaps": self.num_gaps,
            "largest_gap_deg": round(self.largest_gap_deg, 1),
            "gaps": [
                {"start": round(g.start_deg, 1), "end": round(g.end_deg, 1),
                 "span": round(g.span_deg, 1)}
                for g in self.gaps
            ],
        }


def analyze_coverage(
    sfm_cameras_json: str,
    num_input_frames: int,
    half_fov_deg: float = CAMERA_HALF_FOV_DEG,
    azimuth_resolution: int = 360,
) -> CoverageReport:
    """Analyze angular coverage from SfM camera poses.

    Args:
        sfm_cameras_json: Path to sfm_cameras.json.
        num_input_frames: Total number of input frames (for registration rate).
        half_fov_deg: Half field-of-view per camera in degrees.
        azimuth_resolution: Number of bins for the azimuthal ring (1 deg per bin default).

    Returns:
        CoverageReport with gap analysis.
    """
    with open(sfm_cameras_json) as f:
        data = json.load(f)

    poses = data["poses"]
    num_cameras = len(poses)

    if num_cameras == 0:
        return CoverageReport(
            num_cameras=0,
            num_input_frames=num_input_frames,
            registration_rate=0.0,
            covered_deg=0.0,
            coverage_pct=0.0,
            num_gaps=1,
            gaps=[CoverageGap(0, 360, 360)],
            largest_gap_deg=360.0,
        )

    # Extract camera centers and viewing directions
    camera_centers = []
    camera_forwards = []

    for key, pose_data in poses.items():
        R = np.array(pose_data["R"])
        t = np.array(pose_data["t"]).reshape(3, 1)
        # Camera center in world frame: C = -R^T @ t
        center = (-R.T @ t).ravel()
        # Camera forward direction: third row of R (Z axis in camera frame)
        # In world frame, the camera looks along R^T @ [0,0,1]
        forward = R.T @ np.array([0, 0, 1])
        camera_centers.append(center)
        camera_forwards.append(forward)

    camera_centers = np.array(camera_centers)
    camera_forwards = np.array(camera_forwards)

    # Compute centroid of camera positions
    centroid = camera_centers.mean(axis=0)

    # For each camera, compute azimuth of its viewing direction
    # Azimuth = angle in the XZ plane (horizontal), measured from +X axis
    azimuths = []
    camera_details = []
    for i, (center, forward) in enumerate(zip(camera_centers, camera_forwards)):
        # Use the viewing direction projected onto horizontal plane
        az = np.degrees(np.arctan2(forward[2], forward[0])) % 360
        azimuths.append(az)
        camera_details.append({
            "index": list(poses.keys())[i],
            "azimuth_deg": round(float(az), 1),
            "center": center.tolist(),
        })

    azimuths = np.array(azimuths)

    # Build azimuthal coverage map
    coverage_map = np.zeros(azimuth_resolution, dtype=bool)
    bin_size = 360.0 / azimuth_resolution

    for az in azimuths:
        # Mark bins within +/-half_fov_deg of this camera's azimuth
        for offset in np.arange(-half_fov_deg, half_fov_deg + bin_size, bin_size):
            bin_idx = int(((az + offset) % 360) / bin_size) % azimuth_resolution
            coverage_map[bin_idx] = True

    # Count covered degrees
    covered_deg = float(coverage_map.sum()) * bin_size
    coverage_pct = covered_deg / 360.0 * 100.0

    # Find gaps (contiguous uncovered regions)
    gaps = _find_gaps(coverage_map, bin_size)

    largest_gap = max((g.span_deg for g in gaps), default=0.0)

    return CoverageReport(
        num_cameras=num_cameras,
        num_input_frames=num_input_frames,
        registration_rate=num_cameras / max(num_input_frames, 1),
        covered_deg=covered_deg,
        coverage_pct=coverage_pct,
        num_gaps=len(gaps),
        gaps=gaps,
        largest_gap_deg=largest_gap,
        camera_azimuths_deg=[round(float(a), 1) for a in sorted(azimuths)],
        centroid=centroid.tolist(),
        camera_details=camera_details,
    )


def _find_gaps(coverage_map: np.ndarray, bin_size: float) -> List[CoverageGap]:
    """Find contiguous uncovered regions in the circular coverage map."""
    n = len(coverage_map)
    if coverage_map.all():
        return []
    if not coverage_map.any():
        return [CoverageGap(0, 360, 360)]

    gaps = []
    in_gap = False
    gap_start = 0

    # Handle wrap-around: find the first covered bin to start scanning
    first_covered = int(np.argmax(coverage_map))

    for offset in range(n):
        i = (first_covered + offset) % n
        if not coverage_map[i]:
            if not in_gap:
                gap_start = i * bin_size
                in_gap = True
        else:
            if in_gap:
                gap_end = i * bin_size
                span = (gap_end - gap_start) % 360
                if span > 0:
                    gaps.append(CoverageGap(
                        start_deg=round(gap_start, 1),
                        end_deg=round(gap_end, 1),
                        span_deg=round(span, 1),
                    ))
                in_gap = False

    # If we ended in a gap (wraps around to start)
    if in_gap:
        gap_end = first_covered * bin_size
        span = (gap_end - gap_start) % 360
        if span > 0:
            gaps.append(CoverageGap(
                start_deg=round(gap_start, 1),
                end_deg=round(gap_end, 1),
                span_deg=round(span, 1),
            ))

    return gaps


def print_coverage_report(report: CoverageReport) -> None:
    """Print a formatted coverage analysis."""
    print(f"\n{'-' * 52}")
    print(f"  Angular Coverage Analysis")
    print(f"{'-' * 52}")
    print(f"  Cameras registered : {report.num_cameras} / {report.num_input_frames} "
          f"({report.registration_rate:.0%})")
    print(f"  Angular coverage   : {report.coverage_pct:.0f}% of 360 deg  "
          f"({report.covered_deg:.0f} deg covered)")
    print(f"  Gaps               : {report.num_gaps}")

    if report.gaps:
        print(f"  Largest gap        : {report.largest_gap_deg:.0f} deg")
        print(f"\n  Gap details:")
        for i, gap in enumerate(report.gaps):
            severity = "minor" if gap.span_deg < 30 else "moderate" if gap.span_deg < 90 else "LARGE"
            print(f"    Gap {i+1}: {gap.start_deg:.0f} deg -> {gap.end_deg:.0f} deg "
                  f"({gap.span_deg:.0f} deg span, {severity})")
    else:
        print(f"  Full 360 deg coverage achieved!")

    if report.camera_azimuths_deg:
        print(f"\n  Camera azimuths: {', '.join(f'{a:.0f} deg' for a in report.camera_azimuths_deg)}")

    # Quality assessment
    print(f"\n  Assessment: ", end="")
    if report.coverage_pct >= 80:
        print("Good coverage -- most surfaces should be directly observed")
    elif report.coverage_pct >= 50:
        print("Partial coverage -- significant gaps remain, expect noise at edges")
    elif report.coverage_pct >= 20:
        print("Limited coverage -- assembly will show only a portion of the scene")
    else:
        print("Insufficient coverage -- consider re-capture with more walking")
    print(f"{'-' * 52}")
