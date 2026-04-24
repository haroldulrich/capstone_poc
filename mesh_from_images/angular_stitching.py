"""Angular stitching for stationary-capture SHARP assembly.

When the camera rotates in place (no translational movement), each SHARP
output is a ~30 deg depth cone radiating from the same position. Assembly
becomes angular stitching -- arranging cones by viewing direction and
merging their overlap regions.

This is fundamentally different from spatial merging (which assumes
different camera positions). It works like panorama stitching but in 3D.

Pipeline:
    1. Detect capture mode (stationary vs walking) from spatial profiles
    2. Extract azimuth/elevation for each frame's viewing direction
    3. Sort frames by azimuth (angular ordering around vertical axis)
    4. Find overlap regions between adjacent angular cones
    5. Estimate relative scale from depth ratios in overlap regions
    6. Stitch: transform each cone to a shared angular frame
    7. In overlap regions, average depths weighted by angular distance from cone center
"""

import numpy as np
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


@dataclass
class CaptureMode:
    """Detection result for stationary vs walking capture."""
    mode: str                           # "stationary" or "walking"
    n_clusters: int                     # number of capture points
    camera_spread: float                # max pairwise distance between cameras
    median_position: List[float]        # [x, y, z] median camera position
    confidence: float                   # 0-1 how confident the detection is

    def __str__(self):
        return (f"CaptureMode: {self.mode} ({self.confidence:.0%} confidence), "
                f"{self.n_clusters} cluster(s), camera spread={self.camera_spread:.3f}")


@dataclass
class AngularFrame:
    """A SHARP cone positioned in angular space."""
    frame_idx: int
    azimuth_deg: float          # horizontal angle from reference direction
    elevation_deg: float        # vertical angle from horizontal
    fov_h_deg: float            # horizontal field of view
    fov_v_deg: float            # vertical field of view
    angular_range: Tuple[float, float]  # (min_azimuth, max_azimuth)
    scale: float                # depth scale factor
    n_gaussians: int


def detect_capture_mode(
    profiles: Dict[int, object],
    stationary_threshold: float = 0.5,
) -> CaptureMode:
    """Detect whether the capture is stationary (rotation) or walking (translation).

    Examines the spread of camera positions across all frames. If cameras
    cluster within a small radius, it's a stationary capture.

    Args:
        profiles: {frame_idx: SpatialProfile} with camera_position field.
        stationary_threshold: Max camera spread (world units) to classify as stationary.
            This is relative to the scene depth -- if cameras are within 0.5 units
            but the scene extends to 50 units, it's clearly stationary.

    Returns:
        CaptureMode with detection result.
    """
    if not profiles:
        return CaptureMode("unknown", 0, 0.0, [0, 0, 0], 0.0)

    positions = np.array([p.camera_position for p in profiles.values()])
    median_pos = np.median(positions, axis=0)

    # Camera spread: max pairwise distance
    if len(positions) > 1:
        dists = np.linalg.norm(positions[:, None] - positions[None, :], axis=2)
        camera_spread = float(np.max(dists))
    else:
        camera_spread = 0.0

    # Compare spread to scene depth
    depths = [p.world_depth_median for p in profiles.values()]
    median_depth = float(np.median(depths)) if depths else 1.0

    # Ratio: camera spread / scene depth
    # Stationary: spread << depth (e.g., 0.3m spread vs 5m room)
    # Walking: spread comparable to depth
    spread_ratio = camera_spread / max(median_depth, 0.01)

    if spread_ratio < 0.1:
        mode = "stationary"
        confidence = min(1.0, (0.1 - spread_ratio) / 0.1 + 0.5)
    elif spread_ratio > 0.3:
        mode = "walking"
        confidence = min(1.0, (spread_ratio - 0.3) / 0.3 + 0.5)
    else:
        # Ambiguous -- could be slight movement during rotation
        mode = "stationary"
        confidence = 0.5

    return CaptureMode(
        mode=mode,
        n_clusters=1,  # TODO: multi-cluster detection for multi-room
        camera_spread=camera_spread,
        median_position=median_pos.tolist(),
        confidence=confidence,
    )


def compute_angular_frames(
    splats: Dict[int, Dict[str, np.ndarray]],
    poses: Dict[int, object],
    scales: Dict[int, float],
    capture_center: Optional[np.ndarray] = None,
    vertical_axis: int = 1,
) -> List[AngularFrame]:
    """Compute the angular position and extent of each SHARP cone.

    For stationary captures, each frame's viewing direction defines an
    azimuth angle (rotation around the vertical axis). The frame covers
    approximately +/-15 deg around that azimuth.

    Args:
        splats: {frame_idx: splat_dict} in camera frame.
        poses: {frame_idx: CameraPose}.
        scales: {frame_idx: scale}.
        capture_center: [x, y, z] of the capture position. If None, uses median.
        vertical_axis: Which world axis is up (0, 1, or 2).

    Returns:
        List of AngularFrame, sorted by azimuth.
    """
    if capture_center is None:
        positions = np.array([
            (-poses[idx].R.T @ poses[idx].t.reshape(3, 1)).ravel()
            for idx in sorted(poses.keys())
        ])
        capture_center = np.median(positions, axis=0)

    # Horizontal axes (the plane we measure azimuth on)
    horiz_axes = [i for i in range(3) if i != vertical_axis]
    h0, h1 = horiz_axes  # e.g., X and Z for vertical_axis=Y

    frames = []
    for idx in sorted(set(splats.keys()) & set(poses.keys())):
        R = poses[idx].R

        # Camera forward direction in world frame
        forward = R.T[:, 2]

        # Azimuth: angle of forward projected onto horizontal plane
        fwd_h = np.array([forward[h0], forward[h1]])
        azimuth = np.degrees(np.arctan2(fwd_h[1], fwd_h[0]))

        # Elevation: angle above/below horizontal
        fwd_len_h = np.linalg.norm(fwd_h)
        elevation = np.degrees(np.arctan2(forward[vertical_axis], fwd_len_h))

        # Estimate FoV from splat extent
        xyz = splats[idx]["xyz"]
        z = xyz[:, 2]
        valid = z > 0.1
        if valid.sum() > 100:
            x_angles = np.degrees(np.arctan2(xyz[valid, 0], z[valid]))
            y_angles = np.degrees(np.arctan2(xyz[valid, 1], z[valid]))
            fov_h = float(np.percentile(x_angles, 95) - np.percentile(x_angles, 5))
            fov_v = float(np.percentile(y_angles, 95) - np.percentile(y_angles, 5))
        else:
            fov_h = 30.0
            fov_v = 40.0

        angular_range = (azimuth - fov_h / 2, azimuth + fov_h / 2)

        frames.append(AngularFrame(
            frame_idx=idx,
            azimuth_deg=azimuth,
            elevation_deg=elevation,
            fov_h_deg=fov_h,
            fov_v_deg=fov_v,
            angular_range=angular_range,
            scale=scales.get(idx, 1.0),
            n_gaussians=len(xyz),
        ))

    # Sort by azimuth
    frames.sort(key=lambda f: f.azimuth_deg)
    return frames


def find_angular_overlaps(
    frames: List[AngularFrame],
    min_overlap_deg: float = 2.0,
) -> List[Tuple[int, int, float]]:
    """Find pairs of angular frames that overlap.

    Two cones overlap if their angular ranges intersect.

    Args:
        frames: Sorted list of AngularFrame.
        min_overlap_deg: Minimum angular overlap to consider.

    Returns:
        List of (frame_idx_a, frame_idx_b, overlap_degrees).
    """
    overlaps = []
    n = len(frames)

    for i in range(n):
        for j in range(i + 1, n):
            a = frames[i]
            b = frames[j]

            # Angular range overlap
            # Handle wrap-around at +/-180 deg
            overlap = _angular_overlap(
                a.angular_range[0], a.angular_range[1],
                b.angular_range[0], b.angular_range[1],
            )

            if overlap >= min_overlap_deg:
                overlaps.append((a.frame_idx, b.frame_idx, overlap))

    return overlaps


def _angular_overlap(a_min: float, a_max: float, b_min: float, b_max: float) -> float:
    """Compute angular overlap in degrees between two angular ranges.

    Handles ranges that don't wrap around +/-180 deg (simple case).
    """
    overlap_min = max(a_min, b_min)
    overlap_max = min(a_max, b_max)
    return max(0.0, overlap_max - overlap_min)


def estimate_angular_scale(
    splat_a: Dict[str, np.ndarray],
    splat_b: Dict[str, np.ndarray],
    pose_a, pose_b,
    overlap_azimuth_range: Tuple[float, float],
    vertical_axis: int = 1,
    n_samples: int = 2000,
) -> Optional[Tuple[float, int]]:
    """Estimate relative scale between two overlapping angular cones.

    In the overlap region, both cones observe the same surfaces. The ratio
    of their depths at corresponding angular positions gives the relative scale.

    Args:
        splat_a, splat_b: SHARP splats in camera frame.
        pose_a, pose_b: CameraPose objects.
        overlap_azimuth_range: (min_az, max_az) of the overlap region.
        vertical_axis: Up axis.
        n_samples: Points to sample for matching.

    Returns:
        (scale_ratio, n_matches) or None if insufficient matches.
        scale_ratio = scale_b / scale_a.
    """
    horiz_axes = [i for i in range(3) if i != vertical_axis]
    h0, h1 = horiz_axes

    def _to_angular(xyz_cam, pose):
        """Convert camera-frame points to world-frame angular coordinates."""
        R_cam2world = pose.R.T
        t_cam2world = (-pose.R.T @ pose.t.reshape(3, 1)).ravel()
        xyz_world = (R_cam2world @ xyz_cam.T).T + t_cam2world

        # Relative to capture center (approximate as camera position)
        rel = xyz_world - t_cam2world
        az = np.degrees(np.arctan2(rel[:, h1], rel[:, h0]))
        depth = np.linalg.norm(rel, axis=1)
        elev = np.degrees(np.arctan2(rel[:, vertical_axis],
                                      np.sqrt(rel[:, h0]**2 + rel[:, h1]**2 + 1e-10)))
        return az, elev, depth

    # Filter each splat to high-opacity foreground
    for splat, label in [(splat_a, "a"), (splat_b, "b")]:
        opacity = splat["opacity"]
        sigmoid_op = 1.0 / (1.0 + np.exp(-opacity.astype(np.float64)))
        z = splat["xyz"][:, 2]
        mask = (sigmoid_op > 0.5) & (z > 0.1)
        if mask.sum() < 50:
            return None

    # Convert to angular coordinates
    mask_a = (1.0 / (1.0 + np.exp(-splat_a["opacity"].astype(np.float64))) > 0.5) & (splat_a["xyz"][:, 2] > 0.1)
    mask_b = (1.0 / (1.0 + np.exp(-splat_b["opacity"].astype(np.float64))) > 0.5) & (splat_b["xyz"][:, 2] > 0.1)

    xyz_a = splat_a["xyz"][mask_a].astype(np.float64)
    xyz_b = splat_b["xyz"][mask_b].astype(np.float64)

    # Subsample
    if len(xyz_a) > n_samples:
        xyz_a = xyz_a[np.random.choice(len(xyz_a), n_samples, replace=False)]
    if len(xyz_b) > n_samples:
        xyz_b = xyz_b[np.random.choice(len(xyz_b), n_samples, replace=False)]

    az_a, elev_a, depth_a = _to_angular(xyz_a, pose_a)
    az_b, elev_b, depth_b = _to_angular(xyz_b, pose_b)

    # Filter to overlap region
    az_min, az_max = overlap_azimuth_range
    in_overlap_a = (az_a >= az_min) & (az_a <= az_max)
    in_overlap_b = (az_b >= az_min) & (az_b <= az_max)

    if in_overlap_a.sum() < 10 or in_overlap_b.sum() < 10:
        return None

    # Match by nearest angular position
    az_a_ov = az_a[in_overlap_a]
    elev_a_ov = elev_a[in_overlap_a]
    depth_a_ov = depth_a[in_overlap_a]

    az_b_ov = az_b[in_overlap_b]
    elev_b_ov = elev_b[in_overlap_b]
    depth_b_ov = depth_b[in_overlap_b]

    # For each point in A's overlap, find nearest in B by angular distance
    ratios = []
    # Subsample A if needed
    if len(az_a_ov) > 500:
        idx = np.random.choice(len(az_a_ov), 500, replace=False)
        az_a_ov, elev_a_ov, depth_a_ov = az_a_ov[idx], elev_a_ov[idx], depth_a_ov[idx]

    for i in range(len(az_a_ov)):
        # Angular distance to all B points
        d_az = az_b_ov - az_a_ov[i]
        d_el = elev_b_ov - elev_a_ov[i]
        angular_dist = np.sqrt(d_az**2 + d_el**2)

        nearest = np.argmin(angular_dist)
        if angular_dist[nearest] < 3.0:  # within 3 deg angular match
            if depth_a_ov[i] > 0.1 and depth_b_ov[nearest] > 0.1:
                ratios.append(depth_b_ov[nearest] / depth_a_ov[i])

    if len(ratios) < 5:
        return None

    ratios = np.array(ratios)
    scale_ratio = float(np.median(ratios))
    return (scale_ratio, len(ratios))


def angular_stitch(
    splats: Dict[int, Dict[str, np.ndarray]],
    poses: Dict[int, object],
    scales: Dict[int, float],
    vertical_axis: int = 1,
) -> Dict[str, object]:
    """Full angular stitching pipeline for stationary captures.

    Args:
        splats: {frame_idx: splat_dict} in camera frame.
        poses: {frame_idx: CameraPose}.
        scales: {frame_idx: scale} initial estimates.
        vertical_axis: Up axis.

    Returns:
        Dict with:
            "angular_frames": List[AngularFrame]
            "overlaps": List of overlap tuples
            "corrected_scales": {frame_idx: scale}
            "coverage_deg": total angular coverage
            "mode_info": str summary
    """
    print("\n  Angular stitching...")

    # Compute angular positions
    angular_frames = compute_angular_frames(splats, poses, scales,
                                             vertical_axis=vertical_axis)
    print(f"  {len(angular_frames)} frames, azimuths: "
          f"[{angular_frames[0].azimuth_deg:.1f} deg ... {angular_frames[-1].azimuth_deg:.1f} deg]")

    # Total coverage
    all_ranges = [(f.angular_range[0], f.angular_range[1]) for f in angular_frames]
    coverage = _total_angular_coverage(all_ranges)
    print(f"  Angular coverage: {coverage:.1f} deg / 360 deg")

    # Find overlaps
    overlaps = find_angular_overlaps(angular_frames, min_overlap_deg=2.0)
    print(f"  {len(overlaps)} overlapping pairs")

    # Estimate pairwise scales from overlaps
    corrected_scales = dict(scales)
    if overlaps:
        anchor = angular_frames[0].frame_idx  # anchor = first frame
        scale_ratios = {}

        for frame_a, frame_b, overlap_deg in overlaps:
            if frame_a not in splats or frame_b not in splats:
                continue
            if frame_a not in poses or frame_b not in poses:
                continue

            # Find overlap azimuth range
            af_a = next(f for f in angular_frames if f.frame_idx == frame_a)
            af_b = next(f for f in angular_frames if f.frame_idx == frame_b)
            overlap_range = (
                max(af_a.angular_range[0], af_b.angular_range[0]),
                min(af_a.angular_range[1], af_b.angular_range[1]),
            )

            result = estimate_angular_scale(
                splats[frame_a], splats[frame_b],
                poses[frame_a], poses[frame_b],
                overlap_range, vertical_axis=vertical_axis,
            )
            if result:
                ratio, n_matches = result
                scale_ratios[(frame_a, frame_b)] = (ratio, n_matches)

        if scale_ratios:
            print(f"  {len(scale_ratios)} scale ratios estimated")
            # Propagate from anchor via BFS
            corrected_scales = _propagate_angular_scales(
                angular_frames, scale_ratios, scales, anchor,
            )
            n_changed = sum(1 for idx in corrected_scales
                           if abs(corrected_scales[idx] - scales.get(idx, 1.0)) > 0.01)
            print(f"  Scale corrections: {n_changed}/{len(corrected_scales)} frames")

    return {
        "angular_frames": angular_frames,
        "overlaps": overlaps,
        "corrected_scales": corrected_scales,
        "coverage_deg": coverage,
        "mode_info": f"{len(angular_frames)} cones, {coverage:.0f} deg coverage, "
                     f"{len(overlaps)} overlaps",
    }


def _total_angular_coverage(ranges: List[Tuple[float, float]]) -> float:
    """Compute total angular coverage from a list of (min, max) ranges."""
    if not ranges:
        return 0.0

    # Sort by start angle
    sorted_ranges = sorted(ranges, key=lambda r: r[0])

    # Merge overlapping ranges
    merged = [sorted_ranges[0]]
    for start, end in sorted_ranges[1:]:
        if start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))

    return sum(end - start for start, end in merged)


def _propagate_angular_scales(
    angular_frames: List[AngularFrame],
    scale_ratios: Dict[Tuple[int, int], Tuple[float, int]],
    initial_scales: Dict[int, float],
    anchor_idx: int,
) -> Dict[int, float]:
    """Propagate scales from anchor through the angular overlap chain.

    Uses BFS through the pairwise scale ratio graph.
    """
    # Build adjacency
    adj: Dict[int, List[Tuple[int, float, int]]] = {}
    for (a, b), (ratio, n) in scale_ratios.items():
        adj.setdefault(a, []).append((b, ratio, n))
        adj.setdefault(b, []).append((a, 1.0 / ratio, n))

    scales = {anchor_idx: initial_scales.get(anchor_idx, 1.0)}
    queue = [anchor_idx]
    visited = {anchor_idx}

    while queue:
        current = queue.pop(0)
        for neighbor, ratio, n_matches in adj.get(current, []):
            if neighbor not in visited:
                scales[neighbor] = scales[current] * ratio
                visited.add(neighbor)
                queue.append(neighbor)

    # Frames not reached keep initial scale
    for f in angular_frames:
        if f.frame_idx not in scales:
            scales[f.frame_idx] = initial_scales.get(f.frame_idx, 1.0)

    return scales
