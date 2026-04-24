"""Wall detection from SHARP depth cones via polar wall mapping.

Extracts room walls by analyzing the depth histogram of each frame,
mapping wall distances to polar coordinates (azimuth, depth), then
converting to a cartesian floor plan polygon.

Supports complex room geometry:
- Rectangle (4 walls)
- Rectangle + bay window (6 walls)
- L-shape, T-shape, alcoves
- Any convex or mildly concave room

Pipeline:
    1. Per-frame: depth histogram -> find wall peak (farthest consistent surface)
    2. Cross-frame consensus: validate wall depths using neighbor agreement
    3. Polar map: (azimuth, wall_depth) -> smooth depth curve
    4. Wall segments: detect straight runs + corners from depth curve
    5. Floor plan: polar -> cartesian polygon
    6. Regularize: snap walls to straight lines, optionally enforce right angles
"""

import cv2
import numpy as np
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


@dataclass
class WallSegment:
    """A detected wall in polar coordinates."""
    azimuth_start: float    # degrees
    azimuth_end: float      # degrees
    depth: float            # distance from camera center
    n_frames: int           # how many frames support this wall
    confidence: float       # 0-1


@dataclass
class RoomDesign:
    """Clean geometric room from wall detection."""
    walls: List[WallSegment]
    corners_2d: np.ndarray
    floor_height: float
    ceiling_height: float
    camera_center: np.ndarray
    total_coverage_deg: float


def extract_wall_depth_per_frame(
    splat: Dict[str, np.ndarray],
    opacity_threshold: float = 0.5,
    depth_percentile: float = 90.0,
    min_wall_depth: float = 1.5,
    n_bins: int = 50,
) -> Optional[Dict]:
    """Extract the dominant wall depth from a single SHARP frame.

    Improved: filters to wall-distance range, finds the farthest consistent
    peak (not just the strongest), and reports multiple peaks for bay window
    detection.

    Args:
        min_wall_depth: Minimum depth to consider as a wall (filters floor/furniture).

    Returns:
        Dict with wall_depth, all_peaks, peak_strength, or None.
    """
    xyz = splat["xyz"].astype(np.float64)
    opacity = splat["opacity"].astype(np.float64)
    sigmoid_op = 1.0 / (1.0 + np.exp(-opacity))

    z = xyz[:, 2]
    mask = (sigmoid_op > opacity_threshold) & (z > 0.1)
    if mask.sum() < 100:
        return None

    depths = z[mask]
    z_cutoff = np.percentile(depths, depth_percentile)
    depths = depths[depths < z_cutoff]

    if len(depths) < 50:
        return None

    # Histogram
    hist, bin_edges = np.histogram(depths, bins=n_bins)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    hist_norm = hist / max(hist.max(), 1)

    # Find ALL peaks (not just the strongest)
    all_peaks = []
    for i in range(1, len(hist_norm) - 1):
        if hist_norm[i] > hist_norm[i-1] and hist_norm[i] > hist_norm[i+1]:
            if hist_norm[i] > 0.15:  # minimum prominence
                all_peaks.append({
                    "depth": float(bin_centers[i]),
                    "strength": float(hist_norm[i]),
                    "bin_idx": i,
                })

    # Filter to wall-distance range
    wall_peaks = [p for p in all_peaks if p["depth"] >= min_wall_depth]

    if not wall_peaks:
        # Fallback: use strongest peak above min_wall_depth
        far_mask = bin_centers >= min_wall_depth
        if far_mask.any():
            far_hist = hist_norm.copy()
            far_hist[~far_mask] = 0
            if far_hist.max() > 0.1:
                peak_idx = np.argmax(far_hist)
                wall_peaks = [{"depth": float(bin_centers[peak_idx]),
                               "strength": float(hist_norm[peak_idx])}]

    if not wall_peaks:
        return None

    # Primary wall = farthest strong peak (back wall)
    # Sort by depth descending, take the first with strength > 0.3
    wall_peaks.sort(key=lambda p: p["depth"], reverse=True)
    primary = None
    for p in wall_peaks:
        if p["strength"] > 0.25:
            primary = p
            break
    if primary is None:
        primary = wall_peaks[0]  # take farthest regardless

    return {
        "wall_depth": primary["depth"],
        "peak_strength": primary["strength"],
        "all_peaks": wall_peaks,
        "n_peaks": len(wall_peaks),
        "depth_median": float(np.median(depths)),
        "depth_std": float(np.std(depths)),
    }


def build_polar_wall_map(
    frame_wall_data: Dict[int, Dict],
    azimuths: Dict[int, float],
    min_peak_strength: float = 0.2,
) -> List[Dict]:
    """Build a polar map of (azimuth, wall_depth) from per-frame data.

    Returns sorted list of {azimuth, depth, strength, frame_idx, all_peaks}.
    """
    points = []
    for idx in sorted(frame_wall_data.keys()):
        if idx not in azimuths:
            continue
        data = frame_wall_data[idx]
        if data["peak_strength"] < min_peak_strength:
            continue
        points.append({
            "azimuth": azimuths[idx],
            "depth": data["wall_depth"],
            "strength": data["peak_strength"],
            "frame_idx": idx,
            "all_peaks": data.get("all_peaks", []),
        })

    points.sort(key=lambda p: p["azimuth"])
    return points


def validate_wall_depths(
    polar_points: List[Dict],
    neighbor_window: float = 15.0,
    max_deviation: float = 0.4,
) -> List[Dict]:
    """Validate wall depths using cross-frame neighbor consensus.

    For each point, check if nearby azimuth neighbors agree on the depth.
    Points that disagree with their neighbors are likely floor/furniture peaks.

    Args:
        neighbor_window: Azimuth window (degrees) to look for neighbors.
        max_deviation: Max relative depth deviation from neighbor median.

    Returns:
        Filtered list of validated polar points.
    """
    if len(polar_points) < 3:
        return polar_points

    validated = []
    for i, pt in enumerate(polar_points):
        # Find neighbors within azimuth window
        neighbors = []
        for j, other in enumerate(polar_points):
            if i == j:
                continue
            az_diff = abs(pt["azimuth"] - other["azimuth"])
            if az_diff < neighbor_window:
                neighbors.append(other["depth"])

        if not neighbors:
            # No neighbors -- keep with lower confidence
            pt_copy = dict(pt)
            pt_copy["strength"] *= 0.5
            validated.append(pt_copy)
            continue

        neighbor_median = np.median(neighbors)
        deviation = abs(pt["depth"] - neighbor_median) / max(neighbor_median, 0.1)

        if deviation < max_deviation:
            validated.append(pt)
        # else: discard as outlier (floor/furniture peak)

    return validated


def detect_walls_from_polar(
    polar_points: List[Dict],
    azimuth_gap_threshold: float = 25.0,
    depth_consistency_threshold: float = 0.25,
) -> List[WallSegment]:
    """Detect wall segments from the polar wall map.

    Improved: tighter depth consistency for cleaner wall detection,
    and detects bay windows as depth bumps.
    """
    if not polar_points:
        return []

    walls = []
    current_wall = [polar_points[0]]

    for i in range(1, len(polar_points)):
        prev = polar_points[i - 1]
        curr = polar_points[i]

        az_gap = curr["azimuth"] - prev["azimuth"]
        depth_change = abs(curr["depth"] - prev["depth"]) / max(prev["depth"], 0.1)

        if az_gap < azimuth_gap_threshold and depth_change < depth_consistency_threshold:
            current_wall.append(curr)
        else:
            if len(current_wall) >= 1:
                walls.append(_make_wall_segment(current_wall))
            current_wall = [curr]

    if current_wall:
        walls.append(_make_wall_segment(current_wall))

    return walls


def _make_wall_segment(points: List[Dict]) -> WallSegment:
    """Create a WallSegment from a cluster of polar points."""
    azimuths = [p["azimuth"] for p in points]
    depths = [p["depth"] for p in points]
    strengths = [p["strength"] for p in points]

    # Confidence based on: frame count, depth consistency, peak strength
    depth_std = float(np.std(depths)) if len(depths) > 1 else 0.0
    depth_med = float(np.median(depths))
    consistency = 1.0 - min(depth_std / max(depth_med, 0.1), 1.0)  # 0=noisy, 1=flat wall
    span = max(azimuths) - min(azimuths) if len(azimuths) > 1 else 5.0

    confidence = (
        float(np.mean(strengths)) * 0.3 +          # peak strength
        consistency * 0.3 +                          # depth flatness
        min(len(points) / 5.0, 1.0) * 0.2 +        # frame support (cap at 5)
        min(span / 30.0, 1.0) * 0.2                 # angular span (cap at 30 deg)
    )

    return WallSegment(
        azimuth_start=min(azimuths),
        azimuth_end=max(azimuths),
        depth=depth_med,
        n_frames=len(points),
        confidence=float(confidence),
    )


def score_and_rank_walls(walls: List[WallSegment]) -> List[WallSegment]:
    """Score and rank wall segments by confidence.

    Walls are scored on:
    - confidence (from _make_wall_segment: frame count, depth consistency, strength, span)
    - azimuth span (wider = more visible = more certain)
    - n_frames (more supporting frames = more certain)

    Returns walls sorted by confidence descending.
    """
    return sorted(walls, key=lambda w: w.confidence, reverse=True)


def classify_room_shape(walls: List[WallSegment], min_confidence: float = 0.3) -> Dict:
    """Classify the room shape from scored wall segments.

    Determines if the room is a rectangle, has bay windows, or is complex.
    Decides how many walls to keep and what regularization to apply.

    Returns:
        Dict with shape type, wall count, and regularization recommendation.
    """
    confident_walls = [w for w in walls if w.confidence >= min_confidence]

    if len(confident_walls) < 3:
        return {
            "shape": "insufficient",
            "n_walls": len(confident_walls),
            "regularize": "rectangle",
            "note": "Too few confident walls -- defaulting to rectangle",
        }

    # Sort by azimuth for analysis
    sorted_walls = sorted(confident_walls, key=lambda w: w.azimuth_start)

    # Check for depth anomalies (bay window = deeper section within a wall's range)
    depths = [w.depth for w in sorted_walls]
    median_depth = np.median(depths)
    depth_range = max(depths) - min(depths)
    relative_range = depth_range / max(median_depth, 0.1)

    # Count walls with significantly different depths
    depth_groups = []
    current_group = [sorted_walls[0]]
    for i in range(1, len(sorted_walls)):
        depth_diff = abs(sorted_walls[i].depth - current_group[-1].depth) / max(current_group[-1].depth, 0.1)
        if depth_diff < 0.25:  # same depth group
            current_group.append(sorted_walls[i])
        else:
            depth_groups.append(current_group)
            current_group = [sorted_walls[i]]
    depth_groups.append(current_group)

    n_depth_levels = len(depth_groups)

    # Classification logic
    if n_depth_levels <= 2 and len(confident_walls) <= 5:
        if relative_range < 0.3:
            # All walls at similar depth -- simple rectangle
            return {
                "shape": "rectangle",
                "n_walls": 4,
                "regularize": "rectangle",
                "n_confident": len(confident_walls),
                "note": f"Consistent depth (range={relative_range:.1%}), rectangle",
            }
        else:
            # Two depth levels -- possible bay window
            return {
                "shape": "bay_window",
                "n_walls": 6,
                "regularize": "auto",
                "n_confident": len(confident_walls),
                "depth_groups": n_depth_levels,
                "note": f"Two depth levels (range={relative_range:.1%}), possible bay window",
            }
    elif len(confident_walls) <= 8:
        return {
            "shape": "complex",
            "n_walls": len(confident_walls),
            "regularize": "straight",
            "n_confident": len(confident_walls),
            "depth_groups": n_depth_levels,
            "note": f"{n_depth_levels} depth levels, complex shape",
        }
    else:
        return {
            "shape": "noisy",
            "n_walls": len(confident_walls),
            "regularize": "rectangle",
            "n_confident": len(confident_walls),
            "note": f"Too many walls ({len(confident_walls)}) -- likely noise, defaulting to rectangle",
        }


def walls_to_floor_plan(
    walls: List[WallSegment],
    camera_center: np.ndarray = None,
    regularize: str = "auto",
) -> np.ndarray:
    """Convert wall segments to a 2D floor plan polygon.

    Args:
        walls: Detected wall segments.
        camera_center: (2,) camera position. Defaults to origin.
        regularize: "auto" (classify and decide), "rectangle" (force 4),
            "straight" (any count, straight lines), "none" (raw).

    Returns:
        (K, 2) floor plan polygon vertices.
    """
    if not walls:
        return np.zeros((0, 2))

    if camera_center is None:
        camera_center = np.array([0.0, 0.0])

    # Score and rank walls
    ranked = score_and_rank_walls(walls)

    # Auto-classify if requested
    if regularize == "auto":
        classification = classify_room_shape(ranked)
        regularize = classification["regularize"]
        print(f"    Room shape: {classification['shape']} -> {regularize}")
        print(f"    {classification['note']}")
        # If auto resolved to "auto" again (bay window), use straight
        if regularize == "auto":
            regularize = "straight"

    # Convert walls to cartesian endpoints
    vertices = []
    # Use only confident walls for the polygon
    min_conf = 0.2
    strong_walls = [w for w in ranked if w.confidence >= min_conf]
    if len(strong_walls) < 3:
        strong_walls = ranked[:max(4, len(ranked))]  # fallback: use top 4

    for wall in strong_walls:
        az_start = np.radians(wall.azimuth_start)
        az_end = np.radians(wall.azimuth_end)
        d = wall.depth

        x1 = camera_center[0] + d * np.cos(az_start)
        y1 = camera_center[1] + d * np.sin(az_start)
        x2 = camera_center[0] + d * np.cos(az_end)
        y2 = camera_center[1] + d * np.sin(az_end)

        vertices.append([x1, y1])
        vertices.append([x2, y2])

    vertices = np.array(vertices, dtype=np.float64)

    if len(vertices) < 3:
        return vertices

    # Build polygon from convex hull
    pts_f32 = vertices.astype(np.float32).reshape(-1, 1, 2)
    hull = cv2.convexHull(pts_f32)

    if regularize == "rectangle":
        polygon = _regularize_rectangle(hull.reshape(-1, 2).astype(np.float64))
    elif regularize == "straight":
        perimeter = cv2.arcLength(hull, True)
        epsilon = perimeter * 0.02
        simplified = cv2.approxPolyDP(hull, epsilon, True)
        polygon = simplified.reshape(-1, 2).astype(np.float64)
        polygon = _snap_to_straight_walls(polygon)
    else:
        polygon = hull.reshape(-1, 2).astype(np.float64)

    return polygon


def _regularize_rectangle(polygon: np.ndarray) -> np.ndarray:
    """Force polygon to axis-aligned rectangle using dominant edge direction."""
    if len(polygon) < 4:
        return polygon

    # Find dominant edge direction
    edges = []
    for i in range(len(polygon)):
        j = (i + 1) % len(polygon)
        edge = polygon[j] - polygon[i]
        edges.append(edge)

    edge_lengths = [np.linalg.norm(e) for e in edges]
    dominant_idx = np.argmax(edge_lengths)
    dominant_dir = edges[dominant_idx] / max(edge_lengths[dominant_idx], 1e-10)
    perp_dir = np.array([-dominant_dir[1], dominant_dir[0]])

    # Project to dominant frame
    center = polygon.mean(axis=0)
    relative = polygon - center
    proj_dom = relative @ dominant_dir
    proj_perp = relative @ perp_dir

    # Build rectangle
    rect = np.array([
        [proj_dom.min(), proj_perp.min()],
        [proj_dom.max(), proj_perp.min()],
        [proj_dom.max(), proj_perp.max()],
        [proj_dom.min(), proj_perp.max()],
    ])

    # Back to world frame
    return np.array([center + r[0] * dominant_dir + r[1] * perp_dir for r in rect])


def _snap_to_straight_walls(polygon: np.ndarray) -> np.ndarray:
    """Snap each edge to a perfectly straight line.

    For each pair of consecutive vertices, if the edge angle is within
    10 deg of horizontal or vertical (in dominant frame), snap it.
    """
    if len(polygon) < 3:
        return polygon

    # Find dominant direction from longest edge
    edges = [polygon[(i+1) % len(polygon)] - polygon[i] for i in range(len(polygon))]
    lengths = [np.linalg.norm(e) for e in edges]
    dom_idx = np.argmax(lengths)
    dom_angle = np.arctan2(edges[dom_idx][1], edges[dom_idx][0])

    # For each edge, snap to nearest multiple of 90 deg relative to dominant
    snapped = polygon.copy()
    for i in range(len(polygon)):
        j = (i + 1) % len(polygon)
        edge = snapped[j] - snapped[i]
        edge_angle = np.arctan2(edge[1], edge[0])

        # Relative angle to dominant
        rel_angle = edge_angle - dom_angle
        # Snap to nearest 90 deg
        snapped_rel = round(rel_angle / (np.pi / 2)) * (np.pi / 2)

        if abs(rel_angle - snapped_rel) < np.radians(15):
            # Close enough to snap -- adjust endpoint
            edge_len = np.linalg.norm(edge)
            new_angle = dom_angle + snapped_rel
            snapped[j] = snapped[i] + edge_len * np.array([np.cos(new_angle), np.sin(new_angle)])

    return snapped


def build_room_from_walls(
    splats: Dict[int, Dict[str, np.ndarray]],
    poses: Dict[int, object],
    scales: Dict[int, float],
    camera_center_2d: Optional[np.ndarray] = None,
    vertical_axis: int = 1,
    regularize: str = "auto",
) -> Tuple[np.ndarray, List[WallSegment], Dict]:
    """Full pipeline: SHARP splats -> wall detection -> floor plan polygon.

    Args:
        regularize: "auto" (classify shape and decide), "rectangle" (4 walls),
            "straight" (any count, straight walls), or "none" (raw).

    Returns:
        (floor_plan_polygon, wall_segments, info_dict)
    """
    horiz = [i for i in range(3) if i != vertical_axis]

    # Step 1: Per-frame wall depth
    print("  Step 1: Extracting wall depths per frame...")
    frame_wall_data = {}
    for idx in sorted(set(splats.keys()) & set(poses.keys())):
        result = extract_wall_depth_per_frame(splats[idx])
        if result:
            result["wall_depth"] *= scales.get(idx, 1.0)
            # Scale all peaks too
            for p in result.get("all_peaks", []):
                p["depth"] *= scales.get(idx, 1.0)
            frame_wall_data[idx] = result

    print(f"    {len(frame_wall_data)}/{len(splats)} frames have wall depth data")

    # Step 2: Get azimuths
    azimuths = {}
    for idx in sorted(poses.keys()):
        cam_fwd = poses[idx].R.T[:, 2]
        az = float(np.degrees(np.arctan2(cam_fwd[horiz[1]], cam_fwd[horiz[0]])))
        azimuths[idx] = az

    # Step 3: Build polar wall map
    print("  Step 2: Building polar wall map...")
    polar_map = build_polar_wall_map(frame_wall_data, azimuths)
    print(f"    {len(polar_map)} polar points")

    # Step 3b: Validate with cross-frame consensus
    print("  Step 3: Cross-frame validation...")
    validated = validate_wall_depths(polar_map)
    n_removed = len(polar_map) - len(validated)
    if n_removed > 0:
        print(f"    Removed {n_removed} outlier points (floor/furniture peaks)")
    polar_map = validated

    if polar_map:
        depths = [p["depth"] for p in polar_map]
        azs = [p["azimuth"] for p in polar_map]
        print(f"    Azimuth: {min(azs):.0f} deg -> {max(azs):.0f} deg")
        print(f"    Depth: {min(depths):.2f} -> {max(depths):.2f} (median={np.median(depths):.2f})")

    # Step 4: Detect and score wall segments
    print(f"  Step 4: Detecting wall segments...")
    walls = detect_walls_from_polar(polar_map)
    ranked = score_and_rank_walls(walls)
    print(f"    {len(walls)} walls detected, ranked by confidence:")
    for i, w in enumerate(ranked):
        print(f"      Wall {i}: az=[{w.azimuth_start:.0f} deg, {w.azimuth_end:.0f} deg], "
              f"depth={w.depth:.2f}, frames={w.n_frames}, conf={w.confidence:.2f}")

    # Step 4b: Classify room shape
    classification = classify_room_shape(ranked)
    print(f"    Classification: {classification['shape']} ({classification['note']})")

    # Step 5: Convert to floor plan
    print(f"  Step 5: Building floor plan (regularize={regularize})...")
    floor_plan = walls_to_floor_plan(ranked, camera_center_2d, regularize=regularize)
    print(f"    Floor plan: {len(floor_plan)} vertices")

    coverage = (max(azs) - min(azs)) if polar_map else 0.0

    info = {
        "n_frames_with_walls": len(frame_wall_data),
        "n_polar_points": len(polar_map),
        "n_validated": len(validated),
        "n_walls_raw": len(walls),
        "n_walls_confident": len([w for w in ranked if w.confidence >= 0.3]),
        "n_floor_plan_vertices": len(floor_plan),
        "total_coverage_deg": coverage,
        "classification": classification,
        "regularize": regularize,
        "walls": [
            {
                "azimuth_range": [w.azimuth_start, w.azimuth_end],
                "depth": w.depth,
                "n_frames": w.n_frames,
                "confidence": w.confidence,
            }
            for w in ranked
        ],
        "wall_depths": [w.depth for w in ranked],
    }

    return floor_plan, walls, info
