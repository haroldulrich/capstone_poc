"""Wall feature detection -- bay windows, hallways, alcoves.

Two detection methods:
1. From polar depth data (pre-rectangle): finds depth variations within each
   rectangle wall's azimuth range. A bay window shows as a subset of frames
   with deeper depth than the wall baseline.
2. From point cloud (post-rectangle): checks if points extend beyond walls.

Method 1 is preferred -- it uses the raw depth peaks before regularization
discards them. The rectangle is the baseline; features only ADD outward.
"""

import cv2
import numpy as np
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


@dataclass
class WallFeature:
    """A detected feature on a wall of the rectangle."""
    wall_index: int             # which wall (0-3) of the rectangle
    feature_type: str           # "bay_window", "hallway", "alcove", "doorway", "chimney"
    wall_fraction_start: float  # where on the wall it starts (0-1)
    wall_fraction_end: float    # where on the wall it ends (0-1)
    depth_offset: float         # how far it extends (positive=outward, negative=inward)
    return_angle_deg: float     # angle of the return walls (45=bay, 90=rectangular)
    confidence: float           # 0-1
    n_supporting_points: int


def _project_points_to_wall(
    points_2d: np.ndarray,
    wall_start: np.ndarray,
    wall_end: np.ndarray,
    max_distance: float = 5.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project 2D points onto a wall line segment.

    Returns:
        along_wall: (N,) position along wall (0=start, 1=end)
        perpendicular: (N,) signed distance from wall (positive=outward)
        mask: (N,) bool -- points within max_distance of the wall line
    """
    wall_vec = wall_end - wall_start
    wall_len = np.linalg.norm(wall_vec)
    if wall_len < 1e-6:
        return np.zeros(len(points_2d)), np.zeros(len(points_2d)), np.zeros(len(points_2d), dtype=bool)

    wall_dir = wall_vec / wall_len
    wall_normal = np.array([-wall_dir[1], wall_dir[0]])

    relative = points_2d - wall_start

    # Along-wall position (0 to 1)
    along = (relative @ wall_dir) / wall_len

    # Perpendicular distance (positive = outward from room)
    perp = relative @ wall_normal

    # Mask: near the wall's extent and within max_distance
    mask = (along >= -0.1) & (along <= 1.1) & (np.abs(perp) < max_distance)

    return along, perp, mask


def _classify_feature(
    width_fraction: float,
    depth: float,
    wall_length: float,
) -> Tuple[str, float]:
    """Classify a wall feature by its proportions.

    Returns (feature_type, return_angle_deg).
    """
    width_meters = width_fraction * wall_length
    depth_abs = abs(depth)

    if depth > 0:  # extends outward
        if width_fraction < 0.15:
            return "chimney", 90.0
        elif width_fraction < 0.40 and depth_abs < 2.0:
            # Bay window: moderate width, moderate depth -> 45 deg returns
            return "bay_window", 45.0
        elif width_fraction >= 0.40 or depth_abs >= 2.0:
            # Hallway or room extension: wide or deep -> 90 deg returns
            return "hallway", 90.0
        else:
            return "bay_window", 45.0
    else:  # extends inward (alcove)
        if width_fraction < 0.15:
            return "chimney", 90.0
        elif width_fraction < 0.40:
            return "alcove", 90.0
        else:
            return "alcove", 90.0


def detect_features_from_depth(
    rectangle: np.ndarray,
    raw_walls: list,
    camera_center: np.ndarray = None,
    min_depth_diff_fraction: float = 0.15,
) -> Tuple[np.ndarray, List[WallFeature]]:
    """Detect bay windows from depth transitions in the raw wall segments.

    Sorts raw wall segments by azimuth and finds where depth transitions
    from baseline to deeper. The transition azimuths define the bay window
    edges. The deeper section's depth defines how far out the bay extends.

    Args:
        rectangle: (4, 2) floor plan polygon vertices.
        raw_walls: List of WallSegment from wall detection (before regularization).
        camera_center: (2,) camera position. None = polygon center.
        min_depth_diff_fraction: Min relative depth difference to detect transition.

    Returns:
        (refined_polygon, features)
    """
    if len(rectangle) != 4 or not raw_walls:
        return rectangle.copy(), []

    if camera_center is None:
        camera_center = rectangle.mean(axis=0)

    # Sort raw walls by azimuth
    sorted_raw = sorted(raw_walls, key=lambda w: (w.azimuth_start + w.azimuth_end) / 2)
    if len(sorted_raw) < 3:
        return rectangle.copy(), []

    # Find the baseline depth (median of all raw wall depths)
    all_depths = [w.depth for w in sorted_raw]
    baseline = np.median(all_depths)
    print(f"    Baseline depth: {baseline:.2f}")

    # Find depth transitions: where does depth jump significantly above baseline?
    # A bay window is a contiguous run of "deep" segments flanked by "normal" segments
    deep_threshold = baseline * (1 + min_depth_diff_fraction)

    # Mark each segment as deep or normal
    is_deep = []
    for w in sorted_raw:
        is_deep.append(w.depth > deep_threshold)

    # Find contiguous runs of "deep" segments
    deep_runs = []
    run_start = None
    for i, deep in enumerate(is_deep):
        if deep and run_start is None:
            run_start = i
        elif not deep and run_start is not None:
            deep_runs.append((run_start, i - 1))
            run_start = None
    if run_start is not None:
        deep_runs.append((run_start, len(is_deep) - 1))

    if not deep_runs:
        print(f"    No depth transitions found (threshold={deep_threshold:.2f})")
        return rectangle.copy(), []

    print(f"    Found {len(deep_runs)} deep section(s):")

    features = []
    for run_start_idx, run_end_idx in deep_runs:
        deep_segments = sorted_raw[run_start_idx:run_end_idx + 1]
        deep_depth = np.median([w.depth for w in deep_segments])
        depth_offset = deep_depth - baseline

        # Transition azimuths: where depth changes
        # Left edge: azimuth of the first deep segment (or the gap between normal and deep)
        if run_start_idx > 0:
            left_az = (sorted_raw[run_start_idx - 1].azimuth_end + deep_segments[0].azimuth_start) / 2
        else:
            left_az = deep_segments[0].azimuth_start

        # Right edge: azimuth of the last deep segment
        if run_end_idx < len(sorted_raw) - 1:
            right_az = (deep_segments[-1].azimuth_end + sorted_raw[run_end_idx + 1].azimuth_start) / 2
        else:
            right_az = deep_segments[-1].azimuth_end

        print(f"      Deep section: az=[{left_az:.0f} deg, {right_az:.0f} deg], "
              f"depth={deep_depth:.2f} (baseline={baseline:.2f}, offset={depth_offset:.2f})")

        # Convert transition azimuths to positions on the rectangle wall
        # Find which rectangle wall this bay window sits on
        left_dir = np.array([np.cos(np.radians(left_az)), np.sin(np.radians(left_az))])
        right_dir = np.array([np.cos(np.radians(right_az)), np.sin(np.radians(right_az))])

        # Project onto rectangle walls to find which wall
        best_wall = None
        best_along_start = 0
        best_along_end = 1

        for i in range(4):
            j = (i + 1) % 4
            wall_start = rectangle[i]
            wall_end = rectangle[j]
            wall_vec = wall_end - wall_start
            wall_len = np.linalg.norm(wall_vec)
            wall_dir = wall_vec / max(wall_len, 1e-6)

            # Project transition points onto this wall
            left_point = camera_center + left_dir * deep_depth
            right_point = camera_center + right_dir * deep_depth

            along_left = np.dot(left_point - wall_start, wall_dir) / wall_len
            along_right = np.dot(right_point - wall_start, wall_dir) / wall_len

            # Bay window is on this wall if both points project within [0, 1]
            if -0.3 <= along_left <= 1.3 and -0.3 <= along_right <= 1.3:
                if best_wall is None or abs(along_left - 0.5) + abs(along_right - 0.5) < abs(best_along_start - 0.5) + abs(best_along_end - 0.5):
                    best_wall = i
                    best_along_start = np.clip(min(along_left, along_right), 0.05, 0.95)
                    best_along_end = np.clip(max(along_left, along_right), 0.05, 0.95)

        if best_wall is None:
            continue

        width_fraction = best_along_end - best_along_start
        feature_type, return_angle = _classify_feature(width_fraction, depth_offset,
                                                        np.linalg.norm(rectangle[(best_wall + 1) % 4] - rectangle[best_wall]))

        n_frames = sum(w.n_frames for w in deep_segments)
        confidence = np.mean([w.confidence for w in deep_segments])

        features.append(WallFeature(
            wall_index=best_wall,
            feature_type=feature_type,
            wall_fraction_start=best_along_start,
            wall_fraction_end=best_along_end,
            depth_offset=depth_offset,
            return_angle_deg=return_angle,
            confidence=confidence,
            n_supporting_points=n_frames,
        ))

    # Apply features
    applied_walls = set()
    refined = rectangle.copy()
    applied_features = []

    for feat in sorted(features, key=lambda f: f.confidence, reverse=True):
        if feat.wall_index in applied_walls:
            continue
        if feat.confidence < 0.3:
            continue

        new_polygon = _apply_feature(refined, feat)
        if new_polygon is not None:
            refined = new_polygon
            applied_walls.add(feat.wall_index)
            applied_features.append(feat)
            print(f"    Applied: Wall {feat.wall_index} -> {feat.feature_type} "
                  f"({feat.wall_fraction_start:.0%}-{feat.wall_fraction_end:.0%}, "
                  f"depth={feat.depth_offset:.2f}, angle={feat.return_angle_deg:.0f} deg)")

    return refined, applied_features


def detect_wall_features(
    rectangle: np.ndarray,
    points_2d: np.ndarray,
    points_3d: np.ndarray = None,
    floor_height: float = None,
    ceiling_height: float = None,
    min_depth: float = 0.3,
    min_width_fraction: float = 0.1,
    min_supporting_points: int = 50,
    min_vertical_span_fraction: float = 0.5,
    vertical_axis: int = 1,
) -> Tuple[np.ndarray, List[WallFeature]]:
    """Detect features on each wall of a rectangle using point cloud evidence.

    For each wall of the rectangle, projects nearby points and checks if
    they extend beyond the wall face. Extensions are classified by shape.

    Furniture filter: if 3D points are provided, features whose points
    don't span at least min_vertical_span_fraction of the room height
    are discarded (furniture, not wall features).

    Args:
        rectangle: (4, 2) floor plan polygon vertices (in order).
        points_2d: (N, 2) object point cloud projected to floor plane.
        points_3d: (N, 3) original 3D points (for vertical span check).
        floor_height: Floor height (for vertical span).
        ceiling_height: Ceiling height (for vertical span).
        min_depth: Minimum extension depth to consider a feature.
        min_width_fraction: Minimum fraction of wall width for a feature.
        min_supporting_points: Minimum points supporting a feature.
        min_vertical_span_fraction: Min fraction of room height a feature's points
            must span (0.5 = must cover 50% of floor-to-ceiling). Filters furniture.

    Returns:
        (refined_polygon, features):
            refined_polygon: (K, 2) -- rectangle with features applied (4-8 vertices)
            features: list of detected WallFeature objects
    """
    if len(rectangle) != 4 or len(points_2d) < 100:
        return rectangle.copy(), []

    room_height = None
    if floor_height is not None and ceiling_height is not None:
        room_height = ceiling_height - floor_height

    # Polygon center -- used to orient normals outward
    poly_center = rectangle.mean(axis=0)

    features = []

    for wall_idx in range(4):
        wall_start = rectangle[wall_idx]
        wall_end = rectangle[(wall_idx + 1) % 4]
        wall_length = np.linalg.norm(wall_end - wall_start)

        if wall_length < 0.1:
            continue

        # Project points onto this wall
        along, perp, mask = _project_points_to_wall(points_2d, wall_start, wall_end)

        # Ensure positive perp = OUTWARD from room center
        wall_vec = wall_end - wall_start
        wall_dir = wall_vec / max(np.linalg.norm(wall_vec), 1e-10)
        wall_normal = np.array([-wall_dir[1], wall_dir[0]])
        wall_mid = (wall_start + wall_end) / 2
        to_center = poly_center - wall_mid
        if np.dot(wall_normal, to_center) > 0:
            # Normal points toward center (inward) -- flip perp so positive = outward
            perp = -perp

        near_points_along = along[mask]
        near_points_perp = perp[mask]

        if len(near_points_along) < min_supporting_points:
            continue

        # Two detection modes:
        # 1. OUTWARD: points beyond the wall face (extension)
        # 2. RECESSION: points near the wall but pulling away in a section
        #    (bay window = wall face is further from center in one section)
        outward = near_points_perp > min_depth

        # Recession detection: check if wall points cluster at different depths
        # along the wall. A bay window shows as a gap where points pull inward.
        near_wall = (np.abs(near_points_perp) < min_depth * 3)  # points near the wall
        if near_wall.sum() > 20:
            # Bin along-wall position and check depth variation
            n_bins = 10
            bin_edges = np.linspace(0, 1, n_bins + 1)
            bin_depths = []
            for b in range(n_bins):
                in_bin = near_wall & (near_points_along >= bin_edges[b]) & (near_points_along < bin_edges[b+1])
                if in_bin.sum() > 3:
                    bin_depths.append(float(np.median(near_points_perp[in_bin])))
                else:
                    bin_depths.append(None)

            # Find sections where depth is significantly more negative (further from wall)
            valid_depths = [d for d in bin_depths if d is not None]
            if len(valid_depths) > 3:
                baseline = np.median(valid_depths)
                for b in range(n_bins):
                    if bin_depths[b] is not None and bin_depths[b] < baseline - min_depth:
                        # This section recedes -- it's a bay window candidate
                        # Mark the outward mask for this section
                        section_mask = (near_points_along >= bin_edges[b]) & (near_points_along < bin_edges[b+1])
                        # These points show the wall is FURTHER from center here
                        # Create synthetic "outward" points at the recession depth
                        recession_depth = abs(bin_depths[b] - baseline)
                        if recession_depth > min_depth:
                            outward = outward | (section_mask & (near_points_perp < baseline - min_depth * 0.5))

        for direction, dir_mask, sign in [("outward", outward, 1)]:
            if dir_mask.sum() < min_supporting_points:
                continue

            ext_along = near_points_along[dir_mask]
            ext_perp = near_points_perp[dir_mask]

            # Find the extent of the extension along the wall
            along_min = float(np.percentile(ext_along, 10))
            along_max = float(np.percentile(ext_along, 90))
            width_fraction = along_max - along_min

            if width_fraction < min_width_fraction:
                continue

            # Vertical span check -- filter furniture
            # Wall features span floor-to-ceiling; furniture is a narrow band
            if points_3d is not None and room_height is not None and room_height > 0.1:
                # Get the original mask indices for extending points
                # mask -> dir_mask are nested boolean masks
                mask_indices = np.where(mask)[0]
                ext_indices = mask_indices[dir_mask]

                ext_v = points_3d[ext_indices, vertical_axis]
                v_span = ext_v.max() - ext_v.min()
                v_fraction = v_span / room_height

                if v_fraction < min_vertical_span_fraction:
                    continue  # furniture, not wall feature

            # Depth of the extension
            depth = float(np.percentile(np.abs(ext_perp), 75)) * sign

            # Classify the feature
            feature_type, return_angle = _classify_feature(
                width_fraction, depth, wall_length,
            )

            # Confidence based on point density and consistency
            density = dir_mask.sum() / max(mask.sum(), 1)
            perp_std = float(np.std(ext_perp))
            consistency = 1.0 - min(perp_std / max(abs(depth), 0.1), 1.0)
            confidence = density * 0.4 + consistency * 0.4 + min(dir_mask.sum() / 200, 1.0) * 0.2

            features.append(WallFeature(
                wall_index=wall_idx,
                feature_type=feature_type,
                wall_fraction_start=along_min,
                wall_fraction_end=along_max,
                depth_offset=depth,
                return_angle_deg=return_angle,
                confidence=confidence,
                n_supporting_points=int(dir_mask.sum()),
            ))

    # Sort by confidence
    features.sort(key=lambda f: f.confidence, reverse=True)

    # Apply best feature per wall (don't apply multiple features to same wall)
    applied_walls = set()
    refined = rectangle.copy()
    applied_features = []

    for feat in features:
        if feat.wall_index in applied_walls:
            continue
        if feat.confidence < 0.3:
            continue

        new_polygon = _apply_feature(refined, feat)
        if new_polygon is not None:
            refined = new_polygon
            applied_walls.add(feat.wall_index)
            applied_features.append(feat)

    return refined, applied_features


def _apply_feature(
    polygon: np.ndarray,
    feature: WallFeature,
) -> Optional[np.ndarray]:
    """Apply a wall feature to a polygon by modifying one wall.

    Replaces a section of one wall with the feature geometry:
    - Bay window: wall -> return wall -> bay face -> return wall -> wall
    - Hallway: wall -> 90 deg turn -> extension -> 90 deg turn -> wall
    - Alcove: wall -> 90 deg indent -> back face -> 90 deg out -> wall
    """
    n = len(polygon)
    wall_idx = feature.wall_index
    wall_start = polygon[wall_idx]
    wall_end = polygon[(wall_idx + 1) % n]

    wall_vec = wall_end - wall_start
    wall_len = np.linalg.norm(wall_vec)
    wall_dir = wall_vec / max(wall_len, 1e-6)
    wall_normal = np.array([-wall_dir[1], wall_dir[0]])

    # Ensure normal points OUTWARD from polygon center
    poly_center = polygon.mean(axis=0)
    wall_mid = (wall_start + wall_end) / 2
    if np.dot(wall_normal, poly_center - wall_mid) > 0:
        wall_normal = -wall_normal

    # Points along the wall where the feature starts/ends
    feat_start_pos = wall_start + wall_dir * wall_len * feature.wall_fraction_start
    feat_end_pos = wall_start + wall_dir * wall_len * feature.wall_fraction_end

    # Depth offset along the wall normal
    depth = feature.depth_offset
    angle_rad = np.radians(feature.return_angle_deg)

    if abs(feature.return_angle_deg - 90) < 10:
        # Rectangular extension (hallway, chimney, alcove)
        bump_start = feat_start_pos + wall_normal * depth
        bump_end = feat_end_pos + wall_normal * depth
    elif abs(feature.return_angle_deg - 45) < 15:
        # Angled extension (bay window) -- return walls at angle
        inset = abs(depth) * np.tan(np.radians(90 - feature.return_angle_deg))
        bump_start = feat_start_pos + wall_dir * inset + wall_normal * depth
        bump_end = feat_end_pos - wall_dir * inset + wall_normal * depth
    else:
        return None

    # Build new polygon: replace the wall segment with feature geometry
    new_vertices = []
    for i in range(n):
        if i == wall_idx:
            new_vertices.append(polygon[i])  # wall start
            new_vertices.append(feat_start_pos)  # feature start on wall
            new_vertices.append(bump_start)  # feature corner 1
            new_vertices.append(bump_end)  # feature corner 2
            new_vertices.append(feat_end_pos)  # feature end on wall
        else:
            new_vertices.append(polygon[i])

    return np.array(new_vertices, dtype=np.float64)
