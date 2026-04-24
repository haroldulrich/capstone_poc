"""Floor assembly -- combine multiple room designs into one floor plan.

Takes room_design.ply files with placement metadata (position, rotation)
and merges them into a single floor mesh. Shared walls between adjacent
rooms are detected and merged.
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .config import FloorConfig, RoomPlacement


def load_room_mesh(
    ply_path: str,
    legend_path: Optional[str] = None,
    apply_scale: bool = True,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Load vertices, faces, and optional RGBA colors from an ASCII PLY mesh.

    If `legend_path` is provided and `apply_scale` is True, reads the scale
    block from that JSON and uniformly scales vertex positions around
    origin. This keeps the PLY geometry consistent with the scaled polygon
    that `import_rooms_from_scans` applies to the layout.

    Returns (vertices, faces, colors) where colors is (V, 4) uint8 or None.
    """
    vertices = []
    faces = []
    colors = []
    n_verts = 0
    n_faces = 0
    has_color = False
    has_alpha = False
    in_header = True

    with open(ply_path, "r") as f:
        for line in f:
            line = line.strip()
            if in_header:
                if line.startswith("element vertex"):
                    n_verts = int(line.split()[-1])
                elif line.startswith("element face"):
                    n_faces = int(line.split()[-1])
                elif line == "property uchar red":
                    has_color = True
                elif line == "property uchar alpha":
                    has_alpha = True
                elif line == "end_header":
                    in_header = False
                continue
            if n_verts > 0:
                parts = line.split()
                vertices.append([float(parts[0]), float(parts[1]), float(parts[2])])
                if has_color:
                    r, g, b = int(parts[3]), int(parts[4]), int(parts[5])
                    a = int(parts[6]) if has_alpha else 255
                    colors.append([r, g, b, a])
                n_verts -= 1
            elif n_faces > 0:
                parts = line.split()
                faces.append([int(parts[1]), int(parts[2]), int(parts[3])])
                n_faces -= 1

    vert_arr = np.array(vertices, dtype=np.float64)
    face_arr = np.array(faces, dtype=np.int64)
    color_arr = np.array(colors, dtype=np.uint8) if colors else None

    if apply_scale and legend_path:
        try:
            from mesh_from_images.scale_normalization import read_scale_from_legend
            scale = read_scale_from_legend(legend_path)
            if scale and scale != 1.0 and len(vert_arr) > 0:
                vert_arr = vert_arr * float(scale)
        except Exception:
            pass  # legacy or missing -- leave as-is

    return vert_arr, face_arr, color_arr


def transform_room(
    vertices: np.ndarray,
    position: List[float],
    rotation_deg: float = 0.0,
    vertical_axis: int = 1,
    scale: float = 1.0,
) -> np.ndarray:
    """Transform room vertices by scale, rotation, and position offset.

    Args:
        vertices: (V, 3) room mesh vertices.
        position: [x, z] offset on the floor plan.
        rotation_deg: Rotation around vertical axis.
        scale: Uniform scale factor applied around centroid.

    Returns:
        Transformed vertices.
    """
    horiz = [i for i in range(3) if i != vertical_axis]
    transformed = vertices.copy()

    center = transformed[:, horiz].mean(axis=0)

    # Scale around centroid (horizontal axes only)
    if scale != 1.0:
        relative = transformed[:, horiz] - center
        transformed[:, horiz] = relative * scale + center
        # Recompute center after scale
        center = transformed[:, horiz].mean(axis=0)

    if rotation_deg != 0:
        angle = np.radians(rotation_deg)
        cos_a, sin_a = np.cos(angle), np.sin(angle)

        # Rotate around centroid in the horizontal plane
        relative = transformed[:, horiz] - center

        rotated = np.zeros_like(relative)
        rotated[:, 0] = relative[:, 0] * cos_a - relative[:, 1] * sin_a
        rotated[:, 1] = relative[:, 0] * sin_a + relative[:, 1] * cos_a

        transformed[:, horiz] = rotated + center

    # Apply position offset
    transformed[:, horiz[0]] += position[0]
    transformed[:, horiz[1]] += position[1] if len(position) > 1 else 0

    return transformed


def assemble_floor(
    floor_config: FloorConfig,
    vertical_axis: int = 1,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Dict]:
    """Assemble all rooms on one floor into a single mesh.

    Args:
        floor_config: FloorConfig with room placements.

    Returns:
        (vertices, faces, colors_or_None, info_dict)
    """
    all_verts = []
    all_faces = []
    all_colors = []
    has_any_color = False
    offset = 0
    room_info = []

    print(f"  Floor {floor_config.floor_index}: {floor_config.label}")
    print(f"    Height: {floor_config.height}")
    print(f"    Rooms: {len(floor_config.rooms)}")

    for room in floor_config.rooms:
        ply_path = room.source_ply
        if not Path(ply_path).exists():
            print(f"    WARNING: Room '{room.room_id}' source not found: {ply_path}")
            continue

        verts, faces, colors = load_room_mesh(ply_path)
        if len(verts) == 0:
            print(f"    WARNING: Room '{room.room_id}' has no vertices")
            continue

        # Transform room to its position on the floor
        verts = transform_room(verts, room.position, room.rotation_deg, vertical_axis)

        all_verts.append(verts)
        all_faces.append(faces + offset)
        if colors is not None:
            all_colors.append(colors)
            has_any_color = True
        else:
            # Default light grey for rooms without color
            default = np.full((len(verts), 4), 200, dtype=np.uint8)
            default[:, 3] = 255
            all_colors.append(default)
        offset += len(verts)

        dims = room.load_dimensions()
        room_info.append({
            "room_id": room.room_id,
            "label": room.label or room.room_id,
            "n_vertices": len(verts),
            "n_faces": len(faces),
            "position": room.position,
            "rotation_deg": room.rotation_deg,
            "area": dims.get("floor_area", 0) if dims else 0,
        })

        color_note = f", {len(colors)} colors" if colors is not None else ""
        print(f"    Room '{room.room_id}': {len(verts)} verts{color_note}, "
              f"pos=[{room.position[0]:.1f}, {room.position[1]:.1f}], "
              f"rot={room.rotation_deg} deg")

    if not all_verts:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64), None, {"error": "no rooms loaded"}

    # Normalize floor/ceiling: all rooms on this floor should share the same
    # floor and ceiling height. Use the consensus floor (min of all room floors)
    # and ceiling (max of all room ceilings).
    if len(all_verts) > 1:
        combined_temp = np.concatenate(all_verts)
        v_coords = combined_temp[:, vertical_axis]
        shared_floor = v_coords.min()
        shared_ceiling = v_coords.max()

        for i, verts in enumerate(all_verts):
            v = verts[:, vertical_axis]
            room_floor = v.min()
            room_ceiling = v.max()
            room_height = room_ceiling - room_floor

            if room_height > 0:
                # Snap floor vertices to shared floor, ceiling to shared ceiling
                floor_mask = np.abs(v - room_floor) < room_height * 0.1
                ceiling_mask = np.abs(v - room_ceiling) < room_height * 0.1
                verts[floor_mask, vertical_axis] = shared_floor
                verts[ceiling_mask, vertical_axis] = shared_ceiling

        print(f"    Normalized floor/ceiling: floor={shared_floor:.2f}, ceiling={shared_ceiling:.2f}")

    merged_verts = np.concatenate(all_verts)
    merged_faces = np.concatenate(all_faces)
    merged_colors = np.concatenate(all_colors) if has_any_color else None

    info = {
        "floor_index": floor_config.floor_index,
        "label": floor_config.label,
        "height": floor_config.height,
        "n_rooms": len(room_info),
        "n_vertices": len(merged_verts),
        "n_faces": len(merged_faces),
        "rooms": room_info,
    }

    return merged_verts, merged_faces, merged_colors, info


def save_floor_mesh(
    vertices: np.ndarray,
    faces: np.ndarray,
    path: str,
    colors: Optional[np.ndarray] = None,
):
    """Save floor assembly as ASCII PLY, optionally with RGBA vertex colors."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {len(vertices)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        if colors is not None:
            f.write("property uchar red\nproperty uchar green\n"
                    "property uchar blue\nproperty uchar alpha\n")
        f.write(f"element face {len(faces)}\n")
        f.write("property list uchar int vertex_indices\n")
        f.write("end_header\n")
        for i, v in enumerate(vertices):
            line = f"{v[0]:.6f} {v[1]:.6f} {v[2]:.6f}"
            if colors is not None:
                c = colors[i]
                line += f" {c[0]} {c[1]} {c[2]} {c[3]}"
            f.write(line + "\n")
        for face in faces:
            f.write(f"3 {face[0]} {face[1]} {face[2]}\n")


# -- Floor-plan-based assembly --


# Structural colors for floor plan geometry
WALL_COLOR = (180, 180, 180, 255)     # light grey walls
FLOOR_COLOR = (160, 140, 120, 255)    # warm brown floor
CEILING_COLOR = (200, 210, 220, 255)  # cool blue ceiling


def _points_in_polygon(points_2d: np.ndarray, polygon: np.ndarray) -> np.ndarray:
    """Test which 2D points are inside a polygon.

    Args:
        points_2d: (N, 2) array of 2D points.
        polygon: (M, 2) polygon vertices (closed).

    Returns:
        (N,) boolean mask -- True for points inside.
    """
    poly = polygon.astype(np.float32).reshape(-1, 1, 2)
    mask = np.zeros(len(points_2d), dtype=bool)
    for i, pt in enumerate(points_2d):
        result = cv2.pointPolygonTest(poly, (float(pt[0]), float(pt[1])), False)
        mask[i] = result >= 0  # inside or on edge
    return mask


def _project_to_nearest_edge(point: np.ndarray, polygon: np.ndarray) -> np.ndarray:
    """Project a 2D point onto the nearest edge of a polygon.

    Args:
        point: (2,) point to project.
        polygon: (M, 2) polygon vertices.

    Returns:
        (2,) projected point on the polygon boundary.
    """
    best_dist = float("inf")
    best_proj = point.copy()
    n = len(polygon)

    for i in range(n):
        a = polygon[i]
        b = polygon[(i + 1) % n]
        ab = b - a
        ab_len_sq = np.dot(ab, ab)
        if ab_len_sq < 1e-12:
            continue
        t = np.clip(np.dot(point - a, ab) / ab_len_sq, 0.0, 1.0)
        proj = a + t * ab
        dist = np.linalg.norm(point - proj)
        if dist < best_dist:
            best_dist = dist
            best_proj = proj

    return best_proj


def _distance_to_polygon(points_2d: np.ndarray, polygon: np.ndarray) -> np.ndarray:
    """Compute signed distance from 2D points to polygon boundary.

    Positive = inside, negative = outside.

    Args:
        points_2d: (N, 2) array of 2D points.
        polygon: (M, 2) polygon vertices.

    Returns:
        (N,) signed distances.
    """
    poly = polygon.astype(np.float32).reshape(-1, 1, 2)
    distances = np.zeros(len(points_2d), dtype=np.float64)
    for i, pt in enumerate(points_2d):
        distances[i] = cv2.pointPolygonTest(
            poly, (float(pt[0]), float(pt[1])), True)
    return distances


def _smooth_room_boundary(
    room_verts: np.ndarray,
    room_colors: Optional[np.ndarray],
    region_polygon: np.ndarray,
    vertical_axis: int = 1,
    blend_margin: float = 0.15,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Smooth room scan vertices at the boundary of a floor plan region.

    Three operations:
    1. **Clip**: Vertices outside the region polygon are projected onto the
       nearest polygon edge (prevents geometry poking through walls).
    2. **Blend**: Vertices within ``blend_margin`` (as fraction of region size)
       of the boundary are blended toward the boundary -- creating a smooth
       transition zone instead of a hard edge.
    3. **Preserve colors**: RGBA vertex colors are never modified.

    Args:
        room_verts: (V, 3) room mesh vertices (modified in place).
        room_colors: (V, 4) RGBA or None -- passed through unchanged.
        region_polygon: (M, 2) polygon defining the target region.
        vertical_axis: Which axis is vertical (Y=1).
        blend_margin: Fraction of region extent defining the blend zone (0-1).

    Returns:
        (smoothed_verts, colors) -- colors array is unchanged.
    """
    horiz = [i for i in range(3) if i != vertical_axis]
    verts = room_verts.copy()
    pts_2d = verts[:, horiz]
    polygon = np.array(region_polygon, dtype=np.float64)

    # Compute signed distance to polygon boundary (positive = inside)
    signed_dist = _distance_to_polygon(pts_2d, polygon)

    # Region extent for scaling the blend margin
    region_extent = polygon.max(axis=0) - polygon.min(axis=0)
    margin_abs = blend_margin * max(region_extent[0], region_extent[1])

    # 1. Clip: project outside vertices onto the nearest polygon edge
    outside_mask = signed_dist < 0
    n_clipped = 0
    for i in np.where(outside_mask)[0]:
        projected = _project_to_nearest_edge(pts_2d[i], polygon)
        verts[i, horiz[0]] = projected[0]
        verts[i, horiz[1]] = projected[1]
        n_clipped += 1

    # 2. Blend: vertices near the boundary get pulled toward the boundary
    # Blend weight: 1.0 at the boundary, 0.0 at margin_abs distance inside
    if margin_abs > 1e-6:
        # Recompute distances after clipping
        pts_2d = verts[:, horiz]
        signed_dist = _distance_to_polygon(pts_2d, polygon)

        blend_mask = (signed_dist >= 0) & (signed_dist < margin_abs)
        n_blended = 0
        for i in np.where(blend_mask)[0]:
            # Weight: 1.0 at boundary -> 0.0 at margin depth inside
            weight = 1.0 - (signed_dist[i] / margin_abs)
            projected = _project_to_nearest_edge(pts_2d[i], polygon)
            blended = pts_2d[i] * (1.0 - weight) + projected * weight
            verts[i, horiz[0]] = blended[0]
            verts[i, horiz[1]] = blended[1]
            n_blended += 1

        if n_blended > 0:
            print(f"      Edge smoothing: {n_clipped} clipped, {n_blended} blended")
    elif n_clipped > 0:
        print(f"      Edge smoothing: {n_clipped} clipped")

    return verts, room_colors


def _validate_room_insertion(
    room_verts: np.ndarray,
    region_polygon: np.ndarray,
    interior_walls: list,
    vertical_axis: int = 1,
) -> Dict:
    """Validate a room insertion -- detect wall breaches and region overflow.

    Checks:
    1. How many room vertices are outside their assigned region polygon
    2. Which interior walls the room geometry penetrates
    3. Overall severity: minor (<5%), moderate (5-15%), severe (>15%)

    Args:
        room_verts: (V, 3) transformed room vertices.
        region_polygon: (M, 2) target region polygon.
        interior_walls: List of InteriorWall from the floor plan.
        vertical_axis: Which axis is vertical (Y=1).

    Returns:
        Validation report dict with breach counts and severity.
    """
    horiz = [i for i in range(3) if i != vertical_axis]
    pts_2d = room_verts[:, horiz]
    polygon = np.array(region_polygon, dtype=np.float64)
    n_total = len(pts_2d)

    # 1. Region overflow -- vertices outside the polygon
    inside = _points_in_polygon(pts_2d, polygon)
    n_outside = int((~inside).sum())
    pct_outside = n_outside / max(n_total, 1) * 100

    # 2. Wall breaches -- check if room vertices cross interior walls
    wall_breaches = []
    for wall in interior_walls:
        ws = np.array(wall.start, dtype=np.float64)
        we = np.array(wall.end, dtype=np.float64)
        wall_vec = we - ws
        wall_len = np.linalg.norm(wall_vec)
        if wall_len < 0.01:
            continue
        wall_dir = wall_vec / wall_len
        wall_normal = np.array([-wall_dir[1], wall_dir[0]])

        # Distance from each point to the wall line
        to_point = pts_2d - ws
        along = to_point @ wall_dir
        perp = to_point @ wall_normal

        # Point is "near" the wall if within wall length (along) and
        # within wall thickness (perp)
        half_t = wall.thickness / 2 + 0.05  # small tolerance
        on_segment = (along >= 0) & (along <= wall_len)
        penetrating = on_segment & (np.abs(perp) < half_t)
        n_breach = int(penetrating.sum())

        if n_breach > 0:
            wall_breaches.append({
                "wall_start": wall.start,
                "wall_end": wall.end,
                "n_vertices_breaching": n_breach,
                "pct": round(n_breach / max(n_total, 1) * 100, 1),
            })

    # 3. Severity
    if pct_outside > 15 or len(wall_breaches) > 2:
        severity = "severe"
    elif pct_outside > 5 or len(wall_breaches) > 0:
        severity = "moderate"
    else:
        severity = "minor"

    return {
        "n_total": n_total,
        "n_outside_region": n_outside,
        "pct_outside": round(pct_outside, 1),
        "n_wall_breaches": len(wall_breaches),
        "wall_breaches": wall_breaches,
        "severity": severity,
    }


def _fit_room_to_region(
    room_verts: np.ndarray,
    region_polygon: np.ndarray,
    vertical_axis: int = 1,
    legend_path: Optional[str] = None,
    entry_opening: Optional[List[float]] = None,
) -> Tuple[np.ndarray, float, float]:
    """Compute (translation_xz, rotation_deg, scale) to fit room into region.

    Fitting strategy (in priority order):
    1. **Area-based scale** from room_legend.json floor_area (if available).
       Uses sqrt(region_area / legend_area) for uniform scale -- more accurate
       than bounding-box because SHARP inflates axes inconsistently.
    2. **Bounding-box scale** as fallback -- min of width/depth ratios.
    3. **Rotation**: tries 0 deg and 90 deg, picks whichever gives better aspect
       ratio match. If entry_opening is provided, rotates to align the room's
       camera forward toward the entry point.

    Args:
        room_verts: (V, 3) room mesh vertices.
        region_polygon: (N, 2) polygon defining the target region.
        vertical_axis: Which axis is vertical (Y=1).
        legend_path: Optional path to room_legend.json for area-based scale.
        entry_opening: Optional [x, z] entry point for orientation anchor.

    Returns:
        (translation [x, z], rotation_deg, scale_factor)
    """
    horiz = [i for i in range(3) if i != vertical_axis]

    # Room 2D footprint
    room_2d = room_verts[:, horiz]
    room_center = room_2d.mean(axis=0)
    room_extent = room_2d.max(axis=0) - room_2d.min(axis=0)

    # Region 2D bounding box + area
    region = np.array(region_polygon, dtype=np.float64)
    region_center = region.mean(axis=0)
    region_extent = region.max(axis=0) - region.min(axis=0)
    region_area = float(cv2.contourArea(region.astype(np.float32).reshape(-1, 1, 2)))

    # -- Scale --

    # Try area-based scale from legend (more accurate than bbox)
    scale = None
    scale_method = "bbox"
    if legend_path:
        try:
            import json as _json
            with open(legend_path) as f:
                legend = _json.load(f)
            legend_area = legend.get("room", {}).get("floor_area", 0)
            if legend_area > 0 and region_area > 0:
                scale = float(np.sqrt(region_area / legend_area))
                scale_method = "area"
        except (OSError, KeyError, ValueError):
            pass

    # Fallback: bounding-box scale
    def _compute_bbox_scale(r_extent):
        factors = region_extent / np.maximum(r_extent, 1e-6)
        return float(min(factors[0], factors[1]))

    # -- Rotation --

    if entry_opening is not None:
        # Orientation anchor: rotate room so camera forward points toward entry
        # TODO (#21): extract camera_forward from legend annotations
        # For now, fall back to aspect-ratio rotation
        pass

    # Try 0 deg and 90 deg -- pick whichever yields a better fit
    bbox_scale_0 = _compute_bbox_scale(room_extent)
    room_extent_90 = np.array([room_extent[1], room_extent[0]])
    bbox_scale_90 = _compute_bbox_scale(room_extent_90)

    if bbox_scale_90 > bbox_scale_0:
        rotation = 90.0
        if scale is None:
            scale = bbox_scale_90
    else:
        rotation = 0.0
        if scale is None:
            scale = bbox_scale_0

    # Cap: never enlarge beyond 1.0
    scale = min(scale, 1.0)

    # Translation: align centroids
    translation = region_center - room_center

    if scale_method == "area":
        print(f"      Scale from legend area: {scale:.3f} "
              f"(legend={legend_area:.1f} -> region={region_area:.1f})")

    return translation.tolist(), rotation, scale


def _add_room_footprint(
    annotation_verts: np.ndarray,
    annotation_faces: np.ndarray,
    annotation_colors: Optional[np.ndarray],
    legend_path: str,
    region_polygon: np.ndarray,
    vertical_axis: int = 1,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Add a room's detected floor polygon as a colored outline.

    Takes the annotation-only geometry (markers, compass) and appends
    a thin extruded outline of the room's detected shape from
    room_legend.json. This preserves the room's unique detected form
    without the massive structural faces that cut across walls.

    The polygon from the legend is scaled to fit inside the region
    polygon (same transform that was applied to the room scan).

    Args:
        annotation_verts: Existing annotation vertices.
        annotation_faces: Existing annotation faces.
        annotation_colors: Existing annotation colors.
        legend_path: Path to room_legend.json.
        region_polygon: (M, 2) target region polygon.
        vertical_axis: Which axis is vertical (Y=1).

    Returns:
        (verts, faces, colors) with room footprint appended.
    """
    import json as _json

    try:
        with open(legend_path) as f:
            legend = _json.load(f)
        room_polygon = legend.get("room", {}).get("polygon_2d", [])
        if len(room_polygon) < 3:
            return annotation_verts, annotation_faces, annotation_colors
    except (OSError, KeyError):
        return annotation_verts, annotation_faces, annotation_colors

    horiz = [i for i in range(3) if i != vertical_axis]

    # Scale and translate the legend polygon to fit inside the region
    legend_pts = np.array(room_polygon, dtype=np.float64)
    region_pts = np.array(region_polygon, dtype=np.float64)

    # Compute fitting transform (same as _fit_room_to_region logic)
    legend_center = legend_pts.mean(axis=0)
    legend_extent = legend_pts.max(axis=0) - legend_pts.min(axis=0)
    region_center = region_pts.mean(axis=0)
    region_extent = region_pts.max(axis=0) - region_pts.min(axis=0)
    region_area = float(cv2.contourArea(region_pts.astype(np.float32).reshape(-1, 1, 2)))
    legend_area = legend.get("room", {}).get("floor_area", 0)

    if legend_area > 0 and region_area > 0:
        scale = min(float(np.sqrt(region_area / legend_area)), 1.0)
    else:
        factors = region_extent / np.maximum(legend_extent, 1e-6)
        scale = float(min(factors[0], factors[1], 1.0))

    # Apply scale and translate to region center
    fitted_pts = (legend_pts - legend_center) * scale + region_center

    # Clip to region bounds
    r_min = region_pts.min(axis=0)
    r_max = region_pts.max(axis=0)
    fitted_pts = np.clip(fitted_pts, r_min, r_max)

    n_poly = len(fitted_pts)
    if n_poly < 3:
        return annotation_verts, annotation_faces, annotation_colors

    # Build floor outline as thin vertical quads along the polygon edges
    # Height: thin line at floor level (5% of a standard room height)
    outline_height = 0.15
    outline_color = (100, 180, 255, 255)  # light blue -- distinct from structural

    outline_verts = []
    outline_faces = []
    outline_colors = []
    base_idx = len(annotation_verts)

    for i in range(n_poly):
        j = (i + 1) % n_poly
        p0 = fitted_pts[i]
        p1 = fitted_pts[j]

        # 4 vertices per edge segment (floor quad)
        v0 = np.zeros(3)
        v0[horiz[0]], v0[horiz[1]] = p0[0], p0[1]
        v0[vertical_axis] = 0.0

        v1 = np.zeros(3)
        v1[horiz[0]], v1[horiz[1]] = p1[0], p1[1]
        v1[vertical_axis] = 0.0

        v2 = v1.copy()
        v2[vertical_axis] = outline_height

        v3 = v0.copy()
        v3[vertical_axis] = outline_height

        vi = base_idx + len(outline_verts)
        outline_verts.extend([v0, v1, v2, v3])
        outline_faces.append([vi, vi + 1, vi + 2])
        outline_faces.append([vi, vi + 2, vi + 3])
        outline_colors.extend([outline_color] * 4)

    if not outline_verts:
        return annotation_verts, annotation_faces, annotation_colors

    # Also add a floor polygon face (filled, semi-transparent)
    floor_color = (100, 180, 255, 100)  # semi-transparent blue
    floor_base = base_idx + len(outline_verts)
    for pt in fitted_pts:
        v = np.zeros(3)
        v[horiz[0]], v[horiz[1]] = pt[0], pt[1]
        v[vertical_axis] = 0.01  # slightly above floor to avoid z-fighting
        outline_verts.append(v)
        outline_colors.append(floor_color)

    # Triangulate floor polygon (fan from vertex 0)
    for i in range(1, n_poly - 1):
        outline_faces.append([floor_base, floor_base + i, floor_base + i + 1])

    # Merge
    new_verts = np.array(outline_verts, dtype=np.float64)
    new_faces = np.array(outline_faces, dtype=np.int64)
    new_colors = np.array(outline_colors, dtype=np.uint8)

    merged_verts = np.concatenate([annotation_verts, new_verts])
    merged_faces = np.concatenate([annotation_faces, new_faces])
    merged_colors = (np.concatenate([annotation_colors, new_colors])
                     if annotation_colors is not None else new_colors)

    return merged_verts, merged_faces, merged_colors


def _strip_structural_faces(
    verts: np.ndarray,
    faces: np.ndarray,
    colors: Optional[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Remove structural wall/floor/ceiling faces from a room scan.

    Keeps only annotation geometry (corner markers, compass, scale bar,
    orientation arrow). The floor plan substrate already provides structural
    walls/floor/ceiling -- inserting them from the room scan too causes
    large triangular faces to cut across the building.

    Structural vertices are identified by their colors:
    - Wall grey (200, 200, 200, 255)
    - Floor brown (160, 120, 80, 200)
    - Ceiling blue (180, 180, 220, 255)

    A face is removed if ALL 3 of its vertices are structural.
    """
    if colors is None or len(colors) == 0:
        return verts, faces, colors

    structural_colors = {
        (200, 200, 200, 255),
        (160, 120, 80, 200),
        (180, 180, 220, 255),
    }

    vert_is_structural = np.array([
        tuple(colors[i].tolist()) in structural_colors
        for i in range(len(colors))
    ])

    # Keep faces where at least one vertex is non-structural (annotation)
    keep_mask = np.array([
        not (vert_is_structural[f[0]] and vert_is_structural[f[1]] and vert_is_structural[f[2]])
        for f in faces
    ])

    kept_faces = faces[keep_mask]

    # Reindex: find which vertices are still referenced
    used_verts = np.unique(kept_faces.ravel())
    new_idx = np.full(len(verts), -1, dtype=np.int64)
    new_idx[used_verts] = np.arange(len(used_verts))

    new_verts = verts[used_verts]
    new_faces = new_idx[kept_faces]
    new_colors = colors[used_verts] if colors is not None else None

    return new_verts, new_faces, new_colors


def assemble_floor_from_plan(
    floor_plan,
    room_scans: Dict[str, str],
    vertical_axis: int = 1,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Dict]:
    """Assemble a floor using the user-drawn floor plan as the structural base,
    then insert room scans into their designated regions.

    Args:
        floor_plan: FloorPlan instance (perimeter + interior walls + rooms).
        room_scans: {room_id: path_to_room_annotated.ply} mapping.
        vertical_axis: Which axis is vertical (Y=1).

    Returns:
        (vertices, faces, colors, info_dict)
    """
    all_verts = []
    all_faces = []
    all_colors = []
    offset = 0
    room_info = []
    horiz = [i for i in range(3) if i != vertical_axis]

    print(f"  Floor plan assembly: {floor_plan.label}")
    print(f"    Perimeter: {len(floor_plan.perimeter)} points")
    print(f"    Interior walls: {len(floor_plan.interior_walls)}")
    print(f"    Room regions: {len(floor_plan.rooms)}")

    # Step 1: Generate structural base from floor plan
    struct_verts, struct_faces = floor_plan.extrude_to_3d(vertical_axis)
    if len(struct_verts) > 0:
        # Color structural geometry
        struct_colors = np.zeros((len(struct_verts), 4), dtype=np.uint8)
        floor_level = struct_verts[:, vertical_axis].min()
        ceiling_level = struct_verts[:, vertical_axis].max()
        height = ceiling_level - floor_level

        for vi in range(len(struct_verts)):
            v_height = struct_verts[vi, vertical_axis]
            if abs(v_height - floor_level) < height * 0.05:
                struct_colors[vi] = FLOOR_COLOR
            elif abs(v_height - ceiling_level) < height * 0.05:
                struct_colors[vi] = CEILING_COLOR
            else:
                struct_colors[vi] = WALL_COLOR

        all_verts.append(struct_verts)
        all_faces.append(struct_faces)
        all_colors.append(struct_colors)
        offset += len(struct_verts)
        print(f"    Structural base: {len(struct_verts)} verts, {len(struct_faces)} faces")
    else:
        print("    WARNING: Floor plan extrusion produced no geometry")

    # Step 2: Insert room scans into their regions
    # Build list of rooms to insert -- from floor plan regions or from room_scans dict
    rooms_to_insert = []
    if floor_plan.rooms:
        for room_region in floor_plan.rooms:
            scan_path = room_scans.get(room_region.room_id)
            if not scan_path and room_region.tagged_room_path:
                scan_path = room_region.tagged_room_path
            polygon = room_region.polygon if room_region.polygon and len(room_region.polygon) >= 3 else None
            entry = room_region.entry_opening
            rooms_to_insert.append((room_region.room_id, room_region.label, scan_path, polygon, entry))
    else:
        for room_id, scan_path in room_scans.items():
            rooms_to_insert.append((room_id, room_id, scan_path, None, None))

    for room_id, label, scan_path, polygon, entry_opening in rooms_to_insert:
        if not scan_path:
            print(f"    Room '{room_id}': no scan provided -- skipping")
            continue
        if not Path(scan_path).exists():
            print(f"    Room '{room_id}': scan not found at {scan_path} -- skipping")
            continue

        # Load room scan with colors
        room_verts, room_faces, room_colors = load_room_mesh(scan_path)
        if len(room_verts) == 0:
            print(f"    Room '{room_id}': empty mesh -- skipping")
            continue

        # Replace structural faces with the room's detected floor polygon.
        # The room scan's wall/floor/ceiling triangles are too large and cut
        # across the building when inserted. Instead, strip them and regenerate
        # a clean room shell from the detected polygon in room_legend.json.
        n_before = len(room_faces)
        room_verts, room_faces, room_colors = _strip_structural_faces(
            room_verts, room_faces, room_colors)
        n_stripped = n_before - len(room_faces)

        # Regenerate room shell from legend polygon (if available)
        legend_file = Path(scan_path).parent / "room_legend.json"
        if legend_file.exists() and polygon:
            room_verts, room_faces, room_colors = _add_room_footprint(
                room_verts, room_faces, room_colors,
                str(legend_file), np.array(polygon, dtype=np.float64),
                vertical_axis)

        if n_stripped > 0:
            print(f"    Room '{room_id}': replaced {n_stripped} structural faces "
                  f"with detected room footprint")

        # Fit room into its region
        if polygon:
            # Find legend file alongside the scan for area-based scale
            legend_path = str(Path(scan_path).parent / "room_legend.json")
            if not Path(legend_path).exists():
                legend_path = None

            translation, rotation, scale = _fit_room_to_region(
                room_verts, polygon, vertical_axis,
                legend_path=legend_path,
                entry_opening=entry_opening)
            room_verts = transform_room(
                room_verts, translation, rotation, vertical_axis, scale)

            # Edge smoothing: clip outside vertices and blend near-boundary
            room_verts, room_colors = _smooth_room_boundary(
                room_verts, room_colors,
                np.array(polygon, dtype=np.float64),
                vertical_axis,
            )
            # Validate insertion -- check for wall breaches
            validation = _validate_room_insertion(
                room_verts, polygon, floor_plan.interior_walls, vertical_axis)
            if validation["severity"] != "minor":
                breach_note = (f", {validation['severity']}: "
                              f"{validation['pct_outside']:.0f}% outside, "
                              f"{validation['n_wall_breaches']} wall breaches")
            else:
                breach_note = ""
            fit_note = f" (fitted, scale={scale:.3f}, smoothed{breach_note})"
        else:
            validation = None
            # No polygon -- place at origin (room keeps its own coordinates)
            fit_note = " (original coordinates)"

        # Scale + snap room height to match floor plan structural height
        if len(struct_verts) > 0:
            room_v = room_verts[:, vertical_axis]
            room_floor = room_v.min()
            room_ceiling = room_v.max()
            room_height = room_ceiling - room_floor
            struct_height = ceiling_level - floor_level

            if room_height > 0 and struct_height > 0:
                # Scale vertical axis so room height matches structural height
                v_scale = struct_height / room_height
                room_verts[:, vertical_axis] = (
                    (room_v - room_floor) * v_scale + floor_level
                )

        all_verts.append(room_verts)
        all_faces.append(room_faces + offset)
        if room_colors is not None:
            all_colors.append(room_colors)
        else:
            default = np.full((len(room_verts), 4), 200, dtype=np.uint8)
            default[:, 3] = 255
            all_colors.append(default)
        offset += len(room_verts)

        color_note = f", colors" if room_colors is not None else ""
        print(f"    Room '{room_id}': {len(room_verts)} verts{color_note}{fit_note}")

        room_entry = {
            "room_id": room_id,
            "label": label,
            "n_vertices": len(room_verts),
            "n_faces": len(room_faces),
            "has_colors": room_colors is not None,
        }
        if validation:
            room_entry["validation"] = validation
        room_info.append(room_entry)

    if not all_verts:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64), None, {
            "error": "no geometry produced"}

    merged_verts = np.concatenate(all_verts)
    merged_faces = np.concatenate(all_faces)
    merged_colors = np.concatenate(all_colors)

    info = {
        "floor_index": floor_plan.floor_index,
        "label": floor_plan.label,
        "height": floor_plan.ceiling_height,
        "n_rooms": len(room_info),
        "n_vertices": len(merged_verts),
        "n_faces": len(merged_faces),
        "rooms": room_info,
        "assembly_mode": "floor_plan",
    }

    return merged_verts, merged_faces, merged_colors, info


# -- Bottom-up layout assembly --


def _wall_segments_with_openings(openings, wall_len, floor_h, ceiling_h):
    """Return the rectangles of *wall material* remaining around openings.

    Walks left-to-right along the wall in (t, h) coords. For each opening,
    emits a full-height column to its left, then a bottom strip below it
    (sill area, if sill > floor) and a top strip above it (header area, if
    top < ceiling). Trailing column to the right of the last opening.

    Returns a list of (t_start, t_end, h_bot, h_top) tuples in world units
    (t measured along the wall in meters; h in meters).
    """
    segs = []
    cur = 0.0
    sorted_ops = sorted(openings, key=lambda o: o.t_center)
    for op in sorted_ops:
        half_w = op.width / 2.0
        t_start = max(0.0, op.t_center * wall_len - half_w)
        t_end = min(wall_len, op.t_center * wall_len + half_w)
        if t_end <= cur:
            # Fully overlapped by a previous opening -- skip (shouldn't happen
            # under the editor's overlap rule, but be defensive).
            continue
        if t_start < cur:
            t_start = cur

        sill = max(floor_h, float(op.sill_height))
        top = min(ceiling_h, float(op.sill_height + op.height))

        # Full-height column to the left of this opening
        if cur < t_start:
            segs.append((cur, t_start, floor_h, ceiling_h))
        # Bottom strip below the opening (if sill above floor)
        if sill > floor_h + 1e-6:
            segs.append((t_start, t_end, floor_h, sill))
        # Top strip above the opening (if top below ceiling)
        if top < ceiling_h - 1e-6:
            segs.append((t_start, t_end, top, ceiling_h))
        cur = t_end

    if cur < wall_len:
        segs.append((cur, wall_len, floor_h, ceiling_h))
    return segs


def _extrude_room_with_openings(
    polygon_2d, openings_by_wall, floor_h, ceiling_h, vertical_axis,
):
    """Extrude a room polygon to 3D walls + floor + ceiling, with rectangular
    cutouts in walls for each opening.

    Floor and ceiling are fan-triangulated from vertex 0 (same as
    `extrude_boundary_to_3d`). Walls without openings render as a single
    quad. Walls with openings render as multiple quads around the cuts so
    you can see straight through.
    """
    poly = np.asarray(polygon_2d, dtype=np.float64)
    n = len(poly)
    if n < 3:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64)

    horiz = [i for i in range(3) if i != vertical_axis]
    h0, h1 = horiz

    verts: List[np.ndarray] = []
    faces: List[List[int]] = []

    # Floor + ceiling vertices (same indexing as extrude_boundary_to_3d).
    for i in range(n):
        v = np.zeros(3)
        v[h0] = poly[i, 0]
        v[h1] = poly[i, 1]
        v[vertical_axis] = floor_h
        verts.append(v)
    for i in range(n):
        v = np.zeros(3)
        v[h0] = poly[i, 0]
        v[h1] = poly[i, 1]
        v[vertical_axis] = ceiling_h
        verts.append(v)

    # Floor + ceiling fans
    for i in range(1, n - 1):
        faces.append([0, i + 1, i])
    for i in range(1, n - 1):
        faces.append([n, n + i, n + i + 1])

    # Walls
    for i in range(n):
        j = (i + 1) % n
        wall_ops = openings_by_wall.get(i, [])
        if not wall_ops:
            # Reuse the floor/ceiling vertices for a single full-height quad.
            faces.append([i, j, n + j])
            faces.append([i, n + j, n + i])
            continue

        p1 = poly[i]
        p2 = poly[j]
        edge = p2 - p1
        wall_len = float(np.linalg.norm(edge))
        if wall_len < 1e-6:
            continue

        segs = _wall_segments_with_openings(
            wall_ops, wall_len, floor_h, ceiling_h)
        for (t0, t1, h_bot, h_top) in segs:
            if t1 <= t0 or h_top <= h_bot:
                continue
            q1 = p1 + (t0 / wall_len) * edge
            q2 = p1 + (t1 / wall_len) * edge
            base = len(verts)
            for (xz, h) in (
                (q1, h_bot), (q2, h_bot), (q2, h_top), (q1, h_top),
            ):
                v = np.zeros(3)
                v[h0] = xz[0]
                v[h1] = xz[1]
                v[vertical_axis] = h
                verts.append(v)
            faces.append([base, base + 1, base + 2])
            faces.append([base, base + 2, base + 3])

    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def assemble_from_layout(
    layout,
    ceiling_height: float = 2.8,
    vertical_axis: int = 1,
    exterior_wall_config=None,
    wall_config=None,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Dict]:
    """Assemble a floor from a user-arranged room layout (bottom-up).

    Two wall-generation modes:

    * Legacy (default): piecewise room walls + exterior perimeter + shared
      wall segments (the original code path).
    * Unified (via `wall_config.use_unified=True`): one 2D wall polygon
      covering the whole building, extruded in multi-band passes with
      openings cut as 3D prisms. Replaces the piecewise meshes with a
      single connected wall mesh so openings line up cleanly.

    Args:
        layout: RoomLayout with positioned RoomShape objects.
        ceiling_height: Floor-to-ceiling height in meters.
        vertical_axis: Which axis is vertical (Y=1).
        exterior_wall_config: Optional ExteriorWallConfig (legacy path).
        wall_config: Optional WallConfig -- if `use_unified=True`, takes
            over all wall construction and ignores exterior_wall_config.

    Returns:
        (vertices, faces, colors, info_dict)
    """
    from mesh_from_images.room_boundary import extrude_boundary_to_3d

    horiz = [i for i in range(3) if i != vertical_axis]

    print(f"  Layout assembly: {layout.label}")
    print(f"    Rooms: {len(layout.rooms)}")

    # Smooth gaps and overlaps between adjacent rooms
    from building_assembly.room_layout import smooth_layout_gaps
    smooth_result = smooth_layout_gaps(layout.rooms)
    if smooth_result["n_total"] > 0:
        print(f"    Smoothed: {smooth_result['n_gaps_closed']} gaps closed, "
              f"{smooth_result['n_overlaps_resolved']} overlaps resolved")

    # Unified wall mesh path -- short-circuits the legacy piecewise
    # extrusion. Floors, ceilings, object boxes and annotations are still
    # handled by the caller (run_building_assembly.py) as additions.
    if wall_config is not None and getattr(wall_config, "use_unified", False):
        from building_assembly.unified_walls import build_unified_wall_mesh
        uv, uf, uc, uinfo = build_unified_wall_mesh(layout, wall_config)
        if uinfo.get("empty"):
            print(f"    Unified wall: empty ({uinfo.get('reason', '?')})")
            return (np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64), None,
                    {"error": "unified wall produced no geometry"})
        print(f"    Unified wall: {uinfo['n_components']} component(s), "
              f"{uinfo['n_vertices']} verts, "
              f"{uinfo['n_openings_cut']} opening cut(s)")
        info = {
            "floor_index": 0, "label": layout.label,
            "height": ceiling_height,
            "n_rooms": len(layout.rooms),
            "n_vertices": len(uv), "n_faces": len(uf),
            "rooms": [{"room_id": r.room_id, "label": r.label,
                       "position": r.position, "rotation_deg": r.rotation_deg,
                       "n_vertices": 0, "area": r.area}
                      for r in layout.rooms],
            "assembly_mode": "unified_walls",
            "unified_wall": uinfo,
        }
        return uv, uf, uc, info

    all_verts = []
    all_faces = []
    all_colors = []
    offset = 0
    room_info = []

    room_palette = [
        (200, 180, 160, 255), (160, 180, 200, 255),
        (180, 200, 160, 255), (200, 160, 180, 255),
        (180, 160, 200, 255), (200, 200, 160, 255),
        (160, 200, 200, 255), (200, 180, 200, 255),
    ]

    shared_walls = _detect_shared_walls(layout.rooms)
    if shared_walls:
        print(f"    Shared walls: {len(shared_walls)}")

    n_openings = 0
    for i, room in enumerate(layout.rooms):
        poly = room.transformed_polygon
        if len(poly) < 3:
            continue

        # Group openings by wall index for the cutout extrusion.
        openings_by_wall: Dict[int, list] = {}
        for opn in getattr(room, "openings", []) or []:
            if opn.wall_idx < 0 or opn.wall_idx >= len(poly):
                continue
            openings_by_wall.setdefault(opn.wall_idx, []).append(opn)
        n_room_openings = sum(len(v) for v in openings_by_wall.values())
        n_openings += n_room_openings

        if openings_by_wall:
            room_verts, room_faces = _extrude_room_with_openings(
                poly, openings_by_wall, 0.0, ceiling_height, vertical_axis)
        else:
            room_verts, room_faces = extrude_boundary_to_3d(
                poly, 0.0, ceiling_height, vertical_axis)
        if len(room_verts) == 0:
            continue

        n_rv = len(room_verts)

        # Color walls from actual photo data (if available), fall back to palette
        scan_dir = str(Path(room.scan_path).parent) if room.scan_path else None
        if scan_dir and Path(scan_dir).exists():
            try:
                from building_assembly.color_from_scans import color_room_from_pointcloud
                room_c = color_room_from_pointcloud(
                    room_verts, scan_dir, vertical_axis,
                    room_position=np.array(room.position),
                    room_rotation_deg=room.rotation_deg,
                    room_rotation_center=np.array(room.rotation_center) if room.rotation_center else None,
                )
            except Exception:
                room_c = np.zeros((n_rv, 4), dtype=np.uint8)
                pal = room_palette[i % len(room_palette)]
                for vi in range(n_rv):
                    h = room_verts[vi, vertical_axis]
                    if abs(h) < ceiling_height * 0.05:
                        room_c[vi] = FLOOR_COLOR
                    elif abs(h - ceiling_height) < ceiling_height * 0.05:
                        room_c[vi] = CEILING_COLOR
                    else:
                        room_c[vi] = pal
        else:
            room_c = np.zeros((n_rv, 4), dtype=np.uint8)
            pal = room_palette[i % len(room_palette)]
            for vi in range(n_rv):
                h = room_verts[vi, vertical_axis]
                if abs(h) < ceiling_height * 0.05:
                    room_c[vi] = FLOOR_COLOR
                elif abs(h - ceiling_height) < ceiling_height * 0.05:
                    room_c[vi] = CEILING_COLOR
                else:
                    room_c[vi] = pal

        all_verts.append(room_verts)
        all_faces.append(room_faces + offset)
        all_colors.append(room_c)
        offset += n_rv

        # Note: annotation markers and object bounding boxes are NOT included
        # in the building geometry -- they're too noisy in 3D. Annotations are
        # added separately in building_annotated.ply by _annotate_layout_building.
        # Object data is preserved in detected_objects.json for future use.

        bounds = room.bounds
        print(f"    {room.room_id}: {n_rv} verts, "
              f"({room.position[0]:.1f}, {room.position[1]:.1f}), "
              f"{bounds[2]-bounds[0]:.1f}x{bounds[3]-bounds[1]:.1f}")

        room_info.append({
            "room_id": room.room_id,
            "label": room.label,
            "position": room.position,
            "rotation_deg": room.rotation_deg,
            "n_vertices": n_rv,
            "area": room.area,
        })

    if n_openings:
        print(f"    Openings: {n_openings} cut through room walls")

    # Shared wall segments
    for (r1_id, r2_id, ws, we) in shared_walls:
        wv, wf = _build_wall_segment(ws, we, 0.15, 0.0, ceiling_height,
                                      horiz, vertical_axis)
        if len(wv) > 0:
            all_verts.append(wv)
            all_faces.append(wf + offset)
            all_colors.append(np.full((len(wv), 4), list(WALL_COLOR), dtype=np.uint8))
            offset += len(wv)

    # Exterior perimeter wall -- wraps the union of room polygons with a
    # configurable-thickness outer wall. Any caller-provided config is
    # honored (including enabled=False, which records the skip in info).
    exterior_info = None
    if exterior_wall_config is not None:
        from building_assembly.exterior_wall import (
            build_exterior_wall, collect_openings_world_frame,
        )
        room_polys_2d = [r.transformed_polygon for r in layout.rooms
                         if len(r.transformed_polygon) >= 3]
        # Pass the same opening data so the exterior wall is cut wherever a
        # room opening lies on its inner boundary.
        openings_world = collect_openings_world_frame(layout.rooms)
        ext_v, ext_f, ext_c, exterior_info = build_exterior_wall(
            room_polys_2d, ceiling_height, exterior_wall_config,
            openings_world=openings_world)
        if len(ext_v) > 0:
            all_verts.append(ext_v)
            all_faces.append(ext_f + offset)
            all_colors.append(ext_c)
            offset += len(ext_v)
            n_cut = exterior_info.get("n_openings_cut", 0)
            cut_msg = f", {n_cut} opening cut(s)" if n_cut else ""
            print(f"    Exterior wall: {exterior_info['n_components']} "
                  f"component(s), thickness {exterior_info['thickness']:.3f} m, "
                  f"{exterior_info['n_vertices']} verts{cut_msg}")
        elif exterior_info.get("reason"):
            print(f"    Exterior wall skipped: {exterior_info['reason']}")

    if not all_verts:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64), None, {
            "error": "no geometry produced"}

    merged_verts = np.concatenate(all_verts)
    merged_faces = np.concatenate(all_faces)
    merged_colors = np.concatenate(all_colors)

    info = {
        "floor_index": 0, "label": layout.label,
        "height": ceiling_height,
        "n_rooms": len(room_info),
        "n_vertices": len(merged_verts), "n_faces": len(merged_faces),
        "n_shared_walls": len(shared_walls),
        "n_openings": int(n_openings),
        "rooms": room_info, "assembly_mode": "layout",
    }
    if exterior_info is not None:
        info["exterior_wall"] = exterior_info
    return merged_verts, merged_faces, merged_colors, info


def _build_object_box(obj, room, horiz, vertical_axis, ceiling_height):
    """Build a colored bounding box for a detected object in world coords.

    Transforms the object's bbox from room-local coords to the room's
    position in the layout.
    """
    # Object bbox in room-local coords
    bmin = np.array(obj.bbox_min, dtype=np.float64)
    bmax = np.array(obj.bbox_max, dtype=np.float64)

    # Clamp height to room
    bmin[vertical_axis] = max(bmin[vertical_axis], 0.0)
    bmax[vertical_axis] = min(bmax[vertical_axis], ceiling_height)

    # 8 corners of the bounding box (in local coords)
    corners_local = np.array([
        [bmin[0], bmin[1], bmin[2]],
        [bmax[0], bmin[1], bmin[2]],
        [bmax[0], bmin[1], bmax[2]],
        [bmin[0], bmin[1], bmax[2]],
        [bmin[0], bmax[1], bmin[2]],
        [bmax[0], bmax[1], bmin[2]],
        [bmax[0], bmax[1], bmax[2]],
        [bmin[0], bmax[1], bmax[2]],
    ], dtype=np.float64)

    # Transform to world coords using room position + rotation
    center = np.array(room.rotation_center or
                      np.array(room.polygon).mean(axis=0).tolist(), dtype=np.float64)

    world_corners = np.zeros_like(corners_local)
    for ci in range(8):
        pt = corners_local[ci, horiz].copy()
        if room.rotation_deg != 0:
            angle = np.radians(room.rotation_deg)
            cos_a, sin_a = np.cos(angle), np.sin(angle)
            rel = pt - center
            pt = np.array([rel[0]*cos_a - rel[1]*sin_a,
                           rel[0]*sin_a + rel[1]*cos_a]) + center
        world_corners[ci, horiz[0]] = pt[0] + room.position[0]
        world_corners[ci, horiz[1]] = pt[1] + room.position[1]
        world_corners[ci, vertical_axis] = corners_local[ci, vertical_axis]

    # 12 faces (6 quads = 12 triangles)
    faces = np.array([
        [0,1,2], [0,2,3],  # bottom
        [4,6,5], [4,7,6],  # top
        [0,4,5], [0,5,1],  # front
        [1,5,6], [1,6,2],  # right
        [2,6,7], [2,7,3],  # back
        [3,7,4], [3,4,0],  # left
    ], dtype=np.int64)

    return world_corners, faces


def _detect_shared_walls(rooms, tolerance=0.3):
    """Detect parallel, adjacent edges between room pairs."""
    shared = []
    for i, r1 in enumerate(rooms):
        p1 = r1.transformed_polygon
        for j, r2 in enumerate(rooms):
            if j <= i:
                continue
            p2 = r2.transformed_polygon
            for ei in range(len(p1)):
                a1, b1 = p1[ei], p1[(ei + 1) % len(p1)]
                d1 = b1 - a1
                l1 = np.linalg.norm(d1)
                if l1 < 0.1:
                    continue
                d1n = d1 / l1
                normal = np.array([-d1n[1], d1n[0]])
                for ej in range(len(p2)):
                    a2, b2 = p2[ej], p2[(ej + 1) % len(p2)]
                    l2 = np.linalg.norm(b2 - a2)
                    if l2 < 0.1:
                        continue
                    if abs(np.dot(d1n, (b2 - a2) / l2)) < 0.95:
                        continue
                    mid1, mid2 = (a1 + b1) / 2, (a2 + b2) / 2
                    if abs(np.dot(mid2 - mid1, normal)) > tolerance:
                        continue
                    # Overlap along edge
                    ov_s = max(min(np.dot(a1, d1n), np.dot(b1, d1n)),
                               min(np.dot(a2, d1n), np.dot(b2, d1n)))
                    ov_e = min(max(np.dot(a1, d1n), np.dot(b1, d1n)),
                               max(np.dot(a2, d1n), np.dot(b2, d1n)))
                    if ov_e - ov_s < 0.1:
                        continue
                    midline = (mid1 + mid2) / 2
                    perp_c = np.dot(midline, normal) * normal
                    ws = perp_c + d1n * ov_s
                    we = perp_c + d1n * ov_e
                    shared.append((r1.room_id, r2.room_id, ws, we))
    return shared


def _build_wall_segment(start, end, thickness, floor_h, ceiling_h, horiz, vert_ax):
    """Build a thin wall box between two 2D points."""
    d = end - start
    l = np.linalg.norm(d)
    if l < 0.01:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64)
    dn = d / l
    perp = np.array([-dn[1], dn[0]])
    ht = thickness / 2
    corners = [start + perp * ht, start - perp * ht,
               end - perp * ht, end + perp * ht]
    verts = np.zeros((8, 3), dtype=np.float64)
    for ci, c in enumerate(corners):
        verts[ci, horiz[0]], verts[ci, horiz[1]] = c[0], c[1]
        verts[ci, vert_ax] = floor_h
        verts[4+ci, horiz[0]], verts[4+ci, horiz[1]] = c[0], c[1]
        verts[4+ci, vert_ax] = ceiling_h
    faces = []
    for ci in range(4):
        cj = (ci + 1) % 4
        faces.extend([[ci, cj, 4+cj], [ci, 4+cj, 4+ci]])
    faces.extend([[4, 5, 6], [4, 6, 7], [0, 2, 1], [0, 3, 2]])
    return verts, np.array(faces, dtype=np.int64)
