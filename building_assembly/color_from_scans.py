"""Color building geometry using real photo colors from SHARP point clouds.

Instead of generic palette colors for walls/floor/ceiling, samples actual
colors from the combined_points.ply (structural + object Gaussians with
photo-realistic RGB from SHARP's spherical harmonics).

Usage:
    from building_assembly.color_from_scans import color_room_from_pointcloud
    colors = color_room_from_pointcloud(room_verts, combined_ply_path, ...)
"""

import numpy as np
from pathlib import Path
from typing import Optional, Tuple


def load_colored_points(ply_path: str, max_points: int = 50000) -> Tuple[np.ndarray, np.ndarray]:
    """Load and subsample a colored point cloud.

    Returns (vertices, colors) with colors as (N, 3) uint8 RGB.
    """
    vertices = []
    colors = []
    n_verts = 0
    has_color = False
    in_header = True

    with open(ply_path, "r", errors="replace") as f:
        for line in f:
            line_s = line.strip()
            if in_header:
                if line_s.startswith("element vertex"):
                    n_verts = int(line_s.split()[-1])
                if "red" in line_s:
                    has_color = True
                if line_s == "end_header":
                    in_header = False
                continue
            if n_verts <= 0:
                break
            parts = line_s.split()
            if len(parts) >= 3:
                vertices.append([float(parts[0]), float(parts[1]), float(parts[2])])
                if has_color and len(parts) >= 6:
                    colors.append([int(parts[3]), int(parts[4]), int(parts[5])])
            n_verts -= 1

    v = np.array(vertices, dtype=np.float64) if vertices else np.zeros((0, 3))
    c = np.array(colors, dtype=np.uint8) if colors else np.zeros((0, 3), dtype=np.uint8)

    # Subsample if too large
    if len(v) > max_points:
        idx = np.random.default_rng(42).choice(len(v), max_points, replace=False)
        v, c = v[idx], c[idx]

    return v, c


def color_room_from_pointcloud(
    room_verts: np.ndarray,
    scan_dir: str,
    vertical_axis: int = 1,
    room_position: Optional[np.ndarray] = None,
    room_rotation_deg: float = 0.0,
    room_rotation_center: Optional[np.ndarray] = None,
    sample_radius: float = 2.0,
) -> np.ndarray:
    """Color room geometry vertices using nearest colors from the scan point cloud.

    For each vertex in the extruded room mesh, finds the nearest points in
    the combined_points.ply and takes their median color. Falls back to a
    default color if no nearby points exist.

    Args:
        room_verts: (V, 3) room mesh vertices in world coords.
        scan_dir: Path to room scan directory (contains combined_points.ply).
        vertical_axis: Which axis is vertical (Y=1).
        room_position: [x, z] room offset in layout.
        room_rotation_deg: Room rotation angle.
        room_rotation_center: Fixed rotation center.
        sample_radius: Max distance to sample colors from (meters).

    Returns:
        (V, 4) RGBA colors for each vertex.
    """
    horiz = [i for i in range(3) if i != vertical_axis]

    # Try to load combined_points.ply or objects_points.ply
    scan_path = Path(scan_dir)
    combined_path = scan_path / "combined_points.ply"
    if not combined_path.exists():
        combined_path = scan_path / "objects_points.ply"
    if not combined_path.exists():
        return _default_colors(room_verts, vertical_axis)

    pts, pt_colors = load_colored_points(str(combined_path), max_points=30000)
    if len(pts) == 0 or len(pt_colors) == 0:
        return _default_colors(room_verts, vertical_axis)

    # Transform scan points to world coords -- must match transformed_polygon logic:
    # 1. Rotate around rotation_center
    # 2. Add position offset
    pts_2d = pts[:, horiz].copy()

    if room_rotation_deg != 0:
        if room_rotation_center is not None:
            center = np.array(room_rotation_center, dtype=np.float64)
        else:
            center = pts_2d.mean(axis=0)
        angle = np.radians(room_rotation_deg)
        cos_a, sin_a = np.cos(angle), np.sin(angle)
        rel = pts_2d - center
        pts_2d[:, 0] = rel[:, 0] * cos_a - rel[:, 1] * sin_a + center[0]
        pts_2d[:, 1] = rel[:, 0] * sin_a + rel[:, 1] * cos_a + center[1]

    if room_position is not None:
        pts_2d[:, 0] += room_position[0]
        pts_2d[:, 1] += room_position[1]

    pts[:, horiz[0]] = pts_2d[:, 0]
    pts[:, horiz[1]] = pts_2d[:, 1]

    # Scale vertical axis to match room ceiling height
    scan_h_min = pts[:, vertical_axis].min()
    scan_h_max = pts[:, vertical_axis].max()
    scan_h_range = scan_h_max - scan_h_min
    room_h_min = room_verts[:, vertical_axis].min()
    room_h_max = room_verts[:, vertical_axis].max()
    room_h_range = room_h_max - room_h_min
    if scan_h_range > 0.01 and room_h_range > 0.01:
        pts[:, vertical_axis] = (
            (pts[:, vertical_axis] - scan_h_min) / scan_h_range * room_h_range + room_h_min
        )

    # For each room vertex, find nearest scan points and take median color
    n_verts = len(room_verts)
    colors = np.zeros((n_verts, 4), dtype=np.uint8)

    for vi in range(n_verts):
        v = room_verts[vi]
        # Distance to all scan points (horizontal only for walls,
        # full 3D for floor/ceiling)
        dists = np.linalg.norm(pts - v, axis=1)
        nearby = dists < sample_radius

        if nearby.sum() >= 3:
            # Median color of nearby points
            nearby_colors = pt_colors[nearby]
            median_color = np.median(nearby_colors, axis=0).astype(np.uint8)
            colors[vi] = [median_color[0], median_color[1], median_color[2], 255]
        elif nearby.sum() > 0:
            # Single nearest point
            nearest = np.argmin(dists)
            colors[vi] = [pt_colors[nearest][0], pt_colors[nearest][1],
                          pt_colors[nearest][2], 255]
        else:
            # Fallback: default color by height
            h = v[vertical_axis]
            colors[vi] = _height_color(h, room_verts[:, vertical_axis].max())

    return colors


def get_object_points_for_room(
    scan_dir: str,
    room_position: Optional[np.ndarray] = None,
    room_rotation_deg: float = 0.0,
    room_rotation_center: Optional[np.ndarray] = None,
    vertical_axis: int = 1,
    max_points: int = 5000,
    ceiling_height: float = 2.8,
) -> Tuple[np.ndarray, np.ndarray]:
    """Get subsampled colored object points transformed to layout world coords.

    Returns (vertices, colors) ready to append to the building mesh as
    individual point geometry (small triangles at each point position).
    """
    horiz = [i for i in range(3) if i != vertical_axis]
    obj_path = Path(scan_dir) / "objects_points.ply"
    if not obj_path.exists():
        return np.zeros((0, 3)), np.zeros((0, 4), dtype=np.uint8)

    pts, pt_colors = load_colored_points(str(obj_path), max_points=max_points)
    if len(pts) == 0:
        return np.zeros((0, 3)), np.zeros((0, 4), dtype=np.uint8)

    # Clamp vertical to room height
    pts[:, vertical_axis] = np.clip(pts[:, vertical_axis], 0.0, ceiling_height)

    # Transform to world coords
    if room_rotation_deg != 0 and room_rotation_center is not None:
        center = np.array(room_rotation_center, dtype=np.float64)
        angle = np.radians(room_rotation_deg)
        cos_a, sin_a = np.cos(angle), np.sin(angle)
        rel = pts[:, horiz] - center
        rotated = np.zeros_like(rel)
        rotated[:, 0] = rel[:, 0] * cos_a - rel[:, 1] * sin_a
        rotated[:, 1] = rel[:, 0] * sin_a + rel[:, 1] * cos_a
        pts[:, horiz[0]] = rotated[:, 0] + center[0]
        pts[:, horiz[1]] = rotated[:, 1] + center[1]

    if room_position is not None:
        pts[:, horiz[0]] += room_position[0]
        pts[:, horiz[1]] += room_position[1]

    # Convert RGB to RGBA
    rgba = np.zeros((len(pt_colors), 4), dtype=np.uint8)
    rgba[:, :3] = pt_colors
    rgba[:, 3] = 255

    return pts, rgba


def _default_colors(verts, vertical_axis):
    """Generate default colors when no scan data available."""
    n = len(verts)
    colors = np.zeros((n, 4), dtype=np.uint8)
    h_max = verts[:, vertical_axis].max()
    for i in range(n):
        colors[i] = _height_color(verts[i, vertical_axis], h_max)
    return colors


def _height_color(h, h_max):
    """Default color by height -- floor brown, wall grey, ceiling blue."""
    if h < h_max * 0.05:
        return [160, 140, 120, 255]  # floor
    elif h > h_max * 0.95:
        return [200, 210, 220, 255]  # ceiling
    else:
        return [200, 200, 200, 255]  # wall
