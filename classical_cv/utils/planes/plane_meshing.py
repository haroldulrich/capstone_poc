"""Phase 3: Convert fitted planes into a room mesh."""

import sys
import os
import numpy as np
from typing import Dict, List, Optional, Tuple

# Add project root so we can import room_cube
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..'))
from room_cube import RoomCube

from .plane_fitting import FittedPlane


# Default floor color: translucent warm brown (RGBA, alpha=180 for subtle see-through)
FLOOR_COLOR = (160, 120, 80, 180)
# Default wall color: opaque light grey (RGBA)
WALL_COLOR = (200, 200, 200, 255)


def planes_to_room_mesh(
    planes: List[FittedPlane],
    R_manhattan: np.ndarray,
    camera_centers: np.ndarray,
    vertical_axis: Optional[int] = None,
    floor_extend: float = 2.5,
    room_dims: Optional[Tuple[Optional[float], Optional[float], Optional[float]]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, RoomCube]:
    """Build a room mesh from fitted planes.

    Computes the box in Manhattan space (guaranteeing perfect orthogonality),
    then transforms to world frame. Uses a 45-degree overhead viewpoint to
    orient face normals: floor is visible from above (double-sided), walls
    use inward normals so front walls are transparent and back walls visible.

    Args:
        planes: List of FittedPlane from plane fitting.
        R_manhattan: (3, 3) Manhattan-to-world rotation.
        camera_centers: (C, 3) camera center positions (unused for orientation,
            kept for API compatibility).
        vertical_axis: Manhattan axis index for vertical (floor/ceiling).
            If provided, the floor face vertices are extended outward and
            colored distinctly.
        floor_extend: Grounding plane size as a multiplier of the room
            footprint. 2.5 means the floor extends to 2.5x the box size
            on each horizontal axis. 0 disables extension.
        room_dims: Optional (width, depth, height) overrides in world units.
            Each element can be None to use detected extent. Order maps to
            Manhattan axes 0, 2, vertical_axis respectively.

    Returns:
        vertices: (V, 3) corner positions.
        faces: (F, 3) triangle indices.
        vertex_colors: (V, 4) uint8 RGBA per vertex.
        room_cube: RoomCube with the box bounds (before floor extension).
    """
    if len(planes) < 4:
        raise ValueError(f"Need at least 4 planes for a room, got {len(planes)}")

    # --- Compute axis extents in Manhattan frame ---
    axis_ranges = {}  # axis -> (min_position, max_position) in Manhattan frame
    for axis in range(3):
        axis_planes = [p for p in planes if p.manhattan_axis == axis]
        if not axis_planes:
            raise ValueError(
                f"No planes found for Manhattan axis {axis}. "
                f"Need at least 1 plane per axis."
            )
        # Convert each plane offset to its signed position along the
        # Manhattan axis. The plane eq is n*x = offset. The Manhattan axis
        # direction is R_manhattan[:, axis]. If the plane normal aligns with
        # this direction, the position is +offset; if anti-aligned, -offset.
        positions = []
        manhattan_dir = R_manhattan[:, axis]
        for p in axis_planes:
            sign = np.sign(np.dot(p.normal, manhattan_dir))
            if abs(sign) < 0.5:
                sign = 1.0  # fallback for degenerate case
            positions.append(sign * p.offset)
        axis_ranges[axis] = (min(positions), max(positions))

    # Apply dimension overrides if provided
    if room_dims is not None:
        # Map (width, depth, height) to (axis 0, axis 2, vertical_axis)
        dim_map = {0: room_dims[0], 2: room_dims[1]}
        if vertical_axis is not None:
            dim_map[vertical_axis] = room_dims[2]
        else:
            dim_map[1] = room_dims[2]  # fallback: axis 1

        for axis, override in dim_map.items():
            if override is not None:
                lo, hi = axis_ranges[axis]
                center = (lo + hi) / 2.0
                axis_ranges[axis] = (center - override / 2.0, center + override / 2.0)

    # --- Build 8 corners in Manhattan frame ---
    lo = np.array([axis_ranges[a][0] for a in range(3)])
    hi = np.array([axis_ranges[a][1] for a in range(3)])

    # Capture the cube definition (before floor extension)
    v_axis = vertical_axis if vertical_axis is not None else 1
    room_cube = RoomCube(
        bounds_min=lo.copy(),
        bounds_max=hi.copy(),
        R_manhattan=R_manhattan.copy(),
        vertical_axis=v_axis,
        floor_extend=floor_extend,
    )

    # All 2^3 combinations of lo/hi per axis
    corners_m = np.array([
        [lo[0], lo[1], lo[2]],
        [lo[0], lo[1], hi[2]],
        [lo[0], hi[1], lo[2]],
        [lo[0], hi[1], hi[2]],
        [hi[0], lo[1], lo[2]],
        [hi[0], lo[1], hi[2]],
        [hi[0], hi[1], lo[2]],
        [hi[0], hi[1], hi[2]],
    ])

    # --- Identify floor corners and build extended floor plane ---
    # The 8 box corners stay untouched (walls connect to them).
    # For the floor, we add 4 extra vertices at extended positions so
    # the grounding plane is larger without skewing the walls.
    floor_ext_indices = None  # indices of the 4 extended floor verts (if any)
    box_floor_indices = []
    is_floor_vert = np.zeros(8, dtype=bool)

    if vertical_axis is not None:
        v_lo = lo[vertical_axis]
        for vi in range(8):
            if abs(corners_m[vi, vertical_axis] - v_lo) < 1e-8:
                is_floor_vert[vi] = True
                box_floor_indices.append(vi)

        if floor_extend > 0 and len(box_floor_indices) == 4:
            # Duplicate floor corners with extended positions
            ext_corners = []
            for vi in box_floor_indices:
                c = corners_m[vi].copy()
                for axis in range(3):
                    if axis == vertical_axis:
                        continue
                    extent = hi[axis] - lo[axis]
                    half_floor = floor_extend * extent / 2.0
                    center = (lo[axis] + hi[axis]) / 2.0
                    if c[axis] < center:
                        c[axis] = center - half_floor
                    else:
                        c[axis] = center + half_floor
                ext_corners.append(c)

            ext_corners = np.array(ext_corners)
            floor_ext_indices = list(range(8, 8 + len(ext_corners)))
            corners_m = np.vstack([corners_m, ext_corners])

    # --- Transform to world frame ---
    n_verts = len(corners_m)
    vertices = (R_manhattan @ corners_m.T).T  # (N, 3)

    # --- Assign vertex colors (RGBA) ---
    vertex_colors = np.full((n_verts, 4), WALL_COLOR, dtype=np.uint8)
    if vertical_axis is not None:
        # Color box floor corners
        for vi in range(8):
            if is_floor_vert[vi]:
                vertex_colors[vi] = FLOOR_COLOR
        # Color extended floor verts
        if floor_ext_indices is not None:
            for idx in floor_ext_indices:
                vertex_colors[idx] = FLOOR_COLOR

    # --- Compute 45 deg overhead camera for face orientation ---
    box_center_m = (lo + hi) / 2.0
    box_extent = hi - lo
    # Place virtual camera above and behind the box center at 45 deg elevation
    # "behind" = negative on axis 2, "above" = positive on vertical axis
    cam_m = box_center_m.copy()
    if vertical_axis is not None:
        cam_m[vertical_axis] += np.max(box_extent) * 2.0
        # Also offset along one horizontal axis for the 45 deg angle
        horiz_axes = [a for a in range(3) if a != vertical_axis]
        cam_m[horiz_axes[0]] -= np.max(box_extent) * 2.0
    else:
        cam_m[1] += np.max(box_extent) * 2.0
        cam_m[0] -= np.max(box_extent) * 2.0

    cam_world = R_manhattan @ cam_m

    # --- Build vertex remap for floor face ---
    # Maps box corner index -> extended floor vertex index (for floor face only)
    floor_remap = {}
    if floor_ext_indices is not None:
        for i, box_idx in enumerate(box_floor_indices):
            floor_remap[box_idx] = floor_ext_indices[i]

    # --- Build faces ---
    # Each face defined by 4 corner indices sharing a common axis value
    face_quads = [
        (0, 'lo', [0, 1, 3, 2]),  # axis 0 = lo
        (0, 'hi', [4, 5, 7, 6]),  # axis 0 = hi
        (1, 'lo', [0, 1, 5, 4]),  # axis 1 = lo
        (1, 'hi', [2, 3, 7, 6]),  # axis 1 = hi
        (2, 'lo', [0, 2, 6, 4]),  # axis 2 = lo
        (2, 'hi', [1, 3, 7, 5]),  # axis 2 = hi
    ]

    faces = []
    for axis, side, quad in face_quads:
        is_floor_face = (
            vertical_axis is not None
            and axis == vertical_axis
            and side == 'lo'
        )

        # Remap floor face to use extended vertices
        if is_floor_face and floor_remap:
            quad = [floor_remap.get(v, v) for v in quad]

        for tri_indices in [(quad[0], quad[1], quad[2]), (quad[0], quad[2], quad[3])]:
            tri = list(tri_indices)

            # Orient normal toward the 45 deg overhead camera
            v0, v1, v2 = vertices[tri[0]], vertices[tri[1]], vertices[tri[2]]
            face_normal = np.cross(v1 - v0, v2 - v0)
            face_center = (v0 + v1 + v2) / 3
            to_cam = cam_world - face_center

            if np.dot(face_normal, to_cam) < 0:
                tri = [tri[0], tri[2], tri[1]]

            faces.append(tri)

            # Floor gets both windings (visible from above and inside)
            if is_floor_face:
                faces.append([tri[0], tri[2], tri[1]])

    faces = np.array(faces, dtype=np.int32)
    return vertices, faces, vertex_colors, room_cube


def _three_plane_intersection(
    p1: FittedPlane, p2: FittedPlane, p3: FittedPlane,
) -> Optional[np.ndarray]:
    """Compute the intersection point of 3 planes.

    Each plane: normal . x = offset.
    Solves: [n1; n2; n3] @ x = [d1; d2; d3].

    Returns (3,) point or None if planes are parallel/degenerate.
    """
    A = np.array([p1.normal, p2.normal, p3.normal])
    b = np.array([p1.offset, p2.offset, p3.offset])

    det = np.linalg.det(A)
    if abs(det) < 1e-10:
        return None

    return np.linalg.solve(A, b)


def texture_mesh_from_images(
    vertices: np.ndarray,
    faces: np.ndarray,
    images: List[np.ndarray],
    poses: dict,
    K: np.ndarray,
) -> np.ndarray:
    """Assign per-vertex colors by projecting into best-view images.

    For each vertex, finds the camera that sees it most frontally,
    projects into that image, and samples the color.

    Args:
        vertices: (V, 3) mesh vertices.
        faces: (F, 3) triangle indices (unused, included for API consistency).
        images: List of BGR images.
        poses: {image_id: CameraPose}.
        K: (3, 3) intrinsic matrix.

    Returns:
        colors: (V, 4) uint8 RGBA colors.
    """
    V = len(vertices)
    colors = np.full((V, 4), [128, 128, 128, 255], dtype=np.uint8)  # default gray opaque

    pose_ids = sorted(poses.keys())
    if not pose_ids or not images:
        return colors

    # Precompute camera centers and forward directions
    cam_centers = []
    cam_forwards = []
    for pid in pose_ids:
        pose = poses[pid]
        center = pose.camera_center.ravel()
        forward = pose.R[2, :]  # third row of R = viewing direction
        cam_centers.append(center)
        cam_forwards.append(forward)
    cam_centers = np.array(cam_centers)
    cam_forwards = np.array(cam_forwards)

    for vi in range(V):
        pt = vertices[vi]

        best_score = -1
        best_color = None

        for ci, pid in enumerate(pose_ids):
            if pid >= len(images):
                continue

            pose = poses[pid]
            img = images[pid] if pid < len(images) else images[ci % len(images)]
            h, w = img.shape[:2]

            # Project point into this camera
            pt_cam = pose.R @ pt.reshape(3, 1) + pose.t.reshape(3, 1)
            if pt_cam[2, 0] <= 0:
                continue  # behind camera

            pt_img = K @ pt_cam
            px = pt_img[0, 0] / pt_img[2, 0]
            py = pt_img[1, 0] / pt_img[2, 0]

            # Check bounds
            if px < 0 or px >= w - 1 or py < 0 or py >= h - 1:
                continue

            # Score: prefer frontality (view direction aligned with vertex-to-camera)
            to_cam = cam_centers[ci] - pt
            dist = np.linalg.norm(to_cam)
            if dist < 1e-6:
                continue
            to_cam_n = to_cam / dist

            # Frontality score (higher = more frontal)
            score = np.dot(to_cam_n, cam_forwards[ci])
            # Penalize distance
            score /= (1 + dist * 0.1)

            if score > best_score:
                best_score = score
                # Bilinear sample
                ix, iy = int(px), int(py)
                fx, fy = px - ix, py - iy
                c00 = img[iy, ix].astype(np.float64)
                c10 = img[iy, min(ix + 1, w - 1)].astype(np.float64)
                c01 = img[min(iy + 1, h - 1), ix].astype(np.float64)
                c11 = img[min(iy + 1, h - 1), min(ix + 1, w - 1)].astype(np.float64)
                color = (c00 * (1 - fx) * (1 - fy) + c10 * fx * (1 - fy) +
                         c01 * (1 - fx) * fy + c11 * fx * fy)
                # BGR to RGB, keep alpha from existing vertex_colors
                best_color = np.array([color[2], color[1], color[0]], dtype=np.uint8)

        if best_color is not None:
            colors[vi, :3] = best_color

    return colors
