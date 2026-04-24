"""Room mesh annotations -- visual geometry markers for orientation and scale.

Adds to room design/boundary PLY meshes:
- Orientation arrow (points toward first frame's viewing direction)
- Scale bar (1 unit long, placed at floor corner)
- Corner markers (colored pyramids at each room corner)
- Wall labels (colored differently per wall)

All markers are extra vertices/faces appended to the existing mesh.
Colors via per-vertex RGBA in the PLY file.
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple


# Marker colors (R, G, B, A) -- distinct per corner
CORNER_COLORS = [
    (255, 50, 50, 255),     # red -- corner 0
    (50, 50, 255, 255),     # blue -- corner 1
    (50, 200, 50, 255),     # green -- corner 2
    (255, 200, 50, 255),    # yellow -- corner 3
    (200, 50, 200, 255),    # purple -- corner 4
    (50, 200, 200, 255),    # cyan -- corner 5
    (255, 128, 0, 255),     # orange -- corner 6
    (128, 128, 128, 255),   # grey -- corner 7+
]

ARROW_COLOR = (255, 0, 0, 255)      # red arrow
SCALE_BAR_COLOR = (0, 0, 0, 255)    # black scale bar
COMPASS_X_COLOR = (255, 50, 50, 255)   # red = X axis
COMPASS_Y_COLOR = (50, 200, 50, 255)   # green = Y axis (up)
COMPASS_Z_COLOR = (50, 50, 255, 255)   # blue = Z axis
FLOOR_COLOR = (160, 120, 80, 200)   # brownish floor
WALL_COLOR = (200, 200, 200, 255)   # light grey walls
CEILING_COLOR = (180, 180, 220, 255)  # light blue ceiling


def _make_pyramid(center: np.ndarray, size: float, color: Tuple[int, ...]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create a small pyramid marker at a position.

    Returns (vertices, faces, colors) to append to a mesh.
    """
    # Base is a square, apex points up (along +Y)
    s = size / 2
    base = np.array([
        center + [-s, 0, -s],
        center + [s, 0, -s],
        center + [s, 0, s],
        center + [-s, 0, s],
    ])
    apex = center + [0, size, 0]

    vertices = np.vstack([base, apex.reshape(1, 3)])  # 5 vertices
    faces = np.array([
        [0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4],  # sides
        [0, 2, 1], [0, 3, 2],  # base
    ])
    colors = np.tile(color, (5, 1)).astype(np.uint8)
    return vertices, faces, colors


def _make_arrow(origin: np.ndarray, direction: np.ndarray, length: float,
                width: float, color: Tuple[int, ...]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create a flat arrow on the floor plane pointing in a direction.

    Arrow lies in the XZ plane (Y=origin Y).
    """
    d = direction[:2] if len(direction) == 3 else direction
    d_norm = d / max(np.linalg.norm(d), 1e-10)
    perp = np.array([-d_norm[1], d_norm[0]])

    y = origin[1] if len(origin) == 3 else 0.0
    o = origin[[0, 2]] if len(origin) == 3 else origin[:2]

    # Arrow shaft: rectangle
    shaft_end = o + d_norm * length * 0.7
    hw = width / 2

    # Arrow head: triangle
    head_base_l = shaft_end + perp * width
    head_base_r = shaft_end - perp * width
    head_tip = o + d_norm * length

    vertices = np.array([
        [o[0] - perp[0] * hw, y, o[1] - perp[1] * hw],        # shaft base left
        [o[0] + perp[0] * hw, y, o[1] + perp[1] * hw],        # shaft base right
        [shaft_end[0] + perp[0] * hw, y, shaft_end[1] + perp[1] * hw],  # shaft end right
        [shaft_end[0] - perp[0] * hw, y, shaft_end[1] - perp[1] * hw],  # shaft end left
        [head_base_l[0], y, head_base_l[1]],   # head base left
        [head_base_r[0], y, head_base_r[1]],   # head base right
        [head_tip[0], y, head_tip[1]],          # head tip
    ])

    faces = np.array([
        [0, 1, 2], [0, 2, 3],  # shaft
        [4, 5, 6],              # head
    ])

    colors = np.tile(color, (7, 1)).astype(np.uint8)
    return vertices, faces, colors


def _make_compass(origin: np.ndarray, size: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create a 3D XYZ compass icon -- three colored arrows from a single point.

    Red arrow = +X, Green arrow = +Y (up), Blue arrow = +Z.
    Each arrow is a thin shaft + pointed tip.

    Returns (vertices, faces, colors).
    """
    all_verts = []
    all_faces = []
    all_colors = []
    offset = 0

    for axis, color in [(0, COMPASS_X_COLOR), (1, COMPASS_Y_COLOR), (2, COMPASS_Z_COLOR)]:
        # Arrow direction
        direction = np.zeros(3)
        direction[axis] = size

        # Shaft thickness
        w = size * 0.06

        # Two perpendicular axes for the shaft cross-section
        perp1 = np.zeros(3)
        perp2 = np.zeros(3)
        if axis == 0:
            perp1[1] = w
            perp2[2] = w
        elif axis == 1:
            perp1[0] = w
            perp2[2] = w
        else:
            perp1[0] = w
            perp2[1] = w

        # Shaft: 4 vertices at base, 4 at shaft end (80% of length)
        shaft_end = origin + direction * 0.75
        base_verts = np.array([
            origin + perp1 + perp2,
            origin + perp1 - perp2,
            origin - perp1 - perp2,
            origin - perp1 + perp2,
        ])
        top_verts = np.array([
            shaft_end + perp1 + perp2,
            shaft_end + perp1 - perp2,
            shaft_end - perp1 - perp2,
            shaft_end - perp1 + perp2,
        ])

        # Tip: pyramid from wider base to point
        tip_w = w * 2.5
        tip_base = shaft_end
        tip_point = origin + direction

        if axis == 0:
            tip_perp1 = np.array([0, tip_w, 0])
            tip_perp2 = np.array([0, 0, tip_w])
        elif axis == 1:
            tip_perp1 = np.array([tip_w, 0, 0])
            tip_perp2 = np.array([0, 0, tip_w])
        else:
            tip_perp1 = np.array([tip_w, 0, 0])
            tip_perp2 = np.array([0, tip_w, 0])

        tip_verts = np.array([
            tip_base + tip_perp1 + tip_perp2,
            tip_base + tip_perp1 - tip_perp2,
            tip_base - tip_perp1 - tip_perp2,
            tip_base - tip_perp1 + tip_perp2,
            tip_point,
        ])

        # Combine shaft + tip vertices
        verts = np.concatenate([base_verts, top_verts, tip_verts])  # 13 vertices

        # Shaft faces (4 quads = 8 triangles)
        faces = []
        for i in range(4):
            j = (i + 1) % 4
            faces.append([i, j, j + 4])
            faces.append([i, j + 4, i + 4])

        # Tip faces (4 triangles to point)
        for i in range(4):
            j = (i + 1) % 4
            faces.append([8 + i, 8 + j, 12])  # tip base to apex

        faces = np.array(faces) + offset

        colors = np.tile(color, (13, 1)).astype(np.uint8)

        all_verts.append(verts)
        all_faces.append(faces)
        all_colors.append(colors)
        offset += 13

    return (
        np.concatenate(all_verts),
        np.concatenate(all_faces),
        np.concatenate(all_colors),
    )


def _make_scale_bar(origin: np.ndarray, length: float, width: float,
                    height: float, color: Tuple[int, ...]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create a rectangular prism scale bar along X axis."""
    x0, y0, z0 = origin
    vertices = np.array([
        [x0, y0, z0],
        [x0 + length, y0, z0],
        [x0 + length, y0, z0 + width],
        [x0, y0, z0 + width],
        [x0, y0 + height, z0],
        [x0 + length, y0 + height, z0],
        [x0 + length, y0 + height, z0 + width],
        [x0, y0 + height, z0 + width],
    ], dtype=np.float64)

    faces = np.array([
        [0, 2, 1], [0, 3, 2],  # bottom
        [4, 5, 6], [4, 6, 7],  # top
        [0, 1, 5], [0, 5, 4],  # front
        [2, 3, 7], [2, 7, 6],  # back
        [0, 4, 7], [0, 7, 3],  # left
        [1, 2, 6], [1, 6, 5],  # right
    ])

    colors = np.tile(color, (8, 1)).astype(np.uint8)
    return vertices, faces, colors


def annotate_room_mesh(
    room_vertices: np.ndarray,
    room_faces: np.ndarray,
    polygon_2d: np.ndarray,
    floor_height: float,
    ceiling_height: float,
    camera_forward: Optional[np.ndarray] = None,
    vertical_axis: int = 1,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict]:
    """Add annotations to a room mesh.

    Args:
        room_vertices: (V, 3) existing mesh vertices.
        room_faces: (F, 3) existing mesh faces.
        polygon_2d: (K, 2) floor plan polygon vertices.
        floor_height: Floor Y coordinate.
        ceiling_height: Ceiling Y coordinate.
        camera_forward: (2,) or (3,) direction for orientation arrow. None = skip.
        vertical_axis: Which axis is up.

    Returns:
        (vertices, faces, colors, legend) -- annotated mesh + legend metadata.
    """
    horiz = [i for i in range(3) if i != vertical_axis]
    room_height = ceiling_height - floor_height

    # Compute room dimensions for marker sizing
    if len(polygon_2d) >= 2:
        poly_extent = polygon_2d.max(axis=0) - polygon_2d.min(axis=0)
        room_size = max(poly_extent.max(), 1.0)
    else:
        room_size = 5.0

    marker_size = room_size * 0.03  # 3% of room size
    bar_length = room_size * 0.15   # 15% of room size

    # Start with room mesh -- add default wall color
    all_verts = [room_vertices.astype(np.float64)]
    all_faces = [room_faces.copy()]

    # Color the room mesh: floor=brown, walls=grey, ceiling=blue
    n_room = len(room_vertices)
    room_colors = np.zeros((n_room, 4), dtype=np.uint8)
    for i in range(n_room):
        v_coord = room_vertices[i, vertical_axis]
        if abs(v_coord - floor_height) < abs(v_coord - ceiling_height):
            room_colors[i] = FLOOR_COLOR
        else:
            room_colors[i] = CEILING_COLOR
    # Wall vertices (between floor and ceiling) get wall color
    for i in range(n_room):
        v_coord = room_vertices[i, vertical_axis]
        if abs(v_coord - floor_height) > room_height * 0.1 and abs(v_coord - ceiling_height) > room_height * 0.1:
            room_colors[i] = WALL_COLOR
    all_colors = [room_colors]

    legend = {
        "n_corners": len(polygon_2d),
        "corners": [],
        "room_dimensions": {},
    }
    offset = n_room  # track vertex offset for face indexing

    # Corner markers -- colored pyramids at each floor plan corner
    for i, corner_2d in enumerate(polygon_2d):
        corner_3d = np.zeros(3)
        corner_3d[horiz[0]] = corner_2d[0]
        corner_3d[horiz[1]] = corner_2d[1]
        corner_3d[vertical_axis] = floor_height

        color = CORNER_COLORS[i % len(CORNER_COLORS)]
        v, f, c = _make_pyramid(corner_3d, marker_size, color)
        all_verts.append(v)
        all_faces.append(f + offset)
        all_colors.append(c)
        offset += len(v)

        legend["corners"].append({
            "index": i,
            "position_2d": corner_2d.tolist(),
            "position_3d": corner_3d.tolist(),
            "color_rgba": list(color),
            "color_name": ["red", "blue", "green", "yellow", "purple", "cyan", "orange", "grey"][i % 8],
        })

    # Scale bar -- placed near corner 0 on the floor
    if len(polygon_2d) >= 1:
        bar_origin = np.zeros(3)
        bar_origin[horiz[0]] = polygon_2d[0, 0]
        bar_origin[horiz[1]] = polygon_2d[0, 1] - bar_length * 0.3
        bar_origin[vertical_axis] = floor_height

        v, f, c = _make_scale_bar(
            bar_origin, bar_length, marker_size * 0.5, marker_size * 0.3,
            SCALE_BAR_COLOR,
        )
        all_verts.append(v)
        all_faces.append(f + offset)
        all_colors.append(c)
        offset += len(v)

        legend["scale_bar"] = {
            "length_units": float(bar_length),
            "position_3d": bar_origin.tolist(),
            "note": f"Scale bar is {bar_length:.2f} world units long",
        }

    # Orientation arrow -- on the floor pointing toward first frame's direction
    if camera_forward is not None and len(polygon_2d) >= 1:
        # Place arrow at center of floor plan
        center_2d = polygon_2d.mean(axis=0)
        arrow_origin = np.zeros(3)
        arrow_origin[horiz[0]] = center_2d[0]
        arrow_origin[horiz[1]] = center_2d[1]
        arrow_origin[vertical_axis] = floor_height + marker_size * 0.1

        # Direction in 3D
        if len(camera_forward) == 2:
            arrow_dir = np.zeros(3)
            arrow_dir[horiz[0]] = camera_forward[0]
            arrow_dir[horiz[1]] = camera_forward[1]
        else:
            arrow_dir = camera_forward.copy()
            arrow_dir[vertical_axis] = 0  # flatten to floor plane

        arrow_len = room_size * 0.12
        v, f, c = _make_arrow(arrow_origin, arrow_dir, arrow_len,
                               marker_size * 0.4, ARROW_COLOR)
        all_verts.append(v)
        all_faces.append(f + offset)
        all_colors.append(c)
        offset += len(v)

        legend["orientation_arrow"] = {
            "direction_3d": arrow_dir.tolist(),
            "position_3d": arrow_origin.tolist(),
            "color": "red",
            "note": "Points toward first frame's viewing direction",
        }

    # 3D XYZ compass icon -- placed at a corner for orientation
    if len(polygon_2d) >= 1:
        # Place compass at corner 0, slightly offset
        compass_origin = np.zeros(3)
        compass_origin[horiz[0]] = polygon_2d[0, 0] - room_size * 0.05
        compass_origin[horiz[1]] = polygon_2d[0, 1] - room_size * 0.05
        compass_origin[vertical_axis] = floor_height

        compass_size = marker_size * 3  # larger than corner pyramids

        v, f, c = _make_compass(compass_origin, compass_size)
        all_verts.append(v)
        all_faces.append(f + offset)
        all_colors.append(c)
        offset += len(v)

        legend["compass"] = {
            "position_3d": compass_origin.tolist(),
            "size": float(compass_size),
            "axes": {
                "red": "+X",
                "green": "+Y (up)",
                "blue": "+Z",
            },
            "note": "3D compass icon -- Red=X, Green=Y(up), Blue=Z",
        }

    # Compute room dimensions from polygon edges
    if len(polygon_2d) >= 3:
        wall_lengths = []
        for i in range(len(polygon_2d)):
            j = (i + 1) % len(polygon_2d)
            length = float(np.linalg.norm(polygon_2d[j] - polygon_2d[i]))
            wall_lengths.append(length)
        legend["room_dimensions"] = {
            "wall_lengths": wall_lengths,
            "perimeter": float(sum(wall_lengths)),
            "floor_area": float(cv2.contourArea(polygon_2d.astype(np.float32).reshape(-1, 1, 2))),
            "room_height": float(room_height),
            "floor_height": float(floor_height),
            "ceiling_height": float(ceiling_height),
        }

    # Combine all geometry
    final_verts = np.concatenate(all_verts, axis=0)
    final_faces = np.concatenate(all_faces, axis=0)
    final_colors = np.concatenate(all_colors, axis=0)

    return final_verts, final_faces, final_colors, legend


def save_annotated_room_ply(
    vertices: np.ndarray,
    faces: np.ndarray,
    colors: np.ndarray,
    path: str,
):
    """Save an annotated room mesh as PLY with vertex colors."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    n_v = len(vertices)
    n_f = len(faces)
    has_alpha = colors.shape[1] == 4

    with open(path, "w") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {n_v}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("property uchar red\n")
        f.write("property uchar green\n")
        f.write("property uchar blue\n")
        if has_alpha:
            f.write("property uchar alpha\n")
        f.write(f"element face {n_f}\n")
        f.write("property list uchar int vertex_indices\n")
        f.write("end_header\n")

        for i in range(n_v):
            v = vertices[i]
            c = colors[i]
            if has_alpha:
                f.write(f"{v[0]:.6f} {v[1]:.6f} {v[2]:.6f} {c[0]} {c[1]} {c[2]} {c[3]}\n")
            else:
                f.write(f"{v[0]:.6f} {v[1]:.6f} {v[2]:.6f} {c[0]} {c[1]} {c[2]}\n")

        for face in faces:
            f.write(f"3 {face[0]} {face[1]} {face[2]}\n")
