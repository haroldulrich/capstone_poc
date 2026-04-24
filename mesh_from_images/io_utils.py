"""PLY I/O utilities for the mesh-from-images pipeline (no trimesh dependency)."""

import numpy as np
from pathlib import Path
from typing import Optional


def save_colored_point_cloud(
    path: str,
    points: np.ndarray,
    colors: Optional[np.ndarray] = None,
) -> str:
    """Save a colored point cloud as ASCII PLY.

    Args:
        path: Output PLY file path.
        points: (N, 3) float -- xyz positions.
        colors: (N, 3) uint8 -- RGB colors. If None, all white.

    Returns:
        Absolute path to saved file.
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    n = len(points)
    has_color = colors is not None

    with open(path, "w") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {n}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        if has_color:
            f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write("end_header\n")
        for i in range(n):
            p = points[i]
            line = f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f}"
            if has_color:
                c = colors[i]
                line += f" {int(c[0])} {int(c[1])} {int(c[2])}"
            f.write(line + "\n")

    print(f"Saved point cloud ({n:,} pts) -> {path}")
    return str(Path(path).resolve())


def load_ply_points(path: str) -> np.ndarray:
    """Load xyz points from a binary or ASCII PLY file (no trimesh).

    Args:
        path: Path to PLY file.

    Returns:
        (N, 3) float64 array of vertex positions.
    """
    import struct

    with open(path, "rb") as f:
        n_verts = 0
        is_binary = False
        while True:
            line = f.readline().decode("ascii", errors="replace").strip()
            if line.startswith("element vertex"):
                n_verts = int(line.split()[-1])
            elif line.startswith("format binary"):
                is_binary = True
            elif line == "end_header":
                break

        if n_verts == 0:
            return np.zeros((0, 3), dtype=np.float64)

        if is_binary:
            data = f.read(n_verts * 12)
            pts = np.frombuffer(data, dtype=np.float32).reshape(n_verts, 3)
            return pts.astype(np.float64)
        else:
            pts = []
            for _ in range(n_verts):
                vals = f.readline().decode().split()
                pts.append([float(vals[0]), float(vals[1]), float(vals[2])])
            return np.array(pts, dtype=np.float64)


def save_ply_mesh(
    path: str,
    vertices: np.ndarray,
    faces: np.ndarray,
    vertex_colors: Optional[np.ndarray] = None,
) -> str:
    """Save mesh as ASCII PLY (no trimesh dependency).

    Args:
        path: Output PLY file path.
        vertices: (V, 3) float -- vertex positions.
        faces: (F, 3) int -- triangle indices.
        vertex_colors: (V, 3) uint8 -- optional per-vertex RGB.

    Returns:
        Absolute path to saved file.
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    has_color = vertex_colors is not None

    with open(path, "w") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(vertices)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        if has_color:
            f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write(f"element face {len(faces)}\n")
        f.write("property list uchar int vertex_indices\n")
        f.write("end_header\n")
        for i, v in enumerate(vertices):
            line = f"{v[0]:.6f} {v[1]:.6f} {v[2]:.6f}"
            if has_color:
                c = vertex_colors[i]
                line += f" {int(c[0])} {int(c[1])} {int(c[2])}"
            f.write(line + "\n")
        for face in faces:
            f.write(f"3 {face[0]} {face[1]} {face[2]}\n")

    print(f"Saved mesh ({len(vertices)} verts, {len(faces)} faces) -> {path}")
    return str(Path(path).resolve())
