#!/usr/bin/env python3
"""Generate 2D bird's eye snapshots of PLY meshes.

Renders top-down views of mesh/point cloud PLY files as PNG images.
Useful for programmatic evaluation of room boundary shapes, object
placement, and wall detection quality.

Usage:
    # Single file
    python utils/ply_snapshot.py _mesh_from_images_output/room_design.ply

    # Multiple files
    python utils/ply_snapshot.py _mesh_from_images_output/room_design.ply \
        _mesh_from_images_output/room_boundary.ply \
        _mesh_from_images_output/objects_points.ply

    # All PLYs in a directory
    python utils/ply_snapshot.py _mesh_from_images_output/

    # Custom resolution and output dir
    python utils/ply_snapshot.py _mesh_from_images_output/ \
        --resolution 1200 --output _2d_outputs/snapshots/

    # Side view instead of top-down
    python utils/ply_snapshot.py _mesh_from_images_output/room_design.ply --view side
"""

import cv2
import numpy as np
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def load_ply_vertices(ply_path: str) -> tuple:
    """Load vertices and optional colors from a PLY file.

    Returns (vertices, colors) -- colors may be None.
    """
    vertices = []
    colors = []
    n_verts = 0
    has_color = False
    is_binary = False
    in_header = True

    with open(ply_path, "r", errors="replace") as f:
        for line in f:
            line_s = line.strip()
            if in_header:
                if "binary" in line_s.lower():
                    is_binary = True
                if line_s.startswith("element vertex"):
                    n_verts = int(line_s.split()[-1])
                if "red" in line_s or "diffuse_red" in line_s:
                    has_color = True
                if line_s == "end_header":
                    in_header = False
                    if is_binary:
                        break
                continue

            if n_verts > 0:
                parts = line_s.split()
                try:
                    if len(parts) >= 3:
                        x, y, z = float(parts[0]), float(parts[1]), float(parts[2])
                        vertices.append([x, y, z])
                        if has_color and len(parts) >= 6:
                            colors.append([int(parts[3]), int(parts[4]), int(parts[5])])
                except (ValueError, IndexError):
                    break  # hit binary data or corrupt line
                n_verts -= 1
                if n_verts == 0:
                    break

    # For binary PLYs, try trimesh as fallback
    if is_binary and not vertices:
        try:
            import trimesh
            mesh = trimesh.load(ply_path, force="mesh")
            return np.array(mesh.vertices, dtype=np.float64), None
        except Exception:
            try:
                # Try as point cloud
                import trimesh
                cloud = trimesh.load(ply_path)
                if hasattr(cloud, "vertices"):
                    return np.array(cloud.vertices, dtype=np.float64), None
            except Exception:
                return np.zeros((0, 3)), None

    verts = np.array(vertices, dtype=np.float64) if vertices else np.zeros((0, 3))
    cols = np.array(colors, dtype=np.uint8) if colors else None
    return verts, cols


def render_birdseye(
    vertices: np.ndarray,
    colors: np.ndarray = None,
    resolution: int = 800,
    vertical_axis: int = 1,
    point_size: int = 2,
    title: str = "",
    draw_axes: bool = True,
) -> np.ndarray:
    """Render a bird's eye (top-down) view of 3D vertices.

    Args:
        vertices: (N, 3) points.
        colors: (N, 3) uint8 RGB colors. None = depth coloring.
        resolution: Output image size.
        vertical_axis: Which axis is up (dropped for top-down).
        point_size: Pixel size per point.
        title: Text label.
        draw_axes: Draw X/Z axis indicators.

    Returns:
        (resolution, resolution, 3) uint8 BGR image.
    """
    if len(vertices) == 0:
        img = np.full((resolution, resolution, 3), 255, dtype=np.uint8)
        cv2.putText(img, "No vertices", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 200), 2)
        return img

    # Auto-detect vertical axis: the axis with smallest extent is likely vertical
    # (room is wider/deeper than it is tall)
    extents = vertices.max(axis=0) - vertices.min(axis=0)
    if vertical_axis is None:
        vertical_axis = int(np.argmin(extents))

    horiz = [i for i in range(3) if i != vertical_axis]
    pts_2d = vertices[:, horiz]

    margin = 0.1
    bmin = pts_2d.min(axis=0)
    bmax = pts_2d.max(axis=0)
    extent = bmax - bmin
    extent = np.maximum(extent, 0.01)
    bmin -= extent * margin
    bmax += extent * margin

    scale = (resolution - 40) / max((bmax - bmin).max(), 1e-6)

    img = np.full((resolution, resolution, 3), 255, dtype=np.uint8)

    px = ((pts_2d[:, 0] - bmin[0]) * scale + 20).astype(int)
    py = ((pts_2d[:, 1] - bmin[1]) * scale + 20).astype(int)

    valid = (px >= 0) & (px < resolution) & (py >= 0) & (py < resolution)
    px, py = px[valid], py[valid]

    if colors is not None and len(colors) == len(vertices):
        c = colors[valid]
        c_bgr = c[:, ::-1]
    else:
        # Depth coloring based on vertical axis
        depth = vertices[valid, vertical_axis]
        if len(depth) > 0 and depth.max() > depth.min():
            depth_norm = (depth - depth.min()) / (depth.max() - depth.min())
        else:
            depth_norm = np.zeros(len(depth))
        c_bgr = np.zeros((len(depth), 3), dtype=np.uint8)
        c_bgr[:, 0] = (255 * (1 - depth_norm)).astype(np.uint8)
        c_bgr[:, 2] = (255 * depth_norm).astype(np.uint8)

    # Adaptive point size for meshes (few vertices = larger points)
    if len(vertices) < 50:
        point_size = max(point_size, 5)
    elif len(vertices) < 500:
        point_size = max(point_size, 3)

    for i in range(len(px)):
        cv2.circle(img, (px[i], py[i]), point_size, c_bgr[i].tolist(), -1)

    # Connect vertices with lines for meshes (< 100 vertices)
    if len(vertices) < 100 and len(px) > 2:
        pts_draw = np.column_stack([px, py])
        hull = cv2.convexHull(pts_draw.astype(np.float32).reshape(-1, 1, 2))
        cv2.polylines(img, [hull.astype(np.int32)], True, (100, 100, 100), 2)

    # Draw axes indicator
    if draw_axes:
        ax_len = 30
        ax_x, ax_y = 50, resolution - 50
        cv2.arrowedLine(img, (ax_x, ax_y), (ax_x + ax_len, ax_y), (0, 0, 200), 2, tipLength=0.3)
        cv2.arrowedLine(img, (ax_x, ax_y), (ax_x, ax_y - ax_len), (200, 0, 0), 2, tipLength=0.3)
        cv2.putText(img, "X" if horiz[0] == 0 else "Z", (ax_x + ax_len + 5, ax_y + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 200), 1)
        cv2.putText(img, "Z" if horiz[1] == 2 else "Y", (ax_x - 15, ax_y - ax_len - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 0, 0), 1)

    # Title
    if title:
        cv2.putText(img, title, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

    # Stats
    cv2.putText(img, f"{len(vertices):,} vertices", (10, resolution - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (100, 100, 100), 1)

    return img


def render_side_view(
    vertices: np.ndarray,
    colors: np.ndarray = None,
    resolution: int = 800,
    vertical_axis: int = 1,
    point_size: int = 2,
    title: str = "",
) -> np.ndarray:
    """Render a side view (front elevation) of 3D vertices."""
    if len(vertices) == 0:
        return np.full((resolution, resolution, 3), 255, dtype=np.uint8)

    horiz = [i for i in range(3) if i != vertical_axis]
    # Side view: horizontal axis 0 (X) vs vertical axis (Y)
    pts_2d = np.column_stack([vertices[:, horiz[0]], vertices[:, vertical_axis]])

    margin = 0.08
    bmin = pts_2d.min(axis=0)
    bmax = pts_2d.max(axis=0)
    extent = bmax - bmin
    extent = np.maximum(extent, 0.01)
    bmin -= extent * margin
    bmax += extent * margin

    scale = (resolution - 40) / max((bmax - bmin).max(), 1e-6)

    img = np.full((resolution, resolution, 3), 255, dtype=np.uint8)

    px = ((pts_2d[:, 0] - bmin[0]) * scale + 20).astype(int)
    # Flip Y so up is up in the image
    py = (resolution - 20 - (pts_2d[:, 1] - bmin[1]) * scale).astype(int)

    valid = (px >= 0) & (px < resolution) & (py >= 0) & (py < resolution)
    px, py = px[valid], py[valid]

    if colors is not None and len(colors) == len(vertices):
        c = colors[valid][:, ::-1]
    else:
        c = np.full((valid.sum(), 3), 128, dtype=np.uint8)

    for i in range(len(px)):
        cv2.circle(img, (px[i], py[i]), point_size, c[i].tolist(), -1)

    if title:
        cv2.putText(img, title, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

    return img


def snapshot_ply(
    ply_path: str,
    output_path: str = None,
    resolution: int = 800,
    view: str = "top",
):
    """Generate a 2D snapshot of a PLY file.

    Args:
        ply_path: Path to PLY file.
        output_path: Path for output PNG. None = auto from PLY name.
        resolution: Image resolution.
        view: "top" (bird's eye) or "side" (front elevation).

    Returns:
        Path to saved PNG.
    """
    ply = Path(ply_path)
    if output_path is None:
        output_path = str(ply.with_suffix(f".{view}.png"))

    verts, colors = load_ply_vertices(str(ply))
    title = ply.stem

    if view == "side":
        img = render_side_view(verts, colors, resolution, title=title)
    else:
        img = render_birdseye(verts, colors, resolution, title=title)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(output_path, img)
    print(f"  {ply.name} -> {output_path} ({len(verts):,} vertices, {view} view)")
    return output_path


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Generate 2D bird's eye snapshots of PLY files",
    )
    parser.add_argument("input", nargs="+", help="PLY file(s) or directory")
    parser.add_argument("--output", "-o", default=None,
                        help="Output directory (default: alongside input files)")
    parser.add_argument("--resolution", "-r", type=int, default=800,
                        help="Image resolution (default: 800)")
    parser.add_argument("--view", choices=["top", "side", "both"], default="top",
                        help="View type (default: top)")

    args = parser.parse_args()

    ply_files = []
    for inp in args.input:
        p = Path(inp)
        if p.is_dir():
            ply_files.extend(sorted(p.glob("*.ply")))
        elif p.is_file() and p.suffix == ".ply":
            ply_files.append(p)

    if not ply_files:
        print("No PLY files found")
        sys.exit(1)

    print(f"Generating {args.view} view snapshots for {len(ply_files)} PLY files...")

    # Default output: _snapshots/ subdir inside the input directory
    if args.output:
        out_dir = Path(args.output)
    elif ply_files and ply_files[0].parent.name != "":
        out_dir = ply_files[0].parent / "_snapshots"
    else:
        out_dir = Path("_snapshots")
    out_dir.mkdir(parents=True, exist_ok=True)

    for ply in ply_files:
        if args.view == "both":
            snapshot_ply(str(ply), str(out_dir / f"{ply.stem}.top.png"),
                        args.resolution, "top")
            snapshot_ply(str(ply), str(out_dir / f"{ply.stem}.side.png"),
                        args.resolution, "side")
        else:
            snapshot_ply(str(ply), str(out_dir / f"{ply.stem}.{args.view}.png"),
                        args.resolution, args.view)

    print(f"\nAll snapshots -> {out_dir}/")


if __name__ == "__main__":
    main()
