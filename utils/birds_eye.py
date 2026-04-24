#!/usr/bin/env python3
"""Bird's eye polygon extraction and room boundary reconstruction.

Extracts 2D floor plan polygons from SHARP splats by projecting high-opacity
Gaussians to the horizontal plane and computing convex hulls. Combines
per-frame polygons into a room boundary, then extrudes to 3D walls.

Pipeline:
    1. Per-frame: SHARP splat -> top-down projection -> 2D convex hull polygon
    2. Combine: union/overlay of all frame polygons -> room boundary
    3. Extrude: 2D boundary x floor-to-ceiling height -> 3D room shell mesh
    4. Export: PLY or STL for viewing in MeshLab, Shapr3D, etc.

Usage:
    # Extract per-frame polygons
    python utils/birds_eye.py extract \
        --sfm-dir _assembly_outputs/sfm/ \
        --sharp-dir _assembly_outputs/sharp/

    # Combine into room boundary + extrude to 3D
    python utils/birds_eye.py combine \
        --input _birds_eye_polygons/

    # All-in-one
    python utils/birds_eye.py full \
        --sfm-dir _assembly_outputs/sfm/ \
        --sharp-dir _assembly_outputs/sharp/
"""

import json
import numpy as np
import cv2
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def _convex_hull_2d(points: np.ndarray) -> np.ndarray:
    """Compute 2D convex hull using cv2.

    Args:
        points: (N, 2) 2D points.

    Returns:
        (K, 2) hull vertices in order.
    """
    if len(points) < 3:
        return points.copy()

    pts = points.astype(np.float32).reshape(-1, 1, 2)
    hull_indices = cv2.convexHull(pts, returnPoints=False)
    hull = points[hull_indices.ravel()]
    return hull


def _polygon_area(vertices: np.ndarray) -> float:
    """Shoelace formula for polygon area."""
    if len(vertices) < 3:
        return 0.0
    x, y = vertices[:, 0], vertices[:, 1]
    return 0.5 * abs(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def extract_frame_polygon(
    splat: Dict[str, np.ndarray],
    pose,
    scale: float = 1.0,
    vertical_axis: int = 1,
    opacity_threshold: float = 0.5,
    depth_percentile: float = 90.0,
    n_subsample: int = 10000,
    center_override: Optional[np.ndarray] = None,
) -> Optional[Dict]:
    """Extract a bird's eye polygon from a single SHARP splat.

    Args:
        splat: SHARP splat dict in camera frame.
        pose: CameraPose (world-to-camera).
        scale: Scale factor for world transform.
        vertical_axis: Which world axis is up.
        opacity_threshold: Min sigmoid opacity.
        depth_percentile: Clip depth at this percentile.
        n_subsample: Max points for hull computation.

    Returns:
        Dict with polygon vertices, area, camera info, or None if insufficient data.
    """
    xyz = splat["xyz"].astype(np.float64)
    opacity = splat["opacity"].astype(np.float64)
    sigmoid_op = 1.0 / (1.0 + np.exp(-opacity))

    z = xyz[:, 2]
    mask = (sigmoid_op > opacity_threshold) & (z > 0.1)
    if mask.sum() < 50:
        return None

    xyz_fg = xyz[mask]
    z_cutoff = np.percentile(xyz_fg[:, 2], depth_percentile)
    xyz_fg = xyz_fg[xyz_fg[:, 2] < z_cutoff]

    if len(xyz_fg) < 50:
        return None

    # Transform to world frame
    R_c2w = pose.R.T
    if center_override is not None:
        t_c2w = center_override
    else:
        t_c2w = (-pose.R.T @ pose.t.reshape(3, 1)).ravel()
    xyz_world = (R_c2w @ (xyz_fg * scale).T).T + t_c2w

    # Subsample
    if len(xyz_world) > n_subsample:
        idx = np.random.choice(len(xyz_world), n_subsample, replace=False)
        xyz_world = xyz_world[idx]

    # Project to horizontal plane (drop vertical axis)
    horiz = [i for i in range(3) if i != vertical_axis]
    pts_2d = xyz_world[:, horiz]

    # Convex hull
    hull = _convex_hull_2d(pts_2d)
    area = _polygon_area(hull)

    # Camera position in 2D
    cam_2d = t_c2w[horiz]

    # Camera forward in 2D
    cam_fwd = pose.R.T[:, 2]
    cam_fwd_2d = cam_fwd[horiz]
    fwd_len = np.linalg.norm(cam_fwd_2d)
    if fwd_len > 1e-6:
        cam_fwd_2d = cam_fwd_2d / fwd_len

    # Vertical range (for extrusion later)
    v_min = float(xyz_world[:, vertical_axis].min())
    v_max = float(xyz_world[:, vertical_axis].max())

    return {
        "polygon": hull.tolist(),
        "area": float(area),
        "n_points": len(xyz_world),
        "camera_position_2d": cam_2d.tolist(),
        "camera_forward_2d": cam_fwd_2d.tolist(),
        "vertical_range": [v_min, v_max],
        "scale_used": float(scale),
    }


def extract_all_polygons(
    sfm_cameras_json: str,
    sharp_dir: str,
    output_dir: str = "_birds_eye_polygons",
    vertical_axis: int = 1,
    stationary: bool = False,
) -> Dict:
    """Extract bird's eye polygons for all SHARP frames.

    Args:
        sfm_cameras_json: Path to SfM cameras JSON.
        sharp_dir: Path to SHARP output directory.
        output_dir: Output directory.
        vertical_axis: Which axis is up.
        stationary: If True, collapse all camera positions to median center.

    Returns:
        Summary dict with per-frame results.
    """
    from classical_cv.assembly import load_sfm_cameras, estimate_scale_for_image
    from classical_cv.utils.sharp_io import load_sharp_ply

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    intrinsics, poses = load_sfm_cameras(sfm_cameras_json)

    # For stationary captures: compute median camera center
    center_override = None
    if stationary:
        cam_positions = []
        for idx in sorted(poses.keys()):
            pos = (-poses[idx].R.T @ poses[idx].t.reshape(3, 1)).ravel()
            cam_positions.append(pos)
        center_override = np.median(cam_positions, axis=0)
        print(f"  Stationary mode: collapsing cameras to center "
              f"[{center_override[0]:.2f}, {center_override[1]:.2f}, {center_override[2]:.2f}]")

    # Load SfM points for scale estimation
    sfm_points_ply = str(Path(sfm_cameras_json).parent / "sfm_points.ply")
    try:
        import trimesh
        sfm_cloud = trimesh.load(sfm_points_ply)
        sfm_points = np.array(sfm_cloud.vertices, dtype=np.float64)
    except Exception:
        sfm_points = np.zeros((0, 3), dtype=np.float64)

    sharp_path = Path(sharp_dir)
    sharp_subdirs = sorted(sharp_path.iterdir())

    results = {}
    all_polygons = []

    for idx in sorted(poses.keys()):
        if idx >= len(sharp_subdirs):
            continue
        subdir = sharp_subdirs[idx]
        ply_files = list(subdir.glob("*.ply"))
        if not ply_files:
            continue

        splat = load_sharp_ply(str(ply_files[0]))

        # Estimate scale
        scale, n_corr = estimate_scale_for_image(
            sfm_points, poses[idx], intrinsics, splat
        )
        # Cap scale
        scale = min(max(scale, 1.0 / 15), 15.0)

        poly = extract_frame_polygon(
            splat, poses[idx], scale=scale, vertical_axis=vertical_axis,
            center_override=center_override,
        )

        if poly:
            # Compute azimuth (horizontal viewing angle in 360 deg)
            cam_fwd = poses[idx].R.T[:, 2]  # camera Z in world frame
            horiz = [i for i in range(3) if i != vertical_axis]
            azimuth = float(np.degrees(np.arctan2(cam_fwd[horiz[1]], cam_fwd[horiz[0]])))
            # Normalize to 0-360
            azimuth_360 = azimuth % 360

            # Compute elevation (vertical viewing angle)
            fwd_h = np.array([cam_fwd[horiz[0]], cam_fwd[horiz[1]]])
            elevation = float(np.degrees(np.arctan2(cam_fwd[vertical_axis], np.linalg.norm(fwd_h))))

            poly["frame_idx"] = idx
            poly["frame_name"] = subdir.name
            poly["azimuth_deg"] = round(azimuth_360, 1)
            poly["elevation_deg"] = round(elevation, 1)
            poly["azimuth_raw_deg"] = round(azimuth, 1)
            results[idx] = poly
            all_polygons.append(poly)

            # Filename includes azimuth for easy sorting/identification
            az_str = f"{azimuth_360:05.1f}".replace(".", "p")
            el_str = f"{abs(elevation):04.1f}".replace(".", "p")
            el_sign = "up" if elevation >= 0 else "dn"
            fname = f"frame_{idx:04d}_az{az_str}_el{el_sign}{el_str}_polygon.png"

            _render_polygon_png(
                poly, str(out / fname),
                title=f"Frame {idx} -- az={azimuth_360:.0f} deg el={elevation:.0f} deg"
            )

    # Print angular summary sorted by azimuth
    if all_polygons:
        sorted_by_az = sorted(all_polygons, key=lambda p: p["azimuth_deg"])
        print(f"\n  Angular coverage summary ({len(sorted_by_az)} frames):")
        for p in sorted_by_az:
            print(f"    Frame {p['frame_idx']:>2d}: az={p['azimuth_deg']:>5.1f} deg  "
                  f"el={p['elevation_deg']:>+5.1f} deg  area={p['area']:.1f}")

        # Compute angular gaps
        azimuths = [p["azimuth_deg"] for p in sorted_by_az]
        for i in range(len(azimuths)):
            next_az = azimuths[(i + 1) % len(azimuths)]
            curr_az = azimuths[i]
            gap = (next_az - curr_az) % 360
            if gap > 45:
                print(f"    GAP: {curr_az:.0f} deg -> {next_az:.0f} deg = {gap:.0f} deg uncovered")

    # Save all polygons to JSON
    report = {
        "n_frames": len(results),
        "total_area": sum(p["area"] for p in all_polygons),
        "angular_coverage": {
            "frames_by_azimuth": [
                {"frame_idx": p["frame_idx"], "azimuth_deg": p["azimuth_deg"],
                 "elevation_deg": p["elevation_deg"]}
                for p in sorted(all_polygons, key=lambda p: p["azimuth_deg"])
            ],
        },
        "vertical_range_combined": [
            min(p["vertical_range"][0] for p in all_polygons) if all_polygons else 0,
            max(p["vertical_range"][1] for p in all_polygons) if all_polygons else 0,
        ],
        "frames": {str(k): v for k, v in results.items()},
    }

    report_path = str(out / "polygons_report.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"  Saved {len(results)} polygons -> {report_path}")

    return report


def combine_polygons(
    polygons_dir: str,
    output_dir: Optional[str] = None,
    floor_height: float = 0.0,
    ceiling_height: float = 3.0,
    wall_thickness: float = 0.1,
    simplify_pct: float = 2.0,
) -> str:
    """Combine per-frame polygons into a room boundary and extrude to 3D.

    Args:
        polygons_dir: Directory with polygons_report.json.
        output_dir: Output directory (defaults to polygons_dir).
        floor_height: Floor Y/vertical coordinate.
        ceiling_height: Ceiling Y/vertical coordinate.
        wall_thickness: Thickness of extruded walls.

    Returns:
        Path to output mesh file.
    """
    out = Path(output_dir or polygons_dir)
    out.mkdir(parents=True, exist_ok=True)

    report_path = Path(polygons_dir) / "polygons_report.json"
    with open(report_path) as f:
        report = json.load(f)

    # Collect all polygon points
    all_pts = []
    for frame_data in report["frames"].values():
        poly = np.array(frame_data["polygon"])
        all_pts.append(poly)

    if not all_pts:
        print("  No polygons to combine")
        return ""

    combined = np.concatenate(all_pts, axis=0)
    print(f"  Combined {len(combined)} polygon vertices from {len(all_pts)} frames")

    # Use vertical range from data if available
    v_range = report.get("vertical_range_combined", [0, 3])
    if floor_height == 0.0 and ceiling_height == 3.0:
        floor_height = v_range[0]
        ceiling_height = v_range[1]

    # Compute room boundary (convex hull of all polygon points)
    room_hull = _convex_hull_2d(combined)

    # Simplify polygon to get rigid walls with sharp corners
    if simplify_pct > 0 and len(room_hull) > 4:
        hull_cv = room_hull.astype(np.float32).reshape(-1, 1, 2)
        perimeter = cv2.arcLength(hull_cv, True)
        epsilon = perimeter * simplify_pct / 100.0
        simplified = cv2.approxPolyDP(hull_cv, epsilon, True)
        n_before = len(room_hull)
        room_hull = simplified.reshape(-1, 2).astype(np.float64)
        print(f"  Simplified: {n_before} -> {len(room_hull)} vertices "
              f"(epsilon={simplify_pct}% of perimeter)")

    room_area = _polygon_area(room_hull)
    print(f"  Room boundary: {len(room_hull)} vertices, area={room_area:.1f}")
    print(f"  Floor: {floor_height:.2f}, Ceiling: {ceiling_height:.2f}")

    # Extrude to 3D mesh
    vertices, faces = _extrude_polygon(
        room_hull, floor_height, ceiling_height
    )

    # Save as PLY
    mesh_path = str(out / "room_boundary.ply")
    _save_mesh_ply(vertices, faces, mesh_path)
    print(f"  Saved room mesh -> {mesh_path}")

    # Also save as STL
    stl_path = str(out / "room_boundary.stl")
    try:
        import trimesh
        mesh = trimesh.Trimesh(vertices=vertices, faces=faces)
        mesh.export(stl_path)
        print(f"  Saved room STL -> {stl_path}")
    except ImportError:
        pass

    # Save room boundary polygon
    boundary_data = {
        "room_polygon": room_hull.tolist(),
        "room_area": room_area,
        "floor_height": floor_height,
        "ceiling_height": ceiling_height,
        "n_wall_segments": len(room_hull),
        "mesh_vertices": len(vertices),
        "mesh_faces": len(faces),
    }
    boundary_path = str(out / "room_boundary.json")
    with open(boundary_path, "w") as f:
        json.dump(boundary_data, f, indent=2)

    # Render combined view
    _render_polygon_png(
        {"polygon": room_hull.tolist(), "area": room_area,
         "camera_position_2d": [0, 0], "camera_forward_2d": [1, 0]},
        str(out / "room_boundary.png"),
        title=f"Room Boundary ({len(room_hull)} walls, area={room_area:.1f})",
        all_frame_polygons=[np.array(f["polygon"]) for f in report["frames"].values()],
    )

    return mesh_path


def _extrude_polygon(
    polygon_2d: np.ndarray,
    floor_z: float,
    ceiling_z: float,
    vertical_axis: int = 1,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extrude a 2D polygon vertically to create a 3D room shell.

    Creates floor, ceiling, and wall faces.

    Returns:
        (vertices, faces) -- vertices (V, 3), faces (F, 3) 0-indexed.
    """
    n = len(polygon_2d)
    horiz = [i for i in range(3) if i != vertical_axis]
    h0, h1 = horiz

    # Create vertices: floor ring + ceiling ring
    vertices = np.zeros((2 * n, 3), dtype=np.float64)
    for i in range(n):
        # Floor vertex
        vertices[i, h0] = polygon_2d[i, 0]
        vertices[i, h1] = polygon_2d[i, 1]
        vertices[i, vertical_axis] = floor_z

        # Ceiling vertex
        vertices[n + i, h0] = polygon_2d[i, 0]
        vertices[n + i, h1] = polygon_2d[i, 1]
        vertices[n + i, vertical_axis] = ceiling_z

    faces = []

    # Floor face (fan triangulation from vertex 0)
    for i in range(1, n - 1):
        faces.append([0, i + 1, i])  # reversed winding for downward-facing

    # Ceiling face
    for i in range(1, n - 1):
        faces.append([n, n + i, n + i + 1])

    # Wall faces (quads split into 2 triangles each)
    for i in range(n):
        j = (i + 1) % n
        # Two triangles per wall segment
        faces.append([i, j, n + j])
        faces.append([i, n + j, n + i])

    return vertices, np.array(faces, dtype=np.int64)


def _save_mesh_ply(vertices: np.ndarray, faces: np.ndarray, path: str):
    """Write a simple PLY mesh (ASCII)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {len(vertices)}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write(f"element face {len(faces)}\n")
        f.write("property list uchar int vertex_indices\n")
        f.write("end_header\n")
        for v in vertices:
            f.write(f"{v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        for face in faces:
            f.write(f"3 {face[0]} {face[1]} {face[2]}\n")


def _render_polygon_png(
    poly_data: Dict,
    output_path: str,
    title: str = "",
    resolution: int = 600,
    all_frame_polygons: Optional[List[np.ndarray]] = None,
):
    """Render a 2D polygon as a PNG image."""
    polygon = np.array(poly_data["polygon"])
    if len(polygon) < 3:
        return

    # Compute bounds
    all_pts = polygon.copy()
    if all_frame_polygons:
        all_pts = np.concatenate([all_pts] + all_frame_polygons)

    margin = 0.1
    bmin = all_pts.min(axis=0)
    bmax = all_pts.max(axis=0)
    extent = bmax - bmin
    bmin -= extent * margin
    bmax += extent * margin

    scale = (resolution - 40) / max(extent.max() * (1 + 2 * margin), 1e-6)

    img = np.full((resolution, resolution, 3), 255, dtype=np.uint8)

    def to_px(pts):
        px = ((pts[:, 0] - bmin[0]) * scale + 20).astype(int)
        py = ((pts[:, 1] - bmin[1]) * scale + 20).astype(int)
        return np.column_stack([px, py])

    # Draw frame polygons in light grey
    if all_frame_polygons:
        for fp in all_frame_polygons:
            if len(fp) >= 3:
                px_pts = to_px(fp)
                cv2.polylines(img, [px_pts.reshape(-1, 1, 2)], True, (200, 200, 200), 1)

    # Draw main polygon
    px_hull = to_px(polygon)
    cv2.polylines(img, [px_hull.reshape(-1, 1, 2)], True, (0, 0, 200), 2)
    cv2.fillPoly(img, [px_hull.reshape(-1, 1, 2)], (230, 230, 255))
    cv2.polylines(img, [px_hull.reshape(-1, 1, 2)], True, (0, 0, 200), 2)

    # Camera position
    cam = np.array(poly_data.get("camera_position_2d", [0, 0]))
    cam_px = to_px(cam.reshape(1, 2))[0]
    cv2.circle(img, tuple(cam_px), 5, (0, 150, 0), -1)

    # Title
    if title:
        cv2.putText(img, title, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

    # Area
    area = poly_data.get("area", 0)
    cv2.putText(img, f"Area: {area:.1f}", (10, resolution - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (100, 100, 100), 1)

    # Compass indicator (top-right corner) showing azimuth on a 360 deg circle
    azimuth = poly_data.get("azimuth_deg")
    elevation = poly_data.get("elevation_deg")
    if azimuth is not None:
        cx, cy = resolution - 60, 60  # compass center
        r = 40  # compass radius

        # Draw compass circle
        cv2.circle(img, (cx, cy), r, (180, 180, 180), 1)

        # Draw N/E/S/W markers
        for label, angle_deg in [("N", 0), ("E", 90), ("S", 180), ("W", 270)]:
            a = np.radians(angle_deg - 90)  # -90 so N is up
            lx = int(cx + (r + 10) * np.cos(a))
            ly = int(cy + (r + 10) * np.sin(a))
            cv2.putText(img, label, (lx - 4, ly + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.3, (150, 150, 150), 1)

        # Draw viewing direction wedge
        az_rad = np.radians(azimuth - 90)  # -90 so 0 deg=up=North
        fov_half = np.radians(17.5)  # ~35 deg FoV

        # Wedge edges
        for offset in [-fov_half, fov_half]:
            ex = int(cx + r * np.cos(az_rad + offset))
            ey = int(cy + r * np.sin(az_rad + offset))
            cv2.line(img, (cx, cy), (ex, ey), (0, 0, 200), 2)

        # Wedge arc
        start_angle = int(np.degrees(az_rad - fov_half))
        end_angle = int(np.degrees(az_rad + fov_half))
        cv2.ellipse(img, (cx, cy), (r, r), 0, start_angle, end_angle, (0, 0, 200), 2)

        # Center dot
        cv2.circle(img, (cx, cy), 3, (0, 0, 200), -1)

        # Azimuth + elevation text
        el_str = f"{elevation:+.0f} deg" if elevation is not None else ""
        cv2.putText(img, f"az={azimuth:.0f} deg {el_str}", (resolution - 120, resolution - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 150), 1)

    cv2.imwrite(output_path, img)


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Bird's eye polygon extraction and room boundary reconstruction",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    subparsers = parser.add_subparsers(dest="command")

    # Extract
    ext = subparsers.add_parser("extract", help="Extract per-frame bird's eye polygons")
    ext.add_argument("--sfm-dir", required=True, help="SfM output directory")
    ext.add_argument("--sharp-dir", required=True, help="SHARP output directory")
    ext.add_argument("--output", "-o", default="_birds_eye_polygons", help="Output directory")
    ext.add_argument("--stationary", action="store_true",
                     help="Stationary capture -- collapse camera positions to center")

    # Combine
    comb = subparsers.add_parser("combine", help="Combine polygons into room boundary + extrude")
    comb.add_argument("--input", "-i", required=True, help="Directory with polygons_report.json")
    comb.add_argument("--output", "-o", default=None, help="Output directory (default: same as input)")
    comb.add_argument("--floor", type=float, default=0.0, help="Floor height")
    comb.add_argument("--ceiling", type=float, default=3.0, help="Ceiling height")
    comb.add_argument("--simplify", type=float, default=2.0,
                      help="Polygon simplification (%% of perimeter). 2=default, 1=more detail, 5=rectangular, 0=off")

    # Full
    full = subparsers.add_parser("full", help="Extract + combine in one step")
    full.add_argument("--sfm-dir", required=True, help="SfM output directory")
    full.add_argument("--sharp-dir", required=True, help="SHARP output directory")
    full.add_argument("--output", "-o", default="_birds_eye_polygons", help="Output directory")
    full.add_argument("--stationary", action="store_true",
                      help="Stationary capture -- collapse camera positions to center")

    args = parser.parse_args()

    if args.command == "extract":
        print("=" * 60)
        print("Bird's Eye Polygon Extraction")
        print("=" * 60)
        extract_all_polygons(
            str(Path(args.sfm_dir) / "sfm_cameras.json"),
            args.sharp_dir,
            args.output,
            stationary=args.stationary,
        )

    elif args.command == "combine":
        print("=" * 60)
        print("Room Boundary Combination + Extrusion")
        print("=" * 60)
        combine_polygons(args.input, args.output, args.floor, args.ceiling,
                         simplify_pct=args.simplify)

    elif args.command == "full":
        print("=" * 60)
        print("Bird's Eye -> Room Boundary (Full Pipeline)")
        print("=" * 60)
        extract_all_polygons(
            str(Path(args.sfm_dir) / "sfm_cameras.json"),
            args.sharp_dir,
            args.output,
            stationary=args.stationary,
        )
        print()
        combine_polygons(args.output)

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
