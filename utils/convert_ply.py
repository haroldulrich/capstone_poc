#!/usr/bin/env python3
"""Convert PLY files to CAD-compatible formats (STL, OBJ, STEP via mesh).

Handles three types of PLY input:
  1. Triangle mesh PLY (room_shell.ply, room_shell_auto.ply) -> direct conversion
  2. Point cloud PLY (objects_points.ply, combined_points.ply) -> Poisson or convex hull -> mesh
  3. Gaussian splat PLY (objects.ply) -> extract centers as point cloud -> mesh

Supported output formats:
  - STL (.stl)  -- universal mesh, no color. Works in Shapr3D, Blender, CAD tools.
  - OBJ (.obj)  -- mesh with materials. Works in Shapr3D, Blender, MeshLab.
  - GLB (.glb)  -- compact binary glTF. Works in web viewers, Blender.
  - GLTF (.gltf) -- glTF with separate bin. Works in web viewers.

Usage:
    # Convert room shell to STL for Shapr3D
    python utils/convert_ply.py _mesh_from_images_output/room_shell_auto.ply --format stl

    # Convert to OBJ
    python utils/convert_ply.py _mesh_from_images_output/room_shell_auto.ply --format obj

    # Convert point cloud to mesh (convex hull) then STL
    python utils/convert_ply.py _mesh_from_images_output/objects_points.ply --format stl

    # Convert Gaussian splat to point cloud mesh
    python utils/convert_ply.py _mesh_from_images_output/objects.ply --format obj

    # Batch convert all PLYs in a directory
    python utils/convert_ply.py _mesh_from_images_output/ --format stl

    # Custom output path
    python utils/convert_ply.py input.ply --format stl --output my_model.stl
"""

import argparse
import sys
from pathlib import Path


def detect_ply_type(ply_path: str) -> str:
    """Detect whether a PLY file is a mesh, point cloud, or Gaussian splat.

    Returns: "mesh", "point_cloud", or "gaussian_splat"
    """
    has_faces = False
    has_scale = False
    has_color = False
    n_vertices = 0
    n_faces = 0

    with open(ply_path, "r", errors="replace") as f:
        for line in f:
            line = line.strip()
            if line == "end_header":
                break
            if line.startswith("element vertex"):
                n_vertices = int(line.split()[-1])
            elif line.startswith("element face"):
                n_faces = int(line.split()[-1])
                has_faces = True
            elif "scale_0" in line or "rot_0" in line:
                has_scale = True
            elif "red" in line or "diffuse_red" in line:
                has_color = True

    if has_scale:
        return "gaussian_splat"
    elif has_faces and n_faces > 0:
        return "mesh"
    else:
        return "point_cloud"


def convert_ply(
    input_path: str,
    output_path: str,
    output_format: str = "stl",
    mesh_method: str = "hull",
) -> str:
    """Convert a PLY file to a CAD-compatible format.

    Args:
        input_path: Path to input PLY file.
        output_path: Path to output file.
        output_format: "stl", "obj", "glb", or "gltf".
        mesh_method: For point clouds -- "hull" (convex hull) or "poisson".

    Returns:
        Path to the output file.
    """
    import trimesh
    import numpy as np

    ply_type = detect_ply_type(input_path)
    print(f"  Input: {input_path}")
    print(f"  Type: {ply_type}")

    if ply_type == "mesh":
        # Direct load -- already a triangle mesh
        mesh = trimesh.load(input_path, force="mesh")
        print(f"  Loaded mesh: {len(mesh.vertices)} vertices, {len(mesh.faces)} faces")

    elif ply_type == "point_cloud":
        # Load as point cloud, convert to mesh
        cloud = trimesh.load(input_path)
        if hasattr(cloud, "vertices"):
            points = np.array(cloud.vertices)
        else:
            points = np.array(cloud)

        print(f"  Loaded point cloud: {len(points)} points")

        if mesh_method == "poisson" and len(points) > 100:
            try:
                import open3d as o3d
                pcd = o3d.geometry.PointCloud()
                pcd.points = o3d.utility.Vector3dVector(points)
                pcd.estimate_normals()
                mesh_o3d, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=8)
                mesh = trimesh.Trimesh(
                    vertices=np.asarray(mesh_o3d.vertices),
                    faces=np.asarray(mesh_o3d.triangles),
                )
                print(f"  Poisson reconstruction: {len(mesh.vertices)} vertices, {len(mesh.faces)} faces")
            except ImportError:
                print(f"  Open3D not available, falling back to convex hull")
                cloud_tm = trimesh.PointCloud(points)
                mesh = cloud_tm.convex_hull
                print(f"  Convex hull: {len(mesh.vertices)} vertices, {len(mesh.faces)} faces")
        else:
            cloud_tm = trimesh.PointCloud(points)
            mesh = cloud_tm.convex_hull
            print(f"  Convex hull: {len(mesh.vertices)} vertices, {len(mesh.faces)} faces")

    elif ply_type == "gaussian_splat":
        # Extract Gaussian centers as point cloud, then mesh
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        from classical_cv.utils.sharp_io import load_sharp_ply

        splat = load_sharp_ply(input_path)
        points = splat["xyz"]

        # Filter to high-opacity
        opacity = splat["opacity"]
        sigmoid_op = 1.0 / (1.0 + np.exp(-opacity.astype(np.float64)))
        high_op = sigmoid_op > 0.5
        points = points[high_op]

        # Subsample if too large
        if len(points) > 50000:
            idx = np.random.choice(len(points), 50000, replace=False)
            points = points[idx]

        print(f"  Extracted {len(points)} high-opacity Gaussian centers")

        cloud_tm = trimesh.PointCloud(points)
        mesh = cloud_tm.convex_hull
        print(f"  Convex hull: {len(mesh.vertices)} vertices, {len(mesh.faces)} faces")

    else:
        print(f"  Error: Unknown PLY type")
        return ""

    # Export
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    mesh.export(output_path)
    size_kb = Path(output_path).stat().st_size / 1024
    print(f"  Exported -> {output_path} ({size_kb:.0f} KB)")
    return output_path


def main():
    parser = argparse.ArgumentParser(
        description="Convert PLY files to CAD-compatible formats (STL, OBJ, GLB)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("input", type=str,
                        help="Input PLY file or directory of PLY files")
    parser.add_argument("--format", "-f", type=str, default="stl",
                        choices=["stl", "obj", "glb", "gltf"],
                        help="Output format (default: stl)")
    parser.add_argument("--output", "-o", type=str, default=None,
                        help="Output file path (default: same name with new extension)")
    parser.add_argument("--method", type=str, default="hull",
                        choices=["hull", "poisson"],
                        help="Mesh method for point clouds (default: hull)")

    args = parser.parse_args()

    input_path = Path(args.input)

    if input_path.is_dir():
        # Batch convert all PLY files
        ply_files = sorted(input_path.glob("*.ply"))
        if not ply_files:
            print(f"No PLY files found in {input_path}")
            sys.exit(1)

        print(f"Batch converting {len(ply_files)} PLY files to {args.format.upper()}...")
        for ply in ply_files:
            out = ply.with_suffix(f".{args.format}")
            convert_ply(str(ply), str(out), args.format, args.method)
            print()

    elif input_path.is_file():
        if args.output:
            out = args.output
        else:
            out = str(input_path.with_suffix(f".{args.format}"))

        convert_ply(str(input_path), out, args.format, args.method)

    else:
        print(f"Error: {args.input} not found")
        sys.exit(1)


if __name__ == "__main__":
    main()
