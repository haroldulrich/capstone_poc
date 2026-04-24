"""Plane-based room reconstruction from SfM output.

Detects room structure (walls, floor, ceiling) by finding vanishing points,
establishing a Manhattan frame, fitting axis-aligned planes to sparse 3D
points, and building a clean room mesh from plane intersections.
"""

import json
import numpy as np
from pathlib import Path
from typing import Dict, Optional

from .config import PlaneReconConfig
from .utils.camera import CameraIntrinsics, CameraPose
from .utils.image_io import load_image, to_grayscale
try:
    from .utils.mesh_export import save_mesh, save_point_cloud
except Exception:
    save_mesh = None
    save_point_cloud = None
from .utils.planes.line_detection import detect_lines
from .utils.planes.vanishing_points import detect_vanishing_points, estimate_manhattan_frame
from .utils.planes.plane_fitting import (
    fit_manhattan_planes, identify_vertical_axis, ground_to_floor,
)
from .utils.planes.plane_meshing import planes_to_room_mesh, texture_mesh_from_images
from .result import ReconstructionResult


class PlaneReconstruction:
    """Room reconstruction via plane detection from SfM sparse data."""

    def __init__(self, config: PlaneReconConfig = None):
        self.config = config or PlaneReconConfig()

    def run(
        self,
        input_dir: str,
        output_dir: str = None,
        cameras: Dict[int, CameraPose] = None,
        visualize: bool = False,
    ) -> ReconstructionResult:
        """Run plane-based room reconstruction.

        Args:
            input_dir: Directory with images (and optionally sfm_cameras.json).
            output_dir: Override output directory.
            cameras: Pre-computed camera poses. If None, loads from SfM output.
            visualize: Save intermediate visualizations.

        Returns:
            ReconstructionResult with room mesh.
        """
        output_dir = output_dir or self.config.output_dir
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        input_path = Path(input_dir)

        # --- 1. Load images + SfM cameras ---
        intrinsics, poses, sfm_points = self._load_sfm_data(
            input_path, cameras
        )
        K = intrinsics.K

        # Load images
        images, img_paths = self._load_images(input_path)
        print(f"PlaneRecon: {len(images)} images, {len(poses)} cameras, "
              f"{len(sfm_points)} sparse points")

        # --- 2. Detect lines in each image ---
        print("Phase 1a: Detecting lines...")
        lines_per_image = {}
        for img_id in sorted(poses.keys()):
            if img_id >= len(images):
                continue
            gray = to_grayscale(images[img_id])
            lines = detect_lines(gray, self.config.min_line_length_ratio)
            if len(lines) >= 4:
                lines_per_image[img_id] = lines
                print(f"  Image {img_id}: {len(lines)} lines")
            else:
                print(f"  Image {img_id}: {len(lines)} lines (skipped, need >= 4)")

        if len(lines_per_image) < self.config.min_vp_images:
            print(f"  Warning: only {len(lines_per_image)} images with enough lines "
                  f"(need {self.config.min_vp_images}). Relaxing threshold...")

        # --- 3. Detect vanishing points per image ---
        print("Phase 1b: Detecting vanishing points...")
        vps_per_image = {}
        for img_id, lines in lines_per_image.items():
            try:
                vps, labels = detect_vanishing_points(
                    lines, K,
                    n_ransac=self.config.vp_ransac_iterations,
                    inlier_threshold=self.config.vp_inlier_threshold,
                )
                vps_per_image[img_id] = vps
                n_assigned = np.sum(labels >= 0)
                print(f"  Image {img_id}: 3 VPs, {n_assigned}/{len(labels)} lines assigned")
            except ValueError as e:
                print(f"  Image {img_id}: VP detection failed ({e})")

        # --- 4. Estimate global Manhattan frame ---
        print("Phase 1c: Estimating Manhattan frame...")
        if vps_per_image:
            R_manhattan = estimate_manhattan_frame(vps_per_image, poses, K)
        else:
            print("  No VPs detected, using identity Manhattan frame")
            R_manhattan = np.eye(3)

        print(f"  Manhattan axes (world):")
        for i in range(3):
            print(f"    Axis {i}: [{R_manhattan[0,i]:.3f}, {R_manhattan[1,i]:.3f}, {R_manhattan[2,i]:.3f}]")

        # --- 5. Fit planes to SfM sparse points ---
        print("Phase 2: Fitting planes...")
        planes = fit_manhattan_planes(
            sfm_points,
            R_manhattan,
            distance_threshold=self.config.plane_distance_threshold,
            min_inliers=self.config.min_plane_inliers,
            max_planes=self.config.max_planes,
            vertical_max_planes=self.config.vertical_max_planes,
        )

        # --- 5b. Ground to floor plane ---
        vertical_axis = identify_vertical_axis(R_manhattan)
        planes, R_manhattan, floor_offset = ground_to_floor(
            planes, R_manhattan, vertical_axis
        )

        print(f"  Found {len(planes)} planes (vertical axis={vertical_axis}, "
              f"floor grounded to offset=0):")
        for i, p in enumerate(planes):
            label = ""
            if p.manhattan_axis == vertical_axis:
                label = " [FLOOR]" if abs(p.offset) < 1e-6 else " [CEILING]"
            print(f"    Plane {i}: axis={p.manhattan_axis}, "
                  f"offset={p.offset:.3f}, "
                  f"inliers={p.inlier_count}, "
                  f"confidence={p.confidence:.2f}{label}")

        if len(planes) < 4:
            raise RuntimeError(
                f"Only {len(planes)} planes found (need >= 4 for a room). "
                f"Try adjusting plane_distance_threshold or min_plane_inliers."
            )

        # --- 6. Build room mesh ---
        print("Phase 3: Building room mesh...")
        camera_centers = np.array([
            poses[pid].camera_center.ravel() for pid in sorted(poses.keys())
        ])

        room_dims = (
            self.config.room_width,
            self.config.room_depth,
            self.config.room_height,
        )
        # Only pass room_dims if any override is set
        has_dim_override = any(d is not None for d in room_dims)

        vertices, faces, vertex_colors, room_cube = planes_to_room_mesh(
            planes, R_manhattan, camera_centers,
            vertical_axis=vertical_axis,
            floor_extend=self.config.floor_extend,
            room_dims=room_dims if has_dim_override else None,
        )
        print(f"  Mesh: {len(vertices)} vertices, {len(faces)} faces")
        print(f"  {room_cube.summary()}")

        # --- 7. Optional texture from images ---
        if self.config.texture_from_images and images and poses:
            print("Phase 3b: Texturing mesh from images...")
            tex_colors = texture_mesh_from_images(
                vertices, faces, images, poses, K
            )
            # Preserve floor alpha from base colors, apply texture RGB
            for vi in range(len(vertices)):
                if tex_colors[vi, :3].sum() != 128 * 3:  # was actually textured
                    vertex_colors[vi, :3] = tex_colors[vi, :3]

        # --- 8. Save outputs ---
        mesh_path = str(Path(output_dir) / "plane_recon_mesh.ply")
        self._save_ply_mesh(mesh_path, vertices, faces, vertex_colors)

        auxiliary_paths = {}

        # Save sparse points for reference
        pts_path = str(Path(output_dir) / "sfm_points_ref.ply")
        self._save_ply_cloud(pts_path, sfm_points)
        auxiliary_paths["sfm_points"] = pts_path

        # Save plane info as JSON
        planes_json = str(Path(output_dir) / "planes.json")
        self._save_planes_json(planes, R_manhattan, planes_json,
                               vertical_axis=vertical_axis,
                               floor_offset=floor_offset,
                               room_cube=room_cube)
        auxiliary_paths["planes"] = planes_json

        print(f"\nPlaneRecon complete. Output -> {output_dir}/")

        return ReconstructionResult(
            method="plane_recon",
            vertices=vertices,
            faces=faces,
            vertex_colors=vertex_colors,
            point_cloud=sfm_points,
            cameras=poses,
            mesh_path=mesh_path,
            auxiliary_paths=auxiliary_paths,
        )

    def _load_sfm_data(
        self, input_path: Path, cameras: Optional[Dict[int, CameraPose]]
    ):
        """Load SfM cameras and sparse points."""
        intrinsics = None
        poses = {}
        sfm_points = np.zeros((0, 3))

        # Try multiple locations for SfM data
        sfm_cam_candidates = [
            input_path / "sfm_cameras.json",
            input_path / "cameras.json",
            Path("_assembly_outputs/sfm/sfm_cameras.json"),
        ]
        sfm_pts_candidates = [
            input_path / "sfm_points.ply",
            Path("_assembly_outputs/sfm/sfm_points.ply"),
            Path("_classical_cv_outputs/sfm/sfm_points.ply"),
        ]

        if cameras is not None:
            poses = cameras

        # Load camera intrinsics and poses
        for cam_file in sfm_cam_candidates:
            if cam_file.exists() and not poses:
                with open(cam_file) as f:
                    cam_data = json.load(f)
                intrinsics = CameraIntrinsics.from_dict(cam_data["intrinsics"])
                poses = {int(k): CameraPose.from_dict(v)
                         for k, v in cam_data["poses"].items()}
                print(f"  Loaded cameras from {cam_file}")
                break

        if not poses:
            raise RuntimeError(
                "No camera poses found. Run SfM first or provide --sfm-dir."
            )

        # Load sparse 3D points
        for pts_file in sfm_pts_candidates:
            if pts_file.exists():
                sfm_points = self._load_ply_points(pts_file)
                print(f"  Loaded {len(sfm_points)} sparse points from {pts_file}")
                break

        if len(sfm_points) == 0:
            print("  Warning: no sparse points found. Plane fitting may fail.")

        # Default intrinsics if not loaded
        if intrinsics is None:
            intrinsics = CameraIntrinsics.default_for_image(1920, 1080)

        return intrinsics, poses, sfm_points

    def _load_images(self, input_path: Path):
        """Load images from input directory."""
        img_dir = input_path / "images"
        if img_dir.exists():
            img_paths = sorted(img_dir.glob("*.png"))
            if not img_paths:
                img_paths = sorted(img_dir.glob("*.jpg"))
            if not img_paths:
                img_paths = sorted(img_dir.glob("*.jpeg"))
        else:
            img_paths = (sorted(input_path.glob("*.png")) +
                         sorted(input_path.glob("*.jpg")) +
                         sorted(input_path.glob("*.jpeg")))

        images = []
        for p in img_paths:
            try:
                images.append(load_image(str(p)))
            except Exception as e:
                print(f"  Warning: failed to load {p}: {e}")

        return images, img_paths

    @staticmethod
    def _save_ply_mesh(path: str, vertices: np.ndarray, faces: np.ndarray,
                       vertex_colors: Optional[np.ndarray] = None):
        """Save mesh as ASCII PLY with optional RGBA vertex colors."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        has_color = vertex_colors is not None
        has_alpha = has_color and vertex_colors.shape[1] >= 4
        with open(path, "w") as f:
            f.write("ply\nformat ascii 1.0\n")
            f.write(f"element vertex {len(vertices)}\n")
            f.write("property float x\nproperty float y\nproperty float z\n")
            if has_color:
                f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
                if has_alpha:
                    f.write("property uchar alpha\n")
            f.write(f"element face {len(faces)}\n")
            f.write("property list uchar int vertex_indices\n")
            f.write("end_header\n")
            for i, v in enumerate(vertices):
                line = f"{v[0]:.6f} {v[1]:.6f} {v[2]:.6f}"
                if has_color:
                    c = vertex_colors[i]
                    line += f" {int(c[0])} {int(c[1])} {int(c[2])}"
                    if has_alpha:
                        line += f" {int(c[3])}"
                f.write(line + "\n")
            for face in faces:
                f.write(f"3 {face[0]} {face[1]} {face[2]}\n")
        print(f"Saved mesh ({len(vertices)} verts, {len(faces)} faces) -> {path}")

    @staticmethod
    def _save_ply_cloud(path: str, points: np.ndarray):
        """Save point cloud as ASCII PLY (no trimesh dependency)."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            f.write("ply\nformat ascii 1.0\n")
            f.write(f"element vertex {len(points)}\n")
            f.write("property float x\nproperty float y\nproperty float z\n")
            f.write("end_header\n")
            for v in points:
                f.write(f"{v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        print(f"Saved point cloud ({len(points)} pts) -> {path}")

    @staticmethod
    def _load_ply_points(path: Path) -> np.ndarray:
        """Load xyz points from a binary or ASCII PLY file."""
        import struct

        with open(path, "rb") as f:
            # Parse header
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
                # Each vertex: 3 floats (x, y, z) = 12 bytes
                data = f.read(n_verts * 12)
                pts = np.frombuffer(data, dtype=np.float32).reshape(n_verts, 3)
                return pts.astype(np.float64)
            else:
                pts = []
                for _ in range(n_verts):
                    vals = f.readline().decode().split()
                    pts.append([float(vals[0]), float(vals[1]), float(vals[2])])
                return np.array(pts, dtype=np.float64)

    def _save_planes_json(self, planes, R_manhattan, path,
                          vertical_axis=None, floor_offset=None,
                          room_cube=None):
        """Save detected planes, Manhattan frame, and room cube to JSON."""
        data = {
            "manhattan_frame": R_manhattan.tolist(),
            "vertical_axis": vertical_axis,
            "floor_offset_world": float(floor_offset) if floor_offset is not None else None,
            "room_cube": room_cube.to_dict() if room_cube is not None else None,
            "planes": [
                {
                    "normal": p.normal.tolist(),
                    "offset": float(p.offset),
                    "manhattan_axis": p.manhattan_axis,
                    "inlier_count": int(p.inlier_count),
                    "confidence": float(p.confidence),
                    "role": (
                        "floor" if p.manhattan_axis == vertical_axis and abs(p.offset) < 1e-6
                        else "ceiling" if p.manhattan_axis == vertical_axis
                        else "wall"
                    ) if vertical_axis is not None else None,
                }
                for p in planes
            ],
        }
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
