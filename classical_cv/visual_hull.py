"""Visual Hull reconstruction via voxel carving from silhouettes."""

import json
import numpy as np
from pathlib import Path

from .config import VisualHullConfig
from .utils.image_io import load_image, extract_silhouette
from .utils.camera import CameraIntrinsics, CameraPose
from .utils.voxel_grid import VoxelGrid
from .utils.mesh_export import save_mesh
from .result import ReconstructionResult


class VisualHull:
    """Reconstruct a 3D mesh by intersecting silhouette visual cones."""

    def __init__(self, config: VisualHullConfig = None):
        self.config = config or VisualHullConfig()

    def run(self, input_dir: str, output_dir: str = None) -> ReconstructionResult:
        """Run visual hull reconstruction.

        Args:
            input_dir: Directory with images/ or silhouettes/ and cameras.json.
            output_dir: Override output directory.

        Returns:
            ReconstructionResult with mesh data.
        """
        output_dir = output_dir or self.config.output_dir
        input_path = Path(input_dir)

        # Load cameras
        with open(input_path / "cameras.json") as f:
            cam_data = json.load(f)
        intrinsics = CameraIntrinsics.from_dict(cam_data["intrinsics"])
        poses = [CameraPose.from_dict(p) for p in cam_data["poses"]]
        K = intrinsics.K

        # Load silhouettes
        sil_dir = input_path / "silhouettes"
        if sil_dir.exists():
            sil_paths = sorted(sil_dir.glob("*.png"))
            silhouettes = [load_image(str(p), color=False) for p in sil_paths]
        else:
            # Extract from images
            img_dir = input_path / "images"
            img_paths = sorted(img_dir.glob("*.png"))
            silhouettes = []
            for p in img_paths:
                img = load_image(str(p))
                silhouettes.append(extract_silhouette(img, self.config.silhouette_threshold))

        print(f"Visual Hull: {len(silhouettes)} views, resolution {self.config.voxel_resolution}^3")

        # Initialize voxel grid
        grid = VoxelGrid(
            resolution=self.config.voxel_resolution,
            bounds=self.config.volume_bounds,
        )

        # Carve each view
        for i, (sil, pose) in enumerate(zip(silhouettes, poses)):
            before = grid.grid.sum()
            grid.carve_by_silhouette(sil, K, pose.R, pose.t)
            after = grid.grid.sum()
            print(f"  View {i}: {before} -> {after} voxels ({before - after} carved)")

        print(f"  Remaining voxels: {grid.grid.sum()}")

        # Extract mesh
        vertices, faces = grid.to_mesh()
        if len(vertices) == 0:
            raise RuntimeError("No surface extracted. Try adjusting volume bounds or resolution.")

        # Save
        out_path = str(Path(output_dir) / "visual_hull.ply")
        save_mesh(vertices, faces, out_path)
        return ReconstructionResult(
            method="visual_hull",
            vertices=vertices,
            faces=faces,
            mesh_path=out_path,
        )
