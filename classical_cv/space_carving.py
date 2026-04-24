"""Space Carving via photo-consistency voxel carving."""

import json
import numpy as np
from pathlib import Path

from .config import SpaceCarvingConfig
from .utils.image_io import load_image, load_images
from .utils.camera import CameraIntrinsics, CameraPose
from .utils.voxel_grid import VoxelGrid
from .utils.mesh_export import save_mesh
from .result import ReconstructionResult


class SpaceCarving:
    """Reconstruct a 3D mesh by carving photo-inconsistent voxels."""

    def __init__(self, config: SpaceCarvingConfig = None):
        self.config = config or SpaceCarvingConfig()

    def run(self, input_dir: str, output_dir: str = None) -> ReconstructionResult:
        """Run space carving reconstruction.

        Args:
            input_dir: Directory with images/ and cameras.json.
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

        # Load images
        img_dir = input_path / "images"
        img_paths = sorted(img_dir.glob("*.png"))
        images = [load_image(str(p)) for p in img_paths]

        Ks = [K] * len(poses)
        Rs = [p.R for p in poses]
        ts = [p.t for p in poses]

        print(f"Space Carving: {len(images)} views, resolution {self.config.voxel_resolution}^3")

        # Initialize voxel grid
        grid = VoxelGrid(
            resolution=self.config.voxel_resolution,
            bounds=self.config.volume_bounds,
        )

        # Multi-pass carving
        for pass_num in range(self.config.num_passes):
            before = grid.grid.sum()
            grid.carve_by_consistency(
                images, Ks, Rs, ts,
                threshold=self.config.consistency_threshold,
            )
            after = grid.grid.sum()
            print(f"  Pass {pass_num + 1}: {before} -> {after} voxels ({before - after} carved)")
            if before == after:
                print("  Converged.")
                break

        print(f"  Remaining voxels: {grid.grid.sum()}")

        # Extract mesh
        vertices, faces = grid.to_mesh()
        if len(vertices) == 0:
            raise RuntimeError("No surface extracted. Try adjusting threshold or bounds.")

        out_path = str(Path(output_dir) / "space_carving.ply")
        save_mesh(vertices, faces, out_path)
        return ReconstructionResult(
            method="space_carving",
            vertices=vertices,
            faces=faces,
            mesh_path=out_path,
        )
