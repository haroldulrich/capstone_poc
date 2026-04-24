"""Photometric Stereo -- normals from multi-light images (Woodham's method)."""

import json
import numpy as np
from pathlib import Path

from .config import PhotometricStereoConfig
from .utils.image_io import load_image, to_grayscale
from .utils.mesh_export import save_mesh, normals_to_depth, depth_to_mesh
from .utils.visualization import plot_depth_map, plot_normal_map
from .result import ReconstructionResult


class PhotometricStereo:
    """Estimate surface normals and albedo from multiple images under different lighting."""

    def __init__(self, config: PhotometricStereoConfig = None):
        self.config = config or PhotometricStereoConfig()

    def _woodham(self, images: list, light_dirs: np.ndarray) -> tuple:
        """Woodham's least-squares photometric stereo.

        For each pixel: I = rho * (L @ n)
        Solve: n_scaled = (L^T L)^{-1} L^T I
        Then: rho = |n_scaled|, n = n_scaled / rho

        Args:
            images: List of HxW grayscale images (float64, 0-1).
            light_dirs: Kx3 array of light directions.

        Returns:
            (normals HxWx3, albedo HxW)
        """
        k = len(images)
        h, w = images[0].shape

        # Stack intensity images: KxN where N = h*w
        I = np.stack([img.ravel() for img in images], axis=0)  # (K, N)
        L = light_dirs  # (K, 3)

        # Least squares: n_scaled = (L^T L)^{-1} L^T I
        LtL_inv = np.linalg.pinv(L.T @ L)
        n_scaled = LtL_inv @ L.T @ I  # (3, N)

        # Albedo = magnitude
        albedo = np.linalg.norm(n_scaled, axis=0)  # (N,)
        albedo_safe = np.maximum(albedo, 1e-8)

        # Normals
        normals = n_scaled / albedo_safe[None, :]  # (3, N)
        normals = normals.T.reshape(h, w, 3)
        albedo = albedo.reshape(h, w)

        return normals, albedo

    def _woodham_robust(self, images: list, light_dirs: np.ndarray) -> tuple:
        """RANSAC-based robust photometric stereo.

        For each pixel, randomly sample 3 lights and solve, keeping
        the solution with most inliers.
        """
        k = len(images)
        h, w = images[0].shape
        n_pixels = h * w

        I = np.stack([img.ravel() for img in images], axis=0)  # (K, N)
        L = light_dirs  # (K, 3)

        best_normals = np.zeros((3, n_pixels))
        best_albedo = np.zeros(n_pixels)
        best_inliers = np.zeros(n_pixels, dtype=int)

        rng = np.random.default_rng(42)
        for _ in range(self.config.ransac_iterations):
            # Sample 3 lights
            idx = rng.choice(k, 3, replace=False)
            L_sub = L[idx]
            I_sub = I[idx]

            # Solve for normals
            try:
                n_scaled = np.linalg.solve(L_sub, I_sub)  # (3, N)
            except np.linalg.LinAlgError:
                continue

            alb = np.linalg.norm(n_scaled, axis=0)
            alb_safe = np.maximum(alb, 1e-8)
            n_hat = n_scaled / alb_safe[None, :]

            # Count inliers across all lights
            predicted = alb[None, :] * (L @ n_hat)  # (K, N)
            errors = np.abs(I - predicted)
            inlier_count = np.sum(errors < self.config.ransac_threshold, axis=0)

            # Update best
            better = inlier_count > best_inliers
            best_normals[:, better] = n_hat[:, better]
            best_albedo[better] = alb[better]
            best_inliers[better] = inlier_count[better]

        normals = best_normals.T.reshape(h, w, 3)
        albedo = best_albedo.reshape(h, w)
        return normals, albedo

    def run(self, input_dir: str, output_dir: str = None, visualize: bool = False) -> ReconstructionResult:
        """Run photometric stereo.

        Args:
            input_dir: Directory with photometric/ images and lights.json.
            output_dir: Override output directory.
            visualize: Save visualization plots.

        Returns:
            ReconstructionResult with mesh data.
        """
        output_dir = output_dir or self.config.output_dir
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        input_path = Path(input_dir)

        # Load light directions
        with open(input_path / "lights.json") as f:
            lights_data = json.load(f)
        light_dirs = np.array(lights_data["light_directions"], dtype=np.float64)

        # Load images
        photo_dir = input_path / "photometric"
        img_paths = sorted(photo_dir.glob("*.png"))
        images = []
        for p in img_paths:
            img = load_image(str(p))
            gray = to_grayscale(img).astype(np.float64) / 255.0
            images.append(gray)

        print(f"Photometric Stereo: {len(images)} lights")

        # Estimate normals
        if self.config.robust and len(images) > 3:
            print("  Using RANSAC robust estimation...")
            normals, albedo = self._woodham_robust(images, light_dirs)
        else:
            print("  Using least-squares estimation...")
            normals, albedo = self._woodham(images, light_dirs)

        # Ensure normals point towards camera (nz > 0)
        normals[:, :, 2] = np.abs(normals[:, :, 2])

        print(f"  Albedo range: [{albedo.min():.3f}, {albedo.max():.3f}]")

        # Integrate normals to depth
        depth = normals_to_depth(normals)

        # Mask: only where we have valid data (non-zero albedo)
        mask = albedo > 0.01
        depth[~mask] = 0

        if visualize:
            plot_normal_map(normals, save_path=str(Path(output_dir) / "ps_normals.png"))
            plot_depth_map(depth, save_path=str(Path(output_dir) / "ps_depth.png"))

        # Save albedo
        albedo_out = (albedo / max(albedo.max(), 1e-8) * 255).astype(np.uint8)
        import cv2
        cv2.imwrite(str(Path(output_dir) / "ps_albedo.png"), albedo_out)

        # Convert to mesh
        vertices, faces = depth_to_mesh(depth, step=2)
        out_path = str(Path(output_dir) / "photometric_stereo.ply")
        save_mesh(vertices, faces, out_path)
        return ReconstructionResult(
            method="photometric_stereo",
            vertices=vertices,
            faces=faces,
            mesh_path=out_path,
        )
