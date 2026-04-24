"""Shape from Shading -- single-image depth from intensity (Horn's method)."""

import numpy as np
from pathlib import Path

from .config import ShapeFromShadingConfig
from .utils.image_io import load_image, to_grayscale
from .utils.mesh_export import save_mesh, normals_to_depth, depth_to_mesh
from .utils.visualization import plot_depth_map, plot_normal_map
from .result import ReconstructionResult


class ShapeFromShading:
    """Estimate surface normals and depth from a single shaded image."""

    def __init__(self, config: ShapeFromShadingConfig = None):
        self.config = config or ShapeFromShadingConfig()

    def _estimate_light_direction(self, image: np.ndarray) -> np.ndarray:
        """Estimate light direction from image intensity gradients.

        Simple estimation: assumes Lambertian surface and uses
        the brightest region direction as a proxy.
        """
        h, w = image.shape
        img = image.astype(np.float64) / 255.0

        # Use center of mass of bright pixels
        threshold = np.percentile(img, 90)
        bright = img > threshold
        yy, xx = np.where(bright)
        if len(xx) == 0:
            return np.array([0.0, 0.0, 1.0])

        cx, cy = np.mean(xx), np.mean(yy)
        # Normalize to [-1, 1]
        lx = (cx - w / 2) / (w / 2)
        ly = (cy - h / 2) / (h / 2)
        lz = np.sqrt(max(0, 1 - lx ** 2 - ly ** 2))
        light = np.array([lx, ly, lz])
        return light / np.linalg.norm(light)

    def _horn_method(self, image: np.ndarray, light_dir: np.ndarray,
                     num_iterations: int) -> np.ndarray:
        """Horn's iterative method for shape from shading.

        Estimates surface gradients (p, q) iteratively from the image
        irradiance equation: I = (l . n) for Lambertian surfaces.

        Returns HxWx3 normal map.
        """
        h, w = image.shape
        I = image.astype(np.float64) / 255.0 * self.config.albedo
        lx, ly, lz = light_dir

        # Initialize surface gradients
        p = np.zeros((h, w), dtype=np.float64)  # dz/dx
        q = np.zeros((h, w), dtype=np.float64)  # dz/dy

        # Iterative update
        lam = 1.0  # regularization weight
        for it in range(num_iterations):
            # Average of neighbors (Laplacian smoothing)
            p_avg = np.zeros_like(p)
            q_avg = np.zeros_like(q)
            count = np.zeros_like(p)

            p_avg[:-1, :] += p[1:, :]
            count[:-1, :] += 1
            p_avg[1:, :] += p[:-1, :]
            count[1:, :] += 1
            p_avg[:, :-1] += p[:, 1:]
            count[:, :-1] += 1
            p_avg[:, 1:] += p[:, :-1]
            count[:, 1:] += 1
            p_avg /= np.maximum(count, 1)

            count[:] = 0
            q_avg[:-1, :] += q[1:, :]
            count[:-1, :] += 1
            q_avg[1:, :] += q[:-1, :]
            count[1:, :] += 1
            q_avg[:, :-1] += q[:, 1:]
            count[:, :-1] += 1
            q_avg[:, 1:] += q[:, :-1]
            count[:, 1:] += 1
            q_avg /= np.maximum(count, 1)

            # Reflectance: R(p,q) = (lx*p + ly*q + lz) / sqrt(1+p^2+q^2) / sqrt(lx^2+ly^2+lz^2)
            denom_s = np.sqrt(1.0 + p_avg ** 2 + q_avg ** 2)
            R = (lx * p_avg + ly * q_avg + lz) / denom_s

            # Error
            E = I - R

            # Gradient of R w.r.t. p and q
            dR_dp = (lx * denom_s - p_avg * (lx * p_avg + ly * q_avg + lz) / denom_s) / denom_s ** 2
            dR_dq = (ly * denom_s - q_avg * (lx * p_avg + ly * q_avg + lz) / denom_s) / denom_s ** 2

            # Update
            update_denom = lam + dR_dp ** 2 + dR_dq ** 2
            p = p_avg + dR_dp * E / update_denom
            q = q_avg + dR_dq * E / update_denom

        # Convert gradients to normals: n = (-p, -q, 1) / |(-p, -q, 1)|
        normals = np.stack([-p, -q, np.ones_like(p)], axis=2)
        norms = np.linalg.norm(normals, axis=2, keepdims=True)
        normals = normals / np.maximum(norms, 1e-8)
        return normals

    def run(self, input_path: str, output_dir: str = None, visualize: bool = False) -> ReconstructionResult:
        """Run shape from shading on a single image.

        Args:
            input_path: Path to input image.
            output_dir: Override output directory.
            visualize: Save visualization plots.

        Returns:
            ReconstructionResult with mesh data.
        """
        output_dir = output_dir or self.config.output_dir
        Path(output_dir).mkdir(parents=True, exist_ok=True)

        # Load image
        image = load_image(input_path)
        gray = to_grayscale(image)

        # Light direction
        if self.config.light_direction is not None:
            light = np.array(self.config.light_direction, dtype=np.float64)
            light = light / np.linalg.norm(light)
        else:
            light = self._estimate_light_direction(gray)
        print(f"Shape from Shading: light direction = {light}")

        # Estimate normals
        print(f"  Running Horn's method ({self.config.num_iterations} iterations)...")
        normals = self._horn_method(gray, light, self.config.num_iterations)

        # Integrate normals to depth
        depth = normals_to_depth(normals)
        print(f"  Depth range: [{depth.min():.3f}, {depth.max():.3f}]")

        # Save visualizations
        if visualize:
            plot_normal_map(normals, save_path=str(Path(output_dir) / "sfs_normals.png"))
            plot_depth_map(depth, save_path=str(Path(output_dir) / "sfs_depth.png"))

        # Convert to mesh
        vertices, faces = depth_to_mesh(depth, step=2)
        out_path = str(Path(output_dir) / "sfs_mesh.ply")
        save_mesh(vertices, faces, out_path)
        return ReconstructionResult(
            method="sfs",
            vertices=vertices,
            faces=faces,
            mesh_path=out_path,
        )
