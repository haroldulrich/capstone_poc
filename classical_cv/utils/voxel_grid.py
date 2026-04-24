"""Voxel grid with silhouette/consistency carving and marching cubes meshing."""

import numpy as np
from typing import Optional, Tuple


class VoxelGrid:
    """A 3D binary voxel grid for volume carving methods."""

    def __init__(self, resolution: int = 128,
                 bounds: Tuple[float, float, float, float, float, float] = (-1, -1, -1, 1, 1, 1)):
        """
        Args:
            resolution: Number of voxels along each axis.
            bounds: (xmin, ymin, zmin, xmax, ymax, zmax) world-space bounds.
        """
        self.resolution = resolution
        self.bounds = bounds
        xmin, ymin, zmin, xmax, ymax, zmax = bounds
        self.voxel_size = np.array([
            (xmax - xmin) / resolution,
            (ymax - ymin) / resolution,
            (zmax - zmin) / resolution,
        ])
        # True = occupied
        self.grid = np.ones((resolution, resolution, resolution), dtype=bool)

    def voxel_centers(self) -> np.ndarray:
        """Return Nx3 array of voxel center coordinates in world space."""
        xmin, ymin, zmin, xmax, ymax, zmax = self.bounds
        r = self.resolution
        x = np.linspace(xmin + self.voxel_size[0] / 2, xmax - self.voxel_size[0] / 2, r)
        y = np.linspace(ymin + self.voxel_size[1] / 2, ymax - self.voxel_size[1] / 2, r)
        z = np.linspace(zmin + self.voxel_size[2] / 2, zmax - self.voxel_size[2] / 2, r)
        xx, yy, zz = np.meshgrid(x, y, z, indexing="ij")
        return np.stack([xx.ravel(), yy.ravel(), zz.ravel()], axis=1)

    def world_to_voxel(self, points: np.ndarray) -> np.ndarray:
        """Convert Nx3 world coords to voxel indices (float)."""
        xmin, ymin, zmin = self.bounds[:3]
        origin = np.array([xmin, ymin, zmin])
        return (points - origin) / self.voxel_size

    def carve_by_silhouette(self, silhouette: np.ndarray, K: np.ndarray,
                            R: np.ndarray, t: np.ndarray):
        """Carve voxels that project outside the silhouette in a given view.

        Args:
            silhouette: HxW binary mask (255 = foreground).
            K: 3x3 intrinsic matrix.
            R: 3x3 rotation matrix (world-to-camera).
            t: 3x1 translation vector.
        """
        centers = self.voxel_centers()
        occupied = self.grid.ravel()
        active = centers[occupied]

        if len(active) == 0:
            return

        # Project to image
        P = K @ np.hstack([R, t.reshape(3, 1)])
        pts_h = np.hstack([active, np.ones((len(active), 1))])
        proj = (P @ pts_h.T).T
        z = proj[:, 2]
        u = (proj[:, 0] / z).astype(int)
        v = (proj[:, 1] / z).astype(int)

        h, w = silhouette.shape[:2]
        # Voxels to carve: behind camera or outside image or outside silhouette
        remove = (z <= 0)
        remove |= (u < 0) | (u >= w) | (v < 0) | (v >= h)
        in_bounds = ~remove
        sil_vals = np.zeros(len(active), dtype=bool)
        sil_vals[in_bounds] = silhouette[v[in_bounds], u[in_bounds]] > 128

        remove |= ~sil_vals

        # Apply carving
        occ_indices = np.where(occupied)[0]
        flat_grid = self.grid.ravel()
        flat_grid[occ_indices[remove]] = False
        self.grid = flat_grid.reshape(self.grid.shape)

    def carve_by_consistency(self, images: list, Ks: list, Rs: list, ts: list,
                             threshold: float = 25.0):
        """Carve voxels whose projected color is inconsistent across views.

        Removes voxels where color standard deviation exceeds threshold.
        """
        centers = self.voxel_centers()
        occupied = self.grid.ravel()
        active = centers[occupied]

        if len(active) == 0:
            return

        n_views = len(images)
        colors = np.full((len(active), n_views, 3), np.nan)

        for vi in range(n_views):
            img = images[vi]
            K, R, t = Ks[vi], Rs[vi], ts[vi].reshape(3, 1)
            P = K @ np.hstack([R, t])
            pts_h = np.hstack([active, np.ones((len(active), 1))])
            proj = (P @ pts_h.T).T
            z = proj[:, 2]
            u = (proj[:, 0] / z).astype(int)
            v = (proj[:, 1] / z).astype(int)
            h, w = img.shape[:2]
            valid = (z > 0) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
            colors[valid, vi] = img[v[valid], u[valid]]

        # Compute per-voxel color std across views (mean of channel stds)
        with np.errstate(all="ignore"):
            stds = np.nanstd(colors, axis=1)  # (N, 3)
            mean_std = np.nanmean(stds, axis=1)  # (N,)

        # Count valid views per voxel
        valid_views = np.sum(~np.isnan(colors[:, :, 0]), axis=1)

        remove = (mean_std > threshold) | (valid_views < 2)

        occ_indices = np.where(occupied)[0]
        flat_grid = self.grid.ravel()
        flat_grid[occ_indices[remove]] = False
        self.grid = flat_grid.reshape(self.grid.shape)

    def to_mesh(self) -> Tuple[np.ndarray, np.ndarray]:
        """Extract surface mesh using marching cubes.

        Returns:
            (vertices, faces) arrays.
        """
        from skimage.measure import marching_cubes
        volume = self.grid.astype(np.float32)
        if volume.sum() == 0:
            return np.zeros((0, 3)), np.zeros((0, 3), dtype=int)
        verts, faces, _, _ = marching_cubes(volume, level=0.5)
        # Scale to world coordinates
        xmin, ymin, zmin = self.bounds[:3]
        verts = verts * self.voxel_size + np.array([xmin, ymin, zmin])
        return verts, faces

    def to_point_cloud(self) -> np.ndarray:
        """Return Nx3 centers of occupied voxels."""
        centers = self.voxel_centers()
        return centers[self.grid.ravel()]
