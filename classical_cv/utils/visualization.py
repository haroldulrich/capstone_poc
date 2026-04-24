"""Visualization utilities for point clouds, cameras, depth maps, and normal maps."""

import numpy as np
from pathlib import Path
from typing import Optional, List


def plot_point_cloud(points: np.ndarray, colors: Optional[np.ndarray] = None,
                     title: str = "Point Cloud", save_path: Optional[str] = None):
    """Plot a 3D point cloud with matplotlib."""
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")

    # Subsample if too many points
    n = len(points)
    if n > 50000:
        idx = np.random.choice(n, 50000, replace=False)
        points = points[idx]
        if colors is not None:
            colors = colors[idx]

    c = colors / 255.0 if colors is not None else "steelblue"
    ax.scatter(points[:, 0], points[:, 1], points[:, 2], c=c, s=0.5, alpha=0.6)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_title(title)

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved plot -> {save_path}")
    else:
        plt.show()
    plt.close()


def plot_cameras(cameras, K: np.ndarray = None, points: Optional[np.ndarray] = None,
                 title: str = "Cameras", save_path: Optional[str] = None):
    """Plot camera positions and orientations in 3D."""
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")

    centers = []
    for cam in cameras:
        c = cam.camera_center.ravel()
        centers.append(c)
        # Draw camera forward direction
        fwd = cam.R[2, :]  # camera z-axis in world
        ax.quiver(c[0], c[1], c[2], fwd[0], fwd[1], fwd[2],
                  length=0.3, color="red", arrow_length_ratio=0.3)

    centers = np.array(centers)
    ax.scatter(centers[:, 0], centers[:, 1], centers[:, 2], c="blue", s=50, label="cameras")

    if points is not None:
        n = min(len(points), 10000)
        idx = np.random.choice(len(points), n, replace=False) if len(points) > n else np.arange(len(points))
        ax.scatter(points[idx, 0], points[idx, 1], points[idx, 2],
                   c="gray", s=0.3, alpha=0.3, label="points")

    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_title(title)
    ax.legend()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved plot -> {save_path}")
    else:
        plt.show()
    plt.close()


def plot_depth_map(depth: np.ndarray, title: str = "Depth Map",
                   save_path: Optional[str] = None):
    """Plot a depth map as a 2D image."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 6))
    valid = depth[np.isfinite(depth) & (depth > 0)]
    if len(valid) > 0:
        vmin, vmax = np.percentile(valid, [2, 98])
    else:
        vmin, vmax = 0, 1
    im = ax.imshow(depth, cmap="viridis", vmin=vmin, vmax=vmax)
    ax.set_title(title)
    plt.colorbar(im, ax=ax, label="Depth")

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved plot -> {save_path}")
    else:
        plt.show()
    plt.close()


def plot_normal_map(normals: np.ndarray, title: str = "Normal Map",
                    save_path: Optional[str] = None):
    """Plot a normal map (normals mapped to RGB)."""
    import matplotlib.pyplot as plt

    # Map normals from [-1,1] to [0,1] for display
    display = (normals + 1.0) / 2.0
    display = np.clip(display, 0, 1)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.imshow(display)
    ax.set_title(title)
    ax.axis("off")

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved plot -> {save_path}")
    else:
        plt.show()
    plt.close()
