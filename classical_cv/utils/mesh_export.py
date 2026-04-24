"""Mesh and point cloud export utilities."""

import numpy as np
from pathlib import Path
from typing import Optional, Tuple


def save_mesh(vertices: np.ndarray, faces: np.ndarray, path: str,
              vertex_colors: Optional[np.ndarray] = None) -> str:
    """Save a triangle mesh to OBJ or PLY format (determined by extension).

    Args:
        vertices: Nx3 float array
        faces: Mx3 int array (0-indexed)
        path: Output file path (.obj or .ply)
        vertex_colors: Optional Nx3 uint8 colors

    Returns:
        Absolute path to saved file.
    """
    import trimesh
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces)
    if vertex_colors is not None:
        colors = np.zeros((len(vertices), 4), dtype=np.uint8)
        colors[:, :3] = vertex_colors[:, :3]
        colors[:, 3] = 255
        mesh.visual.vertex_colors = colors
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    mesh.export(path)
    print(f"Saved mesh ({len(vertices)} verts, {len(faces)} faces) -> {path}")
    return str(Path(path).resolve())


def save_point_cloud(points: np.ndarray, path: str,
                     colors: Optional[np.ndarray] = None) -> str:
    """Save a point cloud to PLY format."""
    import trimesh
    pc = trimesh.PointCloud(points)
    if colors is not None:
        c = np.zeros((len(points), 4), dtype=np.uint8)
        c[:, :3] = colors[:, :3]
        c[:, 3] = 255
        pc.colors = c
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    pc.export(path)
    print(f"Saved point cloud ({len(points)} pts) -> {path}")
    return str(Path(path).resolve())


def point_cloud_to_mesh(points: np.ndarray, colors: Optional[np.ndarray] = None,
                        method: str = "ball_pivot") -> Tuple[np.ndarray, np.ndarray]:
    """Convert a point cloud to a triangle mesh.

    Tries open3d first, falls back to trimesh convex hull.
    Returns (vertices, faces).
    """
    try:
        import open3d as o3d
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=30))

        if method == "poisson":
            mesh, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=8)
        else:
            radii = [0.005, 0.01, 0.02, 0.04, 0.08]
            mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_ball_pivoting(
                pcd, o3d.utility.DoubleVector(radii))
        return np.asarray(mesh.vertices), np.asarray(mesh.triangles)
    except ImportError:
        import trimesh
        cloud = trimesh.PointCloud(points)
        mesh = cloud.convex_hull
        return np.array(mesh.vertices), np.array(mesh.faces)


def normals_to_depth(normals: np.ndarray) -> np.ndarray:
    """Integrate a normal map to a depth map using Frankot-Chellappa FFT method.

    Args:
        normals: HxWx3 normal map (nx, ny, nz). nz should be positive.

    Returns:
        HxW float64 depth map.
    """
    nx = normals[:, :, 0]
    ny = normals[:, :, 1]
    nz = normals[:, :, 2]

    # Compute surface gradients p = -nx/nz, q = -ny/nz
    nz_safe = np.where(np.abs(nz) < 1e-6, 1e-6, nz)
    p = -nx / nz_safe  # dz/dx
    q = -ny / nz_safe  # dz/dy

    h, w = p.shape
    # Frequency coordinates
    u = np.fft.fftfreq(w) * 2 * np.pi
    v = np.fft.fftfreq(h) * 2 * np.pi
    U, V = np.meshgrid(u, v)

    P = np.fft.fft2(p)
    Q = np.fft.fft2(q)

    # Frankot-Chellappa: Z = F^{-1}[ (j*u*P + j*v*Q) / (u^2 + v^2) ]
    denom = U ** 2 + V ** 2
    denom[0, 0] = 1.0  # avoid division by zero at DC
    Z = (1j * U * P + 1j * V * Q) / denom
    Z[0, 0] = 0.0
    depth = np.real(np.fft.ifft2(Z))
    return depth


def depth_to_mesh(depth: np.ndarray, K: Optional[np.ndarray] = None,
                  step: int = 1) -> Tuple[np.ndarray, np.ndarray]:
    """Convert a depth map to a triangle mesh.

    Args:
        depth: HxW depth map
        K: 3x3 intrinsic matrix. If None, uses orthographic projection.
        step: Sampling step for mesh density.

    Returns:
        (vertices Nx3, faces Mx3)
    """
    h, w = depth.shape
    rows = np.arange(0, h, step)
    cols = np.arange(0, w, step)
    rr, cc = np.meshgrid(rows, cols, indexing="ij")

    if K is not None:
        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
        z = depth[rr, cc]
        x = (cc - cx) * z / fx
        y = (rr - cy) * z / fy
    else:
        x = cc.astype(np.float64)
        y = rr.astype(np.float64)
        z = depth[rr, cc]

    nr, nc = rr.shape
    vertices = np.stack([x.ravel(), y.ravel(), z.ravel()], axis=1)

    # Build triangle faces from grid
    faces = []
    for i in range(nr - 1):
        for j in range(nc - 1):
            idx = i * nc + j
            # Two triangles per quad
            faces.append([idx, idx + nc, idx + 1])
            faces.append([idx + 1, idx + nc, idx + nc + 1])
    faces = np.array(faces, dtype=np.int32)

    # Remove degenerate faces where depth is zero or nan
    valid = np.all(np.isfinite(vertices[faces]) & (vertices[faces, 2:3] > 0), axis=(1, 2))
    faces = faces[valid.ravel() if valid.ndim > 1 else valid]

    return vertices, faces
