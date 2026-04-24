"""Camera intrinsics, extrinsics, and orbit generation utilities."""

import numpy as np
from dataclasses import dataclass
from typing import List, Optional, Tuple


@dataclass
class CameraIntrinsics:
    """Camera intrinsic parameters (K matrix)."""
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int

    @classmethod
    def default_for_image(cls, width: int, height: int, fov_deg: float = 60.0) -> "CameraIntrinsics":
        """Create default intrinsics for a given image size with specified FoV."""
        f = width / (2.0 * np.tan(np.radians(fov_deg / 2.0)))
        return cls(fx=f, fy=f, cx=width / 2.0, cy=height / 2.0, width=width, height=height)

    @property
    def K(self) -> np.ndarray:
        """3x3 intrinsic matrix."""
        return np.array([
            [self.fx, 0, self.cx],
            [0, self.fy, self.cy],
            [0, 0, 1],
        ], dtype=np.float64)

    def to_dict(self) -> dict:
        return {"fx": self.fx, "fy": self.fy, "cx": self.cx, "cy": self.cy,
                "width": self.width, "height": self.height}

    @classmethod
    def from_dict(cls, d: dict) -> "CameraIntrinsics":
        return cls(**d)


@dataclass
class CameraPose:
    """Camera extrinsic parameters: rotation R (3x3) and translation t (3x1).

    Convention: world-to-camera transform. A world point X is projected as K @ (R @ X + t).
    """
    R: np.ndarray  # 3x3
    t: np.ndarray  # 3x1

    @property
    def projection_matrix(self) -> np.ndarray:
        """3x4 extrinsic matrix [R | t]."""
        return np.hstack([self.R, self.t.reshape(3, 1)])

    def full_projection(self, K: np.ndarray) -> np.ndarray:
        """3x4 full projection matrix P = K @ [R | t]."""
        return K @ self.projection_matrix

    @property
    def camera_center(self) -> np.ndarray:
        """Camera center in world coordinates: C = -R^T @ t."""
        return -self.R.T @ self.t.reshape(3, 1)

    def to_dict(self) -> dict:
        return {"R": self.R.tolist(), "t": self.t.flatten().tolist()}

    @classmethod
    def from_dict(cls, d: dict) -> "CameraPose":
        return cls(R=np.array(d["R"], dtype=np.float64),
                   t=np.array(d["t"], dtype=np.float64).reshape(3, 1))


def generate_orbit_cameras(num_views: int, radius: float = 3.0,
                           elevation_deg: float = 30.0,
                           look_at: np.ndarray = None) -> List[CameraPose]:
    """Generate cameras on an orbit looking at a center point.

    Cameras are evenly spaced in azimuth at a fixed elevation.
    """
    if look_at is None:
        look_at = np.zeros(3)
    cameras = []
    elev = np.radians(elevation_deg)
    for i in range(num_views):
        azim = 2.0 * np.pi * i / num_views
        # Camera position in world
        cx = radius * np.cos(elev) * np.cos(azim)
        cy = radius * np.cos(elev) * np.sin(azim)
        cz = radius * np.sin(elev)
        cam_pos = np.array([cx, cy, cz]) + look_at

        # Look-at rotation
        forward = look_at - cam_pos
        forward = forward / np.linalg.norm(forward)
        world_up = np.array([0, 0, 1.0])
        right = np.cross(forward, world_up)
        if np.linalg.norm(right) < 1e-6:
            world_up = np.array([0, 1.0, 0])
            right = np.cross(forward, world_up)
        right = right / np.linalg.norm(right)
        up = np.cross(right, forward)
        up = up / np.linalg.norm(up)

        # R: world-to-camera rotation (rows are camera axes in world)
        R = np.stack([right, -up, forward], axis=0)
        t = -R @ cam_pos.reshape(3, 1)
        cameras.append(CameraPose(R=R, t=t))
    return cameras


def project_points(points_3d: np.ndarray, K: np.ndarray, pose: CameraPose) -> np.ndarray:
    """Project Nx3 world points to Nx2 image coordinates."""
    P = pose.full_projection(K)
    pts_h = np.hstack([points_3d, np.ones((len(points_3d), 1))])
    proj = (P @ pts_h.T).T
    proj = proj[:, :2] / proj[:, 2:3]
    return proj
