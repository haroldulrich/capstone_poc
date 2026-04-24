"""Standard output model for all classical CV reconstruction methods."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np


@dataclass
class ReconstructionResult:
    """Standardized output from any classical CV reconstruction method.

    Every method produces vertices and faces. If reconstruction fails,
    the method should raise rather than returning empty arrays.
    """

    method: str                                        # "visual_hull", "sfm", etc.
    vertices: np.ndarray                               # (N, 3) float
    faces: np.ndarray                                  # (M, 3) int

    vertex_colors: Optional[np.ndarray] = None         # (N, 3) uint8
    point_cloud: Optional[np.ndarray] = None           # raw points (SfM, MVS only)
    cameras: Optional[dict] = None                     # SfM camera poses

    mesh_path: str = ""                                # primary saved file
    auxiliary_paths: dict = field(default_factory=dict) # {"point_cloud": "...", ...}

    @property
    def num_vertices(self) -> int:
        return len(self.vertices)

    @property
    def num_faces(self) -> int:
        return len(self.faces)

    @property
    def bbox_min(self) -> np.ndarray:
        return self.vertices.min(axis=0)

    @property
    def bbox_max(self) -> np.ndarray:
        return self.vertices.max(axis=0)

    @property
    def bbox_dims(self) -> np.ndarray:
        return self.bbox_max - self.bbox_min

    @property
    def is_watertight(self) -> bool:
        """Check if mesh is watertight using trimesh."""
        try:
            import trimesh
            mesh = trimesh.Trimesh(vertices=self.vertices, faces=self.faces)
            return mesh.is_watertight
        except Exception:
            return False

    def save(self, path: str, fmt: str = "ply") -> str:
        """Save mesh to file.

        Args:
            path: Output file path. If no extension, appends fmt.
            fmt: Format to use if path has no extension ("ply" or "obj").

        Returns:
            Absolute path to saved file.
        """
        from .utils.mesh_export import save_mesh
        p = Path(path)
        if not p.suffix:
            path = str(p.with_suffix(f".{fmt}"))
        return save_mesh(self.vertices, self.faces, path,
                         vertex_colors=self.vertex_colors)

    def summary(self) -> dict:
        """Return a summary dict of this result."""
        s = {
            "method": self.method,
            "num_vertices": self.num_vertices,
            "num_faces": self.num_faces,
            "bbox_min": self.bbox_min.tolist(),
            "bbox_max": self.bbox_max.tolist(),
            "bbox_dims": self.bbox_dims.tolist(),
            "mesh_path": self.mesh_path,
        }
        if self.point_cloud is not None:
            s["num_points"] = len(self.point_cloud)
        if self.cameras is not None:
            s["num_cameras"] = len(self.cameras)
        if self.auxiliary_paths:
            s["auxiliary_paths"] = self.auxiliary_paths
        return s
