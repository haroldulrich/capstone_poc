"""Starting Cube -- the room coordinate system and bounding volume.

The RoomCube is the single source of truth for room geometry:
- Computed by PlaneReconstruction from SfM sparse data
- Serialized into planes.json
- Read by MeshFromImages to clip and classify Gaussians

All dimensions are in the Manhattan coordinate frame where the room
is axis-aligned. The Manhattan-to-world rotation (R_manhattan) maps
this frame to world coordinates.
"""

import json
import numpy as np
from dataclasses import dataclass, field
from typing import Optional, Tuple


@dataclass
class RoomCube:
    """Axis-aligned room bounding box in Manhattan frame.

    Attributes:
        bounds_min: (3,) lower corner in Manhattan frame [axis0, axis1, axis2].
        bounds_max: (3,) upper corner in Manhattan frame.
        R_manhattan: (3, 3) rotation from Manhattan axes to world frame.
            Columns are the 3 room directions in world coords.
        vertical_axis: Which Manhattan axis is vertical (0, 1, or 2).
        floor_extend: Grounding plane size as multiplier of box footprint.
    """
    bounds_min: np.ndarray
    bounds_max: np.ndarray
    R_manhattan: np.ndarray
    vertical_axis: int = 1
    floor_extend: float = 2.5

    # --- Derived properties ---

    @property
    def extent(self) -> np.ndarray:
        """(3,) room dimensions along each Manhattan axis."""
        return self.bounds_max - self.bounds_min

    @property
    def width(self) -> float:
        """Room extent along Manhattan axis 0."""
        return float(self.extent[0])

    @property
    def depth(self) -> float:
        """Room extent along Manhattan axis 2."""
        return float(self.extent[2])

    @property
    def height(self) -> float:
        """Room extent along the vertical axis."""
        return float(self.extent[self.vertical_axis])

    @property
    def center_manhattan(self) -> np.ndarray:
        """(3,) center of the cube in Manhattan frame."""
        return (self.bounds_min + self.bounds_max) / 2.0

    @property
    def center_world(self) -> np.ndarray:
        """(3,) center of the cube in world frame."""
        return self.R_manhattan @ self.center_manhattan

    @property
    def floor_offset(self) -> float:
        """Vertical-axis value of the floor plane (min on vertical axis)."""
        return float(self.bounds_min[self.vertical_axis])

    @property
    def ceiling_offset(self) -> float:
        """Vertical-axis value of the ceiling plane (max on vertical axis)."""
        return float(self.bounds_max[self.vertical_axis])

    # --- Point containment ---

    def is_inside(self, xyz: np.ndarray) -> np.ndarray:
        """Test which world-space points lie inside the cube.

        Args:
            xyz: (N, 3) points in world frame.

        Returns:
            (N,) bool mask.
        """
        xyz_m = (self.R_manhattan.T @ xyz.astype(np.float64).T).T
        inside = np.ones(len(xyz), dtype=bool)
        for axis in range(3):
            inside &= (xyz_m[:, axis] >= self.bounds_min[axis])
            inside &= (xyz_m[:, axis] <= self.bounds_max[axis])
        return inside

    # --- Surface queries (RoomVolume protocol) ---

    def _bounding_planes(self):
        """Return the 6 bounding planes as (normals, offsets) in world frame.

        Each Manhattan axis produces 2 planes (min and max face).
        Returns:
            normals: (6, 3) world-frame normals (outward-pointing)
            offsets: (6,) plane offsets (normal * point = offset for on-plane points)
        """
        normals = []
        offsets = []
        for axis in range(3):
            # Positive face (max side): normal = +manhattan_axis_direction
            n_pos = self.R_manhattan[:, axis]
            normals.append(n_pos)
            offsets.append(self.bounds_max[axis])
            # Negative face (min side): normal = -manhattan_axis_direction
            normals.append(-n_pos)
            offsets.append(-self.bounds_min[axis])
        return np.array(normals, dtype=np.float64), np.array(offsets, dtype=np.float64)

    def distance_to_surface(self, xyz: np.ndarray) -> tuple:
        """Compute distance from each point to the nearest box face.

        Args:
            xyz: (N, 3) points in world frame.

        Returns:
            (distances, face_indices):
                distances: (N,) unsigned distance to nearest face
                face_indices: (N,) int -- index 0-5 (2 per axis: +axis, -axis)
        """
        normals, offsets = self._bounding_planes()
        xyz = np.asarray(xyz, dtype=np.float64)
        # Signed distance to each plane: d = xyz @ normal - offset
        # For outward normals, positive = outside, negative = inside
        all_dists = np.abs(xyz @ normals.T - offsets[None, :])  # (N, 6)
        face_indices = np.argmin(all_dists, axis=1)
        distances = all_dists[np.arange(len(xyz)), face_indices]
        return distances, face_indices

    def project_onto_surface(self, xyz: np.ndarray, face_idx: np.ndarray) -> tuple:
        """Project points onto their assigned box face.

        Args:
            xyz: (N, 3) points in world frame.
            face_idx: (N,) int -- which face (0-5) each point projects onto.

        Returns:
            (projected_xyz, normals):
                projected_xyz: (N, 3) closest point on the face
                normals: (N, 3) outward face normal
        """
        plane_normals, plane_offsets = self._bounding_planes()
        xyz = np.asarray(xyz, dtype=np.float64)
        face_idx = np.asarray(face_idx, dtype=np.int64)

        normals = plane_normals[face_idx]  # (N, 3)
        offsets_val = plane_offsets[face_idx]  # (N,)

        # Signed distance to assigned plane
        signed_dist = np.sum(xyz * normals, axis=1) - offsets_val  # (N,)
        # Project onto plane
        projected = xyz - signed_dist[:, None] * normals

        return projected.astype(np.float32), normals.astype(np.float32)

    # --- Dimension overrides ---

    def with_overrides(
        self,
        width: Optional[float] = None,
        depth: Optional[float] = None,
        height: Optional[float] = None,
        floor_extend: Optional[float] = None,
    ) -> "RoomCube":
        """Return a new RoomCube with overridden dimensions.

        Each override recenters that axis around the current midpoint.
        """
        new_min = self.bounds_min.copy()
        new_max = self.bounds_max.copy()

        overrides = {0: width, 2: depth, self.vertical_axis: height}
        for axis, val in overrides.items():
            if val is not None:
                center = (new_min[axis] + new_max[axis]) / 2.0
                new_min[axis] = center - val / 2.0
                new_max[axis] = center + val / 2.0

        return RoomCube(
            bounds_min=new_min,
            bounds_max=new_max,
            R_manhattan=self.R_manhattan.copy(),
            vertical_axis=self.vertical_axis,
            floor_extend=floor_extend if floor_extend is not None else self.floor_extend,
        )

    # --- Serialization ---

    def to_dict(self) -> dict:
        """Serialize to a JSON-safe dict."""
        return {
            "bounds_min": self.bounds_min.tolist(),
            "bounds_max": self.bounds_max.tolist(),
            "R_manhattan": self.R_manhattan.tolist(),
            "vertical_axis": self.vertical_axis,
            "floor_extend": self.floor_extend,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "RoomCube":
        """Deserialize from a dict (e.g., loaded from JSON)."""
        return cls(
            bounds_min=np.array(d["bounds_min"], dtype=np.float64),
            bounds_max=np.array(d["bounds_max"], dtype=np.float64),
            R_manhattan=np.array(d["R_manhattan"], dtype=np.float64),
            vertical_axis=int(d.get("vertical_axis", 1)),
            floor_extend=float(d.get("floor_extend", 2.5)),
        )

    def summary(self) -> str:
        """Human-readable summary."""
        return (
            f"RoomCube: {self.width:.1f} x {self.height:.1f} x {self.depth:.1f} "
            f"(W x H x D), vertical_axis={self.vertical_axis}, "
            f"floor_extend={self.floor_extend}"
        )
