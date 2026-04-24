"""RoomVolume protocol and RoomMesh implementation.

Defines the common interface for room bounding volumes used by the
mesh-from-images pipeline. Both the existing RoomCube (axis-aligned box)
and the new RoomMesh (arbitrary closed mesh) implement this protocol.

The pipeline uses three operations:
    - is_inside(xyz)              -- point containment test
    - distance_to_surface(xyz)    -- nearest surface distance + face index
    - project_onto_surface(xyz, face_idx) -- closest point on surface
"""

import numpy as np
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Protocol, Tuple, runtime_checkable


@runtime_checkable
class RoomVolume(Protocol):
    """Protocol for room bounding volumes.

    Both RoomCube and RoomMesh implement this interface.
    The mesh-from-images pipeline dispatches through it.
    """

    def is_inside(self, xyz: np.ndarray) -> np.ndarray:
        """Test which world-space points lie inside the volume.

        Args:
            xyz: (N, 3) points in world frame.

        Returns:
            (N,) bool mask -- True for points inside.
        """
        ...

    def distance_to_surface(self, xyz: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Compute distance from each point to the nearest surface.

        Args:
            xyz: (N, 3) points in world frame.

        Returns:
            (distances, face_indices):
                distances: (N,) float -- unsigned distance to nearest surface element
                face_indices: (N,) int -- index of nearest surface element
                    For RoomCube: index into the 6 bounding planes
                    For RoomMesh: index into mesh faces
        """
        ...

    def project_onto_surface(self, xyz: np.ndarray, face_idx: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Project points onto their assigned surface element.

        Args:
            xyz: (N, 3) points in world frame.
            face_idx: (N,) int -- which surface element each point projects onto.

        Returns:
            (projected_xyz, normals):
                projected_xyz: (N, 3) -- closest point on the surface
                normals: (N, 3) -- surface normal at the projection point
        """
        ...

    def summary(self) -> str:
        """Human-readable summary string."""
        ...


@dataclass
class RoomMesh:
    """Arbitrary closed mesh defining the room volume.

    Wraps a triangle mesh (vertices + faces) in world frame.
    Uses trimesh for containment tests, proximity queries, and projection.

    Attributes:
        vertices: (V, 3) mesh vertex positions in world frame.
        faces: (F, 3) triangle face indices (0-indexed).
        mesh_path: Optional path to source PLY file (for serialization).
        vertical_axis: Which world axis is vertical (0=X, 1=Y, 2=Z), or None.
        floor_extend: Grounding plane multiplier (visual only, not containment).
    """
    vertices: np.ndarray
    faces: np.ndarray
    mesh_path: Optional[str] = None
    vertical_axis: Optional[int] = None
    floor_extend: float = 2.5
    _mesh_cache: object = field(default=None, repr=False, compare=False)

    def _get_trimesh(self):
        """Lazily build and cache the trimesh object."""
        if self._mesh_cache is None:
            import trimesh
            self._mesh_cache = trimesh.Trimesh(
                vertices=self.vertices,
                faces=self.faces,
                process=False,
            )
        return self._mesh_cache

    def is_inside(self, xyz: np.ndarray) -> np.ndarray:
        """Test which world-space points lie inside the mesh volume.

        Uses trimesh ray-casting for point-in-mesh containment.

        Args:
            xyz: (N, 3) points in world frame.

        Returns:
            (N,) bool mask.
        """
        mesh = self._get_trimesh()
        pts = np.asarray(xyz, dtype=np.float64)

        # Process in chunks to manage memory
        chunk_size = 200_000
        n = len(pts)
        if n <= chunk_size:
            return mesh.contains(pts)

        result = np.zeros(n, dtype=bool)
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            result[start:end] = mesh.contains(pts[start:end])
        return result

    def distance_to_surface(self, xyz: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Compute distance from each point to the nearest mesh face.

        Args:
            xyz: (N, 3) points in world frame.

        Returns:
            (distances, face_indices):
                distances: (N,) unsigned distance to nearest face
                face_indices: (N,) index of nearest triangle face
        """
        mesh = self._get_trimesh()
        pts = np.asarray(xyz, dtype=np.float64)

        import trimesh
        closest_points, distances, face_idx = trimesh.proximity.closest_point(mesh, pts)
        return distances.astype(np.float64), face_idx.astype(np.int64)

    def project_onto_surface(self, xyz: np.ndarray, face_idx: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Project points onto their assigned mesh faces.

        Args:
            xyz: (N, 3) points in world frame.
            face_idx: (N,) int -- which face each point projects onto.

        Returns:
            (projected_xyz, normals):
                projected_xyz: (N, 3) closest point on the face
                normals: (N, 3) face normal at the projection point
        """
        mesh = self._get_trimesh()
        pts = np.asarray(xyz, dtype=np.float64)

        import trimesh
        closest_points, _, _ = trimesh.proximity.closest_point(mesh, pts)

        # Get face normals for the assigned faces
        normals = mesh.face_normals[face_idx]

        return closest_points.astype(np.float32), normals.astype(np.float32)

    def summary(self) -> str:
        """Human-readable summary."""
        bbox_min = self.vertices.min(axis=0)
        bbox_max = self.vertices.max(axis=0)
        extent = bbox_max - bbox_min
        return (
            f"RoomMesh: {len(self.vertices)} vertices, {len(self.faces)} faces, "
            f"extent [{extent[0]:.1f} x {extent[1]:.1f} x {extent[2]:.1f}]"
        )

    def to_dict(self) -> dict:
        """Serialize to a JSON-safe dict.

        Stores mesh_path reference if available, otherwise inlines geometry.
        """
        d = {
            "type": "mesh",
            "vertical_axis": self.vertical_axis,
            "floor_extend": self.floor_extend,
        }
        if self.mesh_path:
            d["mesh_path"] = self.mesh_path
        else:
            d["vertices"] = self.vertices.tolist()
            d["faces"] = self.faces.tolist()
        return d

    @classmethod
    def from_dict(cls, d: dict, base_dir: str = ".") -> "RoomMesh":
        """Deserialize from a dict.

        If mesh_path is present, loads the PLY. Otherwise uses inlined geometry.
        """
        if "mesh_path" in d:
            return cls.from_ply(
                str(Path(base_dir) / d["mesh_path"]),
                vertical_axis=d.get("vertical_axis"),
                floor_extend=d.get("floor_extend", 2.5),
            )

        return cls(
            vertices=np.array(d["vertices"], dtype=np.float64),
            faces=np.array(d["faces"], dtype=np.int64),
            vertical_axis=d.get("vertical_axis"),
            floor_extend=d.get("floor_extend", 2.5),
        )

    @classmethod
    def from_ply(cls, ply_path: str, vertical_axis: Optional[int] = None,
                 floor_extend: float = 2.5) -> "RoomMesh":
        """Load a RoomMesh from a PLY file.

        Args:
            ply_path: Path to a closed triangle mesh PLY file.
            vertical_axis: Which world axis is vertical (0, 1, or 2).
            floor_extend: Grounding plane multiplier.

        Returns:
            RoomMesh instance.
        """
        import trimesh
        mesh = trimesh.load(ply_path, force='mesh')
        return cls(
            vertices=np.array(mesh.vertices, dtype=np.float64),
            faces=np.array(mesh.faces, dtype=np.int64),
            mesh_path=ply_path,
            vertical_axis=vertical_axis,
            floor_extend=floor_extend,
            _mesh_cache=mesh,
        )


def room_cube_to_room_mesh(cube) -> RoomMesh:
    """Convert a RoomCube to an equivalent RoomMesh (box mesh).

    Useful for testing equivalence between box and mesh code paths.

    Args:
        cube: A RoomCube instance.

    Returns:
        RoomMesh with 8 vertices and 12 triangular faces forming the box.
    """
    bmin = cube.bounds_min
    bmax = cube.bounds_max
    R = cube.R_manhattan

    # 8 corners in Manhattan frame
    corners_m = np.array([
        [bmin[0], bmin[1], bmin[2]],
        [bmax[0], bmin[1], bmin[2]],
        [bmax[0], bmax[1], bmin[2]],
        [bmin[0], bmax[1], bmin[2]],
        [bmin[0], bmin[1], bmax[2]],
        [bmax[0], bmin[1], bmax[2]],
        [bmax[0], bmax[1], bmax[2]],
        [bmin[0], bmax[1], bmax[2]],
    ], dtype=np.float64)

    # Transform to world frame
    corners_world = (R @ corners_m.T).T

    # 12 triangles (2 per face, consistent winding for outward normals)
    faces = np.array([
        # -X face (0,3,7,4)
        [0, 7, 3], [0, 4, 7],
        # +X face (1,2,6,5)
        [1, 2, 6], [1, 6, 5],
        # -Y face (0,1,5,4)
        [0, 1, 5], [0, 5, 4],
        # +Y face (2,3,7,6)
        [2, 3, 7], [2, 7, 6],
        # -Z face (0,1,2,3)
        [0, 2, 1], [0, 3, 2],
        # +Z face (4,5,6,7)
        [4, 5, 6], [4, 6, 7],
    ], dtype=np.int64)

    return RoomMesh(
        vertices=corners_world,
        faces=faces,
        vertical_axis=cube.vertical_axis,
        floor_extend=cube.floor_extend,
    )
