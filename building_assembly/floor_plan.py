"""Floor plan data structure and operations.

Represents a floor as:
- Outer perimeter polygon (building footprint boundary)
- Interior wall lines (dividing perimeter into rooms)
- Room regions (labeled enclosed areas)

The floor plan is the user-defined truth about room layout.
Room scans are fitted INTO these defined regions.
"""

import json
import cv2
import numpy as np
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple


@dataclass
class WallOpening:
    """A discontinuity in a wall surface -- door, window, pass-through, arch.

    Mathematically: a gap in a wall segment that breaks the continuous
    surface between start and end. A solid wall has 0 openings.
    A wall with a door has 1 opening at floor level. A wall with a
    door and window has 2 openings at different vertical extents.

    The opening is defined by its position along the wall (0-1),
    width, and vertical extent (sill to head height).

    Attributes:
        opening_type: Classification -- "door", "window", "pass_through", "arch", "other".
        position: 0-1 position along the wall (0 = at start, 1 = at end).
        width: Opening width in meters.
        sill_height: Bottom of opening above floor (0 for doors, ~0.9 for windows).
        head_height: Top of opening above floor (~2.1 for standard doors/windows).
    """
    opening_type: str = "door"  # door, window, pass_through, arch, other
    position: float = 0.5      # 0-1 along wall
    width: float = 0.9         # meters
    sill_height: float = 0.0   # meters above floor (0 = floor level = door)
    head_height: float = 2.1   # meters above floor

    @property
    def is_full_height(self) -> bool:
        """True if opening extends from floor (door, arch, pass-through)."""
        return self.sill_height < 0.1

    @property
    def is_passage(self) -> bool:
        """True if a person can walk through (door, arch, pass-through)."""
        return self.is_full_height and self.head_height > 1.8


@dataclass
class InteriorWall:
    """An interior wall line dividing two rooms.

    A wall is a continuous surface between two endpoints. Openings
    (doors, windows) are discontinuities that break the surface into
    sub-segments with gaps.
    """
    start: List[float]      # [x, z] start point on perimeter or other wall
    end: List[float]        # [x, z] end point
    thickness: float = 0.15 # wall thickness in meters
    openings: List[WallOpening] = field(default_factory=list)

    # Legacy compatibility -- mapped to openings list
    has_doorway: bool = False
    doorway_width: float = 0.9
    doorway_position: float = 0.5  # 0-1 along wall

    def __post_init__(self):
        """Migrate legacy doorway fields to openings list."""
        if self.has_doorway and not self.openings:
            self.openings = [WallOpening(
                opening_type="door",
                position=self.doorway_position,
                width=self.doorway_width,
            )]

    @property
    def wall_length(self) -> float:
        dx = self.end[0] - self.start[0]
        dz = self.end[1] - self.start[1]
        return (dx * dx + dz * dz) ** 0.5

    @property
    def n_openings(self) -> int:
        return len(self.openings)

    @property
    def has_passage(self) -> bool:
        """True if any opening is a walkable passage (door, arch)."""
        return any(o.is_passage for o in self.openings)

    def opening_positions_world(self) -> List[List[float]]:
        """Compute world [x, z] positions of each opening center."""
        positions = []
        sx, sz = self.start
        ex, ez = self.end
        for o in self.openings:
            t = o.position
            positions.append([sx + t * (ex - sx), sz + t * (ez - sz)])
        return positions


@dataclass
class RoomRegion:
    """A room defined by its boundary polygon within the floor plan."""
    room_id: str
    label: str
    polygon: List[List[float]]  # [[x,z], ...] closed polygon
    area: float = 0.0
    tagged_room_path: Optional[str] = None  # path to tagged room scan
    entry_opening: Optional[List[float]] = None  # [x, z] primary entry point (for orientation)

    @property
    def centroid(self) -> List[float]:
        if not self.polygon:
            return [0, 0]
        pts = np.array(self.polygon)
        return pts.mean(axis=0).tolist()

    @property
    def dimensions(self) -> Tuple[float, float]:
        """Approximate width and depth from bounding box."""
        if not self.polygon:
            return (0, 0)
        pts = np.array(self.polygon)
        extent = pts.max(axis=0) - pts.min(axis=0)
        return (float(extent[0]), float(extent[1]))


@dataclass
class FloorPlan:
    """Complete floor plan for one story."""
    floor_index: int
    label: str = ""
    ceiling_height: float = 2.8
    perimeter: List[List[float]] = field(default_factory=list)  # [[x,z], ...]
    interior_walls: List[InteriorWall] = field(default_factory=list)
    rooms: List[RoomRegion] = field(default_factory=list)

    @property
    def perimeter_area(self) -> float:
        if len(self.perimeter) < 3:
            return 0.0
        pts = np.array(self.perimeter, dtype=np.float32).reshape(-1, 1, 2)
        return float(cv2.contourArea(pts))

    @property
    def n_rooms(self) -> int:
        return len(self.rooms)

    def get_room(self, room_id: str) -> Optional[RoomRegion]:
        for r in self.rooms:
            if r.room_id == room_id:
                return r
        return None

    def to_dict(self) -> dict:
        return {
            "floor_index": self.floor_index,
            "label": self.label,
            "ceiling_height": self.ceiling_height,
            "perimeter": self.perimeter,
            "interior_walls": [
                {
                    "start": w.start,
                    "end": w.end,
                    "thickness": w.thickness,
                    "has_doorway": w.has_doorway,
                    "doorway_width": w.doorway_width,
                    "openings": [
                        {
                            "type": o.opening_type,
                            "position": o.position,
                            "width": o.width,
                            "sill_height": o.sill_height,
                            "head_height": o.head_height,
                        }
                        for o in w.openings
                    ] if w.openings else [],
                }
                for w in self.interior_walls
            ],
            "rooms": [
                {
                    "id": r.room_id,
                    "label": r.label,
                    "polygon": r.polygon,
                    "area": r.area,
                    "tagged_room": r.tagged_room_path,
                    "entry_opening": r.entry_opening,
                }
                for r in self.rooms
            ],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "FloorPlan":
        walls = []
        for w in d.get("interior_walls", []):
            openings = [
                WallOpening(
                    opening_type=o.get("type", "door"),
                    position=o.get("position", 0.5),
                    width=o.get("width", 0.9),
                    sill_height=o.get("sill_height", 0.0),
                    head_height=o.get("head_height", 2.1),
                )
                for o in w.get("openings", [])
            ]
            walls.append(InteriorWall(
                start=w["start"],
                end=w["end"],
                thickness=w.get("thickness", 0.15),
                has_doorway=w.get("has_doorway", False),
                doorway_width=w.get("doorway_width", 0.9),
                doorway_position=w.get("doorway_position", 0.5),
                openings=openings,
            ))
        rooms = [
            RoomRegion(
                room_id=r["id"],
                label=r.get("label", r["id"]),
                polygon=r.get("polygon", []),
                area=r.get("area", 0),
                tagged_room_path=r.get("tagged_room"),
                entry_opening=r.get("entry_opening"),
            )
            for r in d.get("rooms", [])
        ]
        return cls(
            floor_index=d["floor_index"],
            label=d.get("label", ""),
            ceiling_height=d.get("ceiling_height", 2.8),
            perimeter=d.get("perimeter", []),
            interior_walls=walls,
            rooms=rooms,
        )

    def compute_room_polygon(
        self, click_x: float, click_z: float, resolution: int = 1024,
    ) -> List[List[float]]:
        """Compute the room polygon enclosing a click point.

        Rasterizes perimeter + interior walls, flood-fills from the click,
        and returns the contour as world-coordinate polygon.

        Args:
            click_x, click_z: Point inside the desired room region.
            resolution: Rasterization resolution.

        Returns:
            List of [x, z] polygon points, or [] on failure.
        """
        if len(self.perimeter) < 3:
            return []

        pts = np.array(self.perimeter, dtype=np.float64)
        margin = 0.15
        bmin = pts.min(axis=0)
        bmax = pts.max(axis=0)
        extent = np.maximum(bmax - bmin, 0.01)
        bmin -= extent * margin
        bmax += extent * margin

        scale = (resolution - 40) / max((bmax - bmin).max(), 1e-6)
        grid_size = 0.5  # snap grid

        def to_px(wx, wz):
            return (int((wx - bmin[0]) * scale + 20),
                    int((wz - bmin[1]) * scale + 20))

        def from_px(px, py):
            wx = (px - 20) / scale + bmin[0]
            wz = (py - 20) / scale + bmin[1]
            return (round(wx / grid_size) * grid_size,
                    round(wz / grid_size) * grid_size)

        # Binary image: white inside perimeter
        img = np.zeros((resolution, resolution), dtype=np.uint8)
        peri_px = np.array([to_px(*p) for p in self.perimeter], dtype=np.int32)
        cv2.fillPoly(img, [peri_px], 255)

        # Draw interior walls as black
        wall_thickness = max(int(0.15 * scale), 3)
        for wall in self.interior_walls:
            p1 = to_px(wall.start[0], wall.start[1])
            p2 = to_px(wall.end[0], wall.end[1])
            cv2.line(img, p1, p2, 0, wall_thickness)

        # Black out existing room polygons
        for room in self.rooms:
            if room.polygon and len(room.polygon) >= 3:
                rpx = np.array([to_px(p[0], p[1]) for p in room.polygon], dtype=np.int32)
                cv2.fillPoly(img, [rpx], 0)

        # Flood-fill from click
        cx, cy = to_px(click_x, click_z)
        if cx < 0 or cx >= resolution or cy < 0 or cy >= resolution:
            return []
        if img[cy, cx] == 0:
            # Try nearby pixels
            found = False
            for dx in range(-3, 4):
                for dy in range(-3, 4):
                    nx, ny = cx + dx, cy + dy
                    if 0 <= nx < resolution and 0 <= ny < resolution and img[ny, nx] == 255:
                        cx, cy = nx, ny
                        found = True
                        break
                if found:
                    break
            if not found:
                return []

        mask = np.zeros((resolution + 2, resolution + 2), dtype=np.uint8)
        cv2.floodFill(img, mask, (cx, cy), 128)

        flooded = (img == 128).astype(np.uint8) * 255
        contours, _ = cv2.findContours(flooded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return []

        contour = max(contours, key=cv2.contourArea)
        epsilon = 0.005 * cv2.arcLength(contour, True)
        contour = cv2.approxPolyDP(contour, epsilon, True)

        polygon = []
        for pt in contour.reshape(-1, 2):
            wx, wz = from_px(pt[0], pt[1])
            polygon.append([wx, wz])

        if len(polygon) < 3:
            return []

        # Validate area
        poly_area = cv2.contourArea(np.array(polygon, dtype=np.float32).reshape(-1, 1, 2))
        if poly_area < self.perimeter_area * 0.01:
            return []

        return polygon

    def save(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2,
                      default=lambda o: float(o) if hasattr(o, 'item') else str(o))

    @classmethod
    def load(cls, path: str) -> "FloorPlan":
        with open(path) as f:
            return cls.from_dict(json.load(f))

    def extrude_to_3d(self, vertical_axis: int = 1) -> Tuple[np.ndarray, np.ndarray]:
        """Extrude the floor plan to 3D -- perimeter walls + interior walls + floor + ceiling.

        Returns (vertices, faces) for the complete floor geometry.
        """
        from mesh_from_images.room_boundary import extrude_boundary_to_3d

        if len(self.perimeter) < 3:
            return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64)

        # Extrude perimeter
        polygon = np.array(self.perimeter, dtype=np.float64)
        peri_verts, peri_faces = extrude_boundary_to_3d(
            polygon, 0.0, self.ceiling_height, vertical_axis)

        if not self.interior_walls:
            return peri_verts, peri_faces

        # Extrude interior walls as thin quads (2 triangles per wall)
        horiz = [i for i in range(3) if i != vertical_axis]
        all_verts = [peri_verts]
        all_faces = [peri_faces]
        offset = len(peri_verts)

        for wall in self.interior_walls:
            start = np.array(wall.start, dtype=np.float64)
            end = np.array(wall.end, dtype=np.float64)

            # Wall direction and perpendicular for thickness
            wall_vec = end - start
            wall_len = np.linalg.norm(wall_vec)
            if wall_len < 0.01:
                continue
            wall_dir = wall_vec / wall_len
            wall_perp = np.array([-wall_dir[1], wall_dir[0]])
            half_t = wall.thickness / 2

            # 4 corners of the wall in 2D (with thickness)
            corners_2d = [
                start + wall_perp * half_t,
                start - wall_perp * half_t,
                end - wall_perp * half_t,
                end + wall_perp * half_t,
            ]

            # Extrude each wall section as a thin box
            n = 4
            wall_verts = np.zeros((2 * n, 3), dtype=np.float64)
            for i, c in enumerate(corners_2d):
                # Floor vertex
                wall_verts[i, horiz[0]] = c[0]
                wall_verts[i, horiz[1]] = c[1]
                wall_verts[i, vertical_axis] = 0.0
                # Ceiling vertex
                wall_verts[n + i, horiz[0]] = c[0]
                wall_verts[n + i, horiz[1]] = c[1]
                wall_verts[n + i, vertical_axis] = self.ceiling_height

            # Faces for thin box (4 side quads + top + bottom)
            wall_faces = []
            # Sides
            for i in range(n):
                j = (i + 1) % n
                wall_faces.append([i, j, n + j])
                wall_faces.append([i, n + j, n + i])
            # Top
            wall_faces.append([n, n + 1, n + 2])
            wall_faces.append([n, n + 2, n + 3])
            # Bottom
            wall_faces.append([0, 2, 1])
            wall_faces.append([0, 3, 2])

            wall_faces = np.array(wall_faces, dtype=np.int64) + offset

            all_verts.append(wall_verts)
            all_faces.append(wall_faces)
            offset += len(wall_verts)

        return np.concatenate(all_verts), np.concatenate(all_faces)

    def render_2d(self, resolution: int = 800) -> np.ndarray:
        """Render a 2D top-down view of the floor plan.

        Returns BGR image.
        """
        if len(self.perimeter) < 3:
            return np.full((resolution, resolution, 3), 255, dtype=np.uint8)

        pts = np.array(self.perimeter, dtype=np.float64)
        margin = 0.1
        bmin = pts.min(axis=0)
        bmax = pts.max(axis=0)
        extent = bmax - bmin
        extent = np.maximum(extent, 0.01)
        bmin -= extent * margin
        bmax += extent * margin

        scale = (resolution - 40) / max((bmax - bmin).max(), 1e-6)

        img = np.full((resolution, resolution, 3), 255, dtype=np.uint8)

        def to_px(p):
            return (int((p[0] - bmin[0]) * scale + 20),
                    int((p[1] - bmin[1]) * scale + 20))

        # Draw perimeter
        peri_pts = np.array([to_px(p) for p in self.perimeter], dtype=np.int32)
        cv2.fillPoly(img, [peri_pts], (240, 240, 240))
        cv2.polylines(img, [peri_pts], True, (0, 0, 0), 2)

        # Draw interior walls
        for wall in self.interior_walls:
            p1 = to_px(wall.start)
            p2 = to_px(wall.end)
            cv2.line(img, p1, p2, (80, 80, 80), 2)

        # Draw room labels
        for room in self.rooms:
            if room.polygon and len(room.polygon) >= 1:
                centroid = room.centroid
                cx, cy = to_px(centroid)
                # Background rectangle for readability
                cv2.rectangle(img, (cx - 35, cy - 10), (cx + 35, cy + 10),
                             (255, 255, 255), -1)
                cv2.putText(img, room.label, (cx - 30, cy + 4),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 150), 1)

                # Draw room polygon if it has >1 point
                if len(room.polygon) >= 3:
                    room_pts = np.array([to_px(p) for p in room.polygon], dtype=np.int32)
                    cv2.polylines(img, [room_pts], True, (150, 150, 200), 1)

        # Title
        cv2.putText(img, f"Floor {self.floor_index}: {self.label}",
                   (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

        return img
