"""Building configuration -- data structures for multi-floor assembly.

Defines the hierarchy: Building -> Floor -> Room placement.
Config is loaded from building_config.json.
"""

import json
import numpy as np
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional


@dataclass
class RoomConnection:
    """Connection between two rooms (doorway, opening, hallway)."""
    from_room: str
    to_room: str
    connection_type: str = "doorway"  # doorway, opening, hallway
    wall_index: Optional[int] = None  # which wall of from_room
    width: float = 0.9  # opening width in world units
    position: float = 0.5  # position along the wall (0-1)


@dataclass
class RoomPlacement:
    """A room placed on a floor."""
    room_id: str
    source_ply: str  # path to room PLY (prefer room_annotated.ply for colors)
    legend_json: Optional[str] = None  # path to room_legend.json
    position: List[float] = field(default_factory=lambda: [0.0, 0.0])  # XZ offset on floor
    rotation_deg: float = 0.0  # rotation around vertical axis
    label: str = ""

    def load_polygon(self) -> Optional[np.ndarray]:
        """Load the room's floor plan polygon from its legend."""
        if self.legend_json and Path(self.legend_json).exists():
            with open(self.legend_json) as f:
                data = json.load(f)
            room = data.get("room", {})
            poly = room.get("polygon_2d")
            if poly:
                return np.array(poly, dtype=np.float64)
        return None

    def load_dimensions(self) -> Optional[Dict]:
        """Load room dimensions from legend."""
        if self.legend_json and Path(self.legend_json).exists():
            with open(self.legend_json) as f:
                data = json.load(f)
            return data.get("room", {})
        return None


@dataclass
class FloorConfig:
    """Configuration for one floor/story."""
    floor_index: int
    label: str = ""
    height: float = 2.8  # floor-to-ceiling height
    rooms: List[RoomPlacement] = field(default_factory=list)
    connections: List[RoomConnection] = field(default_factory=list)
    floor_plan_path: Optional[str] = None  # path to floor_plan_N.json

    def get_room(self, room_id: str) -> Optional[RoomPlacement]:
        for r in self.rooms:
            if r.room_id == room_id:
                return r
        return None


@dataclass
class VerticalConnection:
    """Vertical connection between floors (staircase, elevator)."""
    connection_type: str = "staircase"  # staircase, elevator, shaft
    position: List[float] = field(default_factory=lambda: [0.0, 0.0])
    floors: List[int] = field(default_factory=lambda: [0, 1])
    width: float = 1.0
    depth: float = 2.5


@dataclass
class BuildingConfig:
    """Complete building configuration."""
    name: str = "Building"
    n_floors: int = 1
    floors: List[FloorConfig] = field(default_factory=list)
    vertical_connections: List[VerticalConnection] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "n_floors": self.n_floors,
            "floors": [
                {
                    "floor_index": f.floor_index,
                    "label": f.label,
                    "height": f.height,
                    "floor_plan": f.floor_plan_path,
                    "rooms": [
                        {
                            "id": r.room_id,
                            "source": r.source_ply,
                            "legend": r.legend_json,
                            "position": r.position,
                            "rotation_deg": r.rotation_deg,
                            "label": r.label,
                        }
                        for r in f.rooms
                    ],
                    "connections": [
                        {
                            "from": c.from_room,
                            "to": c.to_room,
                            "type": c.connection_type,
                            "wall": c.wall_index,
                            "width": c.width,
                        }
                        for c in f.connections
                    ],
                }
                for f in self.floors
            ],
            "vertical_connections": [
                {
                    "type": vc.connection_type,
                    "position": vc.position,
                    "floors": vc.floors,
                }
                for vc in self.vertical_connections
            ],
        }

    def save(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def from_dict(cls, d: dict) -> "BuildingConfig":
        floors = []
        for fd in d.get("floors", []):
            rooms = [
                RoomPlacement(
                    room_id=r["id"],
                    source_ply=r["source"],
                    legend_json=r.get("legend"),
                    position=r.get("position", [0, 0]),
                    rotation_deg=r.get("rotation_deg", 0),
                    label=r.get("label", ""),
                )
                for r in fd.get("rooms", [])
            ]
            connections = [
                RoomConnection(
                    from_room=c["from"],
                    to_room=c["to"],
                    connection_type=c.get("type", "doorway"),
                    wall_index=c.get("wall"),
                    width=c.get("width", 0.9),
                )
                for c in fd.get("connections", [])
            ]
            floors.append(FloorConfig(
                floor_index=fd["floor_index"],
                label=fd.get("label", ""),
                height=fd.get("height", 2.8),
                rooms=rooms,
                connections=connections,
                floor_plan_path=fd.get("floor_plan"),
            ))

        vcs = [
            VerticalConnection(
                connection_type=vc.get("type", "staircase"),
                position=vc.get("position", [0, 0]),
                floors=vc.get("floors", [0, 1]),
            )
            for vc in d.get("vertical_connections", [])
        ]

        return cls(
            name=d.get("name", "Building"),
            n_floors=d.get("n_floors", len(floors)),
            floors=floors,
            vertical_connections=vcs,
        )

    @classmethod
    def load(cls, path: str) -> "BuildingConfig":
        with open(path) as f:
            return cls.from_dict(json.load(f))
