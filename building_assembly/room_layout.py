"""Room layout data model -- room shapes arranged into a building plan.

Separted from the Tkinter editor so it can be used without GUI dependencies.
"""

import json
import math
import numpy as np
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple


# -- Wall openings (doors / windows / insets) ----------------------------------

OPENING_KINDS = ("door", "window", "inset", "cutout")

# Per-kind defaults applied at placement time.
# Sizes in meters. `depth` only applies to insets (non-through recess).
OPENING_DEFAULTS: Dict[str, Dict[str, float]] = {
    "door":   {"width": 0.9, "height": 2.1, "sill_height": 0.0, "depth": 0.0, "through": True},
    "window": {"width": 1.2, "height": 1.0, "sill_height": 0.9, "depth": 0.0, "through": True},
    "inset":  {"width": 0.6, "height": 0.6, "sill_height": 0.9, "depth": 0.1, "through": False},
    "cutout": {"width": 0.5, "height": 0.5, "sill_height": 0.5, "depth": 0.0, "through": True},
}

# Colors used by the editor and the assembly decal pass. RGBA, 0-255.
OPENING_COLORS: Dict[str, Tuple[int, int, int, int]] = {
    "door":   (74, 51, 37, 255),     # dark wood
    "window": (160, 200, 224, 255),  # translucent-looking light blue
    "inset":  (122, 122, 122, 255),  # medium gray
    "cutout": (34, 34, 34, 255),     # near-black (through)
}


@dataclass
class Opening:
    """A door / window / inset / cutout on one wall of a RoomShape.

    `wall_idx` is the edge index in the room's *local* polygon
    (`RoomShape.polygon`). `t_center` is the normalized center position along
    that edge (0 = start vertex, 1 = end vertex). `width` is in meters and
    must fit within the wall length.

    Sizes are stored in meters. `sill_height` is the distance from the floor
    to the bottom of the opening (0 for doors). `depth` is non-zero only for
    insets (non-through recesses); everything else has `through=True`.
    """
    kind: str
    wall_idx: int
    t_center: float
    width: float
    height: float
    sill_height: float = 0.0
    depth: float = 0.0
    through: bool = True

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "wall_idx": self.wall_idx,
            "t_center": self.t_center,
            "width": self.width,
            "height": self.height,
            "sill_height": self.sill_height,
            "depth": self.depth,
            "through": self.through,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Opening":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

    @classmethod
    def make_default(cls, kind: str, wall_idx: int, t_center: float) -> "Opening":
        """Create an opening with the default size/sill for the given kind."""
        if kind not in OPENING_KINDS:
            raise ValueError(f"Unknown opening kind: {kind!r}")
        d = OPENING_DEFAULTS[kind]
        return cls(
            kind=kind,
            wall_idx=wall_idx,
            t_center=float(t_center),
            width=float(d["width"]),
            height=float(d["height"]),
            sill_height=float(d["sill_height"]),
            depth=float(d["depth"]),
            through=bool(d["through"]),
        )

    def span_on_wall(self, wall_length: float) -> Tuple[float, float]:
        """(t_start, t_end) normalized span this opening occupies on its wall."""
        if wall_length <= 0:
            return (self.t_center, self.t_center)
        half = (self.width / 2.0) / wall_length
        return (self.t_center - half, self.t_center + half)


def can_place_opening(
    wall_length: float,
    existing: List[Opening],
    wall_idx: int,
    new_t_center: float,
    new_width: float,
    min_gap: float = 0.01,
) -> Tuple[bool, str]:
    """Check whether a new opening fits on a wall without overlap.

    Returns (ok, reason). Rules:
      - new opening must fit within the wall (width <= wall_length)
      - the new span (t_start, t_end) must stay inside [0, 1]
      - must not overlap any existing opening on the same wall
      - the gap to any existing opening must be >= min_gap / wall_length
        (normalized), i.e. at least `min_gap` meters.
    """
    if wall_length <= 0:
        return False, f"wall length {wall_length:.3f} is too small"
    if new_width <= 0:
        return False, f"opening width {new_width:.3f} is invalid"
    if new_width > wall_length:
        return False, (f"opening width {new_width:.2f} m exceeds wall length "
                       f"{wall_length:.2f} m")

    half = (new_width / 2.0) / wall_length
    t_start = new_t_center - half
    t_end = new_t_center + half
    if t_start < 0 or t_end > 1:
        return False, "opening extends past the wall end -- move toward center"

    min_gap_norm = min_gap / wall_length if wall_length > 0 else 0.0
    for opn in existing:
        if opn.wall_idx != wall_idx:
            continue
        ex_start, ex_end = opn.span_on_wall(wall_length)
        # Overlap: [t_start, t_end] vs [ex_start, ex_end]
        gap = max(ex_start - t_end, t_start - ex_end)
        if gap < min_gap_norm - 1e-9:
            if gap < -1e-9:
                return False, (f"overlaps existing {opn.kind} at "
                               f"t={opn.t_center:.2f}")
            return False, (f"gap to existing {opn.kind} is "
                           f"{gap * wall_length * 1000:.0f} mm; "
                           f"need >= {min_gap * 1000:.0f} mm")
    return True, "ok"


@dataclass
class RoomShape:
    """A room's detected polygon with metadata, positioned in the layout."""
    room_id: str
    label: str
    polygon: List[List[float]]   # [[x, z], ...] in room-local coords
    area: float = 0.0
    n_walls: int = 0
    wall_lengths: List[float] = field(default_factory=list)
    scan_path: Optional[str] = None
    legend_path: Optional[str] = None

    # Layout position (user-set via drag-and-drop)
    position: List[float] = field(default_factory=lambda: [0.0, 0.0])  # [x, z] offset
    rotation_deg: float = 0.0
    rotation_center: Optional[List[float]] = None  # fixed rotation pivot

    # Sketch-mode fields (placeholder rectangles before scans exist)
    is_sketch: bool = False
    sketch_size: Optional[List[float]] = None  # [width, depth] in meters
    fit_residual: Optional[float] = None       # RMS vertex-to-edge error from scan->sketch fit

    # Wall openings (doors / windows / insets / cutouts)
    openings: List[Opening] = field(default_factory=list)

    def __post_init__(self):
        """Set rotation center from initial polygon if not provided."""
        if self.rotation_center is None and self.polygon:
            pts = np.array(self.polygon, dtype=np.float64)
            self.rotation_center = pts.mean(axis=0).tolist()

    @property
    def transformed_polygon(self) -> np.ndarray:
        """Polygon vertices after applying position and rotation."""
        pts = np.array(self.polygon, dtype=np.float64)
        # Use fixed rotation center so editing vertices doesn't drift others
        if self.rotation_center:
            center = np.array(self.rotation_center, dtype=np.float64)
        else:
            center = pts.mean(axis=0)

        if self.rotation_deg != 0:
            angle = np.radians(self.rotation_deg)
            cos_a, sin_a = np.cos(angle), np.sin(angle)
            rel = pts - center
            rotated = np.zeros_like(rel)
            rotated[:, 0] = rel[:, 0] * cos_a - rel[:, 1] * sin_a
            rotated[:, 1] = rel[:, 0] * sin_a + rel[:, 1] * cos_a
            pts = rotated + center

        pts[:, 0] += self.position[0]
        pts[:, 1] += self.position[1]
        return pts

    @property
    def centroid(self) -> List[float]:
        tp = self.transformed_polygon
        return tp.mean(axis=0).tolist()

    @property
    def bounds(self) -> Tuple[float, float, float, float]:
        """(x_min, z_min, x_max, z_max) after transform."""
        tp = self.transformed_polygon
        return (float(tp[:, 0].min()), float(tp[:, 1].min()),
                float(tp[:, 0].max()), float(tp[:, 1].max()))

    @property
    def edges(self) -> List[Tuple[np.ndarray, np.ndarray]]:
        """List of (start, end) edge pairs from transformed polygon."""
        tp = self.transformed_polygon
        return [(tp[i], tp[(i + 1) % len(tp)]) for i in range(len(tp))]

    def to_dict(self) -> dict:
        return {
            "room_id": self.room_id,
            "label": self.label,
            "polygon": self.polygon,
            "area": self.area,
            "n_walls": self.n_walls,
            "wall_lengths": self.wall_lengths,
            "scan_path": self.scan_path,
            "legend_path": self.legend_path,
            "position": self.position,
            "rotation_deg": self.rotation_deg,
            "rotation_center": self.rotation_center,
            "is_sketch": self.is_sketch,
            "sketch_size": self.sketch_size,
            "fit_residual": self.fit_residual,
            "openings": [o.to_dict() for o in self.openings],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "RoomShape":
        kwargs = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        if "openings" in kwargs and kwargs["openings"] is not None:
            kwargs["openings"] = [Opening.from_dict(o) for o in kwargs["openings"]]
        return cls(**kwargs)


@dataclass
class RoomLayout:
    """A collection of room shapes arranged into a building layout."""
    rooms: List[RoomShape] = field(default_factory=list)
    label: str = "Layout"
    ceiling_height: float = 2.8

    def to_dict(self) -> dict:
        return {
            "label": self.label,
            "ceiling_height": self.ceiling_height,
            "rooms": [r.to_dict() for r in self.rooms],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "RoomLayout":
        rooms = [RoomShape.from_dict(r) for r in d.get("rooms", [])]
        return cls(
            rooms=rooms,
            label=d.get("label", "Layout"),
            ceiling_height=d.get("ceiling_height", 2.8),
        )

    def save(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str) -> "RoomLayout":
        with open(path) as f:
            return cls.from_dict(json.load(f))


def make_sketch_rectangle(
    room_id: str,
    label: str,
    center: Tuple[float, float],
    size: Tuple[float, float],
    rotation_deg: float = 0.0,
) -> RoomShape:
    """Build a sketch-mode placeholder RoomShape.

    The polygon is a rectangle of `size` = (width, depth) in *room-local*
    coords, centered at (0, 0). The layout `position` carries the world
    location `center`, and `rotation_deg` is applied at render time through
    `transformed_polygon`. This matches how scan-based RoomShapes behave,
    so the same drag/rotate/snap code path works unchanged.
    """
    w, d = float(size[0]), float(size[1])
    hx, hz = w / 2, d / 2
    polygon = [[-hx, -hz], [hx, -hz], [hx, hz], [-hx, hz]]
    return RoomShape(
        room_id=room_id,
        label=label,
        polygon=polygon,
        area=w * d,
        n_walls=4,
        wall_lengths=[w, d, w, d],
        position=[float(center[0]), float(center[1])],
        rotation_deg=float(rotation_deg),
        is_sketch=True,
        sketch_size=[w, d],
    )


def fit_scan_to_sketch(
    sketch: RoomShape,
    scan_polygon: List[List[float]],
    allow_scale: bool = True,
) -> dict:
    """Best-fit 2D transform (scale + rotate + translate) from scan to sketch.

    The scan polygon arrives in its own room-local frame (whatever
    mesh-from-images produced). The sketch is also in room-local coords
    with a `position` and `rotation_deg` for world placement.

    This function returns:
        - new_polygon: scan polygon transformed into the sketch's *room-local*
          frame (so assigning it to a RoomShape with the sketch's position
          and rotation lands the scan in the right world spot).
        - new_position: the sketch's position (unchanged).
        - new_rotation_deg: the sketch's rotation (unchanged).
        - scale: uniform scale factor applied (1.0 if allow_scale=False).
        - residual: RMS distance from scan vertices to the sketch rectangle
          edges after transform, in sketch-local units.
        - ok: True if the fit is within sanity limits.
        - reason: human-readable message for bad fits.

    The 180 deg ambiguity (rectangles are symmetric) is resolved by trying
    both orientations and keeping the one with the smaller residual.
    """
    if sketch.sketch_size is None or len(scan_polygon) < 3:
        return {"ok": False, "reason": "sketch has no size or scan polygon empty",
                "new_polygon": scan_polygon, "new_position": sketch.position[:],
                "new_rotation_deg": sketch.rotation_deg, "scale": 1.0,
                "residual": float("inf")}

    scan = np.asarray(scan_polygon, dtype=np.float64)
    sketch_pts = np.asarray(sketch.polygon, dtype=np.float64)

    # Step 1: center both polygons at origin.
    scan_c = scan.mean(axis=0)
    sketch_c = sketch_pts.mean(axis=0)  # should be ~(0,0) for a make_sketch_rectangle output

    # Step 2: principal axis alignment. Use the longest edge as the reference.
    def _longest_edge_angle(pts: np.ndarray) -> float:
        best_len = 0.0
        best_angle = 0.0
        n = len(pts)
        for i in range(n):
            v = pts[(i + 1) % n] - pts[i]
            L = float(np.linalg.norm(v))
            if L > best_len:
                best_len = L
                best_angle = float(np.degrees(np.arctan2(v[1], v[0])))
        return best_angle

    scan_angle = _longest_edge_angle(scan)
    sketch_angle = _longest_edge_angle(sketch_pts)

    # Step 3: uniform scale from polygon diameter (rotation-invariant,
    # unlike axis-aligned bbox diagonal).
    def _diameter(pts: np.ndarray) -> float:
        diffs = pts[:, None, :] - pts[None, :, :]
        return float(np.sqrt((diffs ** 2).sum(axis=2).max()))

    scan_diam = _diameter(scan)
    sketch_diam = _diameter(sketch_pts)
    if allow_scale and scan_diam > 1e-6:
        scale = sketch_diam / scan_diam
    else:
        scale = 1.0

    def _apply(pts: np.ndarray, angle_deg: float, s: float) -> np.ndarray:
        a = np.radians(angle_deg)
        cos_a, sin_a = np.cos(a), np.sin(a)
        centered = (pts - scan_c) * s
        rotated = np.column_stack([
            centered[:, 0] * cos_a - centered[:, 1] * sin_a,
            centered[:, 0] * sin_a + centered[:, 1] * cos_a,
        ])
        return rotated + sketch_c

    def _residual(transformed: np.ndarray, rect: np.ndarray) -> float:
        # RMS distance from transformed vertices to the rectangle's 4 edges.
        total = 0.0
        n_rect = len(rect)
        for p in transformed:
            best = float("inf")
            for i in range(n_rect):
                a = rect[i]
                b = rect[(i + 1) % n_rect]
                ab = b - a
                L2 = float(np.dot(ab, ab))
                if L2 < 1e-12:
                    continue
                t = float(np.clip(np.dot(p - a, ab) / L2, 0.0, 1.0))
                proj = a + t * ab
                d = float(np.linalg.norm(p - proj))
                if d < best:
                    best = d
            total += best ** 2
        return float(np.sqrt(total / len(transformed)))

    best = None
    for flip in (0.0, 180.0):
        delta = (sketch_angle - scan_angle) + flip
        t = _apply(scan, delta, scale)
        r = _residual(t, sketch_pts)
        if best is None or r < best[1]:
            best = (t, r, delta)

    new_polygon_arr, residual, _ = best
    new_polygon = new_polygon_arr.tolist()

    # Sanity: reject wildly extreme scale.
    ok = True
    reason = "ok"
    if allow_scale and (scale > 3.0 or scale < 1.0 / 3.0):
        ok = False
        reason = f"scale {scale:.2f} outside [0.33, 3.0] -- verify sketch vs scan size"

    return {
        "ok": ok,
        "reason": reason,
        "new_polygon": new_polygon,
        "new_position": sketch.position[:],
        "new_rotation_deg": sketch.rotation_deg,
        "scale": float(scale),
        "residual": float(residual),
    }


def apply_fit_to_sketch(
    sketch: RoomShape,
    fit_result: dict,
    scan_path: Optional[str] = None,
    legend_path: Optional[str] = None,
) -> None:
    """Replace a sketch's polygon with a fitted scan polygon in place.

    Clears is_sketch, sets scan/legend paths, records residual, and resets
    rotation_center so `transformed_polygon` recomputes the pivot from the
    new polygon centroid.
    """
    sketch.polygon = [list(map(float, p)) for p in fit_result["new_polygon"]]
    sketch.rotation_center = None  # recompute from new polygon on next access
    sketch.is_sketch = False
    sketch.fit_residual = float(fit_result["residual"])
    if scan_path:
        sketch.scan_path = scan_path
    if legend_path:
        sketch.legend_path = legend_path


def match_sketches_to_scans(
    sketches: List[RoomShape],
    scan_rooms: List[RoomShape],
) -> Tuple[List[Tuple[RoomShape, RoomShape]], List[RoomShape], List[RoomShape]]:
    """Match sketches to scan rooms by room_id, then by label.

    Returns (matched, unmatched_sketches, unmatched_scans) where matched is
    a list of (sketch, scan) pairs.
    """
    sketch_by_id: Dict[str, RoomShape] = {s.room_id: s for s in sketches}
    scan_by_id: Dict[str, RoomShape] = {s.room_id: s for s in scan_rooms}

    matched: List[Tuple[RoomShape, RoomShape]] = []
    used_scan_ids: set = set()

    # 1) Exact room_id match
    for rid, sk in sketch_by_id.items():
        if rid in scan_by_id:
            matched.append((sk, scan_by_id[rid]))
            used_scan_ids.add(rid)

    # 2) Fuzzy label match (case-insensitive, whitespace-insensitive)
    def _norm(s: str) -> str:
        return "".join(s.lower().split())

    matched_sketch_ids = {m[0].room_id for m in matched}
    remaining_scans = [s for s in scan_rooms if s.room_id not in used_scan_ids]
    for sk in sketches:
        if sk.room_id in matched_sketch_ids:
            continue
        for sc in remaining_scans:
            if sc.room_id in used_scan_ids:
                continue
            if _norm(sk.label) == _norm(sc.label):
                matched.append((sk, sc))
                used_scan_ids.add(sc.room_id)
                matched_sketch_ids.add(sk.room_id)
                break

    unmatched_sketches = [s for s in sketches if s.room_id not in matched_sketch_ids]
    unmatched_scans = [s for s in scan_rooms if s.room_id not in used_scan_ids]
    return matched, unmatched_sketches, unmatched_scans


def import_rooms_from_scans(
    scans_dir: str,
    apply_scale: bool = True,
) -> List[RoomShape]:
    """Discover room legends and create RoomShape objects.

    If `apply_scale` is True (default), each room's `scale_to_meters`
    (from its `room_legend.json` scale block) is applied to the polygon,
    wall_lengths, and area. Rooms without a scale block default to 1.0
    (backward-compatible with legacy legends).
    """
    rooms = []
    root = Path(scans_dir)

    for d in sorted(root.iterdir()):
        if not d.is_dir():
            continue
        legend_path = d / "room_legend.json"
        if not legend_path.exists():
            continue

        try:
            with open(legend_path) as f:
                legend = json.load(f)
            room = legend.get("room", {})
            polygon = room.get("polygon_2d", [])
            if len(polygon) < 3:
                continue

            # Scale factor from the legend's scale block. 1.0 if missing.
            scale = 1.0
            if apply_scale:
                scale_block = legend.get("scale") or {}
                try:
                    scale = float(scale_block.get("scale_to_meters", 1.0))
                except (TypeError, ValueError):
                    scale = 1.0

            if scale != 1.0:
                polygon = [[p[0] * scale, p[1] * scale] for p in polygon]

            area = float(room.get("floor_area", 0.0)) * (scale * scale)
            wall_lengths = [float(wl) * scale for wl in room.get("wall_lengths", [])]

            scan_path = None
            for name in ["room_annotated.ply", "room_design_refined.ply", "room_design.ply"]:
                candidate = d / name
                if candidate.exists():
                    scan_path = str(candidate)
                    break

            rooms.append(RoomShape(
                room_id=d.name,
                label=d.name.replace("_", " ").replace("img ", "Room ").title(),
                polygon=polygon,
                area=area,
                n_walls=room.get("n_walls", 0),
                wall_lengths=wall_lengths,
                scan_path=scan_path,
                legend_path=str(legend_path),
            ))
        except (json.JSONDecodeError, KeyError):
            continue

    return rooms


def auto_layout(rooms: List[RoomShape], spacing: float = 1.0) -> List[RoomShape]:
    """Arrange rooms in a row for initial display."""
    x_offset = 0.0
    for room in rooms:
        pts = np.array(room.polygon)
        extent = pts.max(axis=0) - pts.min(axis=0)
        center = pts.mean(axis=0)
        room.position = [x_offset - center[0] + extent[0] / 2,
                         -center[1] + extent[1] / 2]
        x_offset += extent[0] + spacing
    return rooms


def delete_edge_safe(polygon: List[List[float]], edge_idx: int) -> dict:
    """Attempt to delete an edge from a polygon with safety checks.

    Deleting an edge removes the edge and merges its two endpoints into
    one vertex (the midpoint). The adjacent edges connect to this new point.

    Safety checks:
    - Polygon must have > 3 vertices after deletion (minimum triangle)
    - Post-deletion area must be > 10% of pre-deletion area (no collapse)
    - Post-deletion winding must stay consistent (no self-intersection)

    Args:
        polygon: List of [x, z] points (closed polygon).
        edge_idx: Index of the edge to delete (edge from polygon[i] to polygon[i+1]).

    Returns:
        Dict with:
            "ok": bool -- True if deletion is safe
            "new_polygon": List[List[float]] -- polygon after deletion (if ok)
            "reason": str -- why deletion was blocked (if not ok)
            "area_before": float -- area before deletion
            "area_after": float -- area after deletion (0 if blocked)
    """
    import cv2

    n = len(polygon)
    if n <= 3:
        return {"ok": False, "reason": "Cannot delete -- need at least 3 vertices",
                "new_polygon": polygon, "area_before": 0, "area_after": 0}

    pts = np.array(polygon, dtype=np.float32).reshape(-1, 1, 2)
    area_before = float(cv2.contourArea(pts))

    # Remove one of the two edge vertices (keep the other, effectively
    # merging the adjacent edges). Remove vertex at edge_idx+1 so that
    # the edge from [edge_idx] to [edge_idx+1] collapses.
    j = (edge_idx + 1) % n
    new_polygon = [list(p) for i, p in enumerate(polygon) if i != j]

    if len(new_polygon) < 3:
        return {"ok": False, "reason": "Would leave fewer than 3 vertices",
                "new_polygon": polygon, "area_before": area_before, "area_after": 0}

    new_pts = np.array(new_polygon, dtype=np.float32).reshape(-1, 1, 2)
    area_after = float(cv2.contourArea(new_pts))

    # Area collapse check
    if area_before > 0 and area_after < area_before * 0.1:
        return {"ok": False,
                "reason": f"Area would collapse from {area_before:.1f} to {area_after:.1f} "
                          f"({area_after/area_before*100:.0f}%)",
                "new_polygon": new_polygon, "area_before": area_before,
                "area_after": area_after}

    # Winding order check -- area should stay positive (CCW)
    # If it flips to negative, the polygon self-intersected
    if area_before > 1.0 and area_after < 0:
        return {"ok": False, "reason": "Deletion would invert polygon winding",
                "new_polygon": new_polygon, "area_before": area_before,
                "area_after": area_after}

    return {"ok": True, "reason": "safe",
            "new_polygon": new_polygon, "area_before": area_before,
            "area_after": area_after}


def line_intersect(a1, a2, b1, b2):
    """Compute intersection of two infinite 2D lines.

    Line A passes through a1->a2, line B passes through b1->b2.
    Returns the intersection point as np.ndarray, or None if parallel.
    """
    a1, a2, b1, b2 = (np.asarray(p, dtype=np.float64) for p in (a1, a2, b1, b2))
    da = a2 - a1
    db = b2 - b1
    denom = da[0] * db[1] - da[1] * db[0]
    if abs(denom) < 1e-10:
        return None
    t = ((b1[0] - a1[0]) * db[1] - (b1[1] - a1[1]) * db[0]) / denom
    return a1 + t * da


def smooth_layout_gaps(
    rooms: List[RoomShape],
    max_gap: float = 0.5,
    max_overlap: float = 0.5,
) -> dict:
    """Close small gaps and resolve small overlaps between adjacent rooms.

    For each pair of near-parallel edges between different rooms:
    - Gap (0 < dist < max_gap): move both edges to the midline
    - Overlap (-max_overlap < dist < 0): move both edges to the midline
    - Exact (|dist| < 0.01): already aligned, skip

    Only adjusts the two vertices of each involved edge. Other vertices
    stay fixed -- room shape is preserved, only the shared boundary shifts.

    Args:
        rooms: List of RoomShape with positions set.
        max_gap: Maximum gap distance to auto-close (meters).
        max_overlap: Maximum overlap distance to auto-resolve (meters).

    Returns:
        Dict with stats: n_gaps_closed, n_overlaps_resolved, adjustments list.
    """
    adjustments = []

    for i in range(len(rooms)):
        tp_i = rooms[i].transformed_polygon
        n_i = len(tp_i)
        for j in range(i + 1, len(rooms)):
            tp_j = rooms[j].transformed_polygon
            n_j = len(tp_j)

            for ei in range(n_i):
                a1, b1 = tp_i[ei], tp_i[(ei + 1) % n_i]
                d1 = b1 - a1
                l1 = np.linalg.norm(d1)
                if l1 < 0.1:
                    continue
                d1n = d1 / l1
                normal = np.array([-d1n[1], d1n[0]])

                for ej in range(n_j):
                    a2, b2 = tp_j[ej], tp_j[(ej + 1) % n_j]
                    d2 = b2 - a2
                    l2 = np.linalg.norm(d2)
                    if l2 < 0.1:
                        continue

                    # Parallel check
                    dot = abs(np.dot(d1n, d2 / l2))
                    if dot < 0.9:
                        continue

                    # Perpendicular distance (signed: positive = gap, negative = overlap)
                    m1, m2 = (a1 + b1) / 2, (a2 + b2) / 2
                    perp_dist = float(np.dot(m2 - m1, normal))

                    # Check overlap along edge direction
                    along_dist = abs(float(np.dot(m2 - m1, d1n)))
                    if along_dist > max(l1, l2):
                        continue

                    # Skip if already aligned
                    if abs(perp_dist) < 0.01:
                        continue

                    # Skip if too far
                    if perp_dist > max_gap or perp_dist < -max_overlap:
                        continue

                    # Fix: move each edge halfway to the midline
                    half_fix = perp_dist / 2.0

                    # Move room i's edge outward by half_fix along normal
                    _shift_edge_local(rooms[i], ei, normal * half_fix)
                    # Move room j's edge inward by half_fix along normal
                    _shift_edge_local(rooms[j], ej, -normal * half_fix)

                    adj_type = "gap" if perp_dist > 0 else "overlap"
                    adjustments.append({
                        "room_a": rooms[i].room_id, "edge_a": ei,
                        "room_b": rooms[j].room_id, "edge_b": ej,
                        "type": adj_type, "distance": round(perp_dist, 3),
                        "correction": round(half_fix, 3),
                    })

    # Recompute transformed polygons are automatic (property)
    n_gaps = sum(1 for a in adjustments if a["type"] == "gap")
    n_overlaps = sum(1 for a in adjustments if a["type"] == "overlap")

    return {
        "n_gaps_closed": n_gaps,
        "n_overlaps_resolved": n_overlaps,
        "n_total": len(adjustments),
        "adjustments": adjustments,
    }


def _shift_edge_local(room: RoomShape, edge_idx: int, world_shift: np.ndarray):
    """Shift an edge's two vertices in local coords by a world-space vector."""
    # Convert world shift to local (rotation only)
    if room.rotation_deg != 0:
        angle = np.radians(-room.rotation_deg)
        cos_a, sin_a = np.cos(angle), np.sin(angle)
        local_shift = np.array([
            world_shift[0] * cos_a - world_shift[1] * sin_a,
            world_shift[0] * sin_a + world_shift[1] * cos_a,
        ])
    else:
        local_shift = world_shift

    n = len(room.polygon)
    room.polygon[edge_idx] = [
        room.polygon[edge_idx][0] + float(local_shift[0]),
        room.polygon[edge_idx][1] + float(local_shift[1]),
    ]
    j = (edge_idx + 1) % n
    room.polygon[j] = [
        room.polygon[j][0] + float(local_shift[0]),
        room.polygon[j][1] + float(local_shift[1]),
    ]


def auto_align_rooms(rooms: List[RoomShape]):
    """Auto-rotate each room so its topmost longest wall is horizontal.

    For each room, scores every edge by: length * midpoint_height.
    The edge with the highest score (long + high) is the "top wall".
    Rotates the room so that edge is perfectly horizontal.
    """
    for room in rooms:
        pts = np.array(room.polygon, dtype=np.float64)
        if len(pts) < 3:
            continue

        z_range = pts[:, 1].max() - pts[:, 1].min()
        if z_range < 0.01:
            continue

        best_score = 0
        best_angle = 0

        for i in range(len(pts)):
            j = (i + 1) % len(pts)
            p1, p2 = pts[i], pts[j]
            edge_vec = p2 - p1
            length = float(np.linalg.norm(edge_vec))
            if length < 0.1:
                continue

            # Score: length * normalized midpoint height (0-1)
            midpoint_z = (p1[1] + p2[1]) / 2
            height_norm = (midpoint_z - pts[:, 1].min()) / z_range
            score = length * height_norm

            if score > best_score:
                best_score = score
                best_angle = float(np.degrees(np.arctan2(edge_vec[1], edge_vec[0])))

        if abs(best_angle) > 0.5:
            room.rotation_deg = (room.rotation_deg - best_angle) % 360


def find_snap_edges(
    moving_room: RoomShape,
    other_rooms: List[RoomShape],
    tolerance: float = 0.5,
) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Find parallel edges between moving room and other rooms.

    Returns list of (shift_vector, moving_edge_mid, other_edge_mid) for
    each snap candidate.
    """
    candidates = []
    moving_edges = moving_room.edges

    for other in other_rooms:
        if other is moving_room:
            continue
        other_edges = other.edges

        for mi, mj in moving_edges:
            m_dir = mj - mi
            m_len = np.linalg.norm(m_dir)
            if m_len < 0.1:
                continue
            m_dir_n = m_dir / m_len
            m_normal = np.array([-m_dir_n[1], m_dir_n[0]])

            for oi, oj in other_edges:
                o_dir = oj - oi
                o_len = np.linalg.norm(o_dir)
                if o_len < 0.1:
                    continue

                # Parallel check
                dot = abs(np.dot(m_dir_n, o_dir / o_len))
                if dot < 0.95:
                    continue

                m_mid = (mi + mj) / 2
                o_mid = (oi + oj) / 2

                # Perpendicular distance
                perp_dist = np.dot(o_mid - m_mid, m_normal)
                if abs(perp_dist) > tolerance:
                    continue

                # Check overlap along edge direction
                proj_dist = abs(np.dot(o_mid - m_mid, m_dir_n))
                if proj_dist > max(m_len, o_len):
                    continue

                shift = m_normal * perp_dist
                candidates.append((shift, m_mid, o_mid))

    return candidates


def apply_best_snap(room: RoomShape, other_rooms: List[RoomShape],
                    tolerance: float = 0.5) -> bool:
    """Snap room to the nearest parallel edge. Returns True if snapped."""
    candidates = find_snap_edges(room, other_rooms, tolerance)
    if not candidates:
        return False

    # Pick the smallest shift
    best = min(candidates, key=lambda c: np.linalg.norm(c[0]))
    shift = best[0]
    room.position[0] += float(shift[0])
    room.position[1] += float(shift[1])
    return True
