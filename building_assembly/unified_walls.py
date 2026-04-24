"""Unified wall mesh -- builds every piece of wall material (room walls,
shared walls between rooms, exterior perimeter) as one continuous 3D mesh.

Why one mesh:
    Previous approach built three independent meshes (room walls, exterior
    ring, shared-wall segments). Making opening cuts line up visually
    across all three was fragile. Here, a single 2D "wall material" polygon
    is extruded in multi-band passes with 3D opening cutters subtracted --
    so an opening naturally goes through every bit of wall it crosses.

Model:
    - Room polygons = interior (inner face) of each room, as scanned.
    - `interior_thickness` = total thickness of walls between rooms.
    - `exterior_thickness` = total thickness of the outer perimeter wall.
    - Each room contributes a wall ring of `interior_thickness`
      CENTERED on its polygon edge (so adjacent rooms share one wall of
      thickness `interior_thickness`, not two).
    - Additional exterior perimeter = `exterior_thickness - interior_thickness/2`
      outward of the room union, matching a user-provided total exterior
      wall thickness.

2D wall polygon construction:
    interior_spaces = union(room.buffer(-interior_thickness/2))
    outer_face     = union(rooms).buffer(exterior_thickness - interior_thickness/2)
    wall_polygon   = outer_face - interior_spaces
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass
class WallConfig:
    """Configuration for the unified wall system."""
    interior_thickness: float = 0.12     # total thickness of walls between rooms
    exterior_thickness: float = 0.4064   # total thickness of outer perimeter wall
    cap_top: bool = True
    exterior_color: Tuple[int, int, int, int] = (180, 180, 180, 255)
    interior_color: Tuple[int, int, int, int] = (200, 200, 200, 255)
    simplify_tolerance: float = 0.01
    # Whether to use this unified builder instead of the legacy piecewise
    # extrusion. Gate flag so we can A/B test during migration.
    use_unified: bool = False

    def to_dict(self) -> dict:
        return {
            "interior_thickness": self.interior_thickness,
            "exterior_thickness": self.exterior_thickness,
            "cap_top": self.cap_top,
            "exterior_color": list(self.exterior_color),
            "interior_color": list(self.interior_color),
            "simplify_tolerance": self.simplify_tolerance,
            "use_unified": self.use_unified,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "WallConfig":
        return cls(
            interior_thickness=d.get("interior_thickness", 0.12),
            exterior_thickness=d.get("exterior_thickness", 0.4064),
            cap_top=d.get("cap_top", True),
            exterior_color=tuple(d.get("exterior_color", [180, 180, 180, 255])),
            interior_color=tuple(d.get("interior_color", [200, 200, 200, 255])),
            simplify_tolerance=d.get("simplify_tolerance", 0.01),
            use_unified=d.get("use_unified", False),
        )


# -- 2D wall polygon ----------------------------------------------------------


def compute_wall_polygon(
    room_polygons: List[np.ndarray],
    interior_thickness: float,
    exterior_thickness: float,
    simplify_tolerance: float = 0.01,
):
    """Compute the 2D polygon representing all wall material.

    Args:
        room_polygons: list of Nx2 arrays, each a transformed room polygon.
        interior_thickness: total wall thickness between rooms.
        exterior_thickness: total thickness of outer perimeter wall.
        simplify_tolerance: small buffer radius (meters) used to absorb
            float-precision slivers. 0 disables.

    Returns:
        A shapely (Multi)Polygon for wall material. None if no geometry.
    """
    from shapely.geometry import Polygon
    from shapely.ops import unary_union

    int_half = interior_thickness / 2.0
    # The added outer layer beyond each room's half-interior-wall. Must be
    # positive; clamp if user provided exterior_thickness too small.
    outer_add = max(exterior_thickness - int_half, 0.01)

    rooms: List[Polygon] = []
    interiors: List[Polygon] = []
    for pts in room_polygons:
        arr = np.asarray(pts, dtype=np.float64)
        if arr.shape[0] < 3:
            continue
        try:
            p = Polygon(arr)
            if not p.is_valid:
                p = p.buffer(0)
            if p.is_empty or p.area <= 0:
                continue
            rooms.append(p)
            shrunk = p.buffer(-int_half, join_style=2)
            if not shrunk.is_empty and shrunk.area > 0:
                interiors.append(shrunk)
        except Exception:
            continue

    if not rooms:
        return None

    union_rooms = unary_union(rooms)
    if simplify_tolerance > 0:
        eps = simplify_tolerance
        union_rooms = union_rooms.buffer(+eps, join_style=2).buffer(-eps, join_style=2)

    inner_face = unary_union(interiors) if interiors else None
    outer_face = union_rooms.buffer(outer_add, join_style=2)

    if inner_face is None or inner_face.is_empty:
        wall = outer_face
    else:
        wall = outer_face.difference(inner_face)

    if wall.is_empty:
        return None
    return wall


# -- Opening cutters and Y bands ----------------------------------------------


def _build_opening_cutter_2d(opening: dict, half_l: float):
    """Build the 2D footprint of an opening -- a rectangle centered on the
    opening's world XY, extended +/-half_l along the wall-perpendicular axis
    so it cleanly punches through any wall the opening crosses.
    """
    from shapely.geometry import Polygon
    c = np.asarray(opening["center_xy"], dtype=np.float64)
    d = np.asarray(opening["wall_dir"], dtype=np.float64)
    perp = np.array([-d[1], d[0]])
    half_w = opening["width"] / 2.0
    corners = [
        c - half_w * d - half_l * perp,
        c + half_w * d - half_l * perp,
        c + half_w * d + half_l * perp,
        c - half_w * d + half_l * perp,
    ]
    return Polygon(corners)


def _y_bands(openings: List[dict], ceiling_height: float):
    """Y-bands stacked at each opening's sill/top. Same algorithm used by
    the legacy exterior_wall module."""
    breaks = {0.0, float(ceiling_height)}
    for op in openings:
        sill = max(0.0, op["sill"])
        top = min(float(ceiling_height), op["top"])
        if top <= sill:
            continue
        breaks.add(sill)
        breaks.add(top)
    sorted_breaks = sorted(breaks)
    bands = []
    for i in range(len(sorted_breaks) - 1):
        y_low = sorted_breaks[i]
        y_high = sorted_breaks[i + 1]
        if y_high - y_low < 1e-6:
            continue
        active = [op for op in openings
                  if op["sill"] < y_high and op["top"] > y_low]
        bands.append((y_low, y_high, active))
    return bands


# -- 3D extrusion -------------------------------------------------------------


def _extrude_polygon_sides(poly, y_low: float, y_high: float):
    """Extrude a shapely Polygon's boundary loops into vertical side-wall
    triangles between y=y_low and y=y_high. No top/bottom cap.

    Handles both the exterior shell and any interior holes (room interiors)
    automatically -- each ring becomes vertical walls.
    """
    from shapely.geometry import Polygon

    if not isinstance(poly, Polygon):
        raise TypeError(f"Expected shapely Polygon, got {type(poly).__name__}")

    rings = [list(poly.exterior.coords)] + \
            [list(r.coords) for r in poly.interiors]

    verts: List[List[float]] = []
    faces: List[List[int]] = []

    for ring in rings:
        ring_pts = ring[:-1] if len(ring) > 1 and ring[0] == ring[-1] else ring
        if len(ring_pts) < 3:
            continue
        base = len(verts)
        n = len(ring_pts)
        for (x, z) in ring_pts:
            verts.append([float(x), float(y_low),  float(z)])
            verts.append([float(x), float(y_high), float(z)])
        for i in range(n):
            j = (i + 1) % n
            a = base + 2 * i
            b = base + 2 * j
            c = base + 2 * j + 1
            d = base + 2 * i + 1
            faces.append([a, b, c])
            faces.append([a, c, d])

    if not verts:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64)
    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def _cap_polygon(poly, height: float):
    """Triangulate a polygon at a fixed y = height -- the top/bottom cap.

    Uses trimesh.creation.extrude_polygon and pulls just the top face, so
    holes in the polygon (e.g. room interiors) and notches (e.g. opening
    cuts in the cap) are triangulated correctly.
    """
    import trimesh

    mesh = trimesh.creation.extrude_polygon(poly, height=height)
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)

    # Trimesh extrudes along +Z. Top face is at z ~= height.
    top_mask = np.isclose(verts[:, 2], height, atol=1e-6)
    top_tri_mask = top_mask[faces].all(axis=1)
    top_faces = faces[top_tri_mask]
    if len(top_faces) == 0:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64)

    used = np.unique(top_faces)
    remap = -np.ones(len(verts), dtype=np.int64)
    remap[used] = np.arange(len(used))
    top_faces = remap[top_faces]

    out_verts = verts[used].copy()
    # Reinterpret trimesh's (X, Y, z_extrude) as world (X, Y_world=height, Z_world=Y_trimesh).
    out_verts = np.column_stack([out_verts[:, 0],
                                  np.full(len(out_verts), height),
                                  out_verts[:, 1]])
    return out_verts, top_faces


# -- Main builder -------------------------------------------------------------


def _components(geom):
    """Iterate polygon components of a shapely geometry (Polygon or MultiPolygon)."""
    from shapely.geometry import Polygon, MultiPolygon
    if geom is None or geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom]
    if isinstance(geom, MultiPolygon):
        return [g for g in geom.geoms if isinstance(g, Polygon) and not g.is_empty]
    return [g for g in getattr(geom, "geoms", [])
            if isinstance(g, Polygon) and not g.is_empty]


def _build_room_floors_and_ceilings(
    layout, interior_thickness: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For each room, build floor + ceiling horizontal surfaces at the
    room's interior (polygon shrunk by interior_thickness/2).

    Returns (verts, faces, colors). Empty arrays if no rooms.
    """
    from shapely.geometry import Polygon
    import trimesh

    FLOOR_COLOR = np.array((160, 140, 120, 255), dtype=np.uint8)
    CEILING_COLOR = np.array((220, 220, 220, 255), dtype=np.uint8)

    all_v: List[np.ndarray] = []
    all_f: List[np.ndarray] = []
    all_c: List[np.ndarray] = []
    offset = 0

    for room in layout.rooms:
        poly2d = room.transformed_polygon
        if len(poly2d) < 3:
            continue
        try:
            shape = Polygon(poly2d).buffer(-interior_thickness / 2.0, join_style=2)
            if shape.is_empty:
                continue
        except Exception:
            continue

        # Floor + ceiling share triangulation -- extrude then take top/bottom.
        try:
            mesh = trimesh.creation.extrude_polygon(shape, height=layout.ceiling_height)
        except (ImportError, ValueError):
            continue
        v = np.asarray(mesh.vertices, dtype=np.float64)
        f = np.asarray(mesh.faces, dtype=np.int64)

        # trimesh extrudes along +Z; bottom z ~= 0, top z ~= ceiling_height.
        bot_mask = np.isclose(v[:, 2], 0.0, atol=1e-6)
        top_mask = np.isclose(v[:, 2], layout.ceiling_height, atol=1e-6)
        bot_tri = bot_mask[f].all(axis=1)
        top_tri = top_mask[f].all(axis=1)

        for tri_mask, y_target, color in (
            (bot_tri, 0.0, FLOOR_COLOR),
            (top_tri, float(layout.ceiling_height), CEILING_COLOR),
        ):
            tri = f[tri_mask]
            if len(tri) == 0:
                continue
            used = np.unique(tri)
            remap = -np.ones(len(v), dtype=np.int64)
            remap[used] = np.arange(len(used))
            rel_faces = remap[tri]
            rel_verts = np.column_stack([
                v[used, 0],
                np.full(len(used), y_target),
                v[used, 1],
            ])
            all_v.append(rel_verts)
            all_f.append(rel_faces + offset)
            all_c.append(np.tile(color, (len(rel_verts), 1)))
            offset += len(rel_verts)

    if not all_v:
        return (np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64),
                np.zeros((0, 4), dtype=np.uint8))
    return (np.concatenate(all_v), np.concatenate(all_f),
            np.concatenate(all_c))


def build_unified_wall_mesh(
    layout,
    config: WallConfig,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Build the entire wall system (room walls + shared walls + exterior
    perimeter) as one 3D mesh with openings cut through.

    Also emits per-room floor and ceiling surfaces so the room interiors
    aren't hollow.

    Returns (vertices, faces, colors, info).
    """
    from building_assembly.exterior_wall import collect_openings_world_frame

    room_polygons = [r.transformed_polygon for r in layout.rooms
                     if len(r.transformed_polygon) >= 3]

    wall_polygon = compute_wall_polygon(
        room_polygons,
        interior_thickness=config.interior_thickness,
        exterior_thickness=config.exterior_thickness,
        simplify_tolerance=config.simplify_tolerance,
    )

    empty = (np.zeros((0, 3), dtype=np.float64),
             np.zeros((0, 3), dtype=np.int64),
             np.zeros((0, 4), dtype=np.uint8),
             {"empty": True})
    if wall_polygon is None:
        empty[3]["reason"] = "no wall polygon produced"
        return empty

    openings_world = collect_openings_world_frame(layout.rooms)

    # Opening cutter half-length must clear any wall the opening crosses.
    # Use 2xmax(wall thickness) so a single rectangle punches through.
    cutter_half_l = max(config.exterior_thickness, config.interior_thickness) * 2.0

    opening_cutters = [(op, _build_opening_cutter_2d(op, cutter_half_l))
                       for op in openings_world]

    bands = (_y_bands(openings_world, layout.ceiling_height)
             if openings_world else [(0.0, layout.ceiling_height, [])])

    all_verts: List[np.ndarray] = []
    all_faces: List[np.ndarray] = []
    offset = 0
    n_openings_cut = 0
    cap_errors: List[str] = []

    for (y_low, y_high, active_ops) in bands:
        band_poly = wall_polygon
        for op in active_ops:
            cutter = next((c for (o, c) in opening_cutters if o is op), None)
            if cutter is None:
                continue
            band_poly = band_poly.difference(cutter)
            if band_poly.is_empty:
                break

        for part in _components(band_poly):
            v, f = _extrude_polygon_sides(part, y_low, y_high)
            if len(v) == 0:
                continue
            all_verts.append(v)
            all_faces.append(f + offset)
            offset += len(v)

    # Count how many openings the wall polygon overlaps at all -- a crude
    # "did the cut land on wall material" tally.
    for op in openings_world:
        cutter = next((c for (o, c) in opening_cutters if o is op), None)
        if cutter is not None and wall_polygon.intersects(cutter):
            n_openings_cut += 1

    # Top cap -- use the cut polygon at ceiling level so bird's-eye views
    # show holes matching the openings below.
    if config.cap_top:
        cap_poly = wall_polygon
        for op in openings_world:
            cutter = next((c for (o, c) in opening_cutters if o is op), None)
            if cutter is None:
                continue
            if cap_poly.is_empty:
                break
            cap_poly = cap_poly.difference(cutter)

        for part in _components(cap_poly):
            try:
                cv, cf = _cap_polygon(part, layout.ceiling_height)
            except (ImportError, ValueError) as exc:
                cap_errors.append(str(exc))
                continue
            if len(cv) > 0:
                all_verts.append(cv)
                all_faces.append(cf + offset)
                offset += len(cv)

    if not all_verts:
        empty[3]["reason"] = "no geometry produced from wall polygon"
        return empty

    verts = np.concatenate(all_verts, axis=0)
    faces = np.concatenate(all_faces, axis=0)

    # Uniform color for wall material. Per-face interior/exterior coloring
    # is a v2 follow-up; would need to classify each triangle's normal
    # direction against the nearest room centroid.
    colors = np.tile(np.asarray(config.exterior_color, dtype=np.uint8),
                     (len(verts), 1))

    # Per-room floors and ceilings -- otherwise rooms are hollow.
    fv, ff, fc = _build_room_floors_and_ceilings(
        layout, config.interior_thickness)
    if len(fv) > 0:
        wall_vert_count = len(verts)
        verts = np.concatenate([verts, fv], axis=0)
        faces = np.concatenate([faces, ff + wall_vert_count], axis=0)
        colors = np.concatenate([colors, fc], axis=0)

    info = {
        "empty": False,
        "mode": "unified",
        "interior_thickness": config.interior_thickness,
        "exterior_thickness": config.exterior_thickness,
        "wall_polygon_area": float(wall_polygon.area),
        "n_components": len(_components(wall_polygon)),
        "n_openings_cut": int(n_openings_cut),
        "n_vertices": int(len(verts)),
        "n_faces": int(len(faces)),
        "cap_top": config.cap_top,
    }
    if cap_errors:
        info["cap_skipped"] = True
        info["cap_error"] = cap_errors[0]
        print(f"    Unified wall: top cap skipped -- {cap_errors[0]}. "
              f"Install mapbox-earcut to enable.")
    return verts, faces, colors, info
