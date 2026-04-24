"""Exterior perimeter wall for building assembly.

Wraps the union of all room polygons with a continuous, configurable-thickness
outer wall so the building PLY reads as a finished shell.

The geometry is computed as a 2D polygon set operation and then extruded:

    1. footprint = union(room polygons)           -- inner edge of the wall
    2. outer     = footprint.buffer(thickness)    -- outer edge
    3. ring      = outer  footprint              -- the wall, as a 2D ring
    4. extrude ring to 3D between floor and ceiling (optional top cap)

Because it's a polygon set operation, T-junctions / corners / concave exterior
angles are handled by Shapely -- no intersection cleanup pass is needed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np


DEFAULT_COLOR: Tuple[int, int, int, int] = (180, 180, 180, 255)  # light grey
DEFAULT_THICKNESS_METERS: float = 0.4064  # 16 inches


@dataclass
class ExteriorWallConfig:
    """Config for exterior perimeter wall generation."""
    enabled: bool = True
    thickness: float = DEFAULT_THICKNESS_METERS
    cap_top: bool = True
    color: Tuple[int, int, int, int] = DEFAULT_COLOR
    simplify_tolerance: float = 0.01  # meters; absorbs float-arithmetic slivers
    merge_distance: float = 0.5       # meters; close inter-room gaps so the
                                      # exterior wraps the building as a whole
                                      # rather than each room individually.
                                      # Rooms farther apart than ~2xthis stay
                                      # as separate detached structures.

    def to_dict(self) -> dict:
        return {
            "enabled": self.enabled,
            "thickness": self.thickness,
            "cap_top": self.cap_top,
            "color": list(self.color),
            "simplify_tolerance": self.simplify_tolerance,
            "merge_distance": self.merge_distance,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ExteriorWallConfig":
        color = d.get("color", list(DEFAULT_COLOR))
        return cls(
            enabled=d.get("enabled", True),
            thickness=d.get("thickness", DEFAULT_THICKNESS_METERS),
            cap_top=d.get("cap_top", True),
            color=tuple(color),
            simplify_tolerance=d.get("simplify_tolerance", 0.01),
            merge_distance=d.get("merge_distance", 0.5),
        )


# -- 2D polygon computation ----------------------------------------------------


def compute_exterior_ring(
    room_polygons: List[np.ndarray],
    thickness: float,
    simplify_tolerance: float = 0.01,
    merge_distance: float = 0.5,
):
    """Compute the 2D exterior wall region from a list of transformed room
    polygons.

    Algorithm (all 2D polygon set operations):

        1. union     =  room_polygons
        2. smoothed  = union.buffer(+).buffer(-)        # close slivers
        3. closed    = smoothed.buffer(+m).buffer(-m)      # merge near rooms
        4. outer     = closed.buffer(thickness)            # outer edge
        5. ring      = outer  closed                      # wall region

    `closed` is the *building* footprint -- rooms separated by less than
    ~2xmerge_distance collapse into a single component so the exterior
    wraps the whole building rather than each room individually. Rooms
    placed far apart keep their own rings (detached structures).

    The inner edge of the ring is `closed` (not the raw `union`), so gaps
    between merged rooms remain *inside* the building as empty space -- not
    filled with wall material.

    Args:
        room_polygons: list of Nx2 arrays of (x, z) vertices in world coords.
        thickness: outward offset distance in meters.
        simplify_tolerance: small buffer radius (meters) used to absorb
            float-precision slivers. Set to 0 to disable.
        merge_distance: gap-closing radius (meters) for combining nearby
            rooms into a single building footprint. Set to 0 to disable.

    Returns:
        A shapely (Multi)Polygon representing the wall region. None if no
        valid geometry is produced.
    """
    from shapely.geometry import Polygon
    from shapely.ops import unary_union

    polys = []
    for pts in room_polygons:
        arr = np.asarray(pts, dtype=np.float64)
        if arr.shape[0] < 3:
            continue
        try:
            p = Polygon(arr)
            if not p.is_valid:
                p = p.buffer(0)  # standard self-intersection fix
            if p.is_empty or p.area <= 0:
                continue
            polys.append(p)
        except Exception:
            continue

    if not polys:
        return None

    union = unary_union(polys)

    # Close micro-gaps from float arithmetic without rounding sharp corners.
    if simplify_tolerance > 0:
        eps = float(simplify_tolerance)
        union = union.buffer(+eps, join_style=2).buffer(-eps, join_style=2)

    if union.is_empty:
        return None

    # Merge rooms that are close to each other so the perimeter wraps the
    # building, not individual rooms. `buffer(+m).buffer(-m)` is the standard
    # "morphological closing" pattern.
    if merge_distance > 0:
        m = float(merge_distance)
        closed = union.buffer(+m, join_style=2).buffer(-m, join_style=2)
    else:
        closed = union

    if closed.is_empty:
        return None

    # Mitred join keeps user-drawn right angles.
    outer = closed.buffer(float(thickness), join_style=2)
    # Inflate `closed` by a tiny epsilon (1 mm) before subtracting so the
    # exterior wall's inner face lands 1 mm *outside* the room polygon edge
    # rather than on it. Prevents renderer z-fighting / backface ordering
    # with the room walls (which sit on the room polygon edge).
    closed_offset = closed.buffer(+0.001, join_style=2)
    ring = outer.difference(closed_offset)

    if ring.is_empty:
        return None
    return ring


def compute_closed_footprint(
    room_polygons: List[np.ndarray],
    simplify_tolerance: float = 0.01,
    merge_distance: float = 0.5,
):
    """Internal helper: compute the morphologically-closed footprint of the
    room union.

    Returned geometry matches the `closed` shape used inside
    `compute_exterior_ring`, so callers building cutter polygons can compute
    distances from world-space points (opening centers) to the exterior
    wall's actual inner face.
    """
    from shapely.geometry import Polygon
    from shapely.ops import unary_union

    polys = []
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
            polys.append(p)
        except Exception:
            continue

    if not polys:
        return None

    union = unary_union(polys)
    if simplify_tolerance > 0:
        eps = float(simplify_tolerance)
        union = union.buffer(+eps, join_style=2).buffer(-eps, join_style=2)
    if union.is_empty:
        return None
    if merge_distance > 0:
        m = float(merge_distance)
        closed = union.buffer(+m, join_style=2).buffer(-m, join_style=2)
    else:
        closed = union
    return closed if not closed.is_empty else None


# -- 3D extrusion --------------------------------------------------------------


def _extrude_polygon_no_cap(poly, height: float, y_low: float = 0.0):
    """Extrude a 2D polygon vertically between y_low and (y_low + height),
    returning only the vertical side walls (no top or bottom cap).

    Used by build_exterior_wall; called once for the full ring (no openings)
    or per Y-band (with openings) to stack notched cross-sections.
    """
    from shapely.geometry import Polygon

    if isinstance(poly, Polygon):
        rings = [list(poly.exterior.coords)] + \
                [list(r.coords) for r in poly.interiors]
    else:
        raise TypeError(f"Expected shapely Polygon, got {type(poly).__name__}")

    verts: List[List[float]] = []
    faces: List[List[int]] = []
    y_top = float(y_low) + float(height)

    for ring in rings:
        # Shapely rings are closed -- drop the duplicated last vertex.
        ring_pts = ring[:-1] if len(ring) > 1 and ring[0] == ring[-1] else ring
        if len(ring_pts) < 3:
            continue
        base = len(verts)
        n = len(ring_pts)
        for (x, z) in ring_pts:
            verts.append([float(x), float(y_low), float(z)])
            verts.append([float(x), y_top,        float(z)])
        # Side quads (two tris each)
        for i in range(n):
            j = (i + 1) % n
            a = base + 2 * i        # bottom-i
            b = base + 2 * j        # bottom-j
            c = base + 2 * j + 1    # top-j
            d = base + 2 * i + 1    # top-i
            faces.append([a, b, c])
            faces.append([a, c, d])

    if not verts:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64)
    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def _cap_polygon(poly, height: float):
    """Triangulate a 2D polygon (possibly with holes) at a fixed height,
    using trimesh's extrusion (height->1 here is arbitrary; we take only the
    top face).
    """
    import trimesh

    # Use extrude_polygon with a tiny height and take just the top cap.
    # Simpler: extrude with the real height and take the top vertices/faces.
    mesh = trimesh.creation.extrude_polygon(poly, height=height)
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)

    # trimesh builds extrusions along +Z. Top vertices are the ones near z~=height.
    top_mask = np.isclose(verts[:, 2], height, atol=1e-6)
    top_tri_mask = top_mask[faces].all(axis=1)
    top_faces = faces[top_tri_mask]

    # Remap to only the vertices used by top faces.
    used = np.unique(top_faces)
    remap = -np.ones(len(verts), dtype=np.int64)
    remap[used] = np.arange(len(used))
    top_faces = remap[top_faces]

    out_verts = verts[used].copy()
    # Swap z (cap height) into Y (vertical) axis -- we want Y-up output.
    out_verts = np.column_stack([out_verts[:, 0],
                                  np.full(len(out_verts), height),
                                  out_verts[:, 1]])
    return out_verts, top_faces


def collect_openings_world_frame(rooms) -> List[dict]:
    """Flatten openings from a list of RoomShape into world-frame records
    suitable for cutting through the exterior wall.

    Each record contains:
        center_xy:        np.ndarray (2,) -- opening midpoint in XZ
        wall_dir:         np.ndarray (2,) -- unit vector along the wall
        room_centroid:    np.ndarray (2,) -- owning room's centroid
        width, sill, top, kind: as named
    """
    out = []
    for room in rooms:
        opns = getattr(room, "openings", None) or []
        if not opns:
            continue
        tp = room.transformed_polygon
        room_centroid = np.asarray(tp.mean(axis=0), dtype=np.float64)
        for opn in opns:
            if opn.wall_idx < 0 or opn.wall_idx >= len(tp):
                continue
            p1 = tp[opn.wall_idx]
            p2 = tp[(opn.wall_idx + 1) % len(tp)]
            edge = p2 - p1
            wall_len = float(np.linalg.norm(edge))
            if wall_len < 1e-6:
                continue
            wall_dir = edge / wall_len
            center_xy = p1 + opn.t_center * edge
            out.append({
                "center_xy":     np.asarray(center_xy, dtype=np.float64),
                "wall_dir":      np.asarray(wall_dir, dtype=np.float64),
                "room_centroid": room_centroid,
                "width":         float(opn.width),
                "sill":          float(opn.sill_height),
                "top":           float(opn.sill_height + opn.height),
                "kind":          opn.kind,
            })
    return out


def _outward_normal_for_opening(opening: dict, room_polygons=None):
    """Return the 2D unit normal pointing from the owning room *outward*
    (away from the room interior, toward the exterior wall).

    Uses the opening's `room_centroid` field when available (set by
    `collect_openings_world_frame`). The fallback to `room_polygons` and a
    nearest-centroid search is kept for backward compatibility with older
    callers that pass opening dicts without `room_centroid`.
    """
    c = opening["center_xy"]
    d = opening["wall_dir"]
    perp = np.array([-d[1], d[0]])

    centroid = opening.get("room_centroid")
    if centroid is None and room_polygons:
        # Fallback: nearest room centroid (imprecise if rooms overlap).
        best_dist = float("inf")
        for poly in room_polygons:
            rc = np.asarray(poly).mean(axis=0)
            dist = float(np.linalg.norm(rc - c))
            if dist < best_dist:
                best_dist = dist
                centroid = rc
    if centroid is None:
        return perp  # no info, default

    to_centroid = np.asarray(centroid, dtype=np.float64) - np.asarray(c, dtype=np.float64)
    if np.dot(perp, to_centroid) > 0:
        return -perp  # +perp points toward interior, flip
    return perp


def compute_opening_gap(
    opening: dict,
    closed_footprint,
    thickness: float,
    room_polygons,
):
    """Compute the exact outward distance from the opening center to the
    exterior wall's *outer face*.

    The opening sits on a room wall (== a point near the outer ring of the
    union of rooms, == the inner boundary of the exterior wall once the
    footprint has been morphologically closed). The "gap" this function
    returns is:

        distance_to_closed_footprint_boundary + thickness

    which is exactly how far a cutter must reach outward from the opening
    center to punch all the way through both the inner and outer faces of
    the exterior perimeter wall.

    Also returns the outward unit normal so callers can build an asymmetric
    cutter aligned with the actual wall thickness.
    """
    from shapely.geometry import Point
    from shapely.ops import nearest_points

    c = opening["center_xy"]
    pt = Point(float(c[0]), float(c[1]))
    boundary = closed_footprint.boundary
    n_pt = nearest_points(boundary, pt)[0]
    d_to_inner = pt.distance(Point(n_pt.x, n_pt.y))
    outward = _outward_normal_for_opening(opening, room_polygons)
    gap = float(d_to_inner) + float(thickness)
    return gap, outward


def _build_cutter_polygon(
    opening: dict,
    thickness: float,
    merge_distance: float = 0.0,
    closed_footprint=None,
    room_polygons=None,
):
    """Build a 2D Shapely rectangle that will subtract the opening from the
    exterior wall ring.

    Two sizing modes:

    * **Dynamic** (preferred): if `closed_footprint` and `room_polygons` are
      provided, the cutter is asymmetric -- it extends from a tiny margin on
      the room side to exactly `gap + margin` on the exterior side, where
      `gap` is computed per-opening via `compute_opening_gap`. This lines up
      the cut with the actual wall thickness instead of guessing.

    * **Static** (fallback): symmetric cutter sized by
      `thickness + merge_distance + 0.1` on each perpendicular side. Used
      when we don't have the closed_footprint available (kept for backward
      compatibility with existing tests).
    """
    from shapely.geometry import Polygon
    c = opening["center_xy"]
    d = opening["wall_dir"]
    half_w = opening["width"] / 2.0
    margin = 0.05  # 5 cm margin past each end so the cut is unambiguous

    if closed_footprint is not None and room_polygons is not None:
        gap, outward = compute_opening_gap(
            opening, closed_footprint, thickness, room_polygons)
        # Asymmetric: from (c - margin*outward) to (c + (gap + margin)*outward)
        back = c - margin * outward
        front = c + (gap + margin) * outward
        perp_side = np.array([-d[1], d[0]])
        # (the "width" direction is the wall direction d; the perp direction
        # -- back..front -- is the wall-thickness axis.)
        corners = [
            back - half_w * d,
            back + half_w * d,
            front + half_w * d,
            front - half_w * d,
        ]
        return Polygon(corners)

    # Static fallback.
    perp = np.array([-d[1], d[0]])
    half_l = float(thickness) + float(merge_distance) + 0.1
    corners = [
        c - half_w * d - half_l * perp,
        c + half_w * d - half_l * perp,
        c + half_w * d + half_l * perp,
        c - half_w * d + half_l * perp,
    ]
    return Polygon(corners)


def _y_bands_for_openings(openings_world: List[dict],
                          ceiling_height: float):
    """Return a list of (y_low, y_high) bands and the active openings in
    each, derived from the unique sill/top values of all openings.

    The first band is [0, first_break]; the last is [last_break, ceiling].
    """
    breaks = {0.0, float(ceiling_height)}
    for op in openings_world:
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
        active = [op for op in openings_world
                  if op["sill"] < y_high and op["top"] > y_low]
        bands.append((y_low, y_high, active))
    return bands


def build_exterior_wall(
    room_polygons: List[np.ndarray],
    ceiling_height: float,
    config: ExteriorWallConfig,
    openings_world: Optional[List[dict]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Build the exterior perimeter wall mesh.

    Args:
        room_polygons: transformed (world-space) room polygons, list of Nx2
            arrays. Use each RoomShape.transformed_polygon.
        ceiling_height: floor-to-ceiling height in meters.
        config: ExteriorWallConfig.

    Returns:
        (vertices, faces, colors, info)
        vertices: Mx3 float array (Y-up).
        faces:    Fx3 int array.
        colors:   Mx4 uint8 array.
        info:     dict with keys n_components, perimeter_length, thickness,
                  ring_area, cap_top.

    If config.enabled is False or no valid geometry is produced, returns
    empty arrays and an info dict with "empty": True.
    """
    from shapely.geometry import MultiPolygon, Polygon

    empty = (np.zeros((0, 3), dtype=np.float64),
             np.zeros((0, 3), dtype=np.int64),
             np.zeros((0, 4), dtype=np.uint8),
             {"empty": True})

    if not config.enabled:
        empty[3]["reason"] = "disabled"
        return empty

    ring = compute_exterior_ring(
        room_polygons,
        thickness=config.thickness,
        simplify_tolerance=config.simplify_tolerance,
        merge_distance=config.merge_distance,
    )
    if ring is None:
        empty[3]["reason"] = "no ring produced"
        return empty

    if isinstance(ring, Polygon):
        components = [ring]
    elif isinstance(ring, MultiPolygon):
        components = list(ring.geoms)
    else:
        # Collection of mixed geometry -- keep only polygonal parts.
        components = [g for g in getattr(ring, "geoms", [])
                      if isinstance(g, Polygon) and not g.is_empty]

    all_verts = []
    all_faces = []
    offset = 0
    perim_len = 0.0
    n_openings_cut = 0

    # Pre-build cutters in 2D for each opening -- used by every band that
    # the opening overlaps in Y. Uses the *dynamic* path: each cutter is
    # sized by the precise gap from that opening to the exterior outer
    # face, so rooms with different `closed_footprint` offsets still get
    # correctly-sized cuts.
    opening_cutters = []
    if openings_world:
        closed_fp = compute_closed_footprint(
            room_polygons,
            simplify_tolerance=config.simplify_tolerance,
            merge_distance=config.merge_distance,
        )
        opening_cutters = [
            (op, _build_cutter_polygon(op, config.thickness,
                                        config.merge_distance,
                                        closed_footprint=closed_fp,
                                        room_polygons=room_polygons))
            for op in openings_world
        ]
        bands = _y_bands_for_openings(openings_world, ceiling_height)
    else:
        bands = [(0.0, ceiling_height, [])]

    cap_errors: List[str] = []
    for comp in components:
        if comp.is_empty:
            continue

        # Extrude one Y-band at a time. Without openings there is exactly
        # one band [0, ceiling] and the comp is unchanged.
        for (y_low, y_high, active_ops) in bands:
            band_poly = comp
            if active_ops:
                for op in active_ops:
                    cutter = next((c for (o, c) in opening_cutters if o is op),
                                  None)
                    if cutter is None:
                        continue
                    band_poly = band_poly.difference(cutter)
                    if band_poly.is_empty:
                        break
            if band_poly.is_empty:
                continue

            # band_poly may now be a MultiPolygon -- extrude each part.
            sub_polys = ([band_poly] if isinstance(band_poly, Polygon)
                         else [g for g in getattr(band_poly, "geoms", [])
                               if isinstance(g, Polygon) and not g.is_empty])
            for sp in sub_polys:
                side_v, side_f = _extrude_polygon_no_cap(
                    sp, height=y_high - y_low, y_low=y_low)
                if len(side_v) == 0:
                    continue
                all_verts.append(side_v)
                all_faces.append(side_f + offset)
                offset += len(side_v)

        perim_len += comp.exterior.length
        n_openings_cut += sum(1 for op in (openings_world or [])
                              if comp.intersects(_build_cutter_polygon(
                                  op, config.thickness, config.merge_distance)))

        if config.cap_top:
            # Cut the cap polygon at every opening position too, so bird's
            # eye views show the openings through the top of the wall. The
            # cap's cross-section otherwise matches the uncut annulus and
            # visually hides any cut in the wall faces below.
            cap_poly = comp
            for op in (openings_world or []):
                cutter = next((c for (o, c) in opening_cutters if o is op),
                              None)
                if cutter is None:
                    continue
                if cap_poly.is_empty:
                    break
                cap_poly = cap_poly.difference(cutter)
            try:
                if cap_poly.is_empty:
                    cap_v, cap_f = np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64)
                elif hasattr(cap_poly, "geoms"):
                    # MultiPolygon -- triangulate each piece, offset indices.
                    parts_v, parts_f = [], []
                    part_offset = 0
                    for part in cap_poly.geoms:
                        if part.is_empty:
                            continue
                        pv, pf = _cap_polygon(part, ceiling_height)
                        if len(pv) > 0:
                            parts_v.append(pv)
                            parts_f.append(pf + part_offset)
                            part_offset += len(pv)
                    if parts_v:
                        cap_v = np.concatenate(parts_v, axis=0)
                        cap_f = np.concatenate(parts_f, axis=0)
                    else:
                        cap_v, cap_f = np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64)
                else:
                    cap_v, cap_f = _cap_polygon(cap_poly, ceiling_height)
            except (ImportError, ValueError) as exc:
                cap_v, cap_f = np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64)
                cap_errors.append(str(exc))
            if len(cap_v) > 0:
                all_verts.append(cap_v)
                all_faces.append(cap_f + offset)
                offset += len(cap_v)

    if not all_verts:
        empty[3]["reason"] = "no extrusions produced"
        return empty

    verts = np.concatenate(all_verts, axis=0)
    faces = np.concatenate(all_faces, axis=0)
    colors = np.tile(np.asarray(config.color, dtype=np.uint8), (len(verts), 1))

    info = {
        "empty": False,
        "n_components": len(components),
        "perimeter_length": float(perim_len),
        "thickness": config.thickness,
        "ring_area": float(ring.area),
        "cap_top": config.cap_top,
        "n_vertices": int(len(verts)),
        "n_faces": int(len(faces)),
        "n_openings_cut": int(n_openings_cut),
    }
    if cap_errors:
        info["cap_skipped"] = True
        info["cap_error"] = cap_errors[0]
        print(f"    Exterior wall: top cap skipped -- {cap_errors[0]}. "
              f"Install mapbox-earcut (pip install mapbox-earcut) to enable.")
    return verts, faces, colors, info
