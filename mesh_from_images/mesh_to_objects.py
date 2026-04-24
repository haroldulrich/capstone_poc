"""Mesh-to-Objects: simplify noisy per-frame object point clouds into
clean primitive shapes (axis-aligned boxes or upright cylinders) with
heuristic semantic labels.

Input:  _mesh_from_images_output/<room>/objects/*.ply  (noisy per-frame)
Output: _mesh_from_images_output/<room>/objects/*.ply  (primitive replacements)
        _mesh_from_images_output/<room>/objects/objects_legend.json
        _mesh_from_images_output/<room>/objects/noisy_originals/*.ply
                                                              (preserved raw)

Pipeline stages:
    1. Load existing object PLYs from objects/ (or objects/noisy_originals/
       if the pass has already moved them).
    2. Cluster near-duplicate detections produced by the per-frame pipeline.
    3. Fit a primitive (box or upright cylinder) to each merged cluster via
       PCA on the horizontal plane.
    4. Snap the yaw of asymmetric primitives to the nearest wall if the
       object is within `wall_snap_distance` of one.
    5. Classify by dimensions + floor clearance into {bed, couch, desk,
       table, chair, cabinet, lamp, rug, unknown}.
    6. Emit simplified primitive PLYs + an objects_legend.json with all
       metadata.

Design goals:
    - Heuristic-driven (no learned model), easy to tune thresholds
    - Deterministic for the same input
    - Robust to empty / degenerate point clouds (skip with `unknown`)
    - No external dependencies beyond numpy + trimesh (already used)
"""

from __future__ import annotations

import json
import math
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


# -- Classification rules ------------------------------------------------------

# Ordered list -- first matching rule wins. Each rule's dimensions are in
# meters and represent acceptable ranges. Confidence scores the match:
# 1.0 at center of ranges, 0.0 at edges.
#
# Interpretation:
#   kind:       semantic label
#   shape:      "box" | "cylinder" (must match fitted primitive)
#   long:       (min, max) length along longest horizontal axis
#   short:      (min, max) length along shorter horizontal axis
#   height:     (min, max) vertical extent
#   floor_clear:(min, max) distance from object bottom to room floor
#   color:      (R, G, B, A) RGBA bytes used when emitting the primitive
#
# Empty range (None) means "any value accepted".

DEFAULT_RULES: List[dict] = [
    {"kind": "rug",     "shape": "box",
     "long":  (0.8, 6.0), "short": (0.4, 4.0),
     "height": (0.001, 0.05), "floor_clear": (-0.02, 0.05),
     "color": (120, 100, 80, 255)},
    {"kind": "bed",     "shape": "box",
     "long":  (1.6, 2.4), "short": (1.0, 2.2),
     "height": (0.3, 0.8), "floor_clear": (-0.05, 0.25),
     "color": (180, 200, 220, 255)},
    {"kind": "couch",   "shape": "box",
     "long":  (1.4, 3.2), "short": (0.6, 1.1),
     "height": (0.4, 1.1), "floor_clear": (-0.05, 0.20),
     "color": (150, 160, 180, 255)},
    {"kind": "desk",    "shape": "box",
     "long":  (0.6, 2.2), "short": (0.4, 1.2),
     "height": (0.7, 0.90), "floor_clear": (-0.05, 0.15),
     "color": (160, 120, 80, 255)},
    {"kind": "table",   "shape": "box",
     "long":  (0.4, 2.2), "short": (0.4, 2.2),
     "height": (0.4, 0.85), "floor_clear": (-0.05, 0.15),
     "color": (160, 120, 80, 255)},
    {"kind": "chair",   "shape": "box",
     "long":  (0.35, 0.75), "short": (0.35, 0.75),
     "height": (0.5, 1.3), "floor_clear": (-0.05, 0.20),
     "color": (150, 150, 150, 255)},
    {"kind": "cabinet", "shape": "box",
     "long":  (0.4, 3.0), "short": (0.3, 1.0),
     "height": (1.0, 2.5), "floor_clear": (-0.05, 0.30),
     "color": (140, 110, 90, 255)},
    {"kind": "lamp",    "shape": "cylinder",
     "long":  (0.1, 0.6), "short": (0.1, 0.6),
     "height": (0.8, 2.0), "floor_clear": (-0.05, 1.50),
     "color": (230, 220, 180, 255)},
]

UNKNOWN_COLOR: Tuple[int, int, int, int] = (160, 160, 160, 255)
CONFIDENCE_MIN: float = 0.35   # below this -> kind forced to "unknown"


# -- Data model ----------------------------------------------------------------


@dataclass
class Primitive:
    """An approximated object, ready to be written as a primitive PLY."""
    kind: str                          # "bed" / ... / "unknown"
    shape: str                         # "box" | "cylinder"
    center: Tuple[float, float, float] # world (x, y, z) of the primitive center
    size: Tuple[float, float, float]   # (long, height, short) in meters
    yaw_deg: float                     # rotation about +Y in degrees
    yaw_source: str                    # "wall_aligned" | "obb_only" | "symmetric"
    color: Tuple[int, int, int, int]   # RGBA
    confidence: float                  # 0..1
    source_ply: Optional[str] = None   # relative path to original PLY

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "shape": self.shape,
            "center": list(self.center),
            "size": list(self.size),
            "yaw_deg": self.yaw_deg,
            "yaw_source": self.yaw_source,
            "color": list(self.color),
            "confidence": self.confidence,
            "source_ply": self.source_ply,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Primitive":
        return cls(
            kind=d["kind"],
            shape=d["shape"],
            center=tuple(d["center"]),
            size=tuple(d["size"]),
            yaw_deg=float(d["yaw_deg"]),
            yaw_source=d["yaw_source"],
            color=tuple(d["color"]),
            confidence=float(d["confidence"]),
            source_ply=d.get("source_ply"),
        )


# -- Primitive fitting ---------------------------------------------------------


def fit_primitive(
    points: np.ndarray,
    floor_y: float = 0.0,
    vertical_axis: int = 1,
) -> Tuple[str, Tuple[float, float, float], Tuple[float, float, float], float, str]:
    """Fit a box or upright cylinder to a point cloud.

    Args:
        points: (N, 3) array of XYZ points.
        floor_y: world-Y value of the room floor (for floor-clearance math).
        vertical_axis: which axis is vertical (default Y = 1).

    Returns:
        (shape, center_xyz, size_long_H_short, yaw_deg, yaw_source)

        shape: "box" or "cylinder"
        center_xyz: world coordinates of primitive center
        size: (length along principal axis, vertical height, length along short axis)
        yaw_deg: rotation about the vertical axis (0 = long axis along +X)
        yaw_source: "obb_only" (symmetric primitives return "symmetric")
    """
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[0] < 4:
        # Too few points -- return a degenerate tiny box so downstream code
        # doesn't crash. Caller should classify as unknown.
        c = pts.mean(axis=0).tolist() if pts.size else [0, 0, 0]
        return "box", tuple(c), (0.1, 0.1, 0.1), 0.0, "obb_only"

    horiz = [i for i in range(3) if i != vertical_axis]
    h0, h1 = horiz

    xz = pts[:, [h0, h1]]
    y = pts[:, vertical_axis]

    # Vertical extents
    y_min = float(y.min())
    y_max = float(y.max())
    height = max(y_max - y_min, 1e-4)

    # Principal axis via PCA on horizontal points
    centroid_xz = xz.mean(axis=0)
    centered = xz - centroid_xz
    cov = np.cov(centered.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    # Principal axis = eigenvector with largest eigenvalue
    idx_long = int(np.argmax(eigvals))
    principal = eigvecs[:, idx_long]
    # Flip so +X component is positive (canonical orientation).
    if principal[0] < 0:
        principal = -principal
    short_axis = np.array([-principal[1], principal[0]])

    # Extents along principal / short axes
    proj_long = centered @ principal
    proj_short = centered @ short_axis
    long_ext = max(float(proj_long.max() - proj_long.min()), 1e-4)
    short_ext = max(float(proj_short.max() - proj_short.min()), 1e-4)

    # Adjust centroid to the OBB center (midpoint along each axis)
    long_mid = (proj_long.max() + proj_long.min()) / 2
    short_mid = (proj_short.max() + proj_short.min()) / 2
    center_xz_obb = centroid_xz + long_mid * principal + short_mid * short_axis
    center_y = (y_max + y_min) / 2
    center_xyz = [0.0, 0.0, 0.0]
    center_xyz[h0] = float(center_xz_obb[0])
    center_xyz[h1] = float(center_xz_obb[1])
    center_xyz[vertical_axis] = float(center_y)

    # Shape selection heuristic
    aspect = long_ext / max(short_ext, 1e-6)
    is_tall_thin = (height > 1.3 * max(long_ext, short_ext)) and aspect < 1.3
    is_flat_mat = height < 0.05

    if is_tall_thin and not is_flat_mat:
        # Upright cylinder -- diameter = max horizontal extent, yaw irrelevant
        radius = max(long_ext, short_ext) / 2.0
        size = (2 * radius, height, 2 * radius)
        return "cylinder", tuple(center_xyz), size, 0.0, "symmetric"

    yaw_deg = float(np.degrees(np.arctan2(principal[1], principal[0])))
    return "box", tuple(center_xyz), (long_ext, height, short_ext), yaw_deg, "obb_only"


# -- Yaw alignment to room walls -----------------------------------------------


def snap_yaw_to_nearest_wall(
    center_xz: Tuple[float, float],
    yaw_deg: float,
    room_polygon_world: np.ndarray,
    snap_distance: float = 1.0,
) -> Tuple[float, str]:
    """Rotate the primitive so its long axis aligns with the nearest wall
    if the object sits within `snap_distance` of one.

    Returns (new_yaw_deg, yaw_source).

    yaw_source is:
        - "wall_aligned" if a snap was applied
        - "obb_only"     if no wall was close enough
    """
    cx, cz = float(center_xz[0]), float(center_xz[1])
    poly = np.asarray(room_polygon_world, dtype=np.float64)
    if poly.ndim != 2 or len(poly) < 2:
        return yaw_deg, "obb_only"

    best_edge_angle = None
    best_dist = float(snap_distance)

    for i in range(len(poly)):
        a = poly[i]
        b = poly[(i + 1) % len(poly)]
        edge = b - a
        seg_len = float(np.linalg.norm(edge))
        if seg_len < 1e-6:
            continue
        # Project the center onto the edge, clamped to the segment.
        t = float(np.clip(np.dot([cx - a[0], cz - a[1]], edge) / (seg_len ** 2), 0.0, 1.0))
        proj = a + t * edge
        d = float(np.linalg.norm(np.array([cx, cz]) - proj))
        if d < best_dist:
            best_dist = d
            best_edge_angle = float(np.degrees(np.arctan2(edge[1], edge[0])))

    if best_edge_angle is None:
        return yaw_deg, "obb_only"

    # Snap to the wall angle, picking the +/-180 deg rotation closest to the
    # current PCA yaw so the front/back orientation is preserved.
    options = [best_edge_angle, (best_edge_angle + 180) % 360]
    # Normalize yaw_deg to [0, 360) for comparison
    yd = yaw_deg % 360
    best = min(options, key=lambda a: min(abs(a - yd), 360 - abs(a - yd)))
    return float(best), "wall_aligned"


# -- Classification ------------------------------------------------------------


def _range_score(value: float, rng) -> float:
    """Score 0..1 for how well a value fits a (min, max) range.

    Inside the range: 1.0. Outside: falls off linearly to 0 over a 20%
    buffer on each side. Beyond the buffer: 0.0. This gives a flat plateau
    for "anywhere in range is fine" rather than penalizing off-center fits.
    """
    if rng is None:
        return 1.0
    lo, hi = float(rng[0]), float(rng[1])
    if lo <= value <= hi:
        return 1.0
    span = max(hi - lo, 1e-9)
    tol = span * 0.2
    if value < lo:
        return float(max(0.0, 1.0 - (lo - value) / tol))
    return float(max(0.0, 1.0 - (value - hi) / tol))


def classify_by_heuristics(
    shape: str,
    long_ext: float,
    short_ext: float,
    height: float,
    floor_clearance: float,
    rules: Optional[List[dict]] = None,
) -> Tuple[str, float, Tuple[int, int, int, int]]:
    """Pick the most likely kind for a primitive and report confidence.

    Returns (kind, confidence, color).
    """
    rules = rules or DEFAULT_RULES
    best_kind = "unknown"
    best_conf = 0.0
    best_color = UNKNOWN_COLOR

    for rule in rules:
        if rule["shape"] != shape:
            continue
        # Make long/short canonical within the rule (swap if needed).
        longer, shorter = max(long_ext, short_ext), min(long_ext, short_ext)
        s1 = _range_score(longer, rule["long"])
        s2 = _range_score(shorter, rule["short"])
        s3 = _range_score(height, rule["height"])
        s4 = _range_score(floor_clearance, rule["floor_clear"])
        conf = min(s1, s2, s3, s4)  # all dims must fit
        if conf > best_conf:
            best_conf = conf
            best_kind = rule["kind"]
            best_color = tuple(rule["color"])

    if best_conf < CONFIDENCE_MIN:
        return "unknown", best_conf, UNKNOWN_COLOR
    return best_kind, best_conf, best_color


# -- Deduplication ------------------------------------------------------------


def dedupe_clusters(
    centroids_xz: List[np.ndarray],
    bboxes_xz: List[Tuple[float, float, float, float]],
    dedup_radius: float = 0.4,
    min_bbox_overlap: float = 0.5,
) -> List[List[int]]:
    """Group per-frame object detections that likely describe the same real
    object.

    Two detections are merged if their XZ centroids are within
    `dedup_radius` m AND their XZ bounding boxes overlap by at least
    `min_bbox_overlap` (IoU of the bbox projections).

    Args:
        centroids_xz: list of (x, z) centroids per detection.
        bboxes_xz:    list of (x_min, z_min, x_max, z_max) per detection.
        dedup_radius: max centroid distance for merging.
        min_bbox_overlap: minimum IoU to treat bboxes as the "same object".

    Returns:
        List of groups, each group a list of indices into the input lists.
    """
    n = len(centroids_xz)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj

    for i in range(n):
        for j in range(i + 1, n):
            ci, cj = np.asarray(centroids_xz[i]), np.asarray(centroids_xz[j])
            if float(np.linalg.norm(ci - cj)) > dedup_radius:
                continue
            xi0, zi0, xi1, zi1 = bboxes_xz[i]
            xj0, zj0, xj1, zj1 = bboxes_xz[j]
            # IoU in XZ
            ix0 = max(xi0, xj0); ix1 = min(xi1, xj1)
            iz0 = max(zi0, zj0); iz1 = min(zi1, zj1)
            inter = max(0.0, ix1 - ix0) * max(0.0, iz1 - iz0)
            a_i = max(0.0, xi1 - xi0) * max(0.0, zi1 - zi0)
            a_j = max(0.0, xj1 - xj0) * max(0.0, zj1 - zj0)
            iou = inter / max(a_i + a_j - inter, 1e-9)
            if iou >= min_bbox_overlap:
                union(i, j)

    groups: Dict[int, List[int]] = {}
    for i in range(n):
        r = find(i)
        groups.setdefault(r, []).append(i)
    return list(groups.values())


# -- Primitive PLY emission ----------------------------------------------------


def build_primitive_mesh(
    shape: str,
    size: Tuple[float, float, float],
    center: Tuple[float, float, float],
    yaw_deg: float,
    color: Tuple[int, int, int, int],
    vertical_axis: int = 1,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build the vertices/faces/colors for a box or upright cylinder at the
    given world position.

    Returns (verts, faces, colors). Empty arrays if trimesh unavailable.
    """
    try:
        import trimesh
    except ImportError:
        return (np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64),
                np.zeros((0, 4), dtype=np.uint8))

    long_ext, h, short_ext = size
    if shape == "cylinder":
        radius = max(long_ext, short_ext) / 2.0
        mesh = trimesh.creation.cylinder(radius=radius, height=h, sections=24)
        # trimesh cylinder default axis is +Z. Rotate to point along the
        # vertical axis (+Y for default Y-up coords).
        if vertical_axis == 1:
            rot_to_y = trimesh.transformations.rotation_matrix(
                math.pi / 2, [1, 0, 0])
            mesh.apply_transform(rot_to_y)
        elif vertical_axis == 0:
            rot_to_x = trimesh.transformations.rotation_matrix(
                math.pi / 2, [0, 1, 0])
            mesh.apply_transform(rot_to_x)
        # vertical_axis == 2 is the trimesh default -- no rotation needed
    else:
        # trimesh box uses (x, y, z) extents; we interpret our size as
        # (long, height, short) along principal/vertical/short axes then
        # rotate + translate.
        mesh = trimesh.creation.box(extents=(long_ext, h, short_ext))

    # Rotate around vertical axis by yaw_deg.
    axis = np.zeros(3)
    axis[vertical_axis] = 1
    rot = trimesh.transformations.rotation_matrix(math.radians(yaw_deg), axis)
    mesh.apply_transform(rot)

    # Translate to world center.
    mesh.apply_translation(center)

    v = np.asarray(mesh.vertices, dtype=np.float64)
    f = np.asarray(mesh.faces, dtype=np.int64)
    c = np.tile(np.asarray(color, dtype=np.uint8), (len(v), 1))
    return v, f, c


# -- Whole-room pipeline -------------------------------------------------------


@dataclass
class ApproximationConfig:
    dedup_radius: float = 0.4
    min_bbox_overlap: float = 0.5
    wall_snap_distance: float = 1.0
    rules: List[dict] = field(default_factory=lambda: DEFAULT_RULES)


def approximate_room(
    room_dir: Path,
    room_polygon_world: Optional[np.ndarray] = None,
    floor_y: float = 0.0,
    ceiling_y: float = 2.8,
    vertical_axis: int = 1,
    config: Optional[ApproximationConfig] = None,
    force: bool = False,
) -> dict:
    """Approximate all raw object PLYs in `<room_dir>/objects/` into
    primitives.

    The raw PLYs are moved to `<room_dir>/objects/noisy_originals/` on the
    first run (preserved for debugging). Primitive replacements overwrite
    the top-level `objects/*.ply`. An `objects_legend.json` is emitted.

    Args:
        room_dir: path to _mesh_from_images_output/<room>/
        room_polygon_world: optional Nx2 polygon (world XZ) of the room
            boundary; enables wall-yaw snapping.
        floor_y: world-Y of the floor (usually 0).
        ceiling_y: world-Y of the ceiling (used only for reporting).
        vertical_axis: which axis is vertical.
        config: ApproximationConfig (defaults to sensible thresholds).
        force: if True, re-run even if the top-level PLYs already look
            like primitives (has `objects_legend.json`).

    Returns:
        dict with keys: status, n_input, n_objects, n_unknown,
        legend_path.
    """
    config = config or ApproximationConfig()
    room_dir = Path(room_dir)
    objects_dir = room_dir / "objects"
    originals_dir = objects_dir / "noisy_originals"
    legend_path = objects_dir / "objects_legend.json"

    if not objects_dir.exists():
        return {"status": "no objects dir", "n_input": 0, "n_objects": 0}

    if legend_path.exists() and not force:
        return {"status": "already approximated (use force to redo)",
                "n_input": 0, "n_objects": 0,
                "legend_path": str(legend_path)}

    # Archive raw PLYs on first run
    raw_files: List[Path] = []
    if originals_dir.exists():
        raw_files = sorted(originals_dir.glob("*.ply"))
    else:
        # Move any direct PLY files down into noisy_originals/
        direct = sorted(p for p in objects_dir.glob("*.ply") if p.parent == objects_dir)
        if direct:
            originals_dir.mkdir(parents=True, exist_ok=True)
            for p in direct:
                p.rename(originals_dir / p.name)
            raw_files = sorted(originals_dir.glob("*.ply"))

    if not raw_files:
        return {"status": "no raw object PLYs", "n_input": 0, "n_objects": 0}

    # Read each raw PLY into a point cloud
    from plyfile import PlyData

    clouds: List[np.ndarray] = []
    sources: List[str] = []
    for p in raw_files:
        try:
            pd = PlyData.read(str(p))
            v = pd["vertex"]
            pts = np.column_stack([np.asarray(v["x"]), np.asarray(v["y"]),
                                    np.asarray(v["z"])]).astype(np.float64)
            if pts.size > 0:
                clouds.append(pts)
                sources.append(str(p.relative_to(room_dir)))
        except Exception:
            continue

    if not clouds:
        return {"status": "no readable clouds", "n_input": len(raw_files),
                "n_objects": 0}

    # Dedupe by XZ centroid / bbox
    horiz = [i for i in range(3) if i != vertical_axis]
    h0, h1 = horiz
    centroids_xz = [np.array([c[:, h0].mean(), c[:, h1].mean()]) for c in clouds]
    bboxes_xz = [(float(c[:, h0].min()), float(c[:, h1].min()),
                  float(c[:, h0].max()), float(c[:, h1].max())) for c in clouds]
    groups = dedupe_clusters(centroids_xz, bboxes_xz,
                              dedup_radius=config.dedup_radius,
                              min_bbox_overlap=config.min_bbox_overlap)

    primitives: List[Primitive] = []
    for gi, group in enumerate(groups):
        merged = np.concatenate([clouds[i] for i in group], axis=0)
        shape, center, size, yaw_deg, yaw_source = fit_primitive(
            merged, floor_y=floor_y, vertical_axis=vertical_axis)

        # Yaw snap (skip for symmetric cylinders)
        if yaw_source != "symmetric" and room_polygon_world is not None:
            center_xz = (center[h0], center[h1])
            new_yaw, new_source = snap_yaw_to_nearest_wall(
                center_xz, yaw_deg, room_polygon_world,
                snap_distance=config.wall_snap_distance)
            yaw_deg, yaw_source = new_yaw, new_source

        # Classify
        long_ext, h, short_ext = size
        floor_clear = float(merged[:, vertical_axis].min() - floor_y)
        kind, conf, color = classify_by_heuristics(
            shape, long_ext, short_ext, h, floor_clear, rules=config.rules)

        primitives.append(Primitive(
            kind=kind, shape=shape,
            center=center, size=size,
            yaw_deg=yaw_deg, yaw_source=yaw_source,
            color=color, confidence=conf,
            source_ply=sources[group[0]] if group else None,
        ))

    # Emit primitive PLYs (overwrite top-level objects/*.ply)
    from plyfile import PlyData, PlyElement

    # Clear existing top-level PLYs (not noisy_originals)
    for p in objects_dir.glob("*.ply"):
        if p.parent == objects_dir:
            p.unlink()

    for i, pr in enumerate(primitives):
        v, f, c = build_primitive_mesh(
            pr.shape, pr.size, pr.center, pr.yaw_deg, pr.color,
            vertical_axis=vertical_axis)
        if len(v) == 0:
            continue
        _save_colored_ply(v, f, c, str(objects_dir / f"object_{i:03d}.ply"))

    # Write legend
    legend = {
        "room_dir": str(room_dir.name),
        "floor_y": float(floor_y),
        "ceiling_y": float(ceiling_y),
        "n_input_frames": len(raw_files),
        "objects": [pr.to_dict() for pr in primitives],
    }
    with open(legend_path, "w") as f:
        json.dump(legend, f, indent=2)

    n_unknown = sum(1 for pr in primitives if pr.kind == "unknown")
    return {
        "status": "ok",
        "n_input": len(raw_files),
        "n_objects": len(primitives),
        "n_unknown": n_unknown,
        "legend_path": str(legend_path),
    }


def _save_colored_ply(verts: np.ndarray, faces: np.ndarray,
                       colors: np.ndarray, path: str) -> None:
    """Small helper mirroring the project's existing PLY writers."""
    from plyfile import PlyData, PlyElement

    vertex_data = np.zeros(len(verts), dtype=[
        ("x", "f4"), ("y", "f4"), ("z", "f4"),
        ("red", "u1"), ("green", "u1"), ("blue", "u1"), ("alpha", "u1"),
    ])
    vertex_data["x"] = verts[:, 0].astype(np.float32)
    vertex_data["y"] = verts[:, 1].astype(np.float32)
    vertex_data["z"] = verts[:, 2].astype(np.float32)
    vertex_data["red"] = colors[:, 0]
    vertex_data["green"] = colors[:, 1]
    vertex_data["blue"] = colors[:, 2]
    vertex_data["alpha"] = colors[:, 3]

    face_data = np.zeros(len(faces), dtype=[("vertex_indices", "i4", (3,))])
    face_data["vertex_indices"] = faces.astype(np.int32)

    el_v = PlyElement.describe(vertex_data, "vertex")
    el_f = PlyElement.describe(face_data, "face")
    PlyData([el_v, el_f]).write(path)
