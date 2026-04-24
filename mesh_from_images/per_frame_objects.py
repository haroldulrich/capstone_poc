"""Per-frame object detection -- isolate objects before merging frames.

Detects objects within each individual SHARP frame (where Gaussians are
clean and non-overlapping), then matches across frames to deduplicate.

This avoids the "one giant blob" problem caused by merging per-frame
duplicates into an unclusterable mass.
"""

import json
import numpy as np
from collections import defaultdict
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple


@dataclass
class FrameObject:
    """An object detected in a single frame."""
    frame_idx: int
    cluster_id: int
    centroid: List[float]       # [x, y, z] in world coords
    bbox_min: List[float]
    bbox_max: List[float]
    n_points: int
    dominant_color: List[int]   # [R, G, B]
    points: Optional[np.ndarray] = field(default=None, repr=False)
    colors: Optional[np.ndarray] = field(default=None, repr=False)


@dataclass
class MergedObject:
    """A deduplicated object seen across multiple frames."""
    object_id: str
    centroid: List[float]
    bbox_min: List[float]
    bbox_max: List[float]
    n_points: int
    dominant_color: List[int]
    n_frames_seen: int
    best_frame_idx: int         # frame with most points for this object
    height_class: str
    dims: List[float]           # [width, height, depth]

    def to_dict(self):
        return {k: v for k, v in asdict(self).items()}


def detect_objects_per_frame(
    world_splat: dict,
    is_structural: np.ndarray,
    inside_mask: np.ndarray,
    frame_idx: int,
    cluster_eps: float = 0.15,
    min_points: int = 50,
    sh_dc: Optional[np.ndarray] = None,
    room_polygon: Optional[np.ndarray] = None,
    floor_height: float = None,
    ceiling_height: float = None,
    vertical_axis: int = 1,
) -> List[FrameObject]:
    """Detect individual objects within a single frame's Gaussians.

    Only considers Gaussians that are:
    1. Not structural (not a wall/floor/ceiling)
    2. Inside the room volume
    3. Inside the room polygon boundary (if provided)
    4. Between floor and ceiling height (if provided)

    Args:
        world_splat: Dict with "xyz" key -- Gaussian positions in world coords.
        is_structural: (N,) bool -- True for structural Gaussians.
        inside_mask: (N,) bool -- True for Gaussians inside the room.
        frame_idx: Index of this frame.
        cluster_eps: Grid cell size for clustering.
        min_points: Minimum points per cluster.
        sh_dc: (N, 3) spherical harmonic DC component for colors.
        room_polygon: (M, 2) room boundary polygon for additional filtering.
        floor_height: Reject points below this height.
        ceiling_height: Reject points above this height.
        vertical_axis: Which axis is vertical (Y=1).

    Returns:
        List of FrameObject instances.
    """
    xyz = world_splat["xyz"]

    # Object mask: not structural AND inside room volume
    obj_mask = ~is_structural & inside_mask

    # Additional filter: inside room polygon boundary (XZ plane)
    if room_polygon is not None and len(room_polygon) >= 3:
        import cv2
        horiz = [i for i in range(3) if i != vertical_axis]
        pts_2d = xyz[:, horiz]
        poly = np.array(room_polygon, dtype=np.float32).reshape(-1, 1, 2)
        in_polygon = np.array([
            cv2.pointPolygonTest(poly, (float(p[0]), float(p[1])), False) >= 0
            for p in pts_2d
        ])
        obj_mask = obj_mask & in_polygon

    # Additional filter: between floor and ceiling
    if floor_height is not None:
        obj_mask = obj_mask & (xyz[:, vertical_axis] >= floor_height)
    if ceiling_height is not None:
        obj_mask = obj_mask & (xyz[:, vertical_axis] <= ceiling_height)

    if obj_mask.sum() < min_points:
        return []

    obj_xyz = xyz[obj_mask]
    obj_colors = None
    if sh_dc is not None:
        obj_sh = sh_dc[obj_mask]
        # Convert SH DC to RGB (0-255)
        obj_colors = np.clip((obj_sh + 0.5) * 255, 0, 255).astype(np.uint8)

    # Grid-based clustering within this frame
    labels = _grid_cluster_3d(obj_xyz, cell_size=cluster_eps)

    # Extract clusters
    objects = []
    for label_id in set(labels):
        if label_id == -1:
            continue
        mask = labels == label_id
        n_pts = int(mask.sum())
        if n_pts < min_points:
            continue

        pts = obj_xyz[mask]
        bmin = pts.min(axis=0)
        bmax = pts.max(axis=0)
        centroid = pts.mean(axis=0)

        color = [128, 128, 128]
        cls = None
        if obj_colors is not None:
            cls = obj_colors[mask]
            color = np.median(cls, axis=0).astype(int).tolist()

        objects.append(FrameObject(
            frame_idx=frame_idx,
            cluster_id=len(objects),
            centroid=centroid.tolist(),
            bbox_min=bmin.tolist(),
            bbox_max=bmax.tolist(),
            n_points=n_pts,
            dominant_color=color[:3],
            points=pts,
            colors=cls,
        ))

    return objects


def merge_frame_objects(
    all_frame_objects: List[List[FrameObject]],
    match_distance: float = 0.5,
) -> List[MergedObject]:
    """Match and deduplicate objects across frames.

    Objects from different frames that have overlapping bounding boxes
    or centroids within match_distance are considered the same object.
    The best detection (most points) is kept.

    Args:
        all_frame_objects: List of per-frame object lists.
        match_distance: Max centroid distance to consider same object.

    Returns:
        List of MergedObject (deduplicated).
    """
    # Flatten all detections
    all_detections = []
    for frame_objects in all_frame_objects:
        all_detections.extend(frame_objects)

    if not all_detections:
        return []

    # Greedy matching: for each detection, find if it matches an existing merged object
    merged: List[dict] = []  # each has: centroid, detections list

    for det in all_detections:
        c = np.array(det.centroid)
        matched = False

        for mg in merged:
            mc = np.array(mg["centroid"])
            dist = float(np.linalg.norm(c - mc))
            if dist < match_distance:
                mg["detections"].append(det)
                # Update centroid to running average
                n = len(mg["detections"])
                mg["centroid"] = ((np.array(mg["centroid"]) * (n - 1) + c) / n).tolist()
                matched = True
                break

        if not matched:
            merged.append({
                "centroid": det.centroid,
                "detections": [det],
            })

    # Build MergedObject from each group
    result = []
    for i, mg in enumerate(merged):
        dets = mg["detections"]
        # Pick best detection (most points)
        best = max(dets, key=lambda d: d.n_points)

        # Compute overall bbox from all detections
        all_bmin = np.array([d.bbox_min for d in dets])
        all_bmax = np.array([d.bbox_max for d in dets])
        bbox_min = all_bmin.min(axis=0).tolist()
        bbox_max = all_bmax.max(axis=0).tolist()
        dims = [bbox_max[j] - bbox_min[j] for j in range(3)]

        h_min, h_max = bbox_min[1], bbox_max[1]  # Y axis
        height_class = _classify_height(h_min, h_max)

        result.append(MergedObject(
            object_id=f"obj_{i}",
            centroid=mg["centroid"],
            bbox_min=bbox_min,
            bbox_max=bbox_max,
            n_points=best.n_points,
            dominant_color=best.dominant_color,
            n_frames_seen=len(dets),
            best_frame_idx=best.frame_idx,
            height_class=height_class,
            dims=[round(d, 3) for d in dims],
        ))

    # Sort by confidence (frames seen * points)
    result.sort(key=lambda o: -(o.n_frames_seen * o.n_points))
    # Re-index
    for i, obj in enumerate(result):
        obj.object_id = f"obj_{i}"

    return result


def save_object_plys(
    all_frame_objects: List[List[FrameObject]],
    merged_objects: List[MergedObject],
    output_dir: str,
):
    """Save individual object PLY files and summary JSON.

    Each object gets its own PLY from the best frame's point data.
    """
    obj_dir = Path(output_dir) / "objects"
    obj_dir.mkdir(parents=True, exist_ok=True)

    # Map merged objects to their best detection
    for merged in merged_objects:
        best_det = None
        for frame_objects in all_frame_objects:
            for det in frame_objects:
                if (det.frame_idx == merged.best_frame_idx and
                        det.points is not None and
                        len(det.points) >= merged.n_points * 0.8):
                    if best_det is None or det.n_points > best_det.n_points:
                        best_det = det

        if best_det is not None and best_det.points is not None:
            ply_path = str(obj_dir / f"{merged.object_id}.ply")
            _save_points_ply(best_det.points, best_det.colors, ply_path)
            merged.object_id = merged.object_id  # keep id

    # Save summary
    summary = [o.to_dict() for o in merged_objects]
    summary_path = str(obj_dir / "detected_objects.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    return str(obj_dir)


def _save_points_ply(vertices, colors, path):
    """Save colored point cloud as ASCII PLY."""
    has_color = colors is not None and len(colors) == len(vertices)
    with open(path, "w") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(vertices)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        if has_color:
            f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write("end_header\n")
        for i, v in enumerate(vertices):
            line = f"{v[0]:.4f} {v[1]:.4f} {v[2]:.4f}"
            if has_color:
                c = colors[i]
                line += f" {c[0]} {c[1]} {c[2]}"
            f.write(line + "\n")


def _grid_cluster_3d(points, cell_size=0.15):
    """Grid-based connected component clustering in 3D."""
    n = len(points)
    if n == 0:
        return np.array([], dtype=int)

    grid = np.floor(points / cell_size).astype(np.int64)
    cell_map = defaultdict(list)
    for i in range(n):
        cell_map[tuple(grid[i])].append(i)

    labels = np.full(n, -1, dtype=int)
    cell_labels = {}
    label = 0

    for key in cell_map:
        if key in cell_labels:
            continue
        queue = [key]
        cell_labels[key] = label
        while queue:
            ck = queue.pop(0)
            for pi in cell_map.get(ck, []):
                labels[pi] = label
            cx, cy, cz = ck
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        if dx == 0 and dy == 0 and dz == 0:
                            continue
                        nb = (cx+dx, cy+dy, cz+dz)
                        if nb in cell_map and nb not in cell_labels:
                            cell_labels[nb] = label
                            queue.append(nb)
        label += 1

    return labels


def _classify_height(h_min, h_max):
    """Classify by vertical position."""
    h_center = (h_min + h_max) / 2
    classes = [
        ("floor", 0.0, 0.15), ("low", 0.15, 0.50),
        ("seat", 0.35, 0.55), ("table", 0.50, 0.85),
        ("counter", 0.85, 1.10), ("wall", 1.00, 2.50),
    ]
    best = "unknown"
    best_overlap = 0
    for name, cmin, cmax in classes:
        overlap = max(0, min(h_max, cmax) - max(h_min, cmin))
        if overlap > best_overlap:
            best_overlap = overlap
            best = name
    return best
