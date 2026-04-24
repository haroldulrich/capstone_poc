"""Object detection from SHARP Gaussian point clouds.

Clusters the object point cloud (non-structural Gaussians) into individual
objects using spatial clustering and height-based classification.

Usage:
    from mesh_from_images.object_detection import detect_objects
    objects = detect_objects("_mesh_from_images_output/room/objects_points.ply")
"""

import json
import numpy as np
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple


# Height classes for common household objects
HEIGHT_CLASSES = [
    ("floor",   0.0,  0.15, "Rugs, baseboards, floor items"),
    ("low",     0.15, 0.50, "Coffee tables, ottomans, low furniture"),
    ("seat",    0.35, 0.55, "Chair seats, sofa cushions"),
    ("table",   0.50, 0.85, "Dining tables, desks"),
    ("counter", 0.85, 1.10, "Kitchen counters, bars"),
    ("wall",    1.00, 2.50, "Shelves, TVs, wall-mounted items"),
]


@dataclass
class DetectedObject:
    """A detected object from spatial clustering."""
    object_id: str
    centroid: List[float]       # [x, y, z]
    bbox_min: List[float]
    bbox_max: List[float]
    n_points: int
    volume: float               # cubic meters
    dominant_color: List[int]   # [R, G, B]
    height_class: str           # floor/low/seat/table/counter/wall
    height_range: List[float]   # [min_y, max_y]
    label: Optional[str] = None
    mesh_path: Optional[str] = None

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "DetectedObject":
        # Handle both per-frame and merged-cloud formats
        fields = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        # Compute missing fields from what's available
        if "volume" not in fields and "bbox_min" in fields and "bbox_max" in fields:
            dims = [fields["bbox_max"][i] - fields["bbox_min"][i] for i in range(3)]
            fields["volume"] = dims[0] * dims[1] * dims[2]
        if "height_range" not in fields and "bbox_min" in fields and "bbox_max" in fields:
            fields["height_range"] = [fields["bbox_min"][1], fields["bbox_max"][1]]
        # Defaults for optional fields
        fields.setdefault("volume", 0.0)
        fields.setdefault("height_range", [0.0, 0.0])
        fields.setdefault("height_class", "unknown")
        fields.setdefault("dominant_color", [128, 128, 128])
        return cls(**fields)


def detect_objects(
    objects_ply_path: str,
    cluster_eps: float = 0.2,
    min_cluster_points: int = 80,
    max_cluster_points: int = 50000,
    vertical_axis: int = 1,
) -> List[DetectedObject]:
    """Detect individual objects from an object point cloud.

    Uses grid-based connected-component clustering (no scipy/sklearn needed).

    Args:
        objects_ply_path: Path to objects_points.ply (colored point cloud).
        cluster_eps: Grid cell size for clustering (meters).
        min_cluster_points: Minimum points per cluster to keep.
        max_cluster_points: Maximum points per cluster (larger = wall fragment).
        vertical_axis: Which axis is vertical (Y=1).

    Returns:
        List of DetectedObject instances.
    """
    # Load point cloud
    verts, colors = _load_points(objects_ply_path)
    if len(verts) == 0:
        return []

    # Two-pass clustering:
    # 1. Grid cluster the full cloud
    # 2. If any cluster is too large (dense room), split by height bands
    labels = _grid_cluster(verts, cell_size=cluster_eps)

    # Check for oversized clusters and split them by height
    from collections import Counter
    cluster_sizes = Counter(labels)
    for label_id, size in cluster_sizes.items():
        if label_id == -1 or size <= max_cluster_points:
            continue
        # This cluster is too big -- split by height bands
        mask = labels == label_id
        sub_pts = verts[mask]
        sub_indices = np.where(mask)[0]

        h_vals = sub_pts[:, vertical_axis]
        h_min, h_max = h_vals.min(), h_vals.max()
        h_range = h_max - h_min
        if h_range < 0.1:
            continue

        # Split into height bands of ~0.3m
        band_size = 0.3
        n_bands = max(2, int(h_range / band_size))
        band_edges = np.linspace(h_min, h_max, n_bands + 1)

        next_label = labels.max() + 1
        for bi in range(n_bands):
            band_mask = (h_vals >= band_edges[bi]) & (h_vals < band_edges[bi + 1])
            band_points = sub_pts[band_mask]
            band_indices = sub_indices[band_mask]

            if len(band_points) < min_cluster_points:
                continue

            # Re-cluster within this band
            sub_labels = _grid_cluster(band_points, cell_size=cluster_eps)
            for sl in set(sub_labels):
                if sl == -1:
                    continue
                sl_mask = sub_labels == sl
                for idx in band_indices[sl_mask]:
                    labels[idx] = next_label
                next_label += 1

    # Process each cluster
    objects = []
    unique_labels = set(labels)
    unique_labels.discard(-1)

    for label_id in sorted(unique_labels):
        mask = labels == label_id
        n_pts = int(mask.sum())

        if n_pts < min_cluster_points or n_pts > max_cluster_points:
            continue

        pts = verts[mask]
        cls = colors[mask] if colors is not None else None

        bbox_min = pts.min(axis=0)
        bbox_max = pts.max(axis=0)
        extent = bbox_max - bbox_min
        centroid = pts.mean(axis=0)
        volume = float(np.prod(extent))

        # Dominant color
        if cls is not None and len(cls) > 0:
            # Use median color (more robust than mean)
            dom_color = np.median(cls, axis=0).astype(int).tolist()
        else:
            dom_color = [128, 128, 128]

        # Height classification
        h_min = float(pts[:, vertical_axis].min())
        h_max = float(pts[:, vertical_axis].max())
        h_class = _classify_height(h_min, h_max)

        objects.append(DetectedObject(
            object_id=f"obj_{len(objects)}",
            centroid=[round(float(c), 3) for c in centroid],
            bbox_min=[round(float(c), 3) for c in bbox_min],
            bbox_max=[round(float(c), 3) for c in bbox_max],
            n_points=n_pts,
            volume=round(volume, 4),
            dominant_color=dom_color[:3],
            height_class=h_class,
            height_range=[round(h_min, 3), round(h_max, 3)],
        ))

    # Sort by size (largest first)
    objects.sort(key=lambda o: -o.n_points)
    return objects


def filter_objects(objects: List[DetectedObject]) -> List[DetectedObject]:
    """Filter out wall fragments, floor slabs, and tiny noise clusters.

    Keeps only objects that look like real furniture/items.
    """
    good = []
    for o in objects:
        dims = [o.bbox_max[i] - o.bbox_min[i] for i in range(3)]
        aspect = max(dims) / max(min(dims), 0.01)

        # Reject: height-band slabs (thin and long)
        if min(dims) < 0.35 and max(dims) > 2.0 and aspect > 8:
            continue
        # Reject: tiny clusters
        if o.n_points < 200:
            continue
        good.append(o)

    return good


def save_detected_objects(objects: List[DetectedObject], output_dir: str) -> str:
    """Save detected objects to JSON."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = str(out / "detected_objects.json")
    with open(path, "w") as f:
        json.dump([o.to_dict() for o in objects], f, indent=2)
    return path


def load_detected_objects(path: str) -> List[DetectedObject]:
    """Load detected objects from JSON."""
    with open(path) as f:
        return [DetectedObject.from_dict(d) for d in json.load(f)]


def print_object_summary(objects: List[DetectedObject]):
    """Print a summary of detected objects."""
    if not objects:
        print("  No objects detected")
        return
    print(f"  Detected {len(objects)} objects:")
    for obj in objects:
        dims = [obj.bbox_max[i] - obj.bbox_min[i] for i in range(3)]
        print(f"    {obj.object_id}: {obj.height_class}, "
              f"{obj.n_points:,} pts, "
              f"dims={dims[0]:.2f}x{dims[1]:.2f}x{dims[2]:.2f}m, "
              f"color=RGB({obj.dominant_color[0]},{obj.dominant_color[1]},{obj.dominant_color[2]})")


# -- Internal helpers --


def _load_points(ply_path: str) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Load vertices and optional colors from an ASCII PLY."""
    vertices = []
    colors = []
    n_verts = 0
    has_color = False
    in_header = True

    with open(ply_path, "r", errors="replace") as f:
        for line in f:
            line_s = line.strip()
            if in_header:
                if line_s.startswith("element vertex"):
                    n_verts = int(line_s.split()[-1])
                if "red" in line_s:
                    has_color = True
                if line_s == "end_header":
                    in_header = False
                continue
            if n_verts <= 0:
                break
            parts = line_s.split()
            if len(parts) >= 3:
                vertices.append([float(parts[0]), float(parts[1]), float(parts[2])])
                if has_color and len(parts) >= 6:
                    colors.append([int(parts[3]), int(parts[4]), int(parts[5])])
            n_verts -= 1

    v = np.array(vertices, dtype=np.float64) if vertices else np.zeros((0, 3))
    c = np.array(colors, dtype=np.uint8) if colors else None
    return v, c


def _grid_cluster(points: np.ndarray, cell_size: float = 0.2) -> np.ndarray:
    """Grid-based connected component clustering.

    Assigns each point to a grid cell, then merges adjacent cells into
    connected components using flood-fill. No scipy/sklearn needed.

    Returns:
        (N,) int array of cluster labels (-1 for noise/unassigned).
    """
    n = len(points)
    if n == 0:
        return np.array([], dtype=int)

    # Quantize to grid
    grid_coords = np.floor(points / cell_size).astype(np.int64)

    # Map grid cells to point indices
    cell_to_points: Dict[Tuple, List[int]] = {}
    for i in range(n):
        key = tuple(grid_coords[i])
        if key not in cell_to_points:
            cell_to_points[key] = []
        cell_to_points[key].append(i)

    # Flood-fill connected components (26-connected in 3D)
    labels = np.full(n, -1, dtype=int)
    cell_labels: Dict[Tuple, int] = {}
    current_label = 0

    for cell_key in cell_to_points:
        if cell_key in cell_labels:
            continue

        # BFS flood-fill from this cell
        queue = [cell_key]
        cell_labels[cell_key] = current_label

        while queue:
            ck = queue.pop(0)
            # Mark all points in this cell
            for pi in cell_to_points.get(ck, []):
                labels[pi] = current_label

            # Check 26 neighbors
            cx, cy, cz = ck
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        if dx == 0 and dy == 0 and dz == 0:
                            continue
                        neighbor = (cx + dx, cy + dy, cz + dz)
                        if neighbor in cell_to_points and neighbor not in cell_labels:
                            cell_labels[neighbor] = current_label
                            queue.append(neighbor)

        current_label += 1

    return labels


def _classify_height(h_min: float, h_max: float) -> str:
    """Classify object by its vertical position."""
    h_center = (h_min + h_max) / 2

    best_class = "unknown"
    best_overlap = 0

    for name, class_min, class_max, _ in HEIGHT_CLASSES:
        # Overlap between object height range and class range
        overlap_min = max(h_min, class_min)
        overlap_max = min(h_max, class_max)
        overlap = max(0, overlap_max - overlap_min)

        if overlap > best_overlap:
            best_overlap = overlap
            best_class = name

    return best_class
