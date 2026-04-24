"""Room legend -- comprehensive tracking, reporting, and evaluation of room reconstruction.

Collects all room-related metadata into a single legend file:
- Room dimensions (wall lengths, perimeter, area, height)
- Wall detection data (scores, azimuths, depths, classification)
- Corner positions and annotations
- Capture metadata (frames, coverage, mode)
- Run history for comparison

Saves to both _mesh_from_images_output/ (per-run) and _runner_logs/ (historical).
"""

import json
import numpy as np
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional


def build_room_legend(
    floor_plan: np.ndarray,
    floor_height: float,
    ceiling_height: float,
    wall_info: Optional[Dict] = None,
    spatial_profiles: Optional[Dict] = None,
    quality_report: Optional[Dict] = None,
    capture_mode: Optional[str] = None,
    features: Optional[List] = None,
    config: Optional[Dict] = None,
) -> Dict:
    """Build a comprehensive room legend from all available data.

    Args:
        floor_plan: (K, 2) floor plan polygon vertices.
        floor_height: Floor Y coordinate.
        ceiling_height: Ceiling Y coordinate.
        wall_info: Dict from wall detection (walls, classification, etc.).
        spatial_profiles: Dict of per-frame spatial profiles.
        quality_report: Dict with accepted/rejected frame counts.
        capture_mode: "stationary" or "walking".
        features: List of detected wall features (bay windows, etc.).
        config: Pipeline config dict.

    Returns:
        Comprehensive legend dict.
    """
    room_height = ceiling_height - floor_height

    # Room dimensions from polygon
    n = len(floor_plan)
    wall_lengths = []
    wall_angles = []
    for i in range(n):
        j = (i + 1) % n
        length = float(np.linalg.norm(floor_plan[j] - floor_plan[i]))
        wall_lengths.append(round(length, 2))

        # Angle at this corner
        if n >= 3:
            prev = floor_plan[(i - 1) % n]
            curr = floor_plan[i]
            nxt = floor_plan[(i + 1) % n]
            v1 = prev - curr
            v2 = nxt - curr
            cos_angle = np.dot(v1, v2) / (max(np.linalg.norm(v1), 1e-10) * max(np.linalg.norm(v2), 1e-10))
            angle = float(np.degrees(np.arccos(np.clip(cos_angle, -1, 1))))
            wall_angles.append(round(angle, 1))

    import cv2
    area = float(cv2.contourArea(floor_plan.astype(np.float32).reshape(-1, 1, 2)))
    perimeter = float(cv2.arcLength(floor_plan.astype(np.float32).reshape(-1, 1, 2), True))

    legend = {
        "timestamp": datetime.now().isoformat(),
        "room": {
            "n_walls": n,
            "wall_lengths": wall_lengths,
            "wall_angles": wall_angles,
            "perimeter": round(perimeter, 2),
            "floor_area": round(area, 2),
            "room_height": round(room_height, 2),
            "floor_height": round(floor_height, 2),
            "ceiling_height": round(ceiling_height, 2),
            "polygon_2d": floor_plan.tolist(),
        },
        "shape_classification": "unknown",
    }

    # Classify shape from wall count and angles
    if n == 4:
        right_angles = sum(1 for a in wall_angles if abs(a - 90) < 15)
        if right_angles >= 3:
            legend["shape_classification"] = "rectangle"
        else:
            legend["shape_classification"] = "quadrilateral"
    elif n == 5:
        legend["shape_classification"] = "pentagon"
    elif n == 6:
        legend["shape_classification"] = "hexagon (possible bay window room)"
    elif n > 6:
        legend["shape_classification"] = f"{n}-gon (complex)"
    else:
        legend["shape_classification"] = "triangle or degenerate"

    # Wall detection data
    if wall_info:
        legend["wall_detection"] = {
            "n_raw_walls": wall_info.get("n_walls_raw", wall_info.get("n_walls", 0)),
            "n_confident_walls": wall_info.get("n_walls_confident", 0),
            "classification": wall_info.get("classification", {}),
            "regularize_mode": wall_info.get("regularize", "unknown"),
            "coverage_deg": round(wall_info.get("total_coverage_deg", 0), 1),
            "walls": wall_info.get("walls", []),
        }

    # Wall features (bay windows, etc.)
    if features:
        legend["wall_features"] = [{
            "wall_index": f.wall_index,
            "type": f.feature_type,
            "wall_range": [round(f.wall_fraction_start, 3), round(f.wall_fraction_end, 3)],
            "depth_offset": round(f.depth_offset, 2),
            "return_angle_deg": f.return_angle_deg,
            "confidence": round(f.confidence, 3),
        } for f in features]

    # Capture metadata
    if spatial_profiles:
        profiles = spatial_profiles if isinstance(spatial_profiles, dict) else {}
        legend["capture"] = {
            "mode": capture_mode or "unknown",
            "n_frames_total": len(profiles),
            "angular_coverage_deg": round(wall_info.get("total_coverage_deg", 0) if wall_info else 0, 1),
        }

    # Quality report
    if quality_report:
        legend["quality"] = {
            "n_accepted": quality_report.get("n_accepted", 0),
            "n_rejected": quality_report.get("n_rejected", 0),
            "n_structural": quality_report.get("n_structural_gaussians", 0),
            "n_object": quality_report.get("n_object_gaussians", 0),
        }

    # Config
    if config:
        legend["config"] = config

    return legend


def save_room_legend(
    legend: Dict,
    output_dir: str,
    also_log: bool = True,
) -> str:
    """Save room legend to output directory and optionally to runner logs.

    Args:
        legend: Legend dict from build_room_legend.
        output_dir: Pipeline output directory.
        also_log: If True, also save a timestamped copy to _runner_logs/.

    Returns:
        Path to saved legend file.
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # Save to output dir
    legend_path = str(out_path / "room_legend.json")
    with open(legend_path, "w") as f:
        json.dump(legend, f, indent=2)

    # Save timestamped copy to runner logs (always at project root)
    if also_log:
        log_dir = Path(__file__).resolve().parent.parent / "_runner_logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%dT%H%M%S")
        log_path = str(log_dir / f"room_legend_{timestamp}.json")
        with open(log_path, "w") as f:
            json.dump(legend, f, indent=2)

    return legend_path


def print_room_summary(legend: Dict):
    """Print a human-readable room summary to terminal."""
    room = legend.get("room", {})
    n = room.get("n_walls", 0)

    print(f"\n{'=' * 50}")
    print(f"  ROOM SUMMARY")
    print(f"{'=' * 50}")
    print(f"  Shape: {legend.get('shape_classification', 'unknown')}")
    print(f"  Walls: {n}")

    if room.get("wall_lengths"):
        lengths = room["wall_lengths"]
        print(f"  Wall lengths: {', '.join(f'{l:.1f}' for l in lengths)}")

    if room.get("wall_angles"):
        angles = room["wall_angles"]
        print(f"  Corner angles: {', '.join(f'{a:.0f} deg' for a in angles)}")

    print(f"  Perimeter: {room.get('perimeter', 0):.1f}")
    print(f"  Floor area: {room.get('floor_area', 0):.1f}")
    print(f"  Room height: {room.get('room_height', 0):.1f}")
    print(f"  Floor: {room.get('floor_height', 0):.2f}, Ceiling: {room.get('ceiling_height', 0):.2f}")

    # Wall detection
    wd = legend.get("wall_detection", {})
    if wd:
        cls = wd.get("classification", {})
        print(f"\n  Wall detection:")
        print(f"    Raw walls: {wd.get('n_raw_walls', 0)}, "
              f"Confident: {wd.get('n_confident_walls', 0)}")
        print(f"    Classification: {cls.get('shape', 'unknown')}")
        print(f"    Coverage: {wd.get('coverage_deg', 0):.0f} deg / 360 deg")

    # Features
    features = legend.get("wall_features", [])
    if features:
        print(f"\n  Wall features:")
        for f in features:
            print(f"    Wall {f['wall_index']}: {f['type']} "
                  f"(depth={f['depth_offset']:.1f}, conf={f['confidence']:.2f})")

    # Quality
    q = legend.get("quality", {})
    if q:
        total = q.get("n_accepted", 0) + q.get("n_rejected", 0)
        print(f"\n  Quality:")
        print(f"    Frames: {q.get('n_accepted', 0)}/{total} accepted")
        print(f"    Structural: {q.get('n_structural', 0):,}, Object: {q.get('n_object', 0):,}")

    print(f"{'=' * 50}")


def render_legend_overlay(
    img: "np.ndarray",
    legend: Dict,
    position: str = "bottom-left",
    font_scale: float = 0.35,
) -> "np.ndarray":
    """Render room legend as a text overlay on an image.

    Args:
        img: BGR image to overlay on (modified in place).
        legend: Room legend dict.
        position: "bottom-left", "top-left", "top-right", "bottom-right".
        font_scale: Text size.

    Returns:
        Modified image.
    """
    import cv2

    room = legend.get("room", {})
    shape = legend.get("shape_classification", "unknown")
    features = legend.get("wall_features", [])

    # Build text lines
    lines = [
        f"Shape: {shape}",
        f"Walls: {room.get('n_walls', '?')}",
        f"Area: {room.get('floor_area', 0):.1f}",
        f"Height: {room.get('room_height', 0):.1f}",
        f"Perimeter: {room.get('perimeter', 0):.1f}",
    ]

    if room.get("wall_lengths"):
        lengths = room["wall_lengths"]
        if len(lengths) <= 6:
            lines.append(f"Walls: {', '.join(f'{l:.1f}' for l in lengths)}")

    if features:
        for f in features:
            lines.append(f"Feature: {f['type']} (wall {f['wall_index']})")

    q = legend.get("quality", {})
    if q:
        total = q.get("n_accepted", 0) + q.get("n_rejected", 0)
        lines.append(f"Frames: {q.get('n_accepted', 0)}/{total}")

    # Calculate text box size
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = 1
    line_height = int(20 * font_scale / 0.35)
    padding = 8
    max_width = 0
    for line in lines:
        (w, h), _ = cv2.getTextSize(line, font, font_scale, thickness)
        max_width = max(max_width, w)

    box_w = max_width + padding * 2
    box_h = len(lines) * line_height + padding * 2

    # Position
    h_img, w_img = img.shape[:2]
    if "bottom" in position:
        y0 = h_img - box_h - 10
    else:
        y0 = 10
    if "right" in position:
        x0 = w_img - box_w - 10
    else:
        x0 = 10

    # Draw semi-transparent background
    overlay = img.copy()
    cv2.rectangle(overlay, (x0, y0), (x0 + box_w, y0 + box_h), (255, 255, 255), -1)
    cv2.addWeighted(overlay, 0.85, img, 0.15, 0, img)
    cv2.rectangle(img, (x0, y0), (x0 + box_w, y0 + box_h), (100, 100, 100), 1)

    # Draw text
    for i, line in enumerate(lines):
        y = y0 + padding + (i + 1) * line_height - 4
        cv2.putText(img, line, (x0 + padding, y), font, font_scale, (0, 0, 0), thickness)

    return img


def save_room_design_with_legend(
    vertices: "np.ndarray",
    legend: Dict,
    output_path: str,
    resolution: int = 800,
):
    """Generate a bird's eye snapshot of room design with legend overlay.

    Args:
        vertices: (V, 3) room design mesh vertices.
        legend: Room legend dict.
        output_path: Path for output PNG.
        resolution: Image resolution.
    """
    import cv2
    import numpy as np
    from pathlib import Path

    # Render bird's eye view
    extents = vertices.max(axis=0) - vertices.min(axis=0)
    vertical_axis = int(np.argmin(extents))
    horiz = [i for i in range(3) if i != vertical_axis]
    pts_2d = vertices[:, horiz]

    margin = 0.12
    bmin = pts_2d.min(axis=0)
    bmax = pts_2d.max(axis=0)
    extent = bmax - bmin
    extent = np.maximum(extent, 0.01)
    bmin -= extent * margin
    bmax += extent * margin

    scale = (resolution - 40) / max((bmax - bmin).max(), 1e-6)
    img = np.full((resolution, resolution, 3), 255, dtype=np.uint8)

    px = ((pts_2d[:, 0] - bmin[0]) * scale + 20).astype(int)
    py = ((pts_2d[:, 1] - bmin[1]) * scale + 20).astype(int)
    valid = (px >= 0) & (px < resolution) & (py >= 0) & (py < resolution)

    # Draw filled polygon
    if len(vertices) < 100:
        pts_draw = np.column_stack([px[valid], py[valid]])
        if len(pts_draw) >= 3:
            hull = cv2.convexHull(pts_draw.astype(np.float32).reshape(-1, 1, 2))
            cv2.fillPoly(img, [hull.astype(np.int32)], (220, 220, 220))
            cv2.polylines(img, [hull.astype(np.int32)], True, (80, 80, 80), 2)

    # Draw vertices
    point_size = 5 if len(vertices) < 50 else 2
    for i in range(len(px)):
        if valid[i]:
            cv2.circle(img, (px[i], py[i]), point_size, (50, 50, 200), -1)

    # Add legend overlay
    img = render_legend_overlay(img, legend, position="bottom-left")

    # Title
    shape = legend.get("shape_classification", "")
    cv2.putText(img, f"Room Design ({shape})", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(output_path, img)


def compare_legends(current: Dict, previous: Dict) -> Dict:
    """Compare two room legends and report changes.

    Args:
        current: Current run's legend.
        previous: Previous run's legend.

    Returns:
        Dict with comparison results.
    """
    curr_room = current.get("room", {})
    prev_room = previous.get("room", {})

    changes = {
        "walls_changed": curr_room.get("n_walls") != prev_room.get("n_walls"),
        "area_change_pct": 0,
        "perimeter_change_pct": 0,
        "height_change_pct": 0,
        "shape_changed": current.get("shape_classification") != previous.get("shape_classification"),
    }

    # Percentage changes
    for key in ["floor_area", "perimeter", "room_height"]:
        curr_val = curr_room.get(key, 0)
        prev_val = prev_room.get(key, 0)
        if prev_val > 0:
            pct = (curr_val - prev_val) / prev_val * 100
            changes[f"{key}_change_pct"] = round(pct, 1)

    # Quality changes
    curr_q = current.get("quality", {})
    prev_q = previous.get("quality", {})
    if curr_q and prev_q:
        changes["accepted_change"] = curr_q.get("n_accepted", 0) - prev_q.get("n_accepted", 0)

    return changes
