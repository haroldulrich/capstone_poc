"""Building assembly -- stack floors vertically into a complete building.

Takes assembled floor meshes and stacks them at the correct heights
to produce a multi-story building model.
"""

import json
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple

from .config import BuildingConfig
from .floor_assembly import assemble_floor, assemble_floor_from_plan, save_floor_mesh


# Floor-level colors for visual distinction
FLOOR_COLORS = [
    (200, 200, 200, 255),   # ground floor -- light grey
    (180, 200, 220, 255),   # floor 1 -- light blue
    (200, 220, 180, 255),   # floor 2 -- light green
    (220, 200, 180, 255),   # floor 3 -- light orange
    (210, 190, 220, 255),   # floor 4 -- light purple
]


def _annotate_building(
    building_verts: np.ndarray,
    building_faces: np.ndarray,
    config: BuildingConfig,
    floor_info: List[Dict],
    total_height: float,
    vertical_axis: int = 1,
    existing_colors: np.ndarray = None,
) -> tuple:
    """Add annotations to a building mesh.

    Adds:
    - XYZ compass icon at the base
    - Floor-level color coding (only for vertices without existing colors)
    - Scale bar at the base
    - Floor separator markers (small colored pyramids at each floor level)

    When existing_colors is provided (from room_annotated.ply), those colors
    are preserved. Floor-level tints only apply to uncolored structural geometry.

    Returns (vertices, faces, colors).
    """
    from mesh_from_images.room_annotations import (
        _make_compass, _make_scale_bar, _make_pyramid,
        SCALE_BAR_COLOR,
    )

    horiz = [i for i in range(3) if i != vertical_axis]

    # Building extent for sizing markers
    if len(building_verts) > 0:
        bmin = building_verts.min(axis=0)
        bmax = building_verts.max(axis=0)
        extent = bmax - bmin
        building_size = max(extent.max(), 1.0)
    else:
        bmin = np.zeros(3)
        bmax = np.ones(3)
        building_size = 5.0

    marker_size = building_size * 0.03

    # Start with building mesh
    n_verts = len(building_verts)
    all_verts = [building_verts.astype(np.float64)]
    all_faces = [building_faces.copy()]

    # Use existing colors if provided, otherwise apply floor-level tints
    if existing_colors is not None and len(existing_colors) == n_verts:
        vert_colors = existing_colors.copy()
    else:
        vert_colors = np.full((n_verts, 4), 200, dtype=np.uint8)
        vert_colors[:, 3] = 255
        vert_offset = 0
        for fi, finfo in enumerate(floor_info):
            n_fv = finfo.get("n_vertices", 0)
            color = FLOOR_COLORS[fi % len(FLOOR_COLORS)]
            vert_colors[vert_offset:vert_offset + n_fv] = color
            vert_offset += n_fv

    all_colors = [vert_colors]
    offset = n_verts

    # XYZ Compass at the base corner (inside the footprint)
    inset = marker_size * 2
    compass_origin = np.zeros(3)
    compass_origin[horiz[0]] = bmin[horiz[0]] + inset
    compass_origin[horiz[1]] = bmin[horiz[1]] + inset
    compass_origin[vertical_axis] = bmin[vertical_axis]

    compass_size = marker_size * 4
    v, f, c = _make_compass(compass_origin, compass_size)
    all_verts.append(v)
    all_faces.append(f + offset)
    all_colors.append(c)
    offset += len(v)

    # Scale bar at base (inside the footprint, along the first horizontal edge)
    bar_origin = np.zeros(3)
    bar_origin[horiz[0]] = bmin[horiz[0]] + inset
    bar_origin[horiz[1]] = bmin[horiz[1]] + inset * 0.5
    bar_origin[vertical_axis] = bmin[vertical_axis]

    bar_length = building_size * 0.15
    v, f, c = _make_scale_bar(bar_origin, bar_length, marker_size * 0.5,
                               marker_size * 0.3, SCALE_BAR_COLOR)
    all_verts.append(v)
    all_faces.append(f + offset)
    all_colors.append(c)
    offset += len(v)

    # Floor markers -- colored pyramids at each room corner on each floor level
    floor_marker_colors = [
        (255, 50, 50, 255),     # red -- floor 0
        (50, 50, 255, 255),     # blue -- floor 1
        (50, 200, 50, 255),     # green -- floor 2
        (255, 200, 50, 255),    # yellow -- floor 3
    ]

    # Find corners of each floor's rooms from the building vertices
    cumulative_h = 0.0
    vert_start = 0
    for fi, finfo in enumerate(floor_info):
        n_fv = finfo.get("n_vertices", 0)
        if n_fv == 0:
            cumulative_h += finfo.get("actual_height", finfo.get("height", 2.8))
            continue

        # Get this floor's vertices
        floor_verts = building_verts[vert_start:vert_start + n_fv]
        vert_start += n_fv

        # Find corner positions (vertices at the floor level)
        floor_level = floor_verts[:, vertical_axis].min()
        floor_mask = np.abs(floor_verts[:, vertical_axis] - floor_level) < 0.5
        floor_corners = floor_verts[floor_mask]

        color = floor_marker_colors[fi % len(floor_marker_colors)]

        # Place a pyramid at each floor corner
        for corner in floor_corners:
            v, f, c = _make_pyramid(corner, marker_size * 1.2, color)
            all_verts.append(v)
            all_faces.append(f + offset)
            all_colors.append(c)
            offset += len(v)

        cumulative_h += finfo.get("actual_height", finfo.get("height", 2.8))

    return (
        np.concatenate(all_verts),
        np.concatenate(all_faces),
        np.concatenate(all_colors),
    )


def assemble_building(
    config: BuildingConfig,
    output_dir: str = "_building_output",
    vertical_axis: int = 1,
) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """Assemble a complete building from floor configs.

    Args:
        config: BuildingConfig with all floors and rooms.
        output_dir: Directory for output files.
        vertical_axis: Which axis is vertical (Y=1).

    Returns:
        (vertices, faces, info_dict) of the complete building.
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    print(f"{'=' * 60}")
    print(f"  Building Assembly: {config.name}")
    print(f"  {config.n_floors} floor(s)")
    print(f"{'=' * 60}")

    all_verts = []
    all_faces = []
    all_colors = []
    has_any_color = False
    offset = 0
    floor_info = []
    current_height = 0.0

    # First pass: assemble all floors, normalize heights
    floor_meshes = []  # (verts, faces, colors, info, actual_height)

    for floor_config in sorted(config.floors, key=lambda f: f.floor_index):
        print(f"\n--- Floor {floor_config.floor_index}: {floor_config.label} ---")

        # Use floor-plan-based assembly when a floor plan is provided
        if floor_config.floor_plan_path and Path(floor_config.floor_plan_path).exists():
            from .floor_plan import FloorPlan
            fp = FloorPlan.load(floor_config.floor_plan_path)
            # Build room_id -> source_ply mapping from config
            room_scans = {r.room_id: r.source_ply for r in floor_config.rooms}
            verts, faces, colors, info = assemble_floor_from_plan(
                fp, room_scans, vertical_axis)
        else:
            verts, faces, colors, info = assemble_floor(floor_config, vertical_axis)

        if len(verts) == 0:
            print(f"  WARNING: Floor {floor_config.floor_index} produced no geometry")
            floor_info.append(info)
            continue

        if colors is not None:
            has_any_color = True

        # Measure and normalize to Y=0
        actual_height = verts[:, vertical_axis].max() - verts[:, vertical_axis].min()
        room_floor = verts[:, vertical_axis].min()
        verts[:, vertical_axis] -= room_floor

        floor_meshes.append((verts, faces, colors, info, actual_height))

    # Second pass: remove shared ceiling/floor faces and stack
    for i, (verts, faces, colors, info, actual_height) in enumerate(floor_meshes):
        is_first = (i == 0)
        is_last = (i == len(floor_meshes) - 1)
        tolerance = actual_height * 0.05
        v_min = verts[:, vertical_axis].min()
        v_max = verts[:, vertical_axis].max()

        face_mask = np.ones(len(faces), dtype=bool)

        # Remove bottom faces for all floors except ground
        if not is_first:
            for fi_idx in range(len(faces)):
                face_v = verts[faces[fi_idx], vertical_axis]
                if np.all(np.abs(face_v - v_min) < tolerance):
                    face_mask[fi_idx] = False

        # Remove ceiling faces for all floors except top
        if not is_last:
            for fi_idx in range(len(faces)):
                face_v = verts[faces[fi_idx], vertical_axis]
                if np.all(np.abs(face_v - v_max) < tolerance):
                    face_mask[fi_idx] = False

        n_removed = (~face_mask).sum()
        faces = faces[face_mask]
        if n_removed > 0:
            parts = []
            if not is_first:
                parts.append("bottom")
            if not is_last:
                parts.append("top")
            print(f"    Removed {n_removed} {'+'.join(parts)} faces (shared between floors)")

        # Stack vertically
        verts[:, vertical_axis] += current_height

        # Save individual floor
        floor_path = str(out_path / f"floor_{i}.ply")
        save_floor_mesh(verts, faces, floor_path, colors)
        print(f"  Saved floor -> {floor_path}")

        all_verts.append(verts)
        all_faces.append(faces + offset)
        if colors is not None:
            all_colors.append(colors)
        else:
            default_c = np.full((len(verts), 4), 200, dtype=np.uint8)
            default_c[:, 3] = 255
            all_colors.append(default_c)
        offset += len(verts)

        info["vertical_offset"] = current_height
        info["actual_height"] = actual_height
        floor_info.append(info)

        current_height += actual_height
        print(f"    Floor height: {actual_height:.2f} (stacked at {current_height:.2f})")

    if not all_verts:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64), {"error": "no floors"}

    building_verts = np.concatenate(all_verts)
    building_faces = np.concatenate(all_faces)
    building_colors = np.concatenate(all_colors) if has_any_color else None

    # Save combined building (with colors if available)
    building_path = str(out_path / "building.ply")
    save_floor_mesh(building_verts, building_faces, building_path, building_colors)
    print(f"\n  Complete building -> {building_path}")

    # Save annotated building with compass, floor markers, scale bar
    print("  Adding building annotations...")
    ann_verts, ann_faces, ann_colors = _annotate_building(
        building_verts, building_faces, config, floor_info, current_height, vertical_axis,
        existing_colors=building_colors,
    )
    from mesh_from_images.room_annotations import save_annotated_room_ply
    ann_path = str(out_path / "building_annotated.ply")
    save_annotated_room_ply(ann_verts, ann_faces, ann_colors, ann_path)
    print(f"  Annotated building -> {ann_path}")

    # Save as STL
    try:
        import trimesh
        mesh = trimesh.Trimesh(vertices=building_verts, faces=building_faces)
        stl_path = str(out_path / "building.stl")
        mesh.export(stl_path)
        print(f"  Building STL -> {stl_path}")
    except ImportError:
        pass

    # Save building info
    building_info = {
        "name": config.name,
        "n_floors": len(floor_info),
        "total_height": current_height,
        "n_vertices": len(building_verts),
        "n_faces": len(building_faces),
        "floors": floor_info,
    }

    def _json_safe(obj):
        """Recursively convert numpy types for JSON serialization."""
        if isinstance(obj, dict):
            return {k: _json_safe(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_json_safe(v) for v in obj]
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj

    info_path = str(out_path / "building_info.json")
    with open(info_path, "w") as f:
        json.dump(_json_safe(building_info), f, indent=2)
    print(f"  Building info -> {info_path}")

    # Print summary
    print(f"\n{'=' * 60}")
    print(f"  BUILDING SUMMARY")
    print(f"{'=' * 60}")
    print(f"  Name: {config.name}")
    print(f"  Floors: {len(floor_info)}")
    print(f"  Total height: {current_height:.1f}")
    total_rooms = sum(fi.get("n_rooms", 0) for fi in floor_info)
    print(f"  Total rooms: {total_rooms}")
    print(f"  Total geometry: {len(building_verts):,} vertices, {len(building_faces):,} faces")
    print(f"{'=' * 60}")

    return building_verts, building_faces, building_info
