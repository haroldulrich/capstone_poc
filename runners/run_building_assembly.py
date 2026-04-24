#!/usr/bin/env python3
"""Building Assembly -- combine room designs into a multi-floor building.

Usage:
    # From a building config file
    python runners/run_building_assembly.py --config building_config.json

    # Create a template config (fill in room paths)
    python runners/run_building_assembly.py --template 2

    # Quick single-floor from a directory of room outputs
    python runners/run_building_assembly.py --rooms _mesh_from_images_output/
"""

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def create_template(n_floors: int, output_path: str = "building_config.json"):
    """Create a template building_config.json."""
    from building_assembly.config import BuildingConfig, FloorConfig, RoomPlacement

    floors = []
    for i in range(n_floors):
        floors.append(FloorConfig(
            floor_index=i,
            label=f"Floor {i}" if i > 0 else "Ground Floor",
            height=2.8,
            rooms=[
                RoomPlacement(
                    room_id=f"room_{i}_1",
                    source_ply=f"captures/room_{i}_1/room_annotated.ply",
                    legend_json=f"captures/room_{i}_1/room_legend.json",
                    position=[0, 0],
                    label=f"Room {i}.1",
                ),
            ],
        ))

    config = BuildingConfig(
        name="My Building",
        n_floors=n_floors,
        floors=floors,
    )
    config.save(output_path)
    print(f"Template saved -> {output_path}")
    print(f"Edit the file to set room source paths, positions, and labels.")


def _prompt(msg: str, default: str = "") -> str:
    """Prompt user with a default value."""
    if default:
        result = input(f"  {msg} [{default}]: ").strip()
        return result if result else default
    return input(f"  {msg}: ").strip()


def run_wizard(output_config: str = "building_config.json", output_dir: str = "_building_output"):
    """Interactive building config builder."""
    from building_assembly.config import BuildingConfig, FloorConfig, RoomPlacement, RoomConnection
    from building_assembly.building import assemble_building
    import glob

    print("=" * 60)
    print("  Building Assembly Wizard")
    print("=" * 60)
    print()

    name = _prompt("Building name", "My House")
    n_floors = int(_prompt("Number of floors/stories", "1"))

    floors = []
    for fi in range(n_floors):
        print(f"\n--- Floor {fi} ---")
        if fi == 0:
            label = _prompt("Floor name", "Ground Floor")
        else:
            label = _prompt("Floor name", f"Floor {fi}")

        height_str = _prompt("Ceiling height in meters (default 2.8)", "2.8")
        height = float(height_str)

        rooms = []
        room_idx = 0
        while True:
            print(f"\n  Room {room_idx + 1} on {label}:")
            room_name = _prompt("Room name (or 'done' to finish this floor)", "")
            if room_name.lower() in ("done", "d", ""):
                if room_idx == 0:
                    print("  (At least one room needed -- skipping floor)")
                break

            # Try to find PLY files
            # Suggest the best available room PLY
            default_ply = _find_best_room_ply(Path("_mesh_from_images_output"))
            if not default_ply:
                default_ply = "_mesh_from_images_output/room_design.ply"
            source = _prompt("Room PLY path", default_ply)

            # Check if it exists
            if not Path(source).exists():
                # Try glob
                matches = glob.glob(source)
                if matches:
                    source = matches[0]
                    print(f"  Found: {source}")
                else:
                    print(f"  WARNING: {source} not found -- will fail at assembly time")

            # Try to find room_legend.json alongside the source PLY
            legend_path = Path(source).parent / "room_legend.json"
            legend = str(legend_path) if legend_path.exists() else None

            pos_x = float(_prompt("Position X on floor plan", "0"))
            pos_z = float(_prompt("Position Z on floor plan", str(room_idx * 15)))
            rotation = float(_prompt("Rotation degrees", "0"))

            rooms.append(RoomPlacement(
                room_id=room_name.lower().replace(" ", "_"),
                source_ply=source,
                legend_json=legend,
                position=[pos_x, pos_z],
                rotation_deg=rotation,
                label=room_name,
            ))
            room_idx += 1

            another = _prompt("Add another room to this floor? (y/n)", "n")
            if another.lower() != "y":
                break

        if rooms:
            floors.append(FloorConfig(
                floor_index=fi,
                label=label,
                height=height,
                rooms=rooms,
            ))

    if not floors:
        print("\nNo floors configured. Exiting.")
        return

    config = BuildingConfig(
        name=name,
        n_floors=len(floors),
        floors=floors,
    )

    # Save config
    config.save(output_config)
    print(f"\nConfig saved -> {output_config}")

    # Ask to assemble now
    do_build = _prompt("Assemble building now? (y/n)", "y")
    if do_build.lower() == "y":
        print()
        assemble_building(config, output_dir)

        from utils.run_logger import log_run
        log_run("building_assembly", {"mode": "wizard", "config": output_config, "n_floors": len(floors)})


def _find_best_room_ply(directory: Path) -> str:
    """Find the best room PLY in a directory.

    Priority: room_annotated.ply > room_design_refined.ply > room_design.ply
    Annotated has RGBA colors (corner markers, compass, scale bar) that survive
    through the assembly pipeline. Refined has bay windows. Design is base rectangle.
    """
    for name in ["room_annotated.ply", "room_design_refined.ply", "room_design.ply"]:
        candidate = directory / name
        if candidate.exists():
            return str(candidate)
    # Fallback: any room_design*.ply
    matches = sorted(directory.glob("room_design*.ply"))
    return str(matches[0]) if matches else ""


def quick_single_floor(rooms_dir: str, output_dir: str):
    """Quick assembly from a single directory containing room output."""
    from building_assembly.config import BuildingConfig, FloorConfig, RoomPlacement
    from building_assembly.building import assemble_building

    rooms_path = Path(rooms_dir)

    # Find the best room PLY (refined > annotated > design)
    best_ply = _find_best_room_ply(rooms_path)
    if not best_ply:
        print(f"No room_design*.ply or room_annotated.ply found in {rooms_dir}")
        sys.exit(1)

    print(f"Using room source: {best_ply}")

    legend = rooms_path / "room_legend.json"
    rooms = [RoomPlacement(
        room_id="room_0",
        source_ply=best_ply,
        legend_json=str(legend) if legend.exists() else None,
        position=[0, 0],
        label=rooms_path.name,
    )]

    config = BuildingConfig(
        name="Quick Assembly",
        n_floors=1,
        floors=[FloorConfig(
            floor_index=0,
            label="Ground Floor",
            rooms=rooms,
        )],
    )

    assemble_building(config, output_dir)


def assemble_from_floor_plans(floor_plan_paths, room_scan_args, output_dir):
    """Assemble a building from floor plan JSONs + room scan PLYs.

    Args:
        floor_plan_paths: List of floor_plan_N.json paths (one per floor).
        room_scan_args: List of "room_id=path" strings mapping rooms to PLYs.
        output_dir: Output directory.
    """
    from building_assembly.config import BuildingConfig, FloorConfig, RoomPlacement
    from building_assembly.building import assemble_building

    # Parse room scan mappings
    room_scans = {}
    for arg in room_scan_args:
        if "=" in arg:
            room_id, path = arg.split("=", 1)
            room_scans[room_id.strip()] = path.strip()

    floors = []
    for i, fp_path in enumerate(sorted(floor_plan_paths)):
        from building_assembly.floor_plan import FloorPlan
        fp = FloorPlan.load(fp_path)

        # Build RoomPlacement entries from floor plan rooms + scan mappings
        rooms = []
        matched_ids = set()
        for room_region in fp.rooms:
            scan_path = room_scans.get(room_region.room_id, "")
            if not scan_path and room_region.tagged_room_path:
                scan_path = room_region.tagged_room_path
            rooms.append(RoomPlacement(
                room_id=room_region.room_id,
                source_ply=scan_path,
                label=room_region.label,
            ))
            matched_ids.add(room_region.room_id)

        # Add any room scans not matched to floor plan regions
        for room_id, scan_path in room_scans.items():
            if room_id not in matched_ids:
                rooms.append(RoomPlacement(
                    room_id=room_id,
                    source_ply=scan_path,
                    label=room_id,
                ))

        floors.append(FloorConfig(
            floor_index=fp.floor_index,
            label=fp.label or f"Floor {fp.floor_index}",
            height=fp.ceiling_height,
            rooms=rooms,
            floor_plan_path=fp_path,
        ))

    config = BuildingConfig(
        name="Building",
        n_floors=len(floors),
        floors=floors,
    )

    _, _, info = assemble_building(config, output_dir)

    from utils.run_logger import log_run
    log_run("building_assembly", {
        "mode": "floor_plans",
        "floor_plans": floor_plan_paths,
        "room_scans": room_scans,
        "info": info,
    }, output_dir=output_dir)


def assemble_single_floor(floor_plan_path, room_scans_dir, output_dir):
    """Default single-floor assembly: one floor plan + room scans directory.

    This is the recommended workflow:
    1. User draws a floor plan (floor_plan_editor.py) -> floor_plan_0.json
    2. User scans rooms (run_mesh_from_images.py) -> room_annotated.ply per room
    3. This function assembles the floor plan substrate + room scans -> building

    Args:
        floor_plan_path: Path to a single floor_plan_N.json.
        room_scans_dir: Directory containing room_annotated.ply (or subdirs per room).
        output_dir: Output directory.
    """
    from building_assembly.config import BuildingConfig, FloorConfig, RoomPlacement
    from building_assembly.floor_plan import FloorPlan
    from building_assembly.building import assemble_building

    fp = FloorPlan.load(floor_plan_path)
    scans_path = Path(room_scans_dir)

    # Build room_id -> PLY mapping by matching floor plan room IDs to scan files
    room_scans = {}
    unmatched = []
    for room_region in fp.rooms:
        rid = room_region.room_id
        # Check for subdirectory per room (e.g., scans/living_room/room_annotated.ply)
        subdir = scans_path / rid
        if subdir.is_dir():
            best = _find_best_room_ply(subdir)
            if best:
                room_scans[rid] = best
                continue
        # Check for room_id.ply directly
        direct = scans_path / f"{rid}.ply"
        if direct.exists():
            room_scans[rid] = str(direct)
            continue
        unmatched.append(rid)

    # Single-room fallback: if there's exactly 1 room in the floor plan and
    # no match was found, use the best PLY in the scans directory. For
    # multi-room plans, don't silently reuse the same scan for all rooms.
    if unmatched:
        if len(fp.rooms) == 1:
            best = _find_best_room_ply(scans_path)
            if best:
                room_scans[unmatched[0]] = best
        else:
            # Multi-room: only use fallback for unmatched rooms if there's
            # exactly one unmatched room (likely the user's single scan)
            if len(unmatched) == 1:
                best = _find_best_room_ply(scans_path)
                if best:
                    room_scans[unmatched[0]] = best
            else:
                for rid in unmatched:
                    print(f"  WARNING: No scan found for room '{rid}' -- "
                          f"expected {scans_path / rid}/ or {scans_path / (rid + '.ply')}")
                if not room_scans:
                    print(f"\n  To map rooms to scans explicitly, use:")
                    print(f"    --floor-plans {floor_plan_path} \\")
                    print(f"    --room-scans " + " ".join(
                        f'"{rid}=path/to/{rid}/room_annotated.ply"'
                        for rid in unmatched[:3]))

    rooms = []
    for room_region in fp.rooms:
        scan_path = room_scans.get(room_region.room_id, "")
        rooms.append(RoomPlacement(
            room_id=room_region.room_id,
            source_ply=scan_path,
            label=room_region.label,
        ))

    config = BuildingConfig(
        name="Single Floor",
        n_floors=1,
        floors=[FloorConfig(
            floor_index=fp.floor_index,
            label=fp.label or "Ground Floor",
            height=fp.ceiling_height,
            rooms=rooms,
            floor_plan_path=floor_plan_path,
        )],
    )

    _, _, info = assemble_building(config, output_dir)

    from utils.run_logger import log_run
    log_run("building_assembly", {
        "mode": "single_floor",
        "floor_plan": floor_plan_path,
        "room_scans": room_scans,
        "info": info,
    }, output_dir=output_dir)

    return info


def _auto_detect_inputs():
    """Try to find floor plan and room scans in default locations.

    Returns (floor_plan_path, room_scans_dir) or (None, None).
    """
    # Common locations for floor plan
    fp_candidates = [
        Path("_building_output/floor_plan_0.json"),
        Path("_building_output/floor_plan.json"),
    ]
    # Also check for any floor_plan_*.json in _building_output
    building_out = Path("_building_output")
    if building_out.exists():
        fp_candidates.extend(sorted(building_out.glob("floor_plan*.json")))

    floor_plan = None
    for fp in fp_candidates:
        if fp.exists():
            floor_plan = str(fp)
            break

    # Room scans directory
    scans_dir = None
    scans_path = Path("_mesh_from_images_output")
    if scans_path.exists() and _find_best_room_ply(scans_path):
        scans_dir = str(scans_path)

    return floor_plan, scans_dir


def _build_full_output(
    base_verts, base_faces, base_colors, layout, ceiling_height, vertical_axis=1,
):
    """Build the full building.ply with objects and scan annotations.

    Starts from the clean room geometry and adds:
    1. Detected object bounding boxes (from detected_objects.json)
    2. Annotation markers from room scans (stripped structural faces)
    """
    import numpy as np
    from building_assembly.floor_assembly import (
        load_room_mesh, _strip_structural_faces, _build_object_box,
    )

    horiz = [i for i in range(3) if i != vertical_axis]
    all_verts = [base_verts.astype(np.float64)]
    all_faces = [base_faces.copy()]
    all_colors = [base_colors.copy()]
    offset = len(base_verts)

    for room in layout.rooms:
        poly = room.transformed_polygon

        # Add annotation markers from room scan
        if room.scan_path and Path(room.scan_path).exists():
            ann_v, ann_f, ann_c = load_room_mesh(room.scan_path)
            if len(ann_v) > 0:
                ann_v, ann_f, ann_c = _strip_structural_faces(ann_v, ann_f, ann_c)
                if len(ann_v) > 0:
                    ann_center = ann_v[:, horiz].mean(axis=0)
                    room_center = poly.mean(axis=0)
                    ann_v[:, horiz[0]] += room_center[0] - ann_center[0]
                    ann_v[:, horiz[1]] += room_center[1] - ann_center[1]

                    ann_ext = ann_v[:, horiz].max(axis=0) - ann_v[:, horiz].min(axis=0)
                    room_ext = poly.max(axis=0) - poly.min(axis=0)
                    if ann_ext.max() > 0:
                        s = float(min(room_ext / np.maximum(ann_ext, 1e-6)))
                        s = min(s, 1.0)
                        rel = ann_v[:, horiz] - ann_v[:, horiz].mean(axis=0)
                        ann_v[:, horiz] = rel * s + room_center

                    ann_v[:, vertical_axis] = np.clip(
                        ann_v[:, vertical_axis], 0.0, ceiling_height)

                    all_verts.append(ann_v)
                    all_faces.append(ann_f + offset)
                    all_colors.append(ann_c if ann_c is not None else
                                      np.full((len(ann_v), 4), [200, 200, 200, 255], dtype=np.uint8))
                    offset += len(ann_v)

        # Add filtered detected objects as colored bounding boxes
        if room.legend_path:
            obj_json = Path(room.legend_path).parent / "objects" / "detected_objects.json"
            if not obj_json.exists():
                # Fallback to old location
                obj_json = Path(room.legend_path).parent / "detected_objects.json"
            if obj_json.exists():
                from mesh_from_images.object_detection import load_detected_objects, filter_objects
                det_objects = filter_objects(load_detected_objects(str(obj_json)))
                for obj in det_objects[:8]:
                    obj_v, obj_f = _build_object_box(
                        obj, room, horiz, vertical_axis, ceiling_height)
                    if len(obj_v) > 0:
                        obj_c = np.full((len(obj_v), 4),
                                        [*obj.dominant_color, 180], dtype=np.uint8)
                        all_verts.append(obj_v)
                        all_faces.append(obj_f + offset)
                        all_colors.append(obj_c)
                        offset += len(obj_v)

    return (
        np.concatenate(all_verts),
        np.concatenate(all_faces),
        np.concatenate(all_colors),
    )


def _annotate_layout_building(
    building_verts, building_faces, building_colors, layout, ceiling_height,
):
    """Add annotations to a layout-assembled building.

    Adds per-room corner markers (colored pyramids at polygon vertices),
    compass icon, and scale bar -- matching room_annotated.ply style.
    """
    import numpy as np
    from mesh_from_images.room_annotations import (
        _make_pyramid, _make_compass, _make_scale_bar,
        SCALE_BAR_COLOR, CORNER_COLORS,
    )

    n_verts = len(building_verts)
    all_verts = [building_verts.astype(np.float64)]
    all_faces = [building_faces.copy()]
    all_colors = [building_colors.copy() if building_colors is not None else
                  np.full((n_verts, 4), 200, dtype=np.uint8)]
    offset = n_verts

    # Building extent
    bmin = building_verts.min(axis=0)
    bmax = building_verts.max(axis=0)
    extent = bmax - bmin
    building_size = max(float(extent.max()), 1.0)
    marker_size = building_size * 0.02

    # Per-room corner markers
    for ri, room in enumerate(layout.rooms):
        tp = room.transformed_polygon
        color = CORNER_COLORS[ri % len(CORNER_COLORS)]

        for vi in range(len(tp)):
            corner = np.array([tp[vi][0], 0.0, tp[vi][1]])  # floor level
            # Swap for Y-up: corner is [x, 0, z]
            v, f, c = _make_pyramid(corner, marker_size, color)
            all_verts.append(v)
            all_faces.append(f + offset)
            all_colors.append(c)
            offset += len(v)

        # Also add markers at ceiling level
        for vi in range(len(tp)):
            corner = np.array([tp[vi][0], ceiling_height, tp[vi][1]])
            v, f, c = _make_pyramid(corner, marker_size * 0.6, color)
            all_verts.append(v)
            all_faces.append(f + offset)
            all_colors.append(c)
            offset += len(v)

    # Compass offset away from building (not inside footprint)
    gap = building_size * 0.12
    compass_origin = np.array([
        float(bmin[0]) - gap,
        float(bmin[1]),
        float(bmin[2]) - gap,
    ])
    v, f, c = _make_compass(compass_origin, marker_size * 5)
    all_verts.append(v)
    all_faces.append(f + offset)
    all_colors.append(c)
    offset += len(v)

    # Scale bar next to compass
    bar_origin = np.array([
        float(bmin[0]) - gap,
        float(bmin[1]),
        float(bmin[2]) - gap * 0.4,
    ])
    bar_length = building_size * 0.12
    v, f, c = _make_scale_bar(
        bar_origin, bar_length, marker_size * 0.6,
        marker_size * 0.4, SCALE_BAR_COLOR)
    all_verts.append(v)
    all_faces.append(f + offset)
    all_colors.append(c)
    offset += len(v)

    return (
        np.concatenate(all_verts),
        np.concatenate(all_faces),
        np.concatenate(all_colors),
    )


def _build_wall_config(args):
    """Build a WallConfig for the unified wall mesh from CLI args."""
    from building_assembly.unified_walls import WallConfig
    cfg = WallConfig()
    cfg.use_unified = getattr(args, "unified_walls", False)
    if getattr(args, "interior_wall_thickness", None) is not None:
        cfg.interior_thickness = float(args.interior_wall_thickness)
    if getattr(args, "exterior_wall_thickness", None) is not None:
        cfg.exterior_thickness = float(args.exterior_wall_thickness)
    if getattr(args, "no_exterior_wall_cap", False):
        cfg.cap_top = False
    return cfg


def _parse_color_arg(s: str):
    """Parse 'R,G,B' or 'R,G,B,A' into a 4-tuple of uint8."""
    parts = [p.strip() for p in s.split(",")]
    if len(parts) not in (3, 4):
        raise ValueError(f"Expected 3 or 4 comma-separated ints, got: {s!r}")
    vals = [int(p) for p in parts]
    if any(v < 0 or v > 255 for v in vals):
        raise ValueError(f"Color components must be in [0, 255], got: {vals}")
    if len(vals) == 3:
        vals.append(255)
    return tuple(vals)


def _build_exterior_wall_config(args):
    """Build an ExteriorWallConfig from parsed CLI args."""
    from building_assembly.exterior_wall import ExteriorWallConfig
    cfg = ExteriorWallConfig()
    if getattr(args, "no_exterior_wall", False):
        cfg.enabled = False
    if getattr(args, "exterior_wall_thickness", None) is not None:
        cfg.thickness = float(args.exterior_wall_thickness)
    if getattr(args, "exterior_wall_color", None):
        cfg.color = _parse_color_arg(args.exterior_wall_color)
    if getattr(args, "no_exterior_wall_cap", False):
        cfg.cap_top = False
    if getattr(args, "exterior_wall_merge_distance", None) is not None:
        cfg.merge_distance = float(args.exterior_wall_merge_distance)
    return cfg


def _run_layout_mode(layout_path, scans_dir, output_dir,
                     exterior_wall_config=None, wall_config=None):
    """Bottom-up layout assembly.

    If layout_path is "__editor__", open the interactive layout editor.
    Otherwise, load an existing room_layout.json and assemble.
    """
    from building_assembly.room_layout import RoomLayout, import_rooms_from_scans, auto_layout
    from building_assembly.floor_assembly import assemble_from_layout, save_floor_mesh
    from building_assembly.building import assemble_building
    from building_assembly.config import BuildingConfig, FloorConfig

    if layout_path == "__editor__":
        # Open layout editor
        rooms = import_rooms_from_scans(scans_dir)
        if not rooms:
            print(f"No room scans found in {scans_dir}/")
            sys.exit(1)
        auto_layout(rooms)

        try:
            import tkinter as tk
            from building_assembly.room_layout_editor import RoomLayoutEditor
            layout = RoomLayout(rooms=rooms)
            root = tk.Tk()
            root.geometry("900x750")
            editor = RoomLayoutEditor(root, layout=layout)
            root.mainloop()
        except ImportError:
            print("Tkinter not available. Save a layout JSON manually:")
            layout = RoomLayout(rooms=rooms)
            layout_out = str(Path(output_dir) / "room_layout.json")
            layout.save(layout_out)
            print(f"  Auto-layout saved -> {layout_out}")
            print(f"  Re-run: python runners/run_building_assembly.py --layout {layout_out}")
            return

        # After editor closes, check if layout was saved
        layout_out = str(Path(output_dir) / "room_layout.json")
        if not Path(layout_out).exists():
            print("No layout saved. Use 'Save Layout' in the editor.")
            return
        layout_path = layout_out

    # Load layout and assemble
    layout = RoomLayout.load(layout_path)
    print(f"\nLoaded layout: {len(layout.rooms)} rooms from {layout_path}")

    verts, faces, colors, info = assemble_from_layout(
        layout, layout.ceiling_height,
        exterior_wall_config=exterior_wall_config,
        wall_config=wall_config)

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    from mesh_from_images.room_annotations import save_annotated_room_ply

    # Save floor
    floor_path = str(out / "floor_0.ply")
    save_floor_mesh(verts, faces, floor_path, colors)
    print(f"\n  Floor -> {floor_path}")

    # building_final.ply -- clean geometry, photo-colored walls, no annotations
    final_path = str(out / "building_final.ply")
    save_floor_mesh(verts, faces, final_path, colors)
    print(f"  Final (clean) -> {final_path}")

    # Debug: export just the exterior wall if one was built, so it can be
    # inspected in isolation from the room walls.
    if exterior_wall_config is not None and exterior_wall_config.enabled:
        from building_assembly.exterior_wall import (
            build_exterior_wall, collect_openings_world_frame,
        )
        room_polys_2d = [r.transformed_polygon for r in layout.rooms
                         if len(r.transformed_polygon) >= 3]
        openings_world = collect_openings_world_frame(layout.rooms)
        ev, ef, ec, ew_info = build_exterior_wall(
            room_polys_2d, layout.ceiling_height, exterior_wall_config,
            openings_world=openings_world)
        if len(ev) > 0:
            ew_path = str(out / "exterior_wall_only.ply")
            save_floor_mesh(ev, ef, ew_path, ec)
            print(f"  Exterior-only (debug) -> {ew_path}  "
                  f"[verts={len(ev)}, cuts={ew_info.get('n_openings_cut', 0)}]")

    # building.ply -- full output with objects + annotations
    full_v, full_f, full_c = _build_full_output(
        verts, faces, colors, layout, info.get("height", 2.8),
        vertical_axis=1)
    building_path = str(out / "building.ply")
    save_floor_mesh(full_v, full_f, building_path, full_c)
    print(f"  Building (full) -> {building_path}")

    # building_annotated.ply -- with corner markers, compass, scale bar
    ann_v, ann_f, ann_c = _annotate_layout_building(
        full_v, full_f, full_c, layout, info.get("height", 2.8))
    ann_path = str(out / "building_annotated.ply")
    save_annotated_room_ply(ann_v, ann_f, ann_c, ann_path)
    print(f"  Annotated -> {ann_path}")

    # Save info
    import json
    info_path = str(out / "building_info.json")
    with open(info_path, "w") as f:
        json.dump(info, f, indent=2, default=lambda o: float(o) if hasattr(o, 'item') else str(o))
    print(f"  Info -> {info_path}")

    print(f"\n{'=' * 60}")
    print(f"  LAYOUT ASSEMBLY COMPLETE")
    print(f"{'=' * 60}")
    print(f"  Rooms: {info['n_rooms']}")
    print(f"  Shared walls: {info.get('n_shared_walls', 0)}")
    print(f"  Geometry: {info['n_vertices']} verts, {info['n_faces']} faces")
    print(f"{'=' * 60}")

    from utils.run_logger import log_run
    log_run("building_assembly", {
        "mode": "layout",
        "layout_path": layout_path,
        "info": info,
    }, output_dir=output_dir)


def main():
    parser = argparse.ArgumentParser(
        description="Assemble room scans into a building using floor plans.\n\n"
                    "Default (no flags): single-floor assembly from floor plan + room scans.\n"
                    "Looks for floor_plan_0.json in _building_output/ and room_annotated.ply\n"
                    "in _mesh_from_images_output/.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--config", "-c", type=str, default=None,
                        help="Path to building_config.json")
    parser.add_argument("--template", type=int, default=None, metavar="N_FLOORS",
                        help="Create a template config with N floors")
    parser.add_argument("--rooms", type=str, default=None,
                        help="Quick single-floor from a directory of room outputs")
    parser.add_argument("--wizard", action="store_true",
                        help="Interactive config builder -- walks through building setup step by step")
    parser.add_argument("--floor-plan", type=str, default=None, metavar="JSON",
                        help="Single floor plan JSON for single-floor assembly (with --room-dir)")
    parser.add_argument("--room-dir", type=str, default=None,
                        help="Room scans directory (used with --floor-plan)")
    parser.add_argument("--floor-plans", nargs="+", metavar="JSON",
                        help="Floor plan JSONs (floor_plan_0.json ...) with --room-scans")
    parser.add_argument("--room-scans", nargs="+", metavar="ID=PATH",
                        help="Room scan mappings (room_id=path/to/room_annotated.ply)")
    parser.add_argument("--assign", action="store_true",
                        help="Interactive room assignment -- shows floor plan rooms and "
                             "available scans, lets you assign each visually")
    parser.add_argument("--layout", type=str, nargs="?", const="__editor__", default=None,
                        metavar="JSON",
                        help="Bottom-up layout mode. Without a path: opens the room layout "
                             "editor to arrange rooms visually. With a path: assembles from "
                             "a saved room_layout.json.")
    parser.add_argument("--output", "-o", type=str, default="_building_output",
                        help="Output directory (default: _building_output)")

    # Exterior perimeter wall (layout mode only; see
    # docs/building_assembly/exterior_wall_plan.md)
    parser.add_argument("--exterior-wall-thickness", type=float, default=None,
                        metavar="METERS",
                        help="Exterior perimeter wall thickness in meters "
                             "(default 0.4064 = 16 inches; layout mode only)")
    parser.add_argument("--exterior-wall-color", type=str, default=None,
                        metavar="R,G,B[,A]",
                        help="Exterior wall RGBA color as comma-separated "
                             "0-255 ints (default 180,180,180,255)")
    parser.add_argument("--no-exterior-wall", action="store_true",
                        help="Disable exterior perimeter wall generation")
    parser.add_argument("--no-exterior-wall-cap", action="store_true",
                        help="Leave the exterior wall top open (no cap)")
    parser.add_argument("--exterior-wall-merge-distance", type=float,
                        default=None, metavar="METERS",
                        help="Close inter-room gaps up to ~2x this distance so "
                             "the exterior wraps the whole building, not each "
                             "room. Default 0.5 m. 0 disables merging.")
    # Unified wall mesh -- new architecture that replaces piecewise room +
    # exterior + shared wall meshes with one continuous wall system.
    parser.add_argument("--unified-walls", action="store_true",
                        help="Use the unified wall mesh (option 1): a single "
                             "continuous wall polygon covering rooms + perimeter "
                             "with openings cut as 3D prisms. Replaces the "
                             "piecewise wall system.")
    parser.add_argument("--interior-wall-thickness", type=float,
                        default=None, metavar="METERS",
                        help="Thickness of walls between rooms (unified-walls "
                             "mode only). Default 0.12 m (~4.7 in).")

    args = parser.parse_args()

    if args.layout is not None:
        ext_cfg = _build_exterior_wall_config(args)
        wall_cfg = _build_wall_config(args)
        _run_layout_mode(args.layout, args.room_dir or "_mesh_from_images_output",
                         args.output, exterior_wall_config=ext_cfg,
                         wall_config=wall_cfg)
        return

    if args.assign:
        floor_plan = args.floor_plan
        scans_dir = args.room_dir or "_mesh_from_images_output"
        if not floor_plan:
            auto_fp, _ = _auto_detect_inputs()
            floor_plan = auto_fp
        if not floor_plan:
            print("No floor plan found. Provide --floor-plan or save one to _building_output/")
            sys.exit(1)

        from building_assembly.room_assigner import assign_rooms_interactive
        mapping = assign_rooms_interactive(floor_plan, scans_dir)
        if not mapping:
            print("No rooms assigned.")
            sys.exit(0)

        # Assemble with the mapping
        assemble_from_floor_plans(
            [floor_plan],
            [f"{rid}={path}" for rid, path in mapping.items()],
            args.output,
        )
        return

    if args.wizard:
        run_wizard(output_dir=args.output)
        return

    if args.template:
        create_template(args.template)
        return

    if args.rooms:
        quick_single_floor(args.rooms, args.output)
        from utils.run_logger import log_run
        log_run("building_assembly", {"mode": "quick", "rooms_dir": args.rooms, "output": args.output},
                output_dir=args.output)
        return

    if args.floor_plans:
        assemble_from_floor_plans(args.floor_plans, args.room_scans or [], args.output)
        return

    if args.config:
        from building_assembly.config import BuildingConfig
        from building_assembly.building import assemble_building

        config = BuildingConfig.load(args.config)
        _, _, info = assemble_building(config, args.output)
        from utils.run_logger import log_run
        log_run("building_assembly", {"mode": "config", "config": args.config, "info": info},
                output_dir=args.output)
        return

    # Single floor plan mode (explicit or auto-detected)
    floor_plan = args.floor_plan
    room_dir = args.room_dir

    if not floor_plan or not room_dir:
        auto_fp, auto_rd = _auto_detect_inputs()
        floor_plan = floor_plan or auto_fp
        room_dir = room_dir or auto_rd

    if floor_plan and room_dir:
        if not Path(floor_plan).exists():
            print(f"Floor plan not found: {floor_plan}")
            sys.exit(1)
        print(f"Single-floor assembly: {floor_plan} + {room_dir}")
        assemble_single_floor(floor_plan, room_dir, args.output)
        return

    # Nothing matched -- show help with guidance
    parser.print_help()
    print("\n--- Quick start ---")
    print("1. Draw a floor plan:  python building_assembly/floor_plan_editor.py")
    print("2. Scan rooms:         python runners/run_mesh_from_images.py --input _extracted_frames/ "
          "--stationary --outside-reject 1.0 --regularize rectangle")
    print("3. Assemble:           python runners/run_building_assembly.py "
          "--floor-plan _building_output/floor_plan_0.json "
          "--room-dir _mesh_from_images_output/")


if __name__ == "__main__":
    main()
