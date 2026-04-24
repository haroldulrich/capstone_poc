"""Room post-processing -- tag, validate, and prepare room scans for building assembly.

Before room scans can be placed into a floor plan, they need:
1. Floor number + room ID tags (matching the building config)
2. Validation against expected dimensions
3. A standardized output structure

This creates a tagged room package in a clean input directory
that the building assembly pipeline can consume.
"""

import json
import shutil
import numpy as np
from pathlib import Path
from typing import Dict, Optional


def tag_room(
    source_dir: str,
    output_dir: str,
    floor_index: int,
    room_id: str,
    room_label: str = "",
    building_name: str = "",
) -> Dict:
    """Tag a room scan with floor number and room ID.

    Copies the room outputs to a clean tagged directory and adds
    metadata for building assembly.

    Args:
        source_dir: Directory with mesh-from-images outputs
            (room_design.ply, room_annotated.ply, room_legend.json, etc.)
        output_dir: Base output directory for tagged rooms.
        floor_index: Which floor this room belongs to (0 = ground).
        room_id: Unique room identifier (e.g., "living_room", "kitchen").
        room_label: Human-readable name (e.g., "Living Room").
        building_name: Name of the building this room belongs to.

    Returns:
        Dict with tag metadata.
    """
    src = Path(source_dir)
    # Tagged output goes to: output_dir/floor_N/room_id/
    tagged_dir = Path(output_dir) / f"floor_{floor_index}" / room_id
    tagged_dir.mkdir(parents=True, exist_ok=True)

    # Find best room PLY (refined > annotated > design)
    room_ply = None
    for name in ["room_design_refined.ply", "room_annotated.ply", "room_design.ply"]:
        candidate = src / name
        if candidate.exists():
            room_ply = candidate
            break

    if room_ply is None:
        print(f"  WARNING: No room PLY found in {source_dir}")
        return {"error": "no room PLY found"}

    # Copy room files
    files_copied = []
    for name in [
        "room_design.ply", "room_design.stl",
        "room_design_refined.ply", "room_design_refined.stl",
        "room_annotated.ply",
        "room_legend.json",
        "room_boundary.ply", "room_boundary.stl", "room_boundary.json",
        "room_design_legend.png",
        "wall_features.json",
        "point_cloud_walls.json",
        "spatial_profiles.json",
        "quality_report.json",
    ]:
        src_file = src / name
        if src_file.exists():
            shutil.copy2(str(src_file), str(tagged_dir / name))
            files_copied.append(name)

    # Load room dimensions from legend
    dimensions = {}
    legend_path = tagged_dir / "room_legend.json"
    if legend_path.exists():
        with open(legend_path) as f:
            legend = json.load(f)
        dimensions = legend.get("room", {})

    # Create room tag metadata
    tag = {
        "room_id": room_id,
        "room_label": room_label or room_id,
        "floor_index": floor_index,
        "building_name": building_name,
        "source_dir": str(src),
        "tagged_dir": str(tagged_dir),
        "best_ply": str(room_ply.name),
        "files": files_copied,
        "dimensions": {
            "n_walls": dimensions.get("n_walls", 0),
            "wall_lengths": dimensions.get("wall_lengths", []),
            "perimeter": dimensions.get("perimeter", 0),
            "floor_area": dimensions.get("floor_area", 0),
            "room_height": dimensions.get("room_height", 0),
        },
    }

    # Save tag file
    tag_path = str(tagged_dir / "room_tag.json")
    with open(tag_path, "w") as f:
        json.dump(tag, f, indent=2)

    print(f"  Tagged: floor {floor_index}, room '{room_id}' "
          f"({len(files_copied)} files) -> {tagged_dir}")

    return tag


def tag_rooms_interactive(
    building_config_path: str,
    output_dir: str = "_tagged_rooms",
):
    """Interactive room tagging -- walk through building config and tag each room.

    Args:
        building_config_path: Path to building_config.json (from wizard).
        output_dir: Base directory for tagged rooms.
    """
    with open(building_config_path) as f:
        config = json.load(f)

    print(f"{'=' * 60}")
    print(f"  Room Tagging -- {config.get('name', 'Building')}")
    print(f"{'=' * 60}")

    all_tags = []

    for floor in config.get("floors", []):
        fi = floor["floor_index"]
        print(f"\n--- Floor {fi}: {floor.get('label', '')} ---")

        for room in floor.get("rooms", []):
            room_id = room["id"]
            label = room.get("label", room_id)
            source = room.get("source", "")

            # Check if source directory exists
            source_dir = str(Path(source).parent) if source else ""
            if not source_dir or not Path(source_dir).exists():
                # Prompt user
                source_dir = input(f"  Path to '{label}' outputs: ").strip()
                if not source_dir or not Path(source_dir).exists():
                    print(f"    Skipping '{label}' -- directory not found")
                    continue

            tag = tag_room(
                source_dir=source_dir,
                output_dir=output_dir,
                floor_index=fi,
                room_id=room_id,
                room_label=label,
                building_name=config.get("name", ""),
            )
            all_tags.append(tag)

    # Save manifest
    manifest = {
        "building_name": config.get("name", ""),
        "n_floors": len(config.get("floors", [])),
        "n_rooms_tagged": len(all_tags),
        "rooms": all_tags,
    }
    manifest_path = str(Path(output_dir) / "manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"\nManifest saved -> {manifest_path}")
    print(f"Tagged {len(all_tags)} rooms")

    return manifest


def list_tagged_rooms(tagged_dir: str = "_tagged_rooms") -> Dict:
    """List all tagged rooms in the tagged directory.

    Returns manifest data.
    """
    manifest_path = Path(tagged_dir) / "manifest.json"
    if manifest_path.exists():
        with open(manifest_path) as f:
            return json.load(f)

    # No manifest -- scan directory structure
    rooms = []
    tagged = Path(tagged_dir)
    for floor_dir in sorted(tagged.glob("floor_*")):
        fi = int(floor_dir.name.split("_")[1])
        for room_dir in sorted(floor_dir.iterdir()):
            if room_dir.is_dir():
                tag_file = room_dir / "room_tag.json"
                if tag_file.exists():
                    with open(tag_file) as f:
                        rooms.append(json.load(f))

    return {"n_rooms_tagged": len(rooms), "rooms": rooms}
