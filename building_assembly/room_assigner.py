#!/usr/bin/env python3
"""Interactive room-to-scan assignment.

Shows the floor plan and available room scans, lets the user assign
each scan to a floor plan region via a simple text or GUI prompt.

Usage:
    from building_assembly.room_assigner import assign_rooms_interactive
    mapping = assign_rooms_interactive(floor_plan_path, scans_dir)
    # Returns: {"room_a": "/path/to/img_0622/room_annotated.ply", ...}
"""

import sys
from pathlib import Path
from typing import Dict, List, Optional


def discover_room_scans(scans_dir: str) -> Dict[str, str]:
    """Find all room_annotated.ply files in subdirectories.

    Returns {subdir_name: path_to_room_annotated.ply}.
    """
    scans = {}
    root = Path(scans_dir)
    if not root.is_dir():
        return scans

    for d in sorted(root.iterdir()):
        if not d.is_dir():
            continue
        annotated = d / "room_annotated.ply"
        if annotated.exists():
            scans[d.name] = str(annotated)
            continue
        # Fallback to room_design.ply
        for name in ["room_design_refined.ply", "room_design.ply"]:
            candidate = d / name
            if candidate.exists():
                scans[d.name] = str(candidate)
                break

    return scans


def _get_scan_summary(scan_path: str) -> str:
    """Quick summary of a room scan for display."""
    try:
        import json
        legend_path = Path(scan_path).parent / "room_legend.json"
        if legend_path.exists():
            with open(legend_path) as f:
                d = json.load(f)
            room = d.get("room", {})
            return (f"{room.get('n_walls', '?')} walls, "
                    f"area={room.get('floor_area', 0):.1f}, "
                    f"height={room.get('room_height', 0):.1f}")
    except Exception:
        pass
    return ""


def assign_rooms_interactive(
    floor_plan_path: str,
    scans_dir: str,
) -> Dict[str, str]:
    """Interactive text-based room assignment.

    Shows floor plan rooms and available scans, lets user map each.

    Returns:
        {room_id: scan_ply_path} mapping.
    """
    from building_assembly.floor_plan import FloorPlan

    fp = FloorPlan.load(floor_plan_path)
    scans = discover_room_scans(scans_dir)

    if not fp.rooms:
        print("Floor plan has no labeled rooms.")
        print("Run: python building_assembly/floor_plan_editor.py")
        return {}

    if not scans:
        print(f"No room scans found in {scans_dir}/")
        return {}

    print(f"\n{'=' * 60}")
    print(f"  Room Assignment")
    print(f"{'=' * 60}")

    # Show available scans
    scan_list = list(scans.items())
    print(f"\n  Available scans ({len(scan_list)}):")
    for i, (name, path) in enumerate(scan_list):
        summary = _get_scan_summary(path)
        print(f"    [{i}] {name}: {summary}")

    # Show floor plan rooms
    print(f"\n  Floor plan rooms ({fp.n_rooms}):")
    for room in fp.rooms:
        w, d = room.dimensions
        print(f"    {room.room_id}: {room.label}, "
              f"area={room.area:.1f}, dims={w:.1f}x{d:.1f}")

    # Auto-suggest by size matching
    suggestions = _suggest_by_size(fp.rooms, scan_list)

    # Assign each room
    print(f"\n  Assign scans to rooms (enter scan number, 's' to skip, 'a' for auto):\n")

    mapping = {}
    remaining_scans = set(range(len(scan_list)))

    for room in fp.rooms:
        suggested = suggestions.get(room.room_id)
        if suggested is not None and suggested in remaining_scans:
            default = str(suggested)
            scan_name = scan_list[suggested][0]
            hint = f" (suggested: [{suggested}] {scan_name})"
        else:
            default = "s"
            hint = ""

        choice = input(f"  {room.room_id} ({room.label}){hint} [{default}]: ").strip()
        if not choice:
            choice = default

        if choice.lower() == "s":
            print(f"    Skipped")
            continue
        elif choice.lower() == "a":
            # Use all suggestions
            for r in fp.rooms:
                s = suggestions.get(r.room_id)
                if s is not None and s in remaining_scans:
                    mapping[r.room_id] = scan_list[s][1]
                    remaining_scans.discard(s)
            print(f"    Auto-assigned {len(mapping)} rooms")
            break

        try:
            idx = int(choice)
            if 0 <= idx < len(scan_list):
                mapping[room.room_id] = scan_list[idx][1]
                remaining_scans.discard(idx)
                print(f"    -> {scan_list[idx][0]}")
            else:
                print(f"    Invalid index, skipped")
        except ValueError:
            # Try as scan name
            for i, (name, path) in enumerate(scan_list):
                if name == choice:
                    mapping[room.room_id] = path
                    remaining_scans.discard(i)
                    print(f"    -> {name}")
                    break
            else:
                print(f"    Unknown scan '{choice}', skipped")

    # Summary
    print(f"\n  Assignment:")
    for rid, path in mapping.items():
        scan_name = Path(path).parent.name
        print(f"    {rid} -> {scan_name}")
    unassigned = [r.room_id for r in fp.rooms if r.room_id not in mapping]
    if unassigned:
        print(f"  Unassigned: {', '.join(unassigned)}")

    return mapping


def _suggest_by_size(rooms, scan_list) -> Dict[str, int]:
    """Suggest scan->room mapping by matching areas (largest to largest)."""
    import json

    # Get scan areas
    scan_areas = []
    for i, (name, path) in enumerate(scan_list):
        area = 0
        try:
            legend = Path(path).parent / "room_legend.json"
            if legend.exists():
                with open(legend) as f:
                    area = json.load(f).get("room", {}).get("floor_area", 0)
        except Exception:
            pass
        scan_areas.append((i, area))

    # Get room areas
    room_areas = [(r.room_id, r.area) for r in rooms]

    # Sort both by area descending
    scan_areas.sort(key=lambda x: -x[1])
    room_areas.sort(key=lambda x: -x[1])

    # Match largest to largest
    suggestions = {}
    used_scans = set()
    for room_id, _ in room_areas:
        for scan_idx, _ in scan_areas:
            if scan_idx not in used_scans:
                suggestions[room_id] = scan_idx
                used_scans.add(scan_idx)
                break

    return suggestions


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Assign room scans to floor plan regions")
    parser.add_argument("--floor-plan", required=True, help="Floor plan JSON")
    parser.add_argument("--scans-dir", default="_mesh_from_images_output",
                        help="Directory with room scan subdirs")
    args = parser.parse_args()

    mapping = assign_rooms_interactive(args.floor_plan, args.scans_dir)

    if mapping:
        print(f"\n  Run assembly with:")
        parts = " ".join(f'"{rid}={path}"' for rid, path in mapping.items())
        print(f"    python runners/run_building_assembly.py \\")
        print(f"        --floor-plans {args.floor_plan} \\")
        print(f"        --room-scans {parts}")
