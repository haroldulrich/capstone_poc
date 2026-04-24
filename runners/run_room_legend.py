#!/usr/bin/env python3
"""Room Legend -- view, compare, and track room reconstruction results.

Usage:
    # View current room legend
    python runners/run_room_legend.py

    # View a specific legend file
    python runners/run_room_legend.py --input _mesh_from_images_output/room_legend.json

    # Compare two runs
    python runners/run_room_legend.py --compare _runner_logs/room_legend_20260401T*.json

    # List all historical legends
    python runners/run_room_legend.py --history
"""

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def main():
    parser = argparse.ArgumentParser(description="Room legend viewer and comparator")
    parser.add_argument("--input", "-i", default="_mesh_from_images_output/room_legend.json",
                        help="Path to room_legend.json")
    parser.add_argument("--compare", nargs=2, default=None,
                        help="Compare two legend files")
    parser.add_argument("--history", action="store_true",
                        help="List all historical legends from _runner_logs/")

    args = parser.parse_args()

    if args.history:
        log_dir = Path("_runner_logs")
        legends = sorted(log_dir.glob("room_legend_*.json"))
        if not legends:
            print("No historical legends found in _runner_logs/")
            return

        print(f"\n{'=' * 60}")
        print(f"  ROOM LEGEND HISTORY ({len(legends)} runs)")
        print(f"{'=' * 60}")

        for lf in legends:
            with open(lf) as f:
                d = json.load(f)
            room = d.get("room", {})
            ts = d.get("timestamp", "unknown")[:19]
            shape = d.get("shape_classification", "?")
            n_walls = room.get("n_walls", 0)
            area = room.get("floor_area", 0)
            q = d.get("quality", {})
            accepted = q.get("n_accepted", "?")
            total = q.get("n_accepted", 0) + q.get("n_rejected", 0)
            print(f"  {ts}  {shape:<20s}  {n_walls} walls  area={area:>7.1f}  "
                  f"frames={accepted}/{total}  {lf.name}")

        return

    if args.compare:
        from mesh_from_images.room_legend import compare_legends, print_room_summary

        with open(args.compare[0]) as f:
            prev = json.load(f)
        with open(args.compare[1]) as f:
            curr = json.load(f)

        print("PREVIOUS:")
        print_room_summary(prev)
        print("\nCURRENT:")
        print_room_summary(curr)

        changes = compare_legends(curr, prev)
        print(f"\n{'=' * 50}")
        print(f"  CHANGES")
        print(f"{'=' * 50}")
        print(f"  Walls changed: {changes['walls_changed']}")
        print(f"  Shape changed: {changes['shape_changed']}")
        print(f"  Area: {changes.get('floor_area_change_pct', 0):+.1f}%")
        print(f"  Perimeter: {changes.get('perimeter_change_pct', 0):+.1f}%")
        print(f"  Height: {changes.get('room_height_change_pct', 0):+.1f}%")
        if 'accepted_change' in changes:
            print(f"  Accepted frames: {changes['accepted_change']:+d}")
        return

    # Default: view current legend
    legend_path = Path(args.input)
    if not legend_path.exists():
        print(f"Error: {args.input} not found")
        print(f"Run the pipeline first: python runners/run_mesh_from_images.py --input _extracted_frames/")
        sys.exit(1)

    with open(legend_path) as f:
        legend = json.load(f)

    from mesh_from_images.room_legend import print_room_summary
    print_room_summary(legend)


if __name__ == "__main__":
    main()
