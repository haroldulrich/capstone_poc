#!/usr/bin/env python3
"""Detect objects from existing mesh-from-images outputs.

Runs per-frame object detection on rooms that already have assembly outputs
and mesh outputs, without re-running the full pipeline.

Usage:
    # Single room
    python runners/run_object_detection.py --room _mesh_from_images_output/img_0617/

    # All rooms
    python runners/run_object_detection.py --all

    # Batch with specific scans dir
    python runners/run_object_detection.py --all --scans-dir _mesh_from_images_output/
"""

import argparse
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def detect_for_room(room_dir: str, assembly_dir: str = None) -> dict:
    """Run per-frame object detection for a single room.

    Uses the SHARP splats and SfM data from the assembly outputs,
    plus the room volume from the mesh outputs.

    Falls back to the old merged-cloud clustering if assembly data
    is not available.
    """
    room_path = Path(room_dir)
    room_name = room_path.name

    # Check for existing objects
    obj_dir = room_path / "objects"
    if obj_dir.exists() and (obj_dir / "detected_objects.json").exists():
        with open(obj_dir / "detected_objects.json") as f:
            existing = json.load(f)
        return {"status": "exists", "n_objects": len(existing), "room": room_name}

    # Try merged-cloud detection (works without assembly data)
    objects_ply = room_path / "objects_points.ply"
    if not objects_ply.exists():
        return {"status": "no_data", "room": room_name}

    print(f"  {room_name}: detecting objects from point cloud...")
    t0 = time.perf_counter()

    from mesh_from_images.object_detection import (
        detect_objects, save_detected_objects, print_object_summary,
    )

    objects = detect_objects(
        str(objects_ply),
        cluster_eps=0.2,
        min_cluster_points=80,
        max_cluster_points=200000,
    )

    # Save to objects/ subdirectory
    obj_dir.mkdir(parents=True, exist_ok=True)
    summary_path = str(obj_dir / "detected_objects.json")
    with open(summary_path, "w") as f:
        json.dump([{
            "object_id": o.object_id,
            "centroid": o.centroid,
            "bbox_min": o.bbox_min,
            "bbox_max": o.bbox_max,
            "n_points": o.n_points,
            "volume": o.volume,
            "dominant_color": o.dominant_color,
            "height_class": o.height_class,
            "height_range": o.height_range,
            "n_frames_seen": 1,  # merged cloud, unknown frame count
            "dims": [o.bbox_max[i] - o.bbox_min[i] for i in range(3)],
        } for o in objects], f, indent=2)

    # Also save individual object PLYs by extracting from the point cloud
    _save_object_plys_from_cloud(str(objects_ply), objects, str(obj_dir))

    elapsed = time.perf_counter() - t0
    print_object_summary(objects)
    print(f"    -> {obj_dir}/ ({elapsed:.1f}s)")

    return {"status": "ok", "n_objects": len(objects), "room": room_name,
            "elapsed_s": round(elapsed, 1)}


def _save_object_plys_from_cloud(ply_path, objects, obj_dir):
    """Extract individual object PLYs from the merged point cloud."""
    from mesh_from_images.object_detection import _load_points, _grid_cluster
    import numpy as np

    verts, colors = _load_points(ply_path)
    if len(verts) == 0:
        return

    labels = _grid_cluster(verts, cell_size=0.2)

    # Match clusters to detected objects by centroid proximity
    for obj in objects:
        obj_center = np.array(obj.centroid)
        best_label = None
        best_dist = float("inf")

        for label_id in set(labels):
            if label_id == -1:
                continue
            mask = labels == label_id
            cluster_center = verts[mask].mean(axis=0)
            dist = float(np.linalg.norm(cluster_center - obj_center))
            if dist < best_dist:
                best_dist = dist
                best_label = label_id

        if best_label is not None:
            mask = labels == best_label
            pts = verts[mask]
            cls = colors[mask] if colors is not None else None

            out_path = str(Path(obj_dir) / f"{obj.object_id}.ply")
            with open(out_path, "w") as f:
                has_c = cls is not None
                f.write("ply\nformat ascii 1.0\n")
                f.write(f"element vertex {len(pts)}\n")
                f.write("property float x\nproperty float y\nproperty float z\n")
                if has_c:
                    f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
                f.write("end_header\n")
                for i, v in enumerate(pts):
                    line = f"{v[0]:.4f} {v[1]:.4f} {v[2]:.4f}"
                    if has_c:
                        line += f" {cls[i][0]} {cls[i][1]} {cls[i][2]}"
                    f.write(line + "\n")


def _load_room_polygon(room_dir):
    """Try to load the room's world-space polygon from room_legend.json."""
    legend = Path(room_dir) / "room_legend.json"
    if not legend.exists():
        return None
    try:
        import json
        with open(legend) as f:
            data = json.load(f)
        poly = data.get("room", {}).get("polygon_2d")
        if poly and len(poly) >= 3:
            import numpy as np
            return np.asarray(poly, dtype=np.float64)
    except Exception:
        pass
    return None


def _approximate_room_wrapper(room_dir, force, dedup_radius, wall_snap):
    """Run mesh_to_objects.approximate_room for a single room, with the
    room polygon loaded from room_legend.json if available."""
    from mesh_from_images.mesh_to_objects import (
        approximate_room, ApproximationConfig,
    )
    polygon = _load_room_polygon(room_dir)
    cfg = ApproximationConfig(
        dedup_radius=dedup_radius, wall_snap_distance=wall_snap)
    result = approximate_room(
        Path(room_dir), room_polygon_world=polygon,
        config=cfg, force=force)
    result["room"] = Path(room_dir).name
    return result


def main():
    parser = argparse.ArgumentParser(
        description="Detect objects from mesh-from-images outputs")
    parser.add_argument("--room", type=str, default=None,
                        help="Single room directory")
    parser.add_argument("--all", action="store_true",
                        help="Process all rooms in scans directory")
    parser.add_argument("--scans-dir", default="_mesh_from_images_output",
                        help="Root directory with room subdirs")
    parser.add_argument("--force", action="store_true",
                        help="Re-run even if objects/ already exists")
    # Mesh-to-Objects: approximate noisy per-frame objects into primitives
    # (see docs/building_assembly/object_approximation_plan.md).
    parser.add_argument("--approximate", action="store_true",
                        help="Run the mesh-to-objects approximation pass. "
                             "Replaces noisy per-frame object PLYs with "
                             "classified primitives (box/cylinder) + a "
                             "legend JSON. Originals move to objects/noisy_originals/.")
    parser.add_argument("--dedup-radius", type=float, default=0.4,
                        metavar="METERS",
                        help="Merge per-frame detections whose centroids are "
                             "within this many meters (default 0.4).")
    parser.add_argument("--wall-snap-distance", type=float, default=1.0,
                        metavar="METERS",
                        help="Snap primitive yaw to the nearest wall if the "
                             "object is within this many meters (default 1.0).")

    args = parser.parse_args()

    # Approximation pass (separate from detection)
    if args.approximate:
        if args.room:
            result = _approximate_room_wrapper(
                args.room, args.force, args.dedup_radius, args.wall_snap_distance)
            print(f"\n{result['room']}: {result['status']}, "
                  f"{result.get('n_objects', 0)} primitives "
                  f"({result.get('n_unknown', 0)} unknown)")
            return
        if args.all:
            root = Path(args.scans_dir)
            results = []
            for d in sorted(root.iterdir()):
                if not d.is_dir() or d.name.startswith("_"):
                    continue
                if not (d / "objects").exists():
                    continue
                result = _approximate_room_wrapper(
                    str(d), args.force, args.dedup_radius, args.wall_snap_distance)
                results.append(result)
            print(f"\n{'=' * 60}")
            print(f"  Mesh-to-Objects Approximation Complete")
            print(f"{'=' * 60}")
            for r in results:
                print(f"  {r['room']}: {r['status']}, "
                      f"{r.get('n_objects', 0)} primitives "
                      f"({r.get('n_unknown', 0)} unknown)")
            from utils.run_logger import log_run
            log_run("mesh_to_objects", {
                "n_rooms": len(results), "results": results,
            })
            return
        print("--approximate requires --room PATH or --all")
        return

    if args.room:
        if args.force:
            import shutil
            obj_dir = Path(args.room) / "objects"
            if obj_dir.exists():
                shutil.rmtree(str(obj_dir))
        result = detect_for_room(args.room)
        print(f"\n{result['room']}: {result['status']}, {result.get('n_objects', 0)} objects")
        return

    if args.all:
        root = Path(args.scans_dir)
        results = []
        for d in sorted(root.iterdir()):
            if not d.is_dir() or d.name.startswith("_"):
                continue
            if not (d / "objects_points.ply").exists() and not (d / "objects" / "detected_objects.json").exists():
                continue
            if args.force:
                import shutil
                obj_dir = d / "objects"
                if obj_dir.exists():
                    shutil.rmtree(str(obj_dir))
            result = detect_for_room(str(d))
            results.append(result)

        print(f"\n{'=' * 50}")
        print(f"  Object Detection Complete")
        print(f"{'=' * 50}")
        for r in results:
            print(f"  {r['room']}: {r['status']}, {r.get('n_objects', 0)} objects")

        from utils.run_logger import log_run
        log_run("object_detection", {
            "n_rooms": len(results),
            "results": results,
        })
        return

    parser.print_help()


if __name__ == "__main__":
    main()
