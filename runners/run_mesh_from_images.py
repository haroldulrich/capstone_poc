#!/usr/bin/env python3
"""
Mesh-from-Images Pipeline Runner

Combines PlaneReconstruction room shell with SHARP Gaussian splats to produce
separated structural and object PLY files.

Usage:
    # With defaults (auto-detects paths):
    python runners/run_mesh_from_images.py --input _extracted_frames/

    # With explicit paths:
    python runners/run_mesh_from_images.py \
        --input _extracted_frames/ \
        --sfm-dir _assembly_outputs/sfm/ \
        --sharp-dir _assembly_outputs/sharp/ \
        --planes-json _classical_cv_outputs/plane_recon/planes.json \
        --room-mesh _classical_cv_outputs/plane_recon/plane_recon_mesh.ply

    # With options:
    python runners/run_mesh_from_images.py --input _extracted_frames/ \
        --plane-threshold 0.25 --room-margin 0.3 --max-frames 10
"""

import argparse
import sys
import time
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def _run_mesh_batch(args):
    """Process each room subdirectory through mesh-from-images.

    Auto-resolves SfM/SHARP directories from matching subdirs in the
    assembly output directory (default: _assembly_outputs/<room_name>/).
    """
    import subprocess

    input_root = Path(args.input)
    output_root = Path(args.output)
    assembly_root = Path(args.sfm_dir).parent.parent if args.sfm_dir else Path("_assembly_outputs")

    IMG_EXTS = {"*.png", "*.jpg", "*.jpeg"}

    # Discover room subdirs with images
    room_dirs = sorted(
        d for d in input_root.iterdir()
        if d.is_dir() and any(f for ext in IMG_EXTS for f in d.glob(ext))
    )

    if not room_dirs:
        print(f"No room subdirectories with images found in {args.input}/")
        sys.exit(1)

    # Count rooms that will actually be processed (have assembly, not already done)
    rooms_to_process = []
    for d in room_dirs:
        asm = assembly_root / d.name
        has_asm = (asm / "sfm" / "sfm_cameras.json").exists()
        already_done = (output_root / d.name / "room_annotated.ply").exists()
        rooms_to_process.append((d, has_asm, already_done))

    n_ready = sum(1 for _, has, done in rooms_to_process if has and not done)

    print(f"\n{'=' * 60}")
    print(f"  Batch Mesh from Images -- {len(room_dirs)} rooms ({n_ready} to process)")
    print(f"{'=' * 60}")
    for d, has_asm, already_done in rooms_to_process:
        n = sum(1 for ext in IMG_EXTS for _ in d.glob(ext))
        if already_done:
            status = "done"
        elif has_asm:
            status = "ready"
        else:
            status = "NO ASSEMBLY"
        print(f"  {d.name}: {n} frames  [{status}]")
    print(f"{'=' * 60}\n")

    # Preflight check once for the entire batch
    health_data = {}
    if n_ready > 0:
        try:
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            from preflight import run_preflight, prompt_if_unhealthy
            snapshot = run_preflight("mesh_from_images_batch", {
                "mode": "batch",
                "n_rooms": n_ready,
                "input": str(input_root),
            })
            health_data = {
                "memory_pressure": snapshot.memory_pressure,
                "swap_used_gb": snapshot.swap_used_gb,
                "thermal_state": snapshot.thermal_state,
                "total_ram_gb": snapshot.total_ram_gb,
                "healthy": snapshot.healthy,
                "warnings": snapshot.warnings,
            }
            if not prompt_if_unhealthy(snapshot):
                sys.exit(1)
        except ImportError:
            pass

    results = {}
    t_total = time.perf_counter()

    for i, room_dir in enumerate(room_dirs):
        room_name = room_dir.name
        room_output = str(output_root / room_name)
        room_assembly = assembly_root / room_name

        print(f"\n{'-' * 60}")
        print(f"  [{i+1}/{len(room_dirs)}] {room_name}")
        print(f"{'-' * 60}")

        # Check for assembly outputs
        sfm_dir = str(room_assembly / "sfm")
        sharp_dir = str(room_assembly / "sharp")
        if not Path(sfm_dir).exists() or not (Path(sfm_dir) / "sfm_cameras.json").exists():
            print(f"  Skipping -- no assembly output at {sfm_dir}/")
            print(f"  Run: python runners/run_sharp_assembly.py --input {room_dir}/ "
                  f"--output {room_assembly}/")
            results[room_name] = {"status": "no_assembly"}
            continue

        # Check if already done (skip unless --force)
        annotated = Path(room_output) / "room_annotated.ply"
        if not args.force and annotated.exists() and annotated.stat().st_size > 0:
            print(f"  Already processed: {annotated}")
            print(f"  Skipping (use --force to re-run)")
            results[room_name] = {"status": "skipped", "output": room_output}
            continue

        if args.force and Path(room_output).exists():
            import shutil
            shutil.rmtree(room_output)
            print(f"  Cleared existing output for re-run")

        cmd = [
            sys.executable, str(Path(__file__).resolve()),
            "--input", str(room_dir),
            "--sfm-dir", sfm_dir,
            "--sharp-dir", sharp_dir,
            "--output", room_output,
            "--stationary",
            "--outside-reject", "1.0",
            "--regularize", "rectangle",
        ]

        if args.detect_objects:
            cmd.append("--detect-objects")

        t_room = time.perf_counter()
        result = subprocess.run(cmd, cwd=str(Path(__file__).resolve().parent.parent))
        elapsed_room = time.perf_counter() - t_room

        if result.returncode != 0:
            print(f"\n  {room_name}: FAILED ({elapsed_room:.1f}s)")
            results[room_name] = {"status": "failed", "elapsed_s": round(elapsed_room, 1)}
        else:
            print(f"\n  {room_name}: Done ({elapsed_room:.1f}s)")
            results[room_name] = {"status": "ok", "elapsed_s": round(elapsed_room, 1),
                                  "output": room_output}

    elapsed_total = time.perf_counter() - t_total
    n_ok = sum(1 for r in results.values() if r["status"] == "ok")
    n_skip = sum(1 for r in results.values() if r["status"] == "skipped")
    n_fail = sum(1 for r in results.values() if r["status"] == "failed")
    n_noasm = sum(1 for r in results.values() if r["status"] == "no_assembly")

    print(f"\n{'=' * 60}")
    print(f"  Batch Mesh Complete ({elapsed_total:.1f}s)")
    print(f"{'=' * 60}")
    print(f"  Processed: {n_ok}  Skipped: {n_skip}  Failed: {n_fail}  No assembly: {n_noasm}")
    print()
    for room_name, r in results.items():
        print(f"  {room_name:<25} {r['status'].upper()}")
    print(f"\n  Room scans in: {output_root}/")
    print(f"\n  Next step -- draw floor plan and assemble:")
    print(f"    python building_assembly/floor_plan_editor.py")
    print(f"    python runners/run_building_assembly.py "
          f"--floor-plan _building_output/floor_plan_0.json "
          f"--room-dir {output_root}/")
    print()

    from utils.run_logger import log_run
    log_run("mesh_from_images", {
        "mode": "batch",
        "n_rooms": len(room_dirs),
        "n_ok": n_ok,
        "n_skipped": n_skip,
        "n_failed": n_fail,
        "elapsed_total_s": round(elapsed_total, 1),
        "rooms": results,
        "system_health_at_start": health_data,
    }, config={
        "input": args.input,
        "output": args.output,
        "stationary": True,
        "regularize": "rectangle",
    })


def main():
    parser = argparse.ArgumentParser(
        description="Mesh-from-Images: combine room shell with SHARP Gaussians",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--input", "-i", type=str, required=True,
                        help="Input directory with images, or parent of room subdirs (with --batch)")
    parser.add_argument("--sfm-dir", type=str, default=None,
                        help="Directory with SfM output. Default: _assembly_outputs/sfm/")
    parser.add_argument("--sharp-dir", type=str, default=None,
                        help="Directory with SHARP output. Default: _assembly_outputs/sharp/")
    parser.add_argument("--planes-json", type=str, default=None,
                        help="Path to planes.json. Default: _classical_cv_outputs/plane_recon/planes.json")
    parser.add_argument("--room-mesh", type=str, default=None,
                        help="Path to room mesh PLY. Default: _classical_cv_outputs/plane_recon/plane_recon_mesh.ply")
    parser.add_argument("--output", "-o", type=str, default="_mesh_from_images_output",
                        help="Output directory (default: _mesh_from_images_output)")
    parser.add_argument("--batch", action="store_true",
                        help="Batch mode: process each subdirectory in --input as a room. "
                             "SfM/SHARP dirs are auto-resolved from matching subdirs in _assembly_outputs/.")
    parser.add_argument("--force", action="store_true",
                        help="Force re-run rooms that already have outputs (use with --batch)")
    parser.add_argument("--detect-objects", action="store_true",
                        help="Run per-frame object detection (produces objects/ subdir per room). "
                             "Opt-in due to additional processing time.")

    # Config overrides
    parser.add_argument("--plane-threshold", type=float, default=0.3,
                        help="Distance threshold for structural classification (default: 0.3)")
    parser.add_argument("--room-margin", type=float, default=0.5,
                        help="Room bounds margin in world units (default: 0.5)")
    parser.add_argument("--max-frames", type=int, default=0,
                        help="Max frames to process, 0=all (default: 0)")
    parser.add_argument("--min-correspondences", type=int, default=20,
                        help="Min SfM correspondences to trust a frame (default: 20)")
    parser.add_argument("--min-inside", type=int, default=500,
                        help="Accept frame if at least this many Gaussians inside room (default: 500)")
    parser.add_argument("--outside-reject", type=float, default=0.99,
                        help="Hard reject if this fraction outside room (default: 0.99)")
    parser.add_argument("--dedup-voxel", type=float, default=-1,
                        help="Dedup voxel size, -1=auto (default: -1)")
    parser.add_argument("--flatten-dampen", type=float, default=0.5,
                        help="Scale dampening for structural Gaussians (default: 0.5)")
    parser.add_argument("--min-opacity", type=float, default=-2.0,
                        help="Pre-sigmoid opacity floor (default: -2.0)")
    parser.add_argument("--max-gaussians", type=int, default=200000,
                        help="Max Gaussians per frame to prevent OOM (default: 200000, 0=all)")
    parser.add_argument("--starting-mesh", type=str, default=None,
                        help="Path to custom Starting Mesh PLY (replaces Starting Cube from planes.json). "
                             "Generate with: python runners/run_probe_mesh.py")
    parser.add_argument("--stationary", action="store_true", default=False,
                        help="Force stationary capture mode (collapse all camera positions to center, "
                             "use only rotations for 360 deg stitching)")
    parser.add_argument("--simplify", type=float, default=2.0,
                        help="Room boundary simplification (%%  of perimeter). "
                             "2=~8 vertices (default), 1=more detail, 5=force rectangular, 0=off")
    parser.add_argument("--boundary-method", type=str, default="grid",
                        choices=["grid", "hull"],
                        help="Room boundary method: 'grid' handles concave rooms (L/U/T), "
                             "'hull' is convex only but faster (default: grid)")
    parser.add_argument("--regularize", type=str, default="auto",
                        choices=["auto", "rectangle", "straight", "none"],
                        help="Room shape: 'auto' (classify and decide), 'rectangle' (force 4 walls), "
                             "'straight' (any count, straight lines), 'none' (raw). Default: auto")
    parser.add_argument("--auto-room", action="store_true",
                        help="Auto-generate room volume from SHARP depth when Starting Cube/Mesh is "
                             "invalid or produces 0 accepted frames. Enabled by default as fallback.")
    parser.add_argument("--scale-consensus", action="store_true",
                        help="Refine per-frame scales via inter-splat depth matching (fixes crunched output)")
    parser.add_argument("--consensus-fuse", action="store_true",
                        help="Replace voxel dedup with consensus fusion (opacity-weighted averaging + normal compatibility)")
    parser.add_argument("--normal-threshold", type=float, default=0.5,
                        help="Normal compatibility threshold for consensus fusion (0-1, default: 0.5 ~= 60 deg)")
    parser.add_argument("--refine-alignment", action="store_true",
                        help="Run ICP splat alignment to reduce crunching between overlapping frames")
    parser.add_argument("--alignment-overlap", type=float, default=0.5,
                        help="Overlap threshold for finding frame pairs (world units, default: 0.5)")
    parser.add_argument("--alignment-icp-dist", type=float, default=0.3,
                        help="Max correspondence distance for ICP (default: 0.3)")

    # Scale normalization -- attaches `scale_to_meters` to room_legend.json
    # (see docs/building_assembly/scale_normalization.md)
    parser.add_argument("--ceiling-height", type=float, default=None,
                        metavar="METERS",
                        help="User-provided real ceiling height. Overrides "
                             "the default prior (2.7 m). Used to compute "
                             "scale_to_meters = ceiling_height / detected.")
    parser.add_argument("--ceiling-prior", type=float, default=2.7,
                        metavar="METERS",
                        help="Default assumed ceiling height when "
                             "--ceiling-height not provided (default 2.7 m).")
    parser.add_argument("--no-scale-normalize", action="store_true",
                        help="Skip scale normalization -- writes scale "
                             "block with method='none'. Raw scan units.")

    args = parser.parse_args()

    # -- Batch mode --
    if args.batch:
        _run_mesh_batch(args)
        return

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: Input path does not exist: {args.input}")
        sys.exit(1)

    # Resolve default paths
    sfm_dir = Path(args.sfm_dir) if args.sfm_dir else Path("_assembly_outputs/sfm")
    sharp_dir = Path(args.sharp_dir) if args.sharp_dir else Path("_assembly_outputs/sharp")

    # Plane recon paths -- optional (room volume auto-generated from SHARP if missing)
    planes_json = Path(args.planes_json) if args.planes_json else Path("_classical_cv_outputs/plane_recon/planes.json")
    room_mesh = Path(args.room_mesh) if args.room_mesh else Path("_classical_cv_outputs/plane_recon/plane_recon_mesh.ply")

    sfm_cameras_json = sfm_dir / "sfm_cameras.json"
    sfm_points_ply = sfm_dir / "sfm_points.ply"

    # Validate required inputs
    for name, path in [
        ("SfM cameras", sfm_cameras_json),
        ("SfM points", sfm_points_ply),
        ("SHARP dir", sharp_dir),
    ]:
        if not path.exists():
            print(f"Error: {name} not found at {path}")
            print(f"  Use the appropriate --flag to specify its location.")
            sys.exit(1)

    # Plane recon is optional -- warn if missing but don't exit
    if not planes_json.exists():
        print(f"Note: planes.json not found at {planes_json}")
        print(f"  Room volume will be auto-generated from SHARP depth")
        planes_json = None
        room_mesh = None
    elif not room_mesh.exists():
        print(f"Note: room mesh not found at {room_mesh}")
        room_mesh = None

    from mesh_from_images import MeshFromImages, MeshFromImagesConfig

    config = MeshFromImagesConfig(
        plane_distance_threshold=args.plane_threshold,
        min_opacity=args.min_opacity,
        flatten_scale_dampen=args.flatten_dampen,
        room_margin=args.room_margin,
        max_frames=args.max_frames,
        min_correspondences=args.min_correspondences,
        stationary=args.stationary or None,
        simplify_pct=args.simplify,
        boundary_method=args.boundary_method,
        regularize=args.regularize,
        max_gaussians_per_frame=args.max_gaussians,
        min_inside_count=args.min_inside,
        outside_room_reject=args.outside_reject,
        dedup_voxel_size=args.dedup_voxel,
        scale_consensus=args.scale_consensus,
        consensus_fuse=args.consensus_fuse,
        normal_threshold=args.normal_threshold,
        refine_alignment=args.refine_alignment,
        alignment_overlap=args.alignment_overlap,
        alignment_icp_dist=args.alignment_icp_dist,
        detect_objects=getattr(args, 'detect_objects', False),
        no_scale_normalize=getattr(args, 'no_scale_normalize', False),
        user_ceiling_height=getattr(args, 'ceiling_height', None),
        ceiling_prior=getattr(args, 'ceiling_prior', 2.7),
        output_dir=args.output,
    )

    print("=" * 60)
    print("Mesh-from-Images Pipeline")
    print("=" * 60)
    print(f"  Input images:  {input_path}")
    print(f"  SfM dir:       {sfm_dir}")
    print(f"  SHARP dir:     {sharp_dir}")
    print(f"  Planes JSON:   {planes_json or '(none -- auto room from SHARP)'}")
    print(f"  Room mesh:     {room_mesh or '(none -- auto room from SHARP)'}")
    if args.starting_mesh:
        print(f"  Starting mesh: {args.starting_mesh}")
    print(f"  Output dir:    {args.output}")
    print()

    t_start = time.perf_counter()

    pipeline = MeshFromImages(config)
    result = pipeline.run(
        image_dir=str(input_path),
        sfm_cameras_json=str(sfm_cameras_json),
        sfm_points_ply=str(sfm_points_ply),
        sharp_dir=str(sharp_dir),
        planes_json=str(planes_json) if planes_json else None,
        room_mesh_ply=str(room_mesh) if room_mesh else None,
        starting_mesh_ply=args.starting_mesh,
    )

    elapsed = time.perf_counter() - t_start
    print(f"\n{'=' * 60}")
    print(f"Pipeline complete in {elapsed:.1f}s")
    print(f"{'=' * 60}")

    if "error" not in result:
        print(f"\n  Accepted frames: {result['n_accepted']}")
        print(f"  Rejected frames: {result['n_rejected']}")
        print(f"  Structural Gaussians: {result['n_structural']:,}")
        print(f"  Object Gaussians: {result['n_object']:,}")
        print(f"\nOutputs:")
        for name, path in result.get("output_paths", {}).items():
            print(f"  {name}: {path}")

        # Log results
        from utils.run_logger import log_run
        log_run("mesh_from_images", {
            "elapsed_s": round(elapsed, 1),
            "n_accepted": result["n_accepted"],
            "n_rejected": result["n_rejected"],
            "n_structural": result["n_structural"],
            "n_object": result["n_object"],
            "outputs": list(result.get("output_paths", {}).keys()),
        }, config={
            "stationary": args.stationary,
            "regularize": args.regularize,
            "outside_reject": args.outside_reject,
            "simplify": args.simplify,
            "max_gaussians": args.max_gaussians,
        }, output_dir=args.output, result_files=[
            "quality_report.json", "room_legend.json",
            "spatial_profiles.json", "wall_features.json",
            "room_boundary.json",
        ])
    else:
        print(f"\nPipeline failed: {result['error']}")
        from utils.run_logger import log_run
        log_run("mesh_from_images", {"error": result["error"]})
        sys.exit(1)


if __name__ == "__main__":
    main()
