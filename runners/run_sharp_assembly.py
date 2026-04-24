#!/usr/bin/env python3
"""
SHARP Assembly Runner -- Combine multiple SHARP splats using SfM camera poses.

Pipeline:
  1. Run SfM on input images -> camera poses + sparse point cloud
  2. Run SHARP on each image -> per-image Gaussian splats
  3. Estimate per-image scale from SfM <-> SHARP depth
  4. Transform each splat to world frame
  5. Concatenate + deduplicate -> assembled.ply

Usage:
    # Full pipeline:
    python run_sharp_assembly.py --input _input_imgs/

    # Batch: process all room subdirs (from batch video extraction)
    python run_sharp_assembly.py --input _extracted_frames/ --batch

    # Use existing SfM + SHARP outputs:
    python run_sharp_assembly.py --input _input_imgs/ --skip-sfm --skip-sharp

    # Custom output and dedup settings:
    python run_sharp_assembly.py --input _input_imgs/ --output _my_assembly/ --voxel-size 0.005
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def run_sfm_step(input_dir: str, output_dir: str, visualize: bool = True) -> str:
    """Run SfM and return path to sfm_cameras.json."""
    from classical_cv.sfm import StructureFromMotion
    from classical_cv.config import SfMConfig

    sfm_out = str(Path(output_dir) / "sfm")
    config = SfMConfig(
        feature_type="sift",
        max_features=5000,
        bundle_adjust=True,
        output_dir=sfm_out,
    )
    sfm = StructureFromMotion(config)
    sfm.run(input_dir, output_dir=sfm_out, visualize=visualize)
    return str(Path(sfm_out) / "sfm_cameras.json")


def run_sharp_step(input_dir: str, output_dir: str):
    """Run SHARP on each image in input_dir."""
    from runners.run_sharp import run_sharp

    img_path = Path(input_dir)
    images = sorted(
        list(img_path.glob("*.png"))
        + list(img_path.glob("*.jpg"))
        + list(img_path.glob("*.jpeg"))
        + list(img_path.glob("*.heic"))
    )

    sharp_out = Path(output_dir) / "sharp"
    sharp_out.mkdir(parents=True, exist_ok=True)

    for img in images:
        stem = img.stem
        out_dir = str(sharp_out / stem)
        if list(Path(out_dir).glob("*.ply")):
            print(f"SHARP output exists for {stem}, skipping")
            continue
        print(f"\n{'='*50}")
        print(f"Running SHARP on: {img.name}")
        print(f"{'='*50}")
        result = run_sharp(str(img), out_dir, _exit_on_error=False)
        if not result["success"]:
            print(f"  SHARP failed for {stem}: {result.get('error', 'unknown')}")


def _has_images(directory: Path) -> bool:
    """Check if a directory contains image files."""
    IMG_EXTS = {"*.png", "*.jpg", "*.jpeg", "*.heic"}
    return any(f for ext in IMG_EXTS for f in directory.glob(ext))


def _run_batch(args):
    """Process each subdirectory in --input as a separate room.

    Discovers room subdirs from the extracted frames directory structure
    (e.g. _extracted_frames/living_room/, _extracted_frames/kitchen/),
    runs the full SfM + SHARP assembly on each, and outputs to matching
    subdirs in the output directory.
    """
    import subprocess

    input_root = Path(args.input)
    output_root = Path(args.output)

    if not input_root.is_dir():
        print(f"Error: --batch requires a directory: {args.input}")
        sys.exit(1)

    # Discover room subdirs that contain images
    room_dirs = sorted(
        d for d in input_root.iterdir()
        if d.is_dir() and _has_images(d)
    )

    if not room_dirs:
        # Maybe --input itself has images (not subdirs) -- suggest non-batch usage
        if _has_images(input_root):
            print(f"No room subdirectories found in {args.input}/")
            print(f"  The directory itself contains images -- run without --batch:")
            print(f"    python runners/run_sharp_assembly.py --input {args.input}")
        else:
            print(f"No subdirectories with images found in {args.input}/")
        sys.exit(1)

    print(f"\n{'=' * 60}")
    print(f"  Batch SfM + SHARP Assembly -- {len(room_dirs)} rooms")
    print(f"{'=' * 60}")
    for d in room_dirs:
        n_imgs = sum(1 for ext in ["*.png", "*.jpg", "*.jpeg"]
                     for _ in d.glob(ext))
        print(f"  {d.name}: {n_imgs} frames -> {output_root / d.name}/")
    print(f"{'=' * 60}\n")

    # Run preflight once for the entire batch
    from preflight import run_preflight, prompt_if_unhealthy
    from dataclasses import asdict

    snapshot = run_preflight("sharp_assembly_batch", {
        "mode": "batch",
        "n_rooms": len(room_dirs),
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

    results = {}
    t_total = time.perf_counter()

    for i, room_dir in enumerate(room_dirs):
        room_name = room_dir.name
        room_output = str(output_root / room_name)
        n_imgs = sum(1 for ext in ["*.png", "*.jpg", "*.jpeg"]
                     for _ in room_dir.glob(ext))

        print(f"\n{'-' * 60}")
        print(f"  [{i+1}/{len(room_dirs)}] {room_name} ({n_imgs} frames)")
        print(f"{'-' * 60}")

        # Check if already processed
        assembled = Path(room_output) / "assembled.ply"
        if assembled.exists() and assembled.stat().st_size > 0:
            print(f"  Already assembled: {assembled}")
            print(f"  Skipping (delete {room_output}/ to re-run)")
            results[room_name] = {"status": "skipped", "output": room_output}
            continue

        # Run as subprocess -- preflight already done, skip it per-room
        cmd = [
            sys.executable, str(Path(__file__).resolve()),
            "--input", str(room_dir),
            "--output", room_output,
            "--skip-preflight",
        ]
        # Forward relevant flags
        if args.skip_sfm:
            cmd.append("--skip-sfm")
        if args.skip_sharp:
            cmd.append("--skip-sharp")
        if args.skip_dedup:
            cmd.append("--skip-dedup")
        if args.voxel_size != -1:
            cmd.extend(["--voxel-size", str(args.voxel_size)])

        t_room = time.perf_counter()
        result = subprocess.run(cmd, cwd=str(PROJECT_ROOT))
        elapsed_room = time.perf_counter() - t_room

        if result.returncode != 0:
            print(f"\n  {room_name}: FAILED (exit code {result.returncode})")
            results[room_name] = {"status": "failed", "elapsed_s": round(elapsed_room, 1)}
        else:
            print(f"\n  {room_name}: Done ({elapsed_room:.1f}s)")
            results[room_name] = {"status": "ok", "elapsed_s": round(elapsed_room, 1),
                                  "output": room_output}

    elapsed_total = time.perf_counter() - t_total

    # Summary
    n_ok = sum(1 for r in results.values() if r["status"] == "ok")
    n_skip = sum(1 for r in results.values() if r["status"] == "skipped")
    n_fail = sum(1 for r in results.values() if r["status"] == "failed")

    print(f"\n{'=' * 60}")
    print(f"  Batch Assembly Complete ({elapsed_total:.1f}s)")
    print(f"{'=' * 60}")
    print(f"  Processed: {n_ok}  Skipped: {n_skip}  Failed: {n_fail}")
    print()
    for room_name, r in results.items():
        status = r["status"].upper()
        elapsed = r.get("elapsed_s", "")
        elapsed_str = f" ({elapsed}s)" if elapsed else ""
        print(f"  {room_name:<25} {status}{elapsed_str}")
    print(f"\n  Outputs in: {output_root}/")
    print(f"\n  Next step -- mesh from images for each room:")
    for d in room_dirs[:2]:
        print(f"    python runners/run_mesh_from_images.py "
              f"--input {d}/ "
              f"--sfm-dir {output_root / d.name}/sfm/ "
              f"--sharp-dir {output_root / d.name}/sharp/ "
              f"--output _mesh_from_images_output/{d.name}/ "
              f"--stationary --outside-reject 1.0 --regularize rectangle")
    if len(room_dirs) > 2:
        print(f"    ...")
    print()

    from utils.run_logger import log_run
    log_run("sharp_assembly", {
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
        "skip_sfm": args.skip_sfm,
        "skip_sharp": args.skip_sharp,
    })


def main():
    parser = argparse.ArgumentParser(
        description="Assemble multiple SHARP Gaussian splats using SfM camera poses"
    )
    parser.add_argument(
        "--input", "-i", required=True,
        help="Directory with input images, or parent directory of room subdirs (with --batch)",
    )
    parser.add_argument(
        "--output", "-o", default="_assembly_outputs",
        help="Output directory (default: _assembly_outputs/). "
             "In batch mode, each room gets a matching subdirectory.",
    )
    parser.add_argument(
        "--batch", action="store_true",
        help="Batch mode: process each subdirectory in --input as a separate room. "
             "Outputs go to --output/<room_name>/ matching the input subdirs.",
    )
    parser.add_argument(
        "--skip-sfm", action="store_true",
        help="Skip SfM, use existing output in <output>/sfm/",
    )
    parser.add_argument(
        "--skip-sharp", action="store_true",
        help="Skip SHARP, use existing output in <output>/sharp/",
    )
    parser.add_argument(
        "--sfm-json", type=str, default=None,
        help="Path to sfm_cameras.json (e.g. from COLMAP export). "
             "Default: <output>/sfm/sfm_cameras.json",
    )
    parser.add_argument(
        "--sfm-points", type=str, default=None,
        help="Path to sfm_points.ply. Default: <output>/sfm/sfm_points.ply",
    )
    parser.add_argument(
        "--sharp-dir", type=str, default=None,
        help="Directory with SHARP outputs. Default: <output>/sharp/",
    )
    parser.add_argument(
        "--skip-dedup", action="store_true",
        help="Skip deduplication step",
    )
    parser.add_argument(
        "--voxel-size", type=float, default=-1,
        help="Dedup voxel size (-1 = auto based on scene scale, or specify e.g. 0.01)",
    )
    parser.add_argument(
        "--dedup-method", choices=["voxel"], default="voxel",
        help="Dedup method (default: voxel)",
    )
    parser.add_argument(
        "--visualize", action="store_true", default=True,
        help="Save visualization plots",
    )
    parser.add_argument(
        "--skip-preflight", action="store_true", default=False,
        help=argparse.SUPPRESS,  # internal flag -- used by batch mode
    )

    args = parser.parse_args()

    # -- Batch mode: process each subdirectory as a separate room --
    if args.batch:
        _run_batch(args)
        return

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Preflight check (skipped when called from batch -- already checked once)
    from preflight import run_preflight, prompt_if_unhealthy, save_postflight

    if args.skip_preflight:
        # Create a minimal snapshot -- must be a real PreflightSnapshot dataclass
        # because save_postflight calls dataclasses.asdict() on it
        from preflight import PreflightSnapshot
        snapshot = PreflightSnapshot(
            runner_name="sharp_assembly",
            timestamp="",
            memory_pressure="skipped",
            swap_used_gb=0,
            thermal_state="skipped",
            total_ram_gb=0,
            cpu_brand="",
            gpu_cores=None,
        )
    else:
        snapshot = run_preflight("sharp_assembly", {
            "input": str(Path(args.input).resolve()),
            "output_dir": str(output_dir),
            "skip_sfm": args.skip_sfm,
            "skip_sharp": args.skip_sharp,
            "voxel_size": args.voxel_size,
        })
        if not prompt_if_unhealthy(snapshot):
            sys.exit(1)

    t_start = time.perf_counter()

    # Step 1: SfM
    sfm_cameras = args.sfm_json or str(output_dir / "sfm" / "sfm_cameras.json")
    sfm_points = args.sfm_points or str(output_dir / "sfm" / "sfm_points.ply")

    if args.sfm_json:
        # Using externally-provided SfM (e.g. from COLMAP)
        if not Path(sfm_cameras).exists():
            print(f"Error: --sfm-json path not found: {sfm_cameras}")
            sys.exit(1)
        if not Path(sfm_points).exists():
            print(f"Error: --sfm-points path not found: {sfm_points}")
            sys.exit(1)
        print(f"Using external SfM: {sfm_cameras}")
        args.skip_sfm = True
    elif args.skip_sfm:
        if not Path(sfm_cameras).exists():
            print(f"Error: --skip-sfm but {sfm_cameras} not found")
            sys.exit(1)
        print(f"Using existing SfM output: {sfm_cameras}")
    else:
        print("\n" + "=" * 60)
        print("Step 1/5: Structure from Motion")
        print("=" * 60)
        sfm_cameras = run_sfm_step(args.input, str(output_dir), visualize=args.visualize)
        sfm_points = str(output_dir / "sfm" / "sfm_points.ply")

    # Coverage analysis after SfM
    from sharp_assembly.coverage_analysis import analyze_coverage, print_coverage_report

    # Count input frames
    input_path = Path(args.input)
    num_input_frames = len(
        list(input_path.glob("*.png")) + list(input_path.glob("*.jpg"))
        + list(input_path.glob("*.jpeg")) + list(input_path.glob("*.heic"))
    )
    coverage_report = analyze_coverage(sfm_cameras, num_input_frames)
    print_coverage_report(coverage_report)

    # Step 2: SHARP
    sharp_dir = args.sharp_dir or str(output_dir / "sharp")

    if args.skip_sharp:
        if not Path(sharp_dir).exists():
            print(f"Error: --skip-sharp but {sharp_dir} not found")
            sys.exit(1)
        print(f"Using existing SHARP output: {sharp_dir}")
    else:
        print("\n" + "=" * 60)
        print("Step 2/5: SHARP per-image reconstruction")
        print("=" * 60)
        run_sharp_step(args.input, str(output_dir))

    # Clean stale assembly outputs from previous runs
    stale_patterns = ["aligned_*.ply", "merged_raw.ply", "assembled.ply", "assembled_centers.ply"]
    for pattern in stale_patterns:
        for old_file in output_dir.glob(pattern):
            old_file.unlink()

    # Steps 3-5: Assembly
    print("\n" + "=" * 60)
    print("Steps 3-5: Scale estimation, transform, merge")
    print("=" * 60)

    from classical_cv.assembly import assemble, load_sfm_cameras, plot_assembly

    final_path = assemble(
        sfm_cameras_json=sfm_cameras,
        sfm_points_ply=sfm_points,
        sharp_dir=sharp_dir,
        image_dir=args.input,
        output_dir=str(output_dir),
        dedup_voxel_size=args.voxel_size,
        skip_dedup=args.skip_dedup,
    )

    # Visualization
    if args.visualize and final_path:
        print("\nGenerating assembly visualization...")
        import numpy as np
        import trimesh
        from classical_cv.utils.sharp_io import load_sharp_ply, splat_to_point_cloud

        intrinsics, poses = load_sfm_cameras(sfm_cameras)
        sfm_cloud = trimesh.load(sfm_points)
        sfm_pts = np.array(sfm_cloud.vertices)

        final_splat = load_sharp_ply(final_path)
        centers = splat_to_point_cloud(final_splat)

        plot_assembly(
            sfm_pts, poses, centers,
            save_path=str(output_dir / "assembly_viz.png"),
        )

    elapsed = time.perf_counter() - t_start
    print(f"\n{'='*60}")
    print(f"Assembly complete in {elapsed:.1f}s")
    print(f"{'='*60}")
    if final_path:
        print(f"\nFinal output: {final_path}")
        print(f"\nTo view:")
        print(f"  Splat viewer: https://antimatter15.com/splat/")
        print(f"  Point cloud:  {output_dir / 'assembled_centers.ply'}")

    # Postflight: log preflight + results for later analysis
    postflight_results = {
        "coverage": coverage_report.summary(),
        "final_path": final_path or "",
        "voxel_size": args.voxel_size,
    }
    # Add assembled splat stats if available
    if final_path and Path(final_path).exists():
        try:
            from plyfile import PlyData
            ply = PlyData.read(final_path)
            n_gaussians = len(ply["vertex"])
            xyz = np.column_stack([
                ply["vertex"]["x"], ply["vertex"]["y"], ply["vertex"]["z"]
            ])
            bbox_min = xyz.min(axis=0).tolist()
            bbox_max = xyz.max(axis=0).tolist()
            extent = (xyz.max(axis=0) - xyz.min(axis=0)).tolist()
            postflight_results["assembled_splat"] = {
                "num_gaussians": n_gaussians,
                "bbox_min": [round(v, 3) for v in bbox_min],
                "bbox_max": [round(v, 3) for v in bbox_max],
                "extent": [round(v, 3) for v in extent],
            }
        except Exception:
            pass

    save_postflight("sharp_assembly", snapshot, postflight_results, elapsed)

    # Unified log (supplements postflight with PLY inspection)
    from utils.run_logger import log_run
    log_run("sharp_assembly", {
        "elapsed_s": round(elapsed, 1),
        **postflight_results,
    }, config={
        "input": args.input,
        "skip_sfm": args.skip_sfm,
        "skip_sharp": args.skip_sharp,
    }, output_dir=args.output, system_health=True)


if __name__ == "__main__":
    main()
