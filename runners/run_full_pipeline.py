#!/usr/bin/env python3
"""Full pipeline V1.0.0 -- interactive wrapper from video to building.

Walks the user through each step, calling existing modules directly:
  1. Video -> extracted frames     (video_analyzer)
  2. Frames -> SfM + SHARP         (sharp_assembly)
  3. Frames -> room mesh            (mesh_from_images)
  4. Floor plan (draw or load) -> building assembly

Usage:
    python runners/run_full_pipeline.py --input _input_vids/room.MOV
    python runners/run_full_pipeline.py --input _extracted_frames/
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


# -- Prompts --


def _prompt(msg, default=""):
    """Prompt user with an optional default."""
    if default:
        result = input(f"  {msg} [{default}]: ").strip()
        return result if result else default
    return input(f"  {msg}: ").strip()


def _prompt_yn(msg, default="y"):
    result = _prompt(msg, default).lower()
    return result in ("y", "yes")


def _has_output(path):
    """Check if a path exists and has content."""
    p = Path(path)
    if p.is_dir():
        return p.exists() and any(p.iterdir())
    return p.is_file() and p.stat().st_size > 0


def _step_banner(step_num, name):
    print(f"\n{'=' * 60}")
    print(f"  Step {step_num}: {name}")
    print(f"{'=' * 60}")


# -- Step 1: Video -> Frames --


def step_extract_frames(video_path, frames_dir):
    """Extract frames from video using video analyzer."""
    _step_banner(1, "Extract Frames")

    if _has_output(frames_dir):
        n_existing = len(list(Path(frames_dir).glob("*.png"))) + len(list(Path(frames_dir).glob("*.jpg")))
        if n_existing > 0:
            print(f"\n  Found {n_existing} existing frames in {frames_dir}/")
            if not _prompt_yn("Re-extract frames? (y/n)", "n"):
                print(f"  Using existing frames.")
                return frames_dir

    uniform = _prompt("Frame extraction interval % (5 = every 5%%, ~20 frames)", "5")

    print(f"\n  Extracting frames from {video_path}...")
    print(f"  Uniform interval: {uniform}%")
    print()

    from sharp_assembly.video_analyzer import analyze_video, select_frames, export_frames

    t_start = time.perf_counter()
    result = analyze_video(
        str(video_path),
        uniform_pct=int(uniform),
    )
    export_frames(result, frames_dir)
    elapsed = time.perf_counter() - t_start

    n_frames = len(result.selected_indices)
    print(f"\n  Extracted {n_frames} frames in {elapsed:.1f}s -> {frames_dir}/")
    return frames_dir


# -- Step 2: SfM + SHARP --


def step_sfm_sharp(frames_dir, assembly_dir):
    """Run SfM + SHARP assembly on extracted frames."""
    _step_banner(2, "SfM + SHARP Assembly")

    sharp_out = Path(assembly_dir) / "sharp"
    if _has_output(str(sharp_out)):
        n_splats = len(list(sharp_out.glob("*.ply")))
        if n_splats > 0:
            print(f"\n  Found {n_splats} existing SHARP outputs in {sharp_out}/")
            if not _prompt_yn("Re-run SfM + SHARP? (y/n)", "n"):
                print(f"  Using existing assembly outputs.")
                return

    print(f"\n  Running SfM + SHARP on {frames_dir}...")
    print(f"  This requires the 'sharp3d' conda environment for SHARP inference.")
    print()

    # SfM + SHARP must run as subprocess because SHARP needs the conda env
    cmd = [
        sys.executable, str(PROJECT_ROOT / "runners" / "run_sharp_assembly.py"),
        "--input", frames_dir,
        "--output", assembly_dir,
    ]
    print(f"  $ {' '.join(cmd)}\n")
    t_start = time.perf_counter()
    result = subprocess.run(cmd, cwd=str(PROJECT_ROOT))
    elapsed = time.perf_counter() - t_start

    if result.returncode != 0:
        print(f"\n  SfM + SHARP failed (exit code {result.returncode})")
        print(f"  Make sure conda activate sharp3d is active, or run this step manually:")
        print(f"    conda activate sharp3d")
        print(f"    {' '.join(cmd)}")
        sys.exit(1)

    print(f"\n  SfM + SHARP complete ({elapsed:.1f}s)")


# -- Step 3: Mesh from Images --


def step_mesh_from_images(frames_dir, assembly_dir, mesh_dir):
    """Run mesh-from-images pipeline to produce room_annotated.ply."""
    _step_banner(3, "Mesh from Images -> Room Design")

    room_ply = Path(mesh_dir) / "room_annotated.ply"
    if room_ply.exists():
        print(f"\n  Found existing room output: {room_ply}")
        if not _prompt_yn("Re-run mesh from images? (y/n)", "n"):
            return str(room_ply)

    sfm_dir = Path(assembly_dir) / "sfm"
    sharp_dir = Path(assembly_dir) / "sharp"
    sfm_cameras = sfm_dir / "sfm_cameras.json"
    sfm_points = sfm_dir / "sfm_points.ply"

    if not sfm_cameras.exists():
        print(f"\n  ERROR: SfM cameras not found at {sfm_cameras}")
        print(f"  Run step 2 first (SfM + SHARP assembly).")
        sys.exit(1)

    print(f"\n  Configuration:")
    print(f"    --stationary --outside-reject 1.0 --regularize rectangle")
    print(f"    (best for room structure from stationary rotation capture)")
    print()

    from mesh_from_images import MeshFromImages, MeshFromImagesConfig

    config = MeshFromImagesConfig(
        stationary=True,
        outside_room_reject=1.0,
        regularize="rectangle",
        output_dir=mesh_dir,
    )

    pipeline = MeshFromImages(config)
    t_start = time.perf_counter()

    result = pipeline.run(
        image_dir=frames_dir,
        sfm_cameras_json=str(sfm_cameras),
        sfm_points_ply=str(sfm_points),
        sharp_dir=str(sharp_dir),
    )

    elapsed = time.perf_counter() - t_start

    if "error" in result:
        print(f"\n  Mesh pipeline failed: {result['error']}")
        sys.exit(1)

    print(f"\n  Mesh from images complete ({elapsed:.1f}s)")
    print(f"    Accepted: {result['n_accepted']} frames")
    print(f"    Rejected: {result['n_rejected']} frames")
    print(f"    Structural: {result['n_structural']:,} Gaussians")
    print(f"    Objects:    {result['n_object']:,} Gaussians")

    # Log
    from utils.run_logger import log_run
    log_run("mesh_from_images", {
        "elapsed_s": round(elapsed, 1),
        "n_accepted": result["n_accepted"],
        "n_rejected": result["n_rejected"],
        "n_structural": result["n_structural"],
        "n_object": result["n_object"],
        "outputs": list(result.get("output_paths", {}).keys()),
    }, config={
        "stationary": True,
        "regularize": "rectangle",
        "outside_reject": 1.0,
    }, output_dir=mesh_dir, result_files=[
        "quality_report.json", "room_legend.json",
        "spatial_profiles.json", "wall_features.json",
    ])

    # Find best room PLY
    for name in ["room_annotated.ply", "room_design_refined.ply", "room_design.ply"]:
        candidate = Path(mesh_dir) / name
        if candidate.exists():
            print(f"\n  Room scan ready: {candidate}")
            return str(candidate)

    print(f"\n  WARNING: No room PLY produced in {mesh_dir}/")
    return None


# -- Step 4: Floor Plan + Building Assembly --


def step_floor_plan_and_assembly(mesh_dir, building_dir, floor_plan_path=None):
    """Get or create a floor plan, then assemble into building."""
    _step_banner(4, "Floor Plan + Building Assembly")

    # Check for existing floor plan
    if not floor_plan_path:
        floor_plan_path = _find_floor_plan(building_dir)

    if floor_plan_path and Path(floor_plan_path).exists():
        print(f"\n  Found existing floor plan: {floor_plan_path}")
        choice = _prompt("Use this floor plan? (y)es / (n)ew / (s)elect another", "y").lower()
        if choice in ("n", "new"):
            floor_plan_path = None
        elif choice in ("s", "select"):
            floor_plan_path = _select_floor_plan()
    else:
        floor_plan_path = None

    # Draw or select floor plan
    if not floor_plan_path:
        print(f"\n  No floor plan selected. Options:")
        print(f"    (d) Draw a new floor plan with the editor")
        print(f"    (s) Select an existing floor plan JSON file")
        choice = _prompt("Choice", "d").lower()

        if choice in ("s", "select"):
            floor_plan_path = _select_floor_plan()
        else:
            floor_plan_path = _launch_floor_plan_editor(building_dir)

    if not floor_plan_path or not Path(floor_plan_path).exists():
        print(f"\n  No floor plan available. Cannot assemble building.")
        print(f"  Draw one and re-run, or provide --floor-plan path.")
        sys.exit(0)

    # Assemble building
    print(f"\n  Floor plan: {floor_plan_path}")
    print(f"  Room scans: {mesh_dir}/")
    print(f"  Assembling building...\n")

    from runners.run_building_assembly import assemble_single_floor
    info = assemble_single_floor(floor_plan_path, mesh_dir, building_dir)

    return floor_plan_path, info


def _find_floor_plan(building_output):
    """Find a floor plan JSON in the building output directory."""
    out = Path(building_output)
    if not out.exists():
        return None
    for pattern in ["floor_plan_0.json", "floor_plan.json"]:
        p = out / pattern
        if p.exists():
            return str(p)
    matches = sorted(out.glob("floor_plan_*.json"))
    return str(matches[0]) if matches else None


def _select_floor_plan():
    """Open a file dialog to select an existing floor plan JSON."""
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        path = filedialog.askopenfilename(
            title="Select floor plan JSON",
            initialdir=str(Path("_building_output").resolve()),
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")],
        )
        root.destroy()
        return path if path else None
    except Exception:
        # Fallback to text prompt
        path = _prompt("Enter path to floor plan JSON")
        return path if path and Path(path).exists() else None


def _launch_floor_plan_editor(building_dir):
    """Launch the floor plan editor GUI and wait for user to save."""
    print(f"\n  Opening floor plan editor...")
    print(f"  Draw your floor perimeter, add interior walls, then label rooms.")
    print(f"  When done, click 'Save' -- default save directory is {building_dir}/")
    print()

    Path(building_dir).mkdir(parents=True, exist_ok=True)

    try:
        import tkinter as tk
        from building_assembly.floor_plan_editor import FloorPlanEditor

        root = tk.Tk()
        root.geometry("1000x750")
        editor = FloorPlanEditor(root, floor_index=0)
        root.mainloop()
    except Exception as e:
        print(f"  Could not open editor: {e}")
        print(f"  Run manually: python building_assembly/floor_plan_editor.py")
        print(f"  Save to {building_dir}/, then re-run this pipeline.")
        return None

    # Look for the floor plan the user just saved
    fp = _find_floor_plan(building_dir)
    if fp:
        print(f"\n  Floor plan saved: {fp}")
    else:
        # Check other common locations
        for d in [Path("."), Path("_building_output"), Path(building_dir)]:
            matches = sorted(d.glob("floor_plan*.json"))
            if matches:
                fp = str(matches[-1])
                print(f"\n  Floor plan found: {fp}")
                break

    return fp


# -- Main --


def main():
    parser = argparse.ArgumentParser(
        description="Full pipeline V1.0.0 -- interactive video to building",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Walks through each step interactively:
  1. Extract frames from video (prompts for uniform %%)
  2. Run SfM + SHARP assembly
  3. Run mesh-from-images (stationary, rectangle regularization)
  4. Draw or load a floor plan, then assemble building

Examples:
  # Each video auto-namespaces outputs by filename
  python runners/run_full_pipeline.py --input _input_vids/living_room.MOV
  python runners/run_full_pipeline.py --input _input_vids/kitchen.MOV
  python runners/run_full_pipeline.py --input _input_vids/bedroom.MOV

  # Outputs land in per-room directories:
  #   _extracted_frames/living_room/
  #   _assembly_outputs/living_room/
  #   _mesh_from_images_output/living_room/room_annotated.ply

  # Then assemble all rooms:
  python runners/run_building_assembly.py \\
      --floor-plan _building_output/floor_plan_0.json \\
      --room-dir _mesh_from_images_output/

  # Or with explicit room name:
  python runners/run_full_pipeline.py --input _input_vids/scan1.MOV --room-name kitchen
""",
    )
    parser.add_argument("--input", "-i", required=True,
                        help="Input video (.MOV/.mp4) or extracted frames directory")
    parser.add_argument("--room-name", type=str, default=None,
                        help="Room name (auto-derived from video filename if not set). "
                             "Used to namespace output directories so multi-room scans stay separated.")
    parser.add_argument("--floor-plan", type=str, default=None,
                        help="Pre-existing floor plan JSON (skips editor)")
    parser.add_argument("--frames-dir", default=None,
                        help="Frames output directory (default: _extracted_frames/<room_name>/)")
    parser.add_argument("--assembly-dir", default=None,
                        help="SfM+SHARP output directory (default: _assembly_outputs/<room_name>/)")
    parser.add_argument("--mesh-dir", default=None,
                        help="Mesh output directory (default: _mesh_from_images_output/<room_name>/)")
    parser.add_argument("--building-dir", default="_building_output",
                        help="Building output directory (default: _building_output)")

    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Input not found: {args.input}")
        sys.exit(1)

    is_video = input_path.is_file() and input_path.suffix.lower() in (
        ".mov", ".mp4", ".avi", ".mkv")
    is_frames_dir = input_path.is_dir()

    # Derive room name -- used to namespace all outputs per room.
    # Auto-derived from video filename, but user can confirm or change it.
    room_name = args.room_name
    if not room_name:
        if is_video:
            default_name = input_path.stem.lower().replace(" ", "_").replace("-", "_")
        elif is_frames_dir:
            default_name = input_path.name
        else:
            default_name = "room"

        # Show existing rooms so the user can see what's already been scanned
        existing_rooms = []
        mesh_root = Path("_mesh_from_images_output")
        if mesh_root.is_dir():
            existing_rooms = sorted(
                d.name for d in mesh_root.iterdir()
                if d.is_dir() and any(d.glob("*.ply")))

        print(f"\n  Room name determines where outputs are saved.")
        print(f"  Use a descriptive name matching your floor plan labels")
        print(f"  (e.g. living_room, kitchen, bedroom).\n")
        if existing_rooms:
            print(f"  Existing room scans: {', '.join(existing_rooms)}\n")

        room_name = _prompt("Room name", default_name)
        room_name = room_name.strip().lower().replace(" ", "_").replace("-", "_")

    # Auto-namespace output directories under the room name
    frames_dir = args.frames_dir or f"_extracted_frames/{room_name}"
    assembly_dir = args.assembly_dir or f"_assembly_outputs/{room_name}"
    mesh_dir = args.mesh_dir or f"_mesh_from_images_output/{room_name}"

    print(f"\n{'=' * 60}")
    print(f"  Full Pipeline V1.0.0")
    print(f"{'=' * 60}")
    print(f"  Input:     {args.input}")
    print(f"  Room name: {room_name}")
    print(f"  Frames:    {frames_dir}/")
    print(f"  Assembly:  {assembly_dir}/")
    print(f"  Mesh:      {mesh_dir}/")
    print(f"  Building:  {args.building_dir}/")
    print(f"{'=' * 60}")

    t_total = time.perf_counter()

    # -- Step 1 --
    if is_video:
        frames_dir = step_extract_frames(str(input_path), frames_dir)
    elif is_frames_dir:
        frames_dir = str(input_path)
        print(f"\n  Input is a frames directory: {frames_dir}")
    else:
        print(f"Input must be a video file or frames directory.")
        sys.exit(1)

    # -- Step 2 --
    step_sfm_sharp(frames_dir, assembly_dir)

    # -- Step 3 --
    room_ply = step_mesh_from_images(frames_dir, assembly_dir, mesh_dir)
    if not room_ply:
        print(f"\n  Cannot proceed without a room scan.")
        sys.exit(1)

    # -- Step 4 --
    floor_plan_path, info = step_floor_plan_and_assembly(
        mesh_dir, args.building_dir, args.floor_plan)

    # -- Done --
    elapsed_total = time.perf_counter() - t_total

    building_ann = Path(args.building_dir) / "building_annotated.ply"
    building_ply = Path(args.building_dir) / "building.ply"
    building_out = building_ann if building_ann.exists() else building_ply

    print(f"\n{'=' * 60}")
    print(f"  PIPELINE COMPLETE  ({elapsed_total:.1f}s)")
    print(f"{'=' * 60}")
    print(f"  Room name:   {room_name}")
    print(f"  Room scan:   {room_ply}")
    print(f"  Floor plan:  {floor_plan_path}")
    if building_out.exists():
        print(f"  Building:    {building_out}")
    print(f"\n  Inspect outputs:")
    print(f"    python utils/ply_inspect.py {mesh_dir}/")
    print(f"    python utils/ply_inspect.py {args.building_dir}/")
    print(f"    python utils/ply_snapshot.py {args.building_dir}/ --view both")
    print(f"{'=' * 60}\n")

    # Log
    from utils.run_logger import log_run
    log_run("full_pipeline", {
        "status": "complete",
        "elapsed_total_s": round(elapsed_total, 1),
        "room_name": room_name,
        "room_ply": room_ply,
        "floor_plan": floor_plan_path,
    }, config={
        "input": args.input,
        "room_name": room_name,
        "frames_dir": frames_dir,
    }, output_dir=args.building_dir,
       result_files=["building_info.json"])


if __name__ == "__main__":
    main()
