# 3D Architectural Reconstruction from Photos

A capstone project for reconstructing 3D models of rooms and buildings
from photographs, running locally on macOS Apple Silicon.

This migration contains only the **default pipeline**: video -> frames ->
SfM + SHARP -> Mesh-from-Images -> Layout Editor -> Building Assembly.
Experimental approaches (COLMAP+OpenSplat, RealityKit, Shap-E, LiDAR,
360 camera, the six Classical-CV algorithms) and the ARKit iPhone
capture app are not included.

---

## Quick Full Pipeline

### Single Room (interactive)

```bash
python runners/run_full_pipeline.py --input _input_vids/living_room.MOV
```

Walks through each step with prompts -- room name, frame extraction %,
floor plan drawing. Outputs are auto-namespaced by room name.

### Multi-Room (batch)

Capture each room as a separate stationary rotation video. Name files
after rooms (or use `--room-name`):

```bash
cd ~/Desktop/capstone/capstone

# Step 1: Batch extract frames from all videos -> per-room subdirs
python runners/run_video_analyzer.py --input _input_vids/ --uniform 5
#   -> _extracted_frames/living_room/  (from living_room.MOV)
#   -> _extracted_frames/kitchen/      (from kitchen.MOV)
#   -> _extracted_frames/bedroom/      (from bedroom.MOV)

# Step 2: Batch SfM + SHARP on all room subdirs (requires conda activate sharp3d)
python runners/run_sharp_assembly.py --input _extracted_frames/ --batch
#   -> _assembly_outputs/living_room/sfm/ + sharp/
#   -> _assembly_outputs/kitchen/sfm/ + sharp/
#   -> _assembly_outputs/bedroom/sfm/ + sharp/

# Step 3: Batch mesh from images -> room designs + object detection
python runners/run_mesh_from_images.py --input _extracted_frames/ --batch --detect-objects
#   -> _mesh_from_images_output/living_room/room_annotated.ply
#   -> _mesh_from_images_output/living_room/room_legend.json
#   -> _mesh_from_images_output/living_room/objects/        <- detected objects
#   ->     detected_objects.json + obj_0.ply, obj_1.ply, ...
#   (same for kitchen/, bedroom/)

# Step 4: Room layout editor -- arrange room designs visually (bottom-up)
python building_assembly/room_layout_editor.py
#   Imports room polygons from room_legend.json files
#   Drag rooms to position, R to rotate, S for edge select/resize
#   Edges snap when rooms are placed adjacent
#   More v -> Add Opening  Door / Window / Inset / Cutout -- place on any wall
#   Right-click an opening to edit its width/height/sill or delete
#   Save Layout -> _building_output/room_layout.json

# Step 5: Assemble layout into 3D building mesh
python runners/run_building_assembly.py --layout _building_output/room_layout.json
#   -> _building_output/building_final.ply   (clean, photo-colored walls)
#   -> _building_output/building.ply         (with object bounding boxes + room markers)
#   -> _building_output/building_annotated.ply (with compass, scale bar, corner pyramids)

# Step 5 options -- exterior perimeter wall (wraps the whole building)
python runners/run_building_assembly.py --layout _building_output/room_layout.json \
    --exterior-wall-thickness 0.4 \
    --exterior-wall-merge-distance 1.0
# Flags: --exterior-wall-thickness METERS (default 0.4064 = 16"),
#        --exterior-wall-merge-distance METERS (default 0.5 -- closes inter-room gaps),
#        --exterior-wall-color R,G,B[,A] (default 180,180,180),
#        --no-exterior-wall (disable), --no-exterior-wall-cap (open top)
```

### Manual Single Room (step by step)

```bash
# Step 1: Video -> Frames (stationary rotation capture)
python runners/run_video_analyzer.py --input _input_vids/room.MOV --uniform 5 \
    --output _extracted_frames/room/

# Step 2: SfM + SHARP (requires conda activate sharp3d)
python runners/run_sharp_assembly.py --input _extracted_frames/room/ \
    --output _assembly_outputs/room/

# Step 3: Mesh from Images + object detection
python runners/run_mesh_from_images.py --input _extracted_frames/room/ \
    --sfm-dir _assembly_outputs/room/sfm/ \
    --sharp-dir _assembly_outputs/room/sharp/ \
    --output _mesh_from_images_output/room/ \
    --stationary --outside-reject 1.0 --regularize rectangle \
    --detect-objects

# Step 4: Layout editor (single room)
python building_assembly/room_layout_editor.py

# Step 5: Assemble
python runners/run_building_assembly.py --layout _building_output/room_layout.json
```

### Output

**Per-room (mesh from images):**
- `_mesh_from_images_output/<room>/room_annotated.ply` -- room design with corner markers, compass, scale bar
- `_mesh_from_images_output/<room>/room_design.ply` -- clean structural room mesh (walls, floor, ceiling)
- `_mesh_from_images_output/<room>/room_legend.json` -- room polygon, wall lengths, dimensions, floor area
- `_mesh_from_images_output/<room>/objects/` -- detected objects (with `--detect-objects`)
  - `detected_objects.json` -- object metadata: centroid, bbox, color, height class, frames seen
  - `obj_0.ply`, `obj_1.ply`, ... -- individual object point clouds from best frame

**Building assembly:**
- `_building_output/room_layout.json` -- user-arranged room positions from layout editor
- `_building_output/building_final.ply` -- clean rooms with photo-colored walls, no annotations. Optionally wrapped with an exterior perimeter wall (default 16" / 0.4 m thick, configurable via `--exterior-wall-thickness`)
- `_building_output/building.ply` -- rooms + filtered object bounding boxes + annotation markers
- `_building_output/building_annotated.ply` -- + compass, scale bar, per-room corner pyramids

### Inspect & Compare

```bash
# Room scans
python utils/ply_inspect.py _mesh_from_images_output/*/room_annotated.ply

# Detected objects per room
python runners/run_object_detection.py --all                               # batch detect (standalone)
python utils/ply_inspect.py _mesh_from_images_output/*/objects/obj_*.ply   # inspect individual objects
python utils/ply_snapshot.py _mesh_from_images_output/img_0620/objects/ --view both

# Building outputs
python utils/ply_inspect.py _building_output/building_final.ply            # clean output
python utils/ply_inspect.py _building_output/building.ply                  # with objects
python utils/ply_snapshot.py _building_output/ --view both                 # 2D snapshots

# Run history and regression tracking
python utils/run_logger.py --history
python utils/run_logger.py --compare LOG_A.json LOG_B.json
```

---

## Individual Steps

All commands assume you're in the project root:

```bash
cd ~/Desktop/capstone/capstone
```

Input photos go in `_input_imgs/`. All output directories are prefixed
with `_` and gitignored.

### SHARP -- Single-Image to 3D Gaussian Splat

Produces one `.ply` Gaussian splat per image (~1.2M Gaussians, <30s on MPS).

```bash
# Single image
python runners/run_sharp.py --image _input_imgs/IMG_0578.png

# All PNGs in input directory
for img in _input_imgs/*.png; do
  python runners/run_sharp.py --image "$img"
done
```

Output: `_sharp_outputs/<image_stem>/output.ply`

View with [antimatter15 splat viewer](https://antimatter15.com/splat/),
[SuperSplat](https://superspl.at/), Blender, or MeshLab.

**Limitation:** Each splat captures only the visible half of the scene
from one viewpoint. See SHARP + SfM Assembly below for combining
multiple views.

### SHARP + SfM Assembly -- Multi-View Splat Merging

Uses in-house Structure-from-Motion to recover camera poses, then
transforms each per-image SHARP splat into a shared world frame.

```bash
# Full pipeline (runs SfM + SHARP + assembly)
python runners/run_sharp_assembly.py --input _input_imgs/

# Reuse existing SfM and SHARP outputs
python runners/run_sharp_assembly.py --input _input_imgs/ --skip-sfm --skip-sharp

# Custom dedup voxel size
python runners/run_sharp_assembly.py --input _input_imgs/ --voxel-size 0.005
```

Output: `_assembly_outputs/assembled.ply`

**Options:**

| Flag | Default | Description |
|------|---------|-------------|
| `--input` | (required) | Directory with input images |
| `--output` | `_assembly_outputs/` | Output directory |
| `--sfm-json` | `<output>/sfm/sfm_cameras.json` | Path to camera poses JSON |
| `--sfm-points` | `<output>/sfm/sfm_points.ply` | Path to SfM sparse point cloud |
| `--sharp-dir` | `<output>/sharp/` | Directory with SHARP per-image outputs |
| `--skip-sfm` | off | Skip SfM step (auto-set when `--sfm-json` provided) |
| `--skip-sharp` | off | Skip SHARP step, use existing outputs |
| `--voxel-size` | auto | Dedup voxel size (-1 = auto, 0.5% of scene extent) |
| `--skip-dedup` | off | Skip deduplication |

Pipeline: SfM camera poses -> per-image scale estimation -> splat
transform to world frame -> concatenate -> voxel deduplication. See
`docs/sharp_assembly/` for design notes and capture guidelines.

**Capture tips:** SfM requires translational movement between shots
(walking), not just rotation from a fixed spot. Stationary captures
should use `--stationary` with Mesh from Images (below), which bypasses
SfM entirely for rotation-only inputs.

### Mesh from Images -- Room Reconstruction

Reconstructs room structure from SHARP Gaussian splats. Wall detection
from depth histogram peaks produces clean geometric room designs (4-wall
rectangle with right angles, or complex shapes with `--regularize
straight`). Annotated output includes colored corner markers, orientation
arrow, and scale bar. Auto-detects capture mode (stationary/walking).
Exports PLY/STL for CAD tools.

**Capture modes (auto-detected):**
- **Stationary** -- camera rotates in place, producing ~30 deg depth
  cones. Assembly uses angular stitching (panorama-like) with scale
  propagation through overlap regions.
- **Walking** -- camera moves through the scene. Assembly uses spatial
  merging with SfM-based scale estimation.

**Default 3 Steps:**

```bash
# Step 1: Extract frames from video (at 5% intervals -> ~20 frames per video)
python runners/run_video_analyzer.py --input _input_vids/VIDEO.MOV --uniform 5

# Step 2: SfM + SHARP (must run on same frames -- produces matched poses + splats)
python runners/run_sharp_assembly.py --input _extracted_frames/

# Step 3: Mesh from Images
#   Stationary perspective captures (camera rotates in place):
python runners/run_mesh_from_images.py --input _extracted_frames/ \
    --stationary --outside-reject 1.0 --regularize rectangle
#   Walking captures (moving through the scene):
python runners/run_mesh_from_images.py --input _extracted_frames/ --outside-reject 1.0
```

**Important:** Steps 1-2 must use the same extracted frames. If you
re-extract frames (Step 1), you must re-run Step 2. Stale
`_assembly_outputs/` from a previous extraction will silently produce
bad results because frame names won't match.

**`--outside-reject 1.0`** is recommended because SHARP produces ~90%
background Gaussians -- the default 99% threshold rejects frames that
have valid room content.

**Best tested configuration** (clean 4-wall rectangle):
```bash
python runners/run_mesh_from_images.py --input _extracted_frames/ \
    --stationary --outside-reject 1.0 --regularize rectangle
```

**Post-processing -- Bird's eye analysis + STL export:**

```bash
# Bird's eye polygon extraction + room boundary + 3D extrusion
python utils/birds_eye.py full \
    --sfm-dir _assembly_outputs/sfm/ \
    --sharp-dir _assembly_outputs/sharp/ \
    --stationary

# Compass check -- angular coverage summary + diagram
python utils/compass_check.py --diagram

# Convert outputs to STL for CAD tools (Shapr3D)
python utils/convert_ply.py _mesh_from_images_output/ --format stl
```

Output: `_birds_eye_polygons/` -- per-frame polygon PNGs with compass
indicators, room boundary mesh (PLY/STL), angular coverage diagram. See
`utils/_UTILS.md` for details.

**Key Step-3 options:**

| Flag | Default | Description |
|------|---------|-------------|
| `--max-gaussians` | 200000 | Max Gaussians per frame -- prevents OOM on 16GB machines |
| `--plane-threshold` | 0.3 | Distance to surface to be classified structural (world units) |
| `--max-frames` | 0 (all) | Limit number of frames processed |
| `--outside-reject` | 0.99 | Hard reject if this fraction outside |
| `--scale-consensus` | off | Refine per-frame scales via inter-splat depth matching |
| `--consensus-fuse` | off | Replace voxel dedup with consensus fusion |
| `--refine-alignment` | off | Run pairwise ICP after coarse placement |
| `--stationary` | auto | Force stationary capture mode |
| `--simplify` | 2 | Room boundary simplification (% of perimeter) |
| `--regularize` | rectangle | `rectangle` / `straight` / `none` |
| `--detect-objects` | off | Per-frame object detection -> `objects/` subdir |
| `--batch` | off | Process all room subdirs in `--input` |
| `--force` | off | Re-run rooms that already have outputs |

### Video Frame Analyzer -- Intelligent Frame Selection

Analyzes an MP4 and selects the best frames for SfM reconstruction.
Scores every frame on sharpness, feature density, baseline from the
last selected frame, feature overlap, and epipolar geometry quality.
Rejects blurry frames and pure-rotation segments automatically.

```bash
# Analyze video and export best frames
python runners/run_video_analyzer.py --input room_walk.mp4

# Report only (see scores without exporting)
python runners/run_video_analyzer.py --input room_walk.mp4 --report-only

# Custom selection thresholds
python runners/run_video_analyzer.py --input room_walk.mp4 \
    --min-baseline 50 --max-baseline 200 --min-overlap 0.4
```

Output: `_extracted_frames/` -- selected frames as PNGs, plus optional
`frame_scores.json`. The analyzer lives in
`sharp_assembly/video_analyzer.py`; the runner is a thin CLI wrapper.

**Tip:** Use `video_info` to quickly inspect a video before processing:

```bash
python utils/video_info.py _input_vids/my_video.MOV
python utils/video_info.py _input_vids/*.MOV
```

---

## Testing

```bash
# Default -- fast unit tests (~3s)
pytest

# Single file
pytest tests/building_assembly/test_openings.py -v
```

Covers mesh-from-images, building assembly, layout editor data model,
wall openings, exterior wall, unified wall mesh, scale normalization,
object approximation, and SHARP assembly utilities.

---

## Project Structure

```
room_cube.py                # RoomCube dataclass -- Starting Cube (axis-aligned box)
room_volume.py              # RoomVolume protocol + RoomMesh (arbitrary closed mesh)
runners/
  preflight.py              # Env health check before heavy runs
  system_health.py          # Runtime monitoring (memory, thermal, MPS)
  run_sharp.py              # SHARP single-image -> Gaussian splat
  run_sharp_assembly.py     # SHARP + SfM multi-view assembly
  run_video_analyzer.py     # Video frame analysis + selection for SfM
  run_mesh_from_images.py   # Mesh-from-Images pipeline
  run_object_detection.py   # Standalone object detection + primitive approximation
  run_room_legend.py        # View, compare, and track room reconstruction results
  run_building_assembly.py  # Assemble room designs into 3D building
  run_full_pipeline.py      # End-to-end: video -> frames -> SfM+SHARP -> mesh -> building
mesh_from_images/           # Room reconstruction pipeline
  pipeline.py               # MeshFromImages.run() orchestrator
  wall_detection.py         # Depth peaks -> polar wall map -> floor plan
  scale_normalization.py    # Ceiling-height prior for metric scale
  mesh_to_objects.py        # Primitive approximation of detected objects
  angular_stitching.py      # Stationary capture assembly
  spatial_profile.py        # Per-frame spatial profiling
  ...
building_assembly/          # Multi-floor building assembly
  room_layout.py            # RoomShape, RoomLayout data model, Opening dataclass
  room_layout_editor.py     # Tkinter GUI: drag/rotate/snap rooms, openings, sketch mode
  floor_assembly.py         # Color-preserving PLY I/O, room fitting, edge smoothing
  unified_walls.py          # Unified 2D wall polygon -> multi-band extrusion + opening cut
  exterior_wall.py          # Exterior perimeter wall with opening cuts
  arkit_import.py           # ARKit JSON ingestion (sfm_cameras.json)
classical_cv/               # Utility library (PLY I/O, SfM helpers, plane fitting)
  utils/sharp_io.py         # Gaussian splat PLY I/O, transforms, voxel dedup
  utils/camera.py           # CameraIntrinsics, CameraPose dataclasses
  sfm.py                    # Structure from Motion
  assembly.py               # SHARP + SfM assembly helpers
sharp_assembly/             # SHARP assembly pipeline library
  video_analyzer.py         # Score + select optimal video frames for SfM
utils/                      # Standalone tools (see utils/_UTILS.md for details)
  run_logger.py             # Unified run logging + history + comparison
  ply_inspect.py            # PLY analysis -- geometry stats, colors, annotations
  ply_snapshot.py           # Generate 2D bird's eye / side view PNGs
  video_info.py             # Quick video metadata inspector
  convert_ply.py            # PLY -> STL/OBJ/GLB converter
  birds_eye.py              # Bird's eye polygon extraction + room extrusion
  compass_check.py          # Angular coverage summary + compass diagram
  make_universal_ascii.py   # ASCII sanitizer (PyInstaller prep)
  make_universal_ascii_v2.py # Same, extended: .md aware, binary-skip, non-interactive
tests/
  conftest.py               # Session fixtures
  mesh_from_images/         # Wall detection, polygon extraction, scale, objects, stitching
  building_assembly/        # Layout, walls, openings, sketch, ARKit import
  sharp_assembly/           # Video analyzer, coverage analysis
  utils/                    # Run logger, PLY inspection
docs/
  PROJECT_PLANNING.md       # Requirements, design, DB, plan, testing, deployment
  _PROJECT_HANDOFF.md       # Rolling engineering state / context-restore
  _PROJECT_OUTLINE.md       # Outline of the work
  building_assembly/        # Per-feature plans (openings, exterior wall, scale, objects)
  sharp_assembly/           # Capture guidelines, SfM strategies, test results
  sharp_prepro/             # Spatial profiling, angular stitching, room from depth
  sharp_prepro_spatial/     # Spatial-profile deep dives

# Runtime artifact directories (not in this migration; created on first run)
_input_imgs/                # Input photos
_input_vids/                # Input videos
_extracted_frames/          # Video -> frames output
_sharp_outputs/             # SHARP Gaussian splat results
_assembly_outputs/          # SHARP + SfM assembly results
_mesh_from_images_output/   # Mesh-from-Images pipeline results
_building_output/           # Building assembly results
_runner_logs/               # Timestamped run results (JSON)
```

### Run Logging & Result Tracking

Every runner logs to `_runner_logs/` via unified `log_run()`. Each log
captures config, results, PLY output inspection (vertex count, colors,
annotation features), inlined JSON result files, and optional system
health.

```bash
# View run history across all runners
python utils/run_logger.py --history

# Filter by runner
python utils/run_logger.py --history --runner mesh_from_images

# Compare two runs (detects regressions: color loss, vertex changes, lost features)
python utils/run_logger.py --compare _runner_logs/LOG_A.json _runner_logs/LOG_B.json

# Inspect PLY files directly
python utils/ply_inspect.py _mesh_from_images_output/room_annotated.ply

# View room legend
python runners/run_room_legend.py --history
```

---

## Setup

### SHARP (primary depth model)

SHARP requires its own conda env (Python 3.13 + PyTorch 2.8):

```bash
chmod +x setup_sharp.sh
./setup_sharp.sh
```

### Main env

```bash
chmod +x setup_mac.sh
./setup_mac.sh
conda activate recon3d
```

---

## Platform

macOS Apple Silicon (M2+, 16 GB). MPS (Metal Performance Shaders) for
GPU acceleration. No cross-platform or CUDA support planned.

## Dependencies

- Python 3.10 (main env), Python 3.13 (SHARP env)
- PyTorch with MPS support
- Apple SHARP (`pip install git+https://github.com/apple/ml-sharp.git`)
- NumPy, SciPy, OpenCV, trimesh, Open3D, plyfile, matplotlib
- shapely + mapbox-earcut (2D polygon ops + triangulation for walls and openings)

## Known Issues

### Kernel Panic on Apple Silicon

Heavy MPS workloads can starve the macOS watchdog timer and cause
kernel panics. Mitigations:
- `runners/preflight.py` and `runners/system_health.py` run pre-flight
  and runtime checks (memory pressure, swap, thermal).
- Close Safari, VS Code, and cloud sync apps before running
  GPU-intensive tasks.
- 16 GB unified memory is tight -- swap warnings are common during
  SHARP inference.

## Output Formats

- **PLY (Gaussian Splat)** -- SHARP output. ~1.2M Gaussians per image
  with position, scale, rotation, spherical harmonics color, opacity.
- **PLY (mesh)** -- building/room outputs. Colored triangle mesh.
- **PLY (point cloud)** -- debug outputs, colored.
- **STL** -- CAD-friendly triangle mesh (`utils/convert_ply.py`).
- **JSON** -- room legends, layouts, run logs, diagnostic reports.
