# Utilities

Standalone tools for video inspection, model conversion, and room extraction. These are independent of the main reconstruction pipeline and can be run at any point.

## video_info.py -- Video Metadata Inspector

Quick inspection of video files before processing. Shows resolution, FPS, duration, codec, and frame count.

```bash
# Single file
python utils/video_info.py _input_vids/one_360.MOV

# Multiple files
python utils/video_info.py _input_vids/*.MOV
```

**Output:** Prints to terminal (no files created).

---

## convert_ply.py -- PLY to CAD Format Converter

Converts PLY files to formats compatible with CAD tools (Shapr3D, Blender, MeshLab). Auto-detects the PLY type and handles each appropriately:

| Input PLY Type | Detection | Conversion |
|---------------|-----------|------------|
| **Triangle mesh** (room_shell.ply) | Has `element face` in header | Direct export -- no geometry change |
| **Point cloud** (objects_points.ply) | Vertices only, no faces | Convex hull or Poisson reconstruction -> mesh |
| **Gaussian splat** (objects.ply) | Has `scale_0`, `rot_0` fields | Extract high-opacity centers -> convex hull -> mesh |

**Supported output formats:**
- **STL** -- universal mesh, no color. Works in Shapr3D, Blender, all CAD tools.
- **OBJ** -- mesh with materials. Works in Shapr3D, Blender, MeshLab.
- **GLB** -- compact binary glTF. Works in web viewers, Blender.
- **GLTF** -- glTF with separate binary. Works in web viewers.

```bash
# Single file to STL (for Shapr3D)
python utils/convert_ply.py _mesh_from_images_output/room_shell_auto.ply --format stl

# To OBJ
python utils/convert_ply.py _mesh_from_images_output/room_shell_auto.ply --format obj

# Gaussian splat -> extract centers -> hull -> STL
python utils/convert_ply.py _mesh_from_images_output/objects.ply --format stl

# Batch convert all PLYs in a directory
python utils/convert_ply.py _mesh_from_images_output/ --format stl

# Point cloud with Poisson reconstruction (requires Open3D)
python utils/convert_ply.py _mesh_from_images_output/objects_points.ply --format stl --method poisson
```

**Output:** Creates files alongside the input with the new extension (e.g., `room_shell_auto.stl`), or at the path specified by `--output`.

---

## birds_eye.py -- Bird's Eye Polygon Extraction & Room Reconstruction

Extracts 2D floor plan polygons from SHARP splats by projecting Gaussians top-down, then combines them into a room boundary and extrudes to a 3D room shell mesh. This is the path from SHARP depth cones -> architectural room model.

**Three commands:**

### `extract` -- Per-frame polygon extraction

For each SHARP frame: filters to high-opacity foreground Gaussians, transforms to world frame, projects to horizontal plane, computes convex hull. Produces a PNG rendering and JSON data per frame.

```bash
python utils/birds_eye.py extract \
    --sfm-dir _assembly_outputs/sfm/ \
    --sharp-dir _assembly_outputs/sharp/
```

### `combine` -- Room boundary + 3D extrusion

Takes all per-frame polygons, overlays them, computes the combined convex hull (= room floor plan boundary), then extrudes vertically from floor to ceiling to produce a 3D room shell mesh with walls, floor, and ceiling faces.

```bash
python utils/birds_eye.py combine --input _birds_eye_polygons/

# Custom floor/ceiling heights
python utils/birds_eye.py combine --input _birds_eye_polygons/ --floor 0.0 --ceiling 2.8
```

### `full` -- All-in-one (extract + combine)

```bash
python utils/birds_eye.py full \
    --sfm-dir _assembly_outputs/sfm/ \
    --sharp-dir _assembly_outputs/sharp/
```

### Current Default - Bird's eye
```bash
python utils/birds_eye.py full --sfm-dir _assembly_outputs/sfm/ --sharp-dir _assembly_outputs/sharp/ --stationary
```

**Output:** `_birds_eye_polygons/`

```
_birds_eye_polygons/
    frame_0000_polygon.png       -- per-frame bird's eye polygon with camera position
    frame_0001_polygon.png
    ...
    polygons_report.json         -- all polygon vertices, areas, camera positions, vertical ranges
    room_boundary.png            -- combined room boundary with all frame polygons overlaid
    room_boundary.json           -- room floor plan polygon, area, floor/ceiling heights
    room_boundary.ply            -- extruded 3D room shell mesh (floor + ceiling + walls)
    room_boundary.stl            -- same as STL for Shapr3D import
```

**How it works:**

1. Each SHARP cone produces a wedge-shaped polygon when viewed top-down (~30-55 deg angular width)
2. All wedges from a capture session overlay to cover the room
3. The union boundary = the room floor plan
4. Extrude the floor plan vertically using the detected floor-to-ceiling range
5. The result is a clean geometric room shell -- walls as flat quads, floor and ceiling as polygon caps

**Relation to the main pipeline:** The room boundary mesh can be fed back as a Starting Mesh:
```bash
python runners/run_mesh_from_images.py --input _extracted_frames/ \
    --starting-mesh _birds_eye_polygons/room_boundary.ply
```

---

## compass_check.py -- Angular Coverage Summary

Quick text and visual summary of angular coverage from bird's eye polygon data. Shows which directions are covered, where gaps are, and rates reconstruction feasibility.

```bash
# Text summary with ASCII compass
python utils/compass_check.py

# With 360 deg compass diagram PNG
python utils/compass_check.py --diagram

# Custom input directory
python utils/compass_check.py --input _birds_eye_polygons/ --diagram
```

**Output:**
- Per-frame azimuth, elevation, compass direction (N/NE/E/etc.)
- Gaps > 20 deg flagged with frame indices
- ASCII 360 deg coverage bar
- Feasibility rating (GOOD/FAIR/PARTIAL/LIMITED)
- Optional `compass_360.png` -- colored wedge diagram showing all frames on a 360 deg circle

Requires `_birds_eye_polygons/polygons_report.json` from a prior `birds_eye.py` run.

---

## ply_snapshot.py -- 2D Snapshots of PLY Files

Generates bird's eye (top-down) and side view PNG images from PLY mesh and point cloud files. Auto-detects vertical axis, handles both ASCII and binary PLY formats. Outputs go to a `_snapshots/` subdirectory.

```bash
# All PLYs in a directory (both views)
python utils/ply_snapshot.py _mesh_from_images_output/ --view both

# Single file, top-down only
python utils/ply_snapshot.py _mesh_from_images_output/room_design.ply

# Custom output directory
python utils/ply_snapshot.py _mesh_from_images_output/ --output _2d_outputs/snapshots/

# Side view only
python utils/ply_snapshot.py _mesh_from_images_output/room_design.ply --view side
```

**Output:** `_mesh_from_images_output/_snapshots/`
- `room_design.top.png` -- bird's eye view with depth coloring
- `room_design.side.png` -- front elevation view
- Mesh PLYs (<100 vertices) get convex hull outline drawn
- Adaptive point sizing (larger for meshes, smaller for point clouds)

---

## run_logger.py -- Simple Run Result Logger

Saves timestamped JSON logs to `_runner_logs/` for any runner. Used by runners that don't have the full preflight/postflight system.

```python
from utils.run_logger import log_run
log_run("my_runner", {"result": "success", "count": 42}, config={"flag": True})
# -> _runner_logs/my_runner_20260405T143022.json
```

Each log contains: runner name, ISO timestamp, config dict, results dict. Used by `run_mesh_from_images`, `run_building_assembly`, `run_rotation_chain`, `run_2d_analysis`.

View historical logs: `python runners/run_room_legend.py --history`
