# Mesh-from-Images Pipeline

Bridges PlaneReconstruction (clean room shell) with SHARP assembly (dense Gaussian splats).

## Architecture

```
planes.json + R_manhattan --> room_bounds --> bounding volume
                          --> classifier  --> threshold

Per frame (best-pose-first):
  SHARP .ply --> load --> scale estimate --> transform to world
     +-- classify(xyz, planes) --> structural | object
     +-- flatten(structural) --> project onto nearest plane
     +-- clip(object) --> keep only inside room bounds
     +-- quality_gate --> accept or reject frame
     +-- append to accumulated splat

Post-processing:
  accumulated splat --> voxel dedup --> spatial outlier removal

Output:
  room_shell.ply ------> plane mesh faces (from plane_recon)
  objects.ply ----------> object Gaussian splat
  combined_points.ply --> all Gaussian centers as colored point cloud
  quality_report.json --> per-frame accept/reject + metrics
```

## Modules

| File | Purpose |
|------|---------|
| `config.py` | `MeshFromImagesConfig` dataclass |
| `classifier.py` | Structural vs object classification via plane distance |
| `flattener.py` | Project structural Gaussians onto nearest plane |
| `room_bounds.py` | Compute room volume from planes + Manhattan frame |
| `quality_gate.py` | Per-frame accept/reject with metrics |
| `io_utils.py` | PLY I/O (no trimesh dependency) |
| `pipeline.py` | `MeshFromImages.run()` -- main orchestrator |

## Usage

```bash
python runners/run_mesh_from_images.py \
    --input _extracted_frames/ \
    --sfm-dir _assembly_outputs/sfm/ \
    --sharp-dir _assembly_outputs/sharp/ \
    --planes-json _classical_cv_outputs/plane_recon/planes.json \
    --room-mesh _classical_cv_outputs/plane_recon/plane_recon_mesh.ply
```

## Key Decisions

- **Structural Gaussians** are flattened onto their nearest plane (preserves SHARP color, eliminates wall noise)
- **Frame ordering** is best-pose-first (by SfM correspondence count) with quality gating
- **Threshold** of 0.3 (2x the plane fitting threshold of 0.15) to capture wall surface without sweeping in nearby furniture
- **No trimesh dependency** -- all PLY I/O is hand-written ASCII
