"""Configuration for the Mesh-from-Images pipeline."""

from dataclasses import dataclass
from typing import Optional


@dataclass
class MeshFromImagesConfig:
    plane_distance_threshold: float = 0.3   # structural vs object cutoff (world units)
    min_opacity: float = -2.0               # pre-sigmoid opacity floor
    flatten_scale_dampen: float = 0.5       # shrink structural Gaussians along plane normal
    room_margin: float = 0.5                # slack outside outermost planes (world units)
    max_frames: int = 0                     # 0 = all
    min_correspondences: int = 20           # min SfM matches to trust a frame's pose
    min_inside_count: int = 500             # accept frame if at least this many Gaussians inside room
    outside_room_reject: float = 0.99       # hard reject if >99% outside (likely bad pose)
    max_gaussians_per_frame: int = 200_000   # subsample each frame to this many Gaussians (0 = all)
    dedup_voxel_size: float = -1            # -1 = auto
    consensus_fuse: bool = False            # replace dedup with consensus fusion
    normal_threshold: float = 0.5           # normal compatibility for consensus (dot product)
    scale_consensus: bool = False           # refine per-frame scales via inter-splat depth matching
    refine_alignment: bool = False          # run ICP splat alignment after coarse placement
    alignment_overlap: float = 0.5         # overlap threshold for finding pairs (world units)
    alignment_icp_dist: float = 0.3        # max correspondence distance for ICP
    alignment_icp_iters: int = 15          # max ICP iterations per pair
    stationary: Optional[bool] = None       # None=auto-detect, True=force stationary, False=force walking
    simplify_pct: float = 2.0              # polygon simplification (% of perimeter, 0=off)
    boundary_method: str = "grid"          # "grid" (handles concave rooms) or "hull" (convex only)
    regularize: str = "auto"              # "auto" (classify shape), "rectangle" (4 walls), "straight" (any), "none"
    detect_objects: bool = False            # per-frame object detection (produces objects/ subdir)
    # Scale normalization -- writes `scale_to_meters` into room_legend.json so
    # downstream assembly produces rooms at consistent metric scale. See
    # docs/building_assembly/scale_normalization.md.
    no_scale_normalize: bool = False        # skip the scale block entirely
    user_ceiling_height: Optional[float] = None  # user-provided real ceiling height
    ceiling_prior: float = 2.7              # default assumption for real ceiling (m)
    output_dir: str = "_mesh_from_images_output"
