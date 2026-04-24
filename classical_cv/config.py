"""Configuration dataclasses for all classical CV methods."""

from dataclasses import dataclass, field
from typing import Optional, Tuple


@dataclass
class SfMConfig:
    feature_type: str = "sift"           # "sift" or "orb"
    max_features: int = 5000
    ratio_threshold: float = 0.75        # Lowe's ratio test
    min_matches: int = 50
    ransac_threshold: float = 1.0        # pixels
    bundle_adjust: bool = True
    ba_max_iter: int = 100
    output_dir: str = "_classical_cv_outputs/sfm"


@dataclass
class MVSConfig:
    feature_type: str = "sift"
    sgbm_block_size: int = 5
    sgbm_num_disparities: int = 128      # must be multiple of 16
    sgbm_min_disparity: int = 0
    use_wls_filter: bool = True
    wls_lambda: float = 8000.0
    wls_sigma: float = 1.5
    depth_max: float = 50.0
    fusion_voxel_size: float = 0.02
    output_dir: str = "_classical_cv_outputs/mvs"


@dataclass
class VisualHullConfig:
    voxel_resolution: int = 128
    volume_bounds: Tuple[float, float, float, float, float, float] = (-1.0, -1.0, -1.0, 1.0, 1.0, 1.0)
    silhouette_threshold: int = 128
    output_dir: str = "_classical_cv_outputs/visual_hull"


@dataclass
class SpaceCarvingConfig:
    voxel_resolution: int = 128
    volume_bounds: Tuple[float, float, float, float, float, float] = (-1.0, -1.0, -1.0, 1.0, 1.0, 1.0)
    consistency_threshold: float = 25.0  # color std dev threshold
    num_passes: int = 3
    output_dir: str = "_classical_cv_outputs/space_carving"


@dataclass
class ShapeFromShadingConfig:
    num_iterations: int = 200
    light_direction: Optional[Tuple[float, float, float]] = None  # estimated if None
    albedo: float = 1.0
    output_dir: str = "_classical_cv_outputs/sfs"


@dataclass
class PhotometricStereoConfig:
    robust: bool = False                  # RANSAC-based robust estimation
    ransac_iterations: int = 100
    ransac_threshold: float = 10.0
    output_dir: str = "_classical_cv_outputs/photometric"


@dataclass
class PlaneReconConfig:
    # Line detection
    min_line_length_ratio: float = 0.03  # fraction of image diagonal

    # Vanishing points
    vp_ransac_iterations: int = 2000
    vp_inlier_threshold: float = 2.0     # pixels

    # Manhattan frame
    min_vp_images: int = 5                # need VPs from at least this many images

    # Plane fitting
    plane_distance_threshold: float = 0.15
    min_plane_inliers: int = 15
    max_planes: int = 12
    vertical_max_planes: int = 2          # floor + ceiling only (no interior horizontal planes)

    # Meshing
    texture_from_images: bool = True
    room_width: Optional[float] = None     # override axis 0 extent (world units)
    room_depth: Optional[float] = None     # override axis 2 extent (world units)
    room_height: Optional[float] = None    # override vertical axis extent (world units)
    floor_extend: float = 2.5              # grounding plane size as multiplier of box footprint

    output_dir: str = "_classical_cv_outputs/plane_recon"
