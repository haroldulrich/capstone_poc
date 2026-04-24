"""Main Mesh-from-Images pipeline.

Bridges PlaneReconstruction (clean room shell) with SHARP assembly
(dense Gaussian splats) by classifying, flattening, and quality-gating
per-frame Gaussians.
"""

import cv2
import json
import numpy as np
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from room_cube import RoomCube

from .config import MeshFromImagesConfig
from .classifier import classify_gaussians
from .flattener import flatten_structural
from .room_bounds import is_inside_room
from .quality_gate import FrameQuality, evaluate_frame
from .io_utils import save_colored_point_cloud, load_ply_points, save_ply_mesh


@dataclass
class GroundingState:
    """Coordinate system grounding derived from plane reconstruction.

    Captures which Manhattan axis is vertical, the original floor offset
    before normalization, and per-plane role labels (floor/ceiling/wall).
    """
    vertical_axis: Optional[int] = None
    floor_offset_world: Optional[float] = None
    plane_roles: List[Optional[str]] = field(default_factory=list)

    @property
    def is_grounded(self) -> bool:
        return self.vertical_axis is not None

    @property
    def floor_plane_idx(self) -> Optional[int]:
        try:
            return self.plane_roles.index("floor")
        except ValueError:
            return None

    @property
    def ceiling_plane_idx(self) -> Optional[int]:
        try:
            return self.plane_roles.index("ceiling")
        except ValueError:
            return None


class MeshFromImages:
    """Combine plane-reconstructed room shell with SHARP Gaussian splats."""

    def __init__(self, config: MeshFromImagesConfig = None):
        self.config = config or MeshFromImagesConfig()
        self.grounding = GroundingState()
        self.room_cube: Optional[RoomCube] = None

    def run(
        self,
        image_dir: str,
        sfm_cameras_json: str,
        sfm_points_ply: str,
        sharp_dir: str,
        planes_json: Optional[str] = None,
        room_mesh_ply: Optional[str] = None,
        starting_mesh_ply: Optional[str] = None,
    ) -> dict:
        """Run the full mesh-from-images pipeline.

        Room volume priority:
            1. --starting-mesh (user-provided mesh PLY) -- highest priority
            2. --planes-json (plane recon Starting Cube) -- optional override
            3. Auto-generated from SHARP + SfM depth -- default

        Args:
            image_dir: Directory with input images.
            sfm_cameras_json: Path to sfm_cameras.json from SfM.
            sfm_points_ply: Path to sfm_points.ply from SfM.
            sharp_dir: Directory with SHARP outputs (subdirs per image).
            planes_json: Optional path to planes.json from PlaneReconstruction.
            room_mesh_ply: Optional path to plane_recon_mesh.ply.
            starting_mesh_ply: Optional path to a custom Starting Mesh PLY.

        Returns:
            Dict with output paths and summary statistics.
        """
        cfg = self.config
        output_path = Path(cfg.output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        # --- Step 1: Load inputs ---
        print("Step 1: Loading inputs...")
        intrinsics, poses = self._load_sfm_cameras(sfm_cameras_json)
        sfm_points = load_ply_points(sfm_points_ply)
        print(f"  SfM: {len(poses)} poses, {len(sfm_points)} sparse points")

        # Load plane recon if available (optional override)
        planes = []
        R_manhattan = np.eye(3, dtype=np.float64)
        if planes_json and Path(planes_json).exists():
            planes, R_manhattan = self._load_planes(planes_json)
            g = self.grounding
            if g.is_grounded:
                print(f"  Planes: {len(planes)} planes (grounded, vertical_axis={g.vertical_axis}, "
                      f"floor_offset={g.floor_offset_world:.3f})")
            else:
                print(f"  Planes: {len(planes)} planes (no grounding info)")
        else:
            print("  No planes.json -- room volume will be derived from SHARP depth")

        if room_mesh_ply and Path(room_mesh_ply).exists():
            room_verts, room_faces = self._load_room_mesh(room_mesh_ply)
            print(f"  Room mesh: {len(room_verts)} vertices, {len(room_faces)} faces")

        # --- Step 2: Determine room volume ---
        print("Step 2: Room volume...")

        room_volume = None
        use_mesh_mode = False
        bounds_min = np.array([-10, -10, -10], dtype=np.float64)
        bounds_max = np.array([10, 10, 10], dtype=np.float64)

        if starting_mesh_ply:
            # Priority 1: User-provided Starting Mesh
            from room_volume import RoomMesh
            print(f"  Loading Starting Mesh: {starting_mesh_ply}")
            room_volume = RoomMesh.from_ply(starting_mesh_ply)
            print(f"  {room_volume.summary()}")
            use_mesh_mode = True
            bounds_min = room_volume.vertices.min(axis=0)
            bounds_max = room_volume.vertices.max(axis=0)

        elif self.room_cube is not None:
            # Priority 2: Starting Cube from plane recon
            cube = self.room_cube
            print(f"  Starting Cube from plane recon: {cube.summary()}")
            bounds_min = cube.bounds_min
            bounds_max = cube.bounds_max

            # Sanity check -- does the cube actually contain the scene?
            if len(sfm_points) > 0:
                sfm_inside = is_inside_room(sfm_points, R_manhattan, bounds_min, bounds_max)
                if sfm_inside.sum() == 0:
                    print(f"  WARNING: Starting Cube contains 0/{len(sfm_points)} SfM points")
                    print(f"  Will auto-generate room volume from SHARP depth instead")
                    self.room_cube = None  # Force fallback to auto
                else:
                    print(f"  SfM points inside cube: {sfm_inside.sum()}/{len(sfm_points)}")

        # Priority 3: Auto-generate room bounds -- deferred to after scale estimation
        # (Step 4 computes per-frame scales; auto-room needs those to place points correctly)
        need_auto_room = (room_volume is None and self.room_cube is None)
        if need_auto_room:
            print("  Room volume will be auto-generated after scale estimation (Step 4)")

        extent = bounds_max - bounds_min
        print(f"  Room volume extent: {extent[0]:.2f} x {extent[1]:.2f} x {extent[2]:.2f}")

        # --- Step 3: Enumerate SHARP frames ---
        print("Step 3: Enumerating SHARP frames...")
        img_path = Path(image_dir)
        img_files = sorted(
            list(img_path.glob("*.png"))
            + list(img_path.glob("*.jpg"))
            + list(img_path.glob("*.jpeg"))
            + list(img_path.glob("*.heic"))
        )
        print(f"  Found {len(img_files)} input images")

        sharp_path = Path(sharp_dir)

        # --- Step 4: First pass -- scale estimation + sort by quality ---
        print("Step 4: Scale estimation...")
        from classical_cv.assembly import estimate_scale_for_image
        from classical_cv.utils.sharp_io import load_sharp_ply, transform_splat, voxel_deduplicate, concatenate_splats

        frame_data = []  # (img_idx, stem, splat, pose, scale, n_corr)
        n_pose_no_sharp = 0
        n_sharp_no_pose = 0
        sharp_subdirs = set(p.name for p in sharp_path.iterdir() if p.is_dir()) if sharp_path.exists() else set()

        for img_idx, pose in sorted(poses.items()):
            if img_idx >= len(img_files):
                continue

            stem = img_files[img_idx].stem
            splat_dir = sharp_path / stem
            ply_files = list(splat_dir.glob("*.ply")) if splat_dir.exists() else []

            if not ply_files:
                n_pose_no_sharp += 1
                continue

            splat = load_sharp_ply(str(ply_files[0]))
            scale, n_corr = estimate_scale_for_image(
                sfm_points, pose, intrinsics, splat
            )
            frame_data.append((img_idx, stem, splat, pose, scale, n_corr))

        # Count SHARP outputs without SfM poses
        posed_stems = set(img_files[idx].stem for idx in poses.keys() if idx < len(img_files))
        n_sharp_no_pose = len(sharp_subdirs - posed_stems)

        # Warn about mismatches
        if n_pose_no_sharp > 0:
            print(f"  WARNING: {n_pose_no_sharp} SfM poses have no matching SHARP output")
            print(f"    This usually means _assembly_outputs/ is stale.")
            print(f"    Fix: re-run 'python runners/run_sharp_assembly.py --input _extracted_frames/'")
        if n_sharp_no_pose > len(poses):
            print(f"  WARNING: {n_sharp_no_pose} SHARP outputs have no SfM pose (vs {len(poses)} poses)")
            print(f"    SHARP and SfM may be from different frame extractions.")

        if not frame_data:
            print("No SHARP frames matched SfM poses. Check that Steps 1-2 used the same frames.")
            print(f"  SfM poses: {len(poses)} (from {sfm_cameras_json})")
            print(f"  SHARP dirs: {len(sharp_subdirs)} (in {sharp_dir})")
            print(f"  Extracted frames: {len(img_files)} (in {image_dir})")
            print(f"  Matched: 0")
            return {"error": "no frames matched -- stale outputs?"}

        # Sort by correspondence count descending (best-pose-first)
        frame_data.sort(key=lambda x: x[5], reverse=True)
        n_with_corr = sum(1 for d in frame_data if d[5] >= cfg.min_correspondences)
        print(f"  {len(frame_data)} frames with SHARP output")
        print(f"  {n_with_corr}/{len(frame_data)} frames have >= {cfg.min_correspondences} correspondences")
        if frame_data[0][5] > 0:
            print(f"  Best frame: idx={frame_data[0][0]} ({frame_data[0][1]}) "
                  f"with {frame_data[0][5]} correspondences")

        # Scale outlier filtering (same as assembly.py)
        # Use only frames with correspondences for robust median; fall back to all
        corr_scales = np.array([d[4] for d in frame_data if d[5] > 0])
        raw_scales = np.array([d[4] for d in frame_data])
        if len(corr_scales) > 0:
            median_scale = float(np.median(corr_scales))
        else:
            median_scale = float(np.median(raw_scales))
        mad = float(np.median(np.abs(raw_scales - median_scale)))
        print(f"  Scale median={median_scale:.4f}, MAD={mad:.4f}")

        # Cap scales to prevent OOM -- scales >15 are almost certainly wrong
        # (SHARP depth in camera frame is typically 1-10 units, SfM world frame similar)
        MAX_SCALE = 15.0
        capped = 0
        for i, (idx, stem, splat, pose, scale, n_corr) in enumerate(frame_data):
            if scale > MAX_SCALE:
                frame_data[i] = (idx, stem, splat, pose, MAX_SCALE, n_corr)
                capped += 1
            elif scale < 1.0 / MAX_SCALE:
                frame_data[i] = (idx, stem, splat, pose, 1.0 / MAX_SCALE, n_corr)
                capped += 1
        if capped > 0:
            print(f"  Capped {capped}/{len(frame_data)} extreme scales to [{1/MAX_SCALE:.3f}, {MAX_SCALE}]")
            raw_scales = np.array([d[4] for d in frame_data])
            median_scale = float(np.median(raw_scales))
            mad = float(np.median(np.abs(raw_scales - median_scale)))
            print(f"  After capping: median={median_scale:.4f}, MAD={mad:.4f}")

        # If no frames have enough correspondences, disable the correspondence
        # gate and warn -- the poses may still be usable (SfM solved them).
        if n_with_corr == 0:
            print(f"\n  WARNING: No frames reached {cfg.min_correspondences} "
                  f"scale correspondences.")
            print(f"  This usually means SfM points don't project into SHARP images.")
            print(f"  Disabling correspondence gate -- all frames will be evaluated "
                  f"on room containment only.")
            corr_gate_disabled = True
        else:
            corr_gate_disabled = False

        # Auto-room generation deferred to after stationary detection (Step 4a)

        # --- Step 4a: Spatial profiling + capture mode detection ---
        print("\nStep 4a: Spatial profiling...")
        from .spatial_profile import compute_all_profiles, save_profiles

        profile_splats = {d[0]: d[2] for d in frame_data}
        profile_poses = {d[0]: d[3] for d in frame_data}
        profile_scales = {d[0]: d[4] for d in frame_data}
        profile_names = {d[0]: d[1] for d in frame_data}

        spatial_profiles = compute_all_profiles(
            profile_splats, profile_poses, profile_scales, profile_names,
        )
        profiles_path = str(output_path / "spatial_profiles.json")
        save_profiles(spatial_profiles, profiles_path)

        # Log summary
        if spatial_profiles:
            areas = [p.footprint_area for p in spatial_profiles.values()]
            weights = [p.total_weight for p in spatial_profiles.values()]
            fg_fracs = [p.foreground_fraction for p in spatial_profiles.values()]
            print(f"  Mean footprint area: {np.mean(areas):.1f}")
            print(f"  Mean boldness: {np.mean(weights):.0f}")
            print(f"  Mean foreground fraction: {np.mean(fg_fracs):.1%}")

        # Detect capture mode
        from .angular_stitching import detect_capture_mode, angular_stitch
        if cfg.stationary is True:
            # User forced stationary mode
            from .angular_stitching import CaptureMode
            capture_mode = CaptureMode("stationary", 1, 0.0, [0, 0, 0], 1.0)
            print(f"  Capture mode: stationary (forced via --stationary)")
        elif cfg.stationary is False:
            from .angular_stitching import CaptureMode
            capture_mode = CaptureMode("walking", 1, 999.0, [0, 0, 0], 1.0)
            print(f"  Capture mode: walking (forced)")
        else:
            capture_mode = detect_capture_mode(spatial_profiles)
            print(f"  Capture mode: {capture_mode}")

        # For stationary captures: collapse all camera positions to median center
        # SfM invents translations for stationary captures (no baseline), so the
        # positions scatter randomly. The rotations are correct -- only use those.
        is_stationary = capture_mode.mode == "stationary"
        stationary_center = None

        if is_stationary:
            # Compute median camera position
            cam_positions = []
            for idx, stem, splat, pose, scale, n_corr in frame_data:
                cam_pos = (-pose.R.T @ pose.t.reshape(3, 1)).ravel()
                cam_positions.append(cam_pos)
            stationary_center = np.median(cam_positions, axis=0)
            print(f"  Stationary center: [{stationary_center[0]:.2f}, "
                  f"{stationary_center[1]:.2f}, {stationary_center[2]:.2f}]")
            print(f"  Collapsing {len(frame_data)} camera positions to center "
                  f"(keeping rotations for 360 deg stitching)")

        # If stationary capture, run angular stitching for scale correction
        angular_info = None
        if is_stationary:
            splat_dict = {d[0]: d[2] for d in frame_data}
            pose_dict = {d[0]: d[3] for d in frame_data}
            scale_dict = {d[0]: d[4] for d in frame_data}

            angular_info = angular_stitch(splat_dict, pose_dict, scale_dict)

            # Apply corrected scales from angular stitching
            corrected = angular_info["corrected_scales"]
            frame_data = [
                (idx, stem, splat, pose, corrected.get(idx, scale), n_corr)
                for idx, stem, splat, pose, scale, n_corr in frame_data
            ]
            raw_scales = np.array([d[4] for d in frame_data])
            median_scale = float(np.median(raw_scales))
            mad = float(np.median(np.abs(raw_scales - median_scale)))
            print(f"  Angular scales: median={median_scale:.4f}, MAD={mad:.4f}")

        # --- Step 4a.5: Build room volume from wall detection ---
        if need_auto_room and frame_data:
            print(f"\nStep 4a.5: Wall detection -> room volume...")
            from .room_boundary import extrude_boundary_to_3d
            from .wall_detection import build_room_from_walls

            vert_ax = 1
            horiz = [i for i in range(3) if i != vert_ax]

            # Estimate gravity direction from camera up vectors
            cam_ups = []
            for idx, stem, splat, pose, scale, n_corr in frame_data:
                cam_up = -pose.R.T[:, 1]
                cam_ups.append(cam_up)
            cam_ups = np.array(cam_ups)
            gravity_up = cam_ups.mean(axis=0)
            gravity_up = gravity_up / max(np.linalg.norm(gravity_up), 1e-10)
            print(f"  Gravity up: [{gravity_up[0]:+.3f}, {gravity_up[1]:+.3f}, {gravity_up[2]:+.3f}]")

            target_up = np.array([0, 1, 0], dtype=np.float64)
            v = np.cross(gravity_up, target_up)
            c = np.dot(gravity_up, target_up)
            if np.linalg.norm(v) < 1e-6:
                R_gravity = np.eye(3) if c > 0 else np.diag([1, -1, -1]).astype(np.float64)
            else:
                vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
                R_gravity = np.eye(3) + vx + vx @ vx / (1 + c)

            # Camera center in 2D
            if is_stationary and stationary_center is not None:
                cam_2d = stationary_center[horiz]
            else:
                cam_positions = [(-p.R.T @ p.t.reshape(3, 1)).ravel()
                                 for _, _, _, p, _, _ in frame_data]
                cam_2d = np.median(cam_positions, axis=0)[horiz]

            # Run wall detection (depth peaks -> polar map -> walls -> floor plan)
            wall_splats = {d[0]: d[2] for d in frame_data}
            wall_poses = {d[0]: d[3] for d in frame_data}
            wall_scales = {d[0]: d[4] for d in frame_data}

            room_poly_2d, walls, wall_info = build_room_from_walls(
                wall_splats, wall_poses, wall_scales,
                camera_center_2d=cam_2d,
                vertical_axis=vert_ax,
                regularize=cfg.regularize,
            )

            # Get floor/ceiling from all frame vertical ranges
            vertical_vals = []
            for idx, stem, splat, pose, scale, n_corr in frame_data:
                xyz = splat["xyz"].astype(np.float64)
                opacity = splat["opacity"].astype(np.float64)
                sigmoid_op = 1.0 / (1.0 + np.exp(-opacity))
                z = xyz[:, 2]
                mask = (sigmoid_op > 0.5) & (z > 0.1)
                if mask.sum() < 50:
                    continue
                xyz_fg = xyz[mask]
                z_cutoff = np.percentile(xyz_fg[:, 2], 90)
                xyz_fg = xyz_fg[xyz_fg[:, 2] < z_cutoff]
                R_c2w = pose.R.T
                if is_stationary and stationary_center is not None:
                    t_c2w = stationary_center
                else:
                    t_c2w = (-pose.R.T @ pose.t.reshape(3, 1)).ravel()
                xyz_world = (R_c2w @ (xyz_fg * scale).T).T + t_c2w
                xyz_world = (R_gravity @ xyz_world.T).T
                vertical_vals.extend(xyz_world[:, vert_ax].tolist()[:500])

            if vertical_vals:
                floor_h = float(np.percentile(vertical_vals, 5))
                ceiling_h = float(np.percentile(vertical_vals, 95))
            else:
                floor_h, ceiling_h = 0.0, 3.0

            print(f"  Floor: {floor_h:.2f}, Ceiling: {ceiling_h:.2f}")

            # Extrude wall-detected floor plan to 3D room mesh
            if len(room_poly_2d) >= 3:
                room_verts, room_faces_arr = extrude_boundary_to_3d(
                    room_poly_2d, floor_h, ceiling_h, vertical_axis=vert_ax,
                )

                from room_volume import RoomMesh
                room_volume = RoomMesh(
                    vertices=room_verts,
                    faces=room_faces_arr,
                )
                use_mesh_mode = True
                bounds_min = room_verts.min(axis=0)
                bounds_max = room_verts.max(axis=0)
                print(f"  Room volume from wall detection: {room_volume.summary()}")

                # Save room boundary mesh
                boundary_path = str(output_path / "room_boundary.ply")
                _save_mesh_ply_simple(room_verts, room_faces_arr, boundary_path)
                print(f"  Saved room boundary -> {boundary_path}")

                try:
                    import trimesh as _tm
                    _tm.Trimesh(vertices=room_verts, faces=room_faces_arr).export(
                        str(output_path / "room_boundary.stl"))
                    print(f"  Saved room boundary STL -> {output_path / 'room_boundary.stl'}")
                except ImportError:
                    pass

                # Save metadata -- include full wall scoring for evaluation
                boundary_meta = {
                    "room_polygon_2d": room_poly_2d.tolist(),
                    "room_area": float(cv2.contourArea(room_poly_2d.astype(np.float32).reshape(-1, 1, 2))),
                    "floor_height": floor_h,
                    "ceiling_height": ceiling_h,
                    "n_wall_segments": len(room_poly_2d),
                    "stationary": is_stationary,
                    "method": "wall_detection",
                    "wall_detection": wall_info,
                }
                with open(str(output_path / "room_boundary.json"), "w") as f:
                    json.dump(boundary_meta, f, indent=2)
            else:
                print(f"  No valid polygons -- using default bounds [-10, 10]^3")

        # --- Step 4b: Scale consensus (optional, for walking captures or additional refinement) ---
        if cfg.scale_consensus and len(frame_data) > 1:
            print("\nStep 4b: Inter-splat scale consensus...")
            from .scale_consensus import refine_scales_via_consensus

            # Build dicts for consensus module
            splat_dict = {d[0]: d[2] for d in frame_data}  # {idx: splat}
            pose_dict = {d[0]: d[3] for d in frame_data}   # {idx: pose}
            initial_scales = {d[0]: d[4] for d in frame_data}  # {idx: scale}

            consensus_scales = refine_scales_via_consensus(
                splat_dict, pose_dict, intrinsics, initial_scales,
            )

            # Replace scales in frame_data
            frame_data = [
                (idx, stem, splat, pose, consensus_scales.get(idx, scale), n_corr)
                for idx, stem, splat, pose, scale, n_corr in frame_data
            ]

            # Recompute median for outlier filtering
            raw_scales = np.array([d[4] for d in frame_data])
            median_scale = float(np.median(raw_scales))
            mad = float(np.median(np.abs(raw_scales - median_scale)))
            print(f"  Consensus scales: median={median_scale:.4f}, MAD={mad:.4f}")

            # Re-apply scale cap after consensus
            capped = 0
            for i, (idx, stem, splat, pose, scale, n_corr) in enumerate(frame_data):
                if scale > MAX_SCALE:
                    frame_data[i] = (idx, stem, splat, pose, MAX_SCALE, n_corr)
                    capped += 1
                elif scale < 1.0 / MAX_SCALE:
                    frame_data[i] = (idx, stem, splat, pose, 1.0 / MAX_SCALE, n_corr)
                    capped += 1
            if capped > 0:
                print(f"  Re-capped {capped} scales after consensus")

        # Apply max_frames limit
        if cfg.max_frames > 0:
            frame_data = frame_data[:cfg.max_frames]
            print(f"  Limited to {cfg.max_frames} frames")

        # --- Step 5: Incremental frame loop ---
        print(f"\nStep 5: Processing {len(frame_data)} frames (best-pose-first)...")
        all_structural = []
        all_object = []
        all_frame_objects: List[list] = []  # per-frame object detections
        quality_reports: List[dict] = []
        n_accepted = 0
        n_rejected = 0

        for i, (img_idx, stem, splat, pose, scale, n_corr) in enumerate(frame_data):
            # Replace outlier scales with median
            if mad > 1e-8 and abs(scale - median_scale) > 3.0 * mad:
                scale = median_scale

            # Pre-filter: opacity + depth outliers
            n_before = len(splat["xyz"])
            opacity_mask = splat["opacity"] > cfg.min_opacity
            z = splat["xyz"][:, 2]
            z_valid = z[z > 0]
            if len(z_valid) > 100:
                z_med = np.median(z_valid)
                z_mad = np.median(np.abs(z_valid - z_med))
                if z_mad > 1e-6:
                    depth_mask = (z > 0) & (np.abs(z - z_med) < 5.0 * z_mad)
                else:
                    depth_mask = z > 0
            else:
                depth_mask = z > 0

            keep = opacity_mask & depth_mask
            if keep.sum() < n_before:
                splat = {key: val[keep] for key, val in splat.items()}

            # Subsample per frame to cap memory (21 frames x 1.2M = 25M Gaussians -> OOM)
            if cfg.max_gaussians_per_frame > 0 and len(splat["xyz"]) > cfg.max_gaussians_per_frame:
                # Keep highest-opacity Gaussians
                top_k = np.argpartition(splat["opacity"], -cfg.max_gaussians_per_frame)[
                    -cfg.max_gaussians_per_frame:]
                top_k.sort()
                splat = {key: val[top_k] for key, val in splat.items()}

            # Transform to world frame
            R_cam2world = pose.R.T
            if is_stationary and stationary_center is not None:
                # Stationary: use rotation only, collapse position to center
                t_cam2world = stationary_center
            else:
                # Walking: use full SfM pose (rotation + translation)
                t_cam2world = (-pose.R.T @ pose.t.reshape(3, 1)).ravel()
            world_splat = transform_splat(
                splat, R=R_cam2world, t=t_cam2world, scale=scale
            )

            # Classify -- mesh mode uses surface distance, plane mode uses plane equations
            if use_mesh_mode:
                from .classifier import classify_gaussians_mesh
                is_struct, nearest_idx, min_dist = classify_gaussians_mesh(
                    world_splat["xyz"], room_volume, cfg.plane_distance_threshold
                )
            else:
                is_struct, nearest_idx, min_dist = classify_gaussians(
                    world_splat["xyz"], planes, cfg.plane_distance_threshold
                )

            # Quality gate -- if correspondence gate is disabled, pass a
            # large n_correspondences so only room containment is checked.
            effective_corr = n_corr if not corr_gate_disabled else cfg.min_correspondences

            # Containment: mesh mode uses room_volume.is_inside, box mode uses axis-aligned bounds
            if use_mesh_mode:
                inside_mask = room_volume.is_inside(world_splat["xyz"])
                n_inside = int(inside_mask.sum())
                n_total = len(world_splat["xyz"])
                outside_ratio = 1.0 - (n_inside / max(n_total, 1))

                # Manual quality gate for mesh mode
                from .quality_gate import FrameQuality
                accepted = True
                reason = "passed"
                if effective_corr < cfg.min_correspondences:
                    accepted = False
                    reason = f"too few correspondences ({effective_corr} < {cfg.min_correspondences})"
                elif outside_ratio > cfg.outside_room_reject:
                    accepted = False
                    reason = f"too many outside room ({outside_ratio:.1%} > {cfg.outside_room_reject:.0%})"
                elif n_inside < cfg.min_inside_count:
                    accepted = False
                    reason = f"too few inside ({n_inside} < {cfg.min_inside_count})"

                fq = FrameQuality(
                    frame_idx=img_idx,
                    accepted=accepted,
                    reason=reason,
                    n_total=n_total,
                    n_structural=int(is_struct.sum()),
                    n_object=int((~is_struct).sum()),
                    n_inside=n_inside,
                    n_outside=n_total - n_inside,
                )
            else:
                fq = evaluate_frame(
                    xyz=world_splat["xyz"],
                    is_structural=is_struct,
                    R_manhattan=R_manhattan,
                    bounds_min=bounds_min,
                    bounds_max=bounds_max,
                    frame_idx=img_idx,
                    n_correspondences=effective_corr,
                    min_inside_count=cfg.min_inside_count,
                    outside_room_reject=cfg.outside_room_reject,
                    min_correspondences=cfg.min_correspondences,
                )
            quality_reports.append(fq.to_dict())

            status = "ACCEPT" if fq.accepted else "REJECT"
            print(f"  Frame {i+1}/{len(frame_data)} (img {img_idx}, {stem}): "
                  f"{status} -- {fq.n_total:,} Gaussians "
                  f"({fq.n_structural:,} struct, {fq.n_object:,} obj, "
                  f"{fq.n_inside:,} inside) {fq.reason}")

            if not fq.accepted:
                n_rejected += 1
                continue

            n_accepted += 1

            # Flatten structural Gaussians
            if use_mesh_mode:
                from .flattener import flatten_structural_mesh
                world_splat = flatten_structural_mesh(
                    world_splat, is_struct, nearest_idx, room_volume,
                    scale_dampen=cfg.flatten_scale_dampen,
                )
            else:
                world_splat = flatten_structural(
                    world_splat, is_struct, nearest_idx, planes,
                    scale_dampen=cfg.flatten_scale_dampen,
                )

            # Split into structural and object -- containment test
            if use_mesh_mode:
                inside = room_volume.is_inside(world_splat["xyz"])
            else:
                inside = is_inside_room(
                    world_splat["xyz"], R_manhattan, bounds_min, bounds_max
                )

            # Structural: keep all (they're on planes, already "inside")
            struct_mask = is_struct
            if struct_mask.any():
                all_structural.append(
                    {key: val[struct_mask] for key, val in world_splat.items()}
                )

            # Object: keep only those inside room bounds
            obj_mask = ~is_struct & inside
            if obj_mask.any():
                all_object.append(
                    {key: val[obj_mask] for key, val in world_splat.items()}
                )

            # Per-frame object detection (opt-in via config)
            if cfg.detect_objects:
                try:
                    from .per_frame_objects import detect_objects_per_frame
                    # Pass room polygon and height bounds to filter out-of-room noise
                    _room_poly = floor_plan if ('floor_plan' in dir() and len(floor_plan) >= 3) else None
                    _floor_h = floor_h if 'floor_h' in dir() else None
                    _ceil_h = ceiling_h if 'ceiling_h' in dir() else None
                    frame_objs = detect_objects_per_frame(
                        world_splat, is_struct, inside,
                        frame_idx=img_idx,
                        sh_dc=world_splat.get("sh_dc"),
                        room_polygon=_room_poly,
                        floor_height=_floor_h,
                        ceiling_height=_ceil_h,
                    )
                    if frame_objs:
                        all_frame_objects.append(frame_objs)
                except Exception as e:
                    if img_idx == frame_data[0][0]:
                        print(f"    Per-frame object detection: {e}")

        print(f"\n  Accepted {n_accepted}/{n_accepted + n_rejected} frames")

        if n_accepted == 0 and use_mesh_mode and room_volume is not None:
            # Fallback: room volume may be misaligned with transformed Gaussians.
            # Rebuild a bounding-box room volume from actual Gaussian positions
            # and retry the frame processing loop.
            print("\n  0 frames accepted -- room volume may be misaligned.")
            print("  Retrying with auto room volume from Gaussian positions...")

            # Collect all transformed Gaussian positions from frame_data
            all_positions = []
            for _, _, world_splat_for_retry, _, _, _ in frame_data:
                if world_splat_for_retry is not None and "xyz" in world_splat_for_retry:
                    # Sample to keep memory reasonable
                    xyz = world_splat_for_retry["xyz"]
                    if len(xyz) > 10000:
                        idx = np.random.default_rng(42).choice(len(xyz), 10000, replace=False)
                        xyz = xyz[idx]
                    all_positions.append(xyz)

            if all_positions:
                combined = np.concatenate(all_positions)
                # Trim outliers (5th-95th percentile per axis)
                lo = np.percentile(combined, 5, axis=0)
                hi = np.percentile(combined, 95, axis=0)
                margin = (hi - lo) * 0.1
                lo -= margin
                hi += margin

                from room_cube import RoomCube
                from room_volume import room_cube_to_room_mesh
                fallback_cube = RoomCube(
                    bounds_min=lo.astype(np.float64),
                    bounds_max=hi.astype(np.float64),
                    R_manhattan=np.eye(3),
                    vertical_axis=1,
                )
                room_volume = room_cube_to_room_mesh(fallback_cube)
                print(f"  Fallback room volume: {room_volume.summary()}")

                # Retry frame processing
                n_accepted = 0
                n_rejected = 0
                all_structural = []
                all_object = []
                quality_reports = []

                for img_idx, frame_idx, world_splat, pose, n_corr, scale_est in frame_data:
                    frame_name = f"img_{img_idx}"

                    if use_mesh_mode:
                        dists, _ = room_volume.distance_to_surface(world_splat["xyz"])
                        is_struct = dists < cfg.plane_distance_threshold
                    else:
                        is_struct, _, _ = classify_gaussians(
                            world_splat["xyz"], planes, cfg.plane_distance_threshold)

                    inside_mask = room_volume.is_inside(world_splat["xyz"])
                    n_inside = int(inside_mask.sum())
                    n_total = len(world_splat["xyz"])
                    outside_ratio = 1.0 - (n_inside / max(n_total, 1))

                    # Retry skips the correspondence gate -- the retry is only
                    # about room volume alignment, not pose quality.
                    from .quality_gate import FrameQuality
                    accepted = True
                    reason = "passed"
                    if outside_ratio > cfg.outside_room_reject:
                        accepted = False
                        reason = f"too many outside ({outside_ratio:.1%})"
                    elif n_inside < cfg.min_inside_count:
                        accepted = False
                        reason = f"too few inside ({n_inside} < {cfg.min_inside_count})"

                    n_struct = int(is_struct.sum())
                    n_obj = n_total - n_struct
                    inside = inside_mask

                    label = "ACCEPT" if accepted else "REJECT"
                    print(f"  Retry {frame_name}: {label} -- {n_total:,} Gaussians "
                          f"({n_struct} struct, {n_obj} obj, {n_inside} inside) {reason}")

                    quality_reports.append({
                        "image_index": img_idx,
                        "frame_index": frame_idx,
                        "accepted": accepted,
                        "reason": reason,
                        "n_gaussians": n_total,
                        "n_structural": n_struct,
                        "n_inside": n_inside,
                        "retry": True,
                    })

                    if not accepted:
                        n_rejected += 1
                        continue

                    n_accepted += 1

                    struct_mask = is_struct
                    if struct_mask.any():
                        all_structural.append(
                            {key: val[struct_mask] for key, val in world_splat.items()})
                    obj_mask = ~is_struct & inside
                    if obj_mask.any():
                        all_object.append(
                            {key: val[obj_mask] for key, val in world_splat.items()})

                    # Per-frame object detection in retry path
                    if cfg.detect_objects:
                        try:
                            from .per_frame_objects import detect_objects_per_frame
                            _room_poly = floor_plan if ('floor_plan' in dir() and len(floor_plan) >= 3) else None
                            _floor_h = floor_h if 'floor_h' in dir() else None
                            _ceil_h = ceiling_h if 'ceiling_h' in dir() else None
                            frame_objs = detect_objects_per_frame(
                                world_splat, is_struct, inside_mask,
                                frame_idx=img_idx,
                                sh_dc=world_splat.get("sh_dc"),
                                room_polygon=_room_poly,
                                floor_height=_floor_h,
                                ceiling_height=_ceil_h,
                            )
                            if frame_objs:
                                all_frame_objects.append(frame_objs)
                        except Exception:
                            pass

                print(f"\n  Retry accepted {n_accepted}/{n_accepted + n_rejected} frames")

        if n_accepted == 0:
            print("No frames accepted after retry. Check capture quality.")
            return {"error": "no accepted frames", "quality_report": quality_reports}

        # --- Step 5b: ICP splat alignment (optional) ---
        if cfg.refine_alignment and len(all_object) > 1:
            print("\nStep 5b: Refining splat alignment via ICP...")
            from .splat_alignment import refine_splat_alignment, apply_correction

            # Build indexed dict of object splats for alignment
            obj_splats_indexed = {}
            for i, obj_splat in enumerate(all_object):
                if len(obj_splat["xyz"]) > 0:
                    obj_splats_indexed[i] = obj_splat

            corrections = refine_splat_alignment(
                obj_splats_indexed,
                overlap_threshold=cfg.alignment_overlap,
                icp_max_dist=cfg.alignment_icp_dist,
                icp_iterations=cfg.alignment_icp_iters,
            )

            # Apply corrections to both object and structural splats
            for i in range(len(all_object)):
                if i in corrections:
                    R_corr, t_corr, s_corr = corrections[i]
                    if not (np.allclose(R_corr, np.eye(3)) and
                            np.allclose(t_corr, 0) and abs(s_corr - 1.0) < 1e-6):
                        all_object[i] = apply_correction(all_object[i], R_corr, t_corr, s_corr)
                        if i < len(all_structural):
                            all_structural[i] = apply_correction(
                                all_structural[i], R_corr, t_corr, s_corr)

        # --- Step 6: Post-process ---
        print("\nStep 6: Post-processing...")

        # Concatenate
        structural_splat = concatenate_splats(all_structural) if all_structural else None
        object_splat = concatenate_splats(all_object) if all_object else None

        n_struct = len(structural_splat["xyz"]) if structural_splat else 0
        n_obj = len(object_splat["xyz"]) if object_splat else 0
        print(f"  Structural: {n_struct:,} Gaussians")
        print(f"  Object: {n_obj:,} Gaussians")

        # Dedup or consensus fuse
        dedup_voxel = cfg.dedup_voxel_size
        if dedup_voxel < 0:
            room_extent = bounds_max - bounds_min
            median_ext = float(np.median(room_extent[np.isfinite(room_extent)]))
            dedup_voxel = max(median_ext * 0.001, 1e-5)
            print(f"  Auto voxel size: {dedup_voxel:.5f}")

        if cfg.consensus_fuse:
            from classical_cv.utils.sharp_io import consensus_fuse
            print("  Consensus fusion (opacity-weighted averaging + normal compatibility)...")
            if structural_splat and n_struct > 1000:
                structural_splat = consensus_fuse(
                    structural_splat, voxel_size=dedup_voxel,
                    normal_threshold=cfg.normal_threshold,
                )
            if object_splat and n_obj > 1000:
                object_splat = consensus_fuse(
                    object_splat, voxel_size=dedup_voxel,
                    normal_threshold=cfg.normal_threshold,
                )
        else:
            if structural_splat and n_struct > 1000:
                structural_splat = voxel_deduplicate(structural_splat, voxel_size=dedup_voxel)
            if object_splat and n_obj > 1000:
                object_splat = voxel_deduplicate(object_splat, voxel_size=dedup_voxel)

        # Spatial outlier removal on objects
        if object_splat and len(object_splat["xyz"]) > 100:
            xyz = object_splat["xyz"]
            center = np.median(xyz, axis=0)
            dists = np.linalg.norm(xyz - center, axis=1)
            dist_med = np.median(dists)
            dist_mad = np.median(np.abs(dists - dist_med))
            if dist_mad > 1e-6:
                spatial_keep = dists < dist_med + 5.0 * dist_mad
                n_removed = (~spatial_keep).sum()
                if n_removed > 0:
                    object_splat = {k: v[spatial_keep] for k, v in object_splat.items()}
                    print(f"  Object outlier removal: {n_removed:,} Gaussians removed")

        # --- Step 7: Save outputs ---
        print("\nStep 7: Saving outputs...")
        output_paths = {}

        # Room shell -- will be set from room_design after it's built (below)
        import shutil
        room_shell_path = str(output_path / "room_shell.ply")
        output_paths["room_shell"] = room_shell_path
        room_shell_written = False

        # Room design mesh -- clean geometric model from wall detection
        # Uses depth histogram peaks + azimuth -> polar wall map -> floor plan
        # This is independent of structural classification
        if frame_data:
            print("  Generating room design from wall detection...")
            from .wall_detection import build_room_from_walls
            from .room_boundary import extrude_boundary_to_3d

            vert_ax = 1
            horiz_axes = [i for i in range(3) if i != vert_ax]

            # Build wall data from raw splats + poses
            wall_splats = {d[0]: d[2] for d in frame_data}
            wall_poses = {d[0]: d[3] for d in frame_data}
            wall_scales = {d[0]: d[4] for d in frame_data}

            # Camera center in floor plan
            if is_stationary and stationary_center is not None:
                cam_2d = stationary_center[horiz_axes]
            else:
                cam_positions = [(-p.R.T @ p.t.reshape(3, 1)).ravel() for p in wall_poses.values()]
                cam_2d = np.median(cam_positions, axis=0)[horiz_axes]

            floor_plan, walls, wall_info = build_room_from_walls(
                wall_splats, wall_poses, wall_scales,
                camera_center_2d=cam_2d,
                vertical_axis=vert_ax,
                regularize=cfg.regularize,
            )

            # Get floor/ceiling from all accepted Gaussians
            if structural_splat and len(structural_splat["xyz"]) > 0:
                all_v = structural_splat["xyz"][:, vert_ax]
            elif object_splat and len(object_splat["xyz"]) > 0:
                all_v = object_splat["xyz"][:, vert_ax]
            else:
                all_v = np.array([0, 3])

            # Apply gravity alignment if available
            if 'R_gravity' in dir() and len(all_v) > 10:
                if structural_splat and len(structural_splat["xyz"]) > 0:
                    aligned = (R_gravity @ structural_splat["xyz"].astype(np.float64).T).T
                    all_v = aligned[:, vert_ax]

            floor_h = float(np.percentile(all_v, 5))
            ceiling_h = float(np.percentile(all_v, 95))
            print(f"  Floor: {floor_h:.2f}, Ceiling: {ceiling_h:.2f}")

            if len(floor_plan) >= 3:
                design_verts, design_faces = extrude_boundary_to_3d(
                    floor_plan, floor_h, ceiling_h, vertical_axis=vert_ax,
                )

                design_path = str(output_path / "room_design.ply")
                _save_mesh_ply_simple(design_verts, design_faces, design_path)
                output_paths["room_design"] = design_path
                print(f"  Room design: {len(floor_plan)} wall segments, "
                      f"floor={floor_h:.2f}, ceiling={ceiling_h:.2f} -> {design_path}")

                # Room shell = room design (structural Gaussians are more accurate
                # than the grid boundary which may have outlier blocks)
                _save_mesh_ply_simple(design_verts, design_faces, room_shell_path)
                room_shell_written = True
                print(f"  Room shell from structural design -> {room_shell_path}")

                # Also as STL
                try:
                    import trimesh as _tm
                    design_mesh = _tm.Trimesh(vertices=design_verts, faces=design_faces)
                    stl_path = str(output_path / "room_design.stl")
                    design_mesh.export(stl_path)
                    output_paths["room_design_stl"] = stl_path
                    print(f"  Room design STL -> {stl_path}")
                except ImportError:
                    pass

        # Wall feature refinement -- detect bay windows from depth data
        if 'floor_plan' in dir() and len(floor_plan) == 4 and 'walls' in dir() and walls:
            print("  Detecting wall features from depth data...")
            from .wall_features import detect_features_from_depth
            from .room_boundary import extrude_boundary_to_3d

            vert_ax_feat = 1
            horiz_feat = [i for i in range(3) if i != vert_ax_feat]

            # Use camera center for azimuth calculations
            if is_stationary and stationary_center is not None:
                feat_center = stationary_center[horiz_feat]
            else:
                cam_positions = [(-p.R.T @ p.t.reshape(3, 1)).ravel() for _, _, _, p, _, _ in frame_data]
                feat_center = np.median(cam_positions, axis=0)[horiz_feat]

            refined_plan, features = detect_features_from_depth(
                floor_plan, walls, camera_center=feat_center,
            )

            if features:
                for feat in features:
                    print(f"    Wall {feat.wall_index}: {feat.feature_type} "
                          f"(depth={feat.depth_offset:.2f}, width={feat.wall_fraction_start:.0%}-{feat.wall_fraction_end:.0%}, "
                          f"angle={feat.return_angle_deg:.0f} deg, conf={feat.confidence:.2f}, "
                          f"pts={feat.n_supporting_points})")

                if len(refined_plan) > 4:
                    # Feature detected -- save refined design
                    refined_verts, refined_faces = extrude_boundary_to_3d(
                        refined_plan, floor_h, ceiling_h, vertical_axis=vert_ax_feat,
                    )
                    refined_path = str(output_path / "room_design_refined.ply")
                    _save_mesh_ply_simple(refined_verts, refined_faces, refined_path)
                    output_paths["room_design_refined"] = refined_path
                    print(f"  Refined room: {len(refined_plan)} vertices -> {refined_path}")

                    try:
                        import trimesh as _tm
                        _tm.Trimesh(vertices=refined_verts, faces=refined_faces).export(
                            str(output_path / "room_design_refined.stl"))
                        print(f"  Refined STL -> {output_path / 'room_design_refined.stl'}")
                    except ImportError:
                        pass

                    # Use refined for annotations -- annotated_refined includes features
                    floor_plan = refined_plan
                    design_verts = refined_verts
                    design_faces = refined_faces

                    # Save feature data to room_boundary.json
                    feat_data = [{
                        "wall_index": f.wall_index,
                        "type": f.feature_type,
                        "wall_range": [f.wall_fraction_start, f.wall_fraction_end],
                        "depth_offset": f.depth_offset,
                        "return_angle_deg": f.return_angle_deg,
                        "confidence": f.confidence,
                        "n_points": f.n_supporting_points,
                    } for f in features]
                    feat_path = str(output_path / "wall_features.json")
                    import json as _json
                    with open(feat_path, "w") as f:
                        _json.dump({"features": feat_data, "n_features": len(features)}, f, indent=2)
                    print(f"  Wall features -> {feat_path}")
            else:
                print("    No wall features detected -- keeping rectangle")

        # Point cloud wall/corner detection -- cross-validate with depth-based walls
        if object_splat and len(object_splat["xyz"]) > 100:
            print("  Point cloud wall/corner detection...")
            from .wall_from_points import detect_walls_from_points, find_corners, cross_validate_with_depth

            vert_ax_pc = 1
            horiz_pc = [i for i in range(3) if i != vert_ax_pc]

            # Combine structural + object for wall detection
            all_pc = []
            if structural_splat and len(structural_splat["xyz"]) > 0:
                all_pc.append(structural_splat["xyz"])
            all_pc.append(object_splat["xyz"])
            combined_pc = np.concatenate(all_pc, axis=0)
            pc_2d = combined_pc[:, horiz_pc].astype(np.float64)

            # Camera center
            if is_stationary and stationary_center is not None:
                pc_center = stationary_center[horiz_pc]
            else:
                pc_center = np.median(pc_2d, axis=0)

            point_walls = detect_walls_from_points(pc_2d, camera_center=pc_center)
            corners = find_corners(point_walls)

            if point_walls:
                print(f"    {len(point_walls)} walls detected from points:")
                for i, pw in enumerate(point_walls[:6]):
                    print(f"      Wall {i}: az=[{pw.azimuth_range[0]:.0f} deg, {pw.azimuth_range[1]:.0f} deg], "
                          f"depth={pw.depth_median:.1f}+/-{pw.depth_std:.1f}, "
                          f"{pw.n_inliers} inliers, conf={pw.confidence:.2f}")

            if corners:
                print(f"    {len(corners)} corners detected:")
                for c in corners[:4]:
                    print(f"      Corner at [{c.position[0]:.1f}, {c.position[1]:.1f}], "
                          f"angle={c.angle_deg:.0f} deg, conf={c.confidence:.2f}")

            # Cross-validate with depth walls
            if point_walls and 'walls' in dir() and walls:
                xval = cross_validate_with_depth(point_walls, walls)
                matched = sum(1 for x in xval if x["depth_match"])
                print(f"    Cross-validation: {matched}/{len(xval)} point walls match depth walls")

            # Save results
            pc_wall_data = {
                "n_point_walls": len(point_walls),
                "n_corners": len(corners),
                "walls": [{
                    "azimuth_range": list(w.azimuth_range),
                    "depth_median": w.depth_median,
                    "depth_std": w.depth_std,
                    "n_inliers": w.n_inliers,
                    "confidence": w.confidence,
                } for w in point_walls],
                "corners": [{
                    "position": c.position.tolist(),
                    "angle_deg": c.angle_deg,
                    "confidence": c.confidence,
                } for c in corners],
            }
            import json as _json
            with open(str(output_path / "point_cloud_walls.json"), "w") as f:
                _json.dump(pc_wall_data, f, indent=2)
            print(f"    Saved -> {output_path / 'point_cloud_walls.json'}")

        # Annotated room mesh -- add corner markers, scale bar, orientation arrow
        if 'design_verts' in dir() and 'floor_plan' in dir() and len(floor_plan) >= 3:
            print("  Adding room annotations...")
            from .room_annotations import annotate_room_mesh, save_annotated_room_ply

            # Get camera forward direction for orientation arrow
            cam_fwd_2d = None
            if frame_data:
                first_pose = frame_data[0][3]
                fwd_3d = first_pose.R.T[:, 2]
                horiz_ax = [i for i in range(3) if i != 1]  # Y-up
                cam_fwd_2d = fwd_3d[horiz_ax]

            ann_verts, ann_faces, ann_colors, legend = annotate_room_mesh(
                design_verts, design_faces,
                polygon_2d=floor_plan,
                floor_height=floor_h,
                ceiling_height=ceiling_h,
                camera_forward=cam_fwd_2d,
                vertical_axis=1,
            )

            ann_path = str(output_path / "room_annotated.ply")
            save_annotated_room_ply(ann_verts, ann_faces, ann_colors, ann_path)
            output_paths["room_annotated"] = ann_path
            print(f"  Annotated room -> {ann_path}")
            print(f"    {legend['n_corners']} corner markers, scale bar, orientation arrow")

            # Build and save comprehensive room legend
            from .room_legend import build_room_legend, save_room_legend, print_room_summary

            # Collect features if detected
            detected_features = []
            if 'features' in dir() and features:
                detected_features = features

            room_legend = build_room_legend(
                floor_plan=floor_plan,
                floor_height=floor_h,
                ceiling_height=ceiling_h,
                wall_info=wall_info if 'wall_info' in dir() else None,
                quality_report={
                    "n_accepted": n_accepted,
                    "n_rejected": n_rejected,
                    "n_structural_gaussians": len(structural_splat["xyz"]) if structural_splat else 0,
                    "n_object_gaussians": len(object_splat["xyz"]) if object_splat else 0,
                },
                capture_mode="stationary" if is_stationary else "walking",
                features=detected_features,
                config={
                    "regularize": cfg.regularize,
                    "stationary": is_stationary,
                    "outside_reject": cfg.outside_room_reject,
                    "max_gaussians_per_frame": cfg.max_gaussians_per_frame,
                },
            )

            # Also merge annotation legend data (corners, scale bar, arrow)
            room_legend["annotations"] = legend

            # Attach scale normalization block so downstream consumers can
            # apply a consistent metric scale. Config-driven: user ceiling
            # override > prior (2.7 m). See scale_normalization.py.
            from .scale_normalization import add_scale_to_legend
            add_scale_to_legend(
                room_legend,
                user_ceiling=getattr(cfg, "user_ceiling_height", None),
                prior_ceiling=getattr(cfg, "ceiling_prior", 2.7),
                normalize=not getattr(cfg, "no_scale_normalize", False),
            )

            legend_path = save_room_legend(room_legend, str(output_path))
            output_paths["room_legend"] = legend_path
            print_room_summary(room_legend)

            # Generate room design snapshot with legend overlay
            from .room_legend import save_room_design_with_legend
            snapshot_path = str(output_path / "room_design_legend.png")
            save_room_design_with_legend(design_verts, room_legend, snapshot_path)
            output_paths["room_design_legend"] = snapshot_path
            print(f"  Room design snapshot -> {snapshot_path}")

        # Fallback annotated room -- if wall detection failed but we have geometry
        if "room_annotated" not in output_paths:
            fallback_verts = None
            fallback_faces = None
            fallback_polygon = None
            fallback_src = None

            # Try room_design.ply first (exists if floor_plan has >=3 points)
            if 'design_verts' in dir() and len(design_verts) > 0:
                fallback_verts, fallback_faces = design_verts, design_faces
                fallback_src = "room_design"
                if 'floor_plan' in dir():
                    fallback_polygon = floor_plan
            # Try room_boundary.ply
            elif (output_path / "room_boundary.ply").exists():
                from .io_utils import load_ply_vertices
                bv, _ = load_ply_vertices(str(output_path / "room_boundary.ply"))
                if len(bv) > 0:
                    from .room_boundary import extrude_boundary_to_3d
                    horiz = [i for i in range(3) if i != 1]
                    pts_2d = bv[:, horiz]
                    poly = pts_2d[np.unique(np.round(pts_2d, 2), axis=0, return_index=True)[1]]
                    if len(poly) >= 3:
                        f_h = float(bv[:, 1].min())
                        c_h = float(bv[:, 1].max())
                        fallback_verts, fallback_faces = extrude_boundary_to_3d(
                            poly, f_h, c_h, vertical_axis=1)
                        fallback_polygon = poly
                        fallback_src = "room_boundary"
            # Try room_shell.ply
            elif Path(room_shell_path).exists():
                from building_assembly.floor_assembly import load_room_mesh
                sv, sf, _ = load_room_mesh(room_shell_path)
                if len(sv) > 0:
                    fallback_verts, fallback_faces = sv, sf
                    fallback_src = "room_shell"

            if fallback_verts is not None and len(fallback_verts) > 0:
                print(f"  Adding annotations to {fallback_src} (fallback)...")
                from .room_annotations import annotate_room_mesh, save_annotated_room_ply

                cam_fwd_2d = None
                if frame_data:
                    first_pose = frame_data[0][3]
                    fwd_3d = first_pose.R.T[:, 2]
                    horiz_ax = [i for i in range(3) if i != 1]
                    cam_fwd_2d = fwd_3d[horiz_ax]

                fb_floor = float(fallback_verts[:, 1].min())
                fb_ceil = float(fallback_verts[:, 1].max())

                ann_verts, ann_faces, ann_colors, legend = annotate_room_mesh(
                    fallback_verts, fallback_faces,
                    polygon_2d=fallback_polygon,
                    floor_height=fb_floor,
                    ceiling_height=fb_ceil,
                    camera_forward=cam_fwd_2d,
                    vertical_axis=1,
                )

                ann_path = str(output_path / "room_annotated.ply")
                save_annotated_room_ply(ann_verts, ann_faces, ann_colors, ann_path)
                output_paths["room_annotated"] = ann_path
                print(f"  Annotated room (fallback from {fallback_src}) -> {ann_path}")

        # Fallback room shell if room design wasn't built
        if not room_shell_written:
            boundary_ply = output_path / "room_boundary.ply"
            if boundary_ply.exists():
                shutil.copy2(str(boundary_ply), room_shell_path)
                print(f"  Room shell from boundary (fallback) -> {room_shell_path}")
            elif room_volume is not None and hasattr(room_volume, 'vertices'):
                _save_mesh_ply_simple(room_volume.vertices, room_volume.faces, room_shell_path)
                print(f"  Room shell from auto volume (fallback) -> {room_shell_path}")
            elif room_mesh_ply and Path(room_mesh_ply).exists():
                shutil.copy2(room_mesh_ply, room_shell_path)
                print(f"  Room shell from plane recon (fallback) -> {room_shell_path}")

        # Object point cloud
        if object_splat:
            from classical_cv.utils.sharp_io import save_sharp_ply
            obj_splat_path = str(output_path / "objects.ply")
            save_sharp_ply(object_splat, obj_splat_path)
            output_paths["objects_splat"] = obj_splat_path

            # Also save as colored point cloud
            obj_pts = object_splat["xyz"]
            obj_colors = self._sh_to_rgb(object_splat["sh_dc"])
            obj_pc_path = str(output_path / "objects_points.ply")
            save_colored_point_cloud(obj_pc_path, obj_pts, obj_colors)
            output_paths["objects_points"] = obj_pc_path

        # Per-frame object detection -> deduplicated individual objects
        if all_frame_objects:
            try:
                from .per_frame_objects import merge_frame_objects, save_object_plys
                merged_objects = merge_frame_objects(all_frame_objects)
                if merged_objects:
                    obj_out = save_object_plys(
                        all_frame_objects, merged_objects, str(output_path))
                    output_paths["objects_dir"] = obj_out
                    print(f"  Per-frame objects: {len(merged_objects)} detected "
                          f"(from {sum(len(fo) for fo in all_frame_objects)} per-frame clusters)")
                    for obj in merged_objects[:5]:
                        print(f"    {obj.object_id}: {obj.height_class}, "
                              f"{obj.dims[0]:.2f}x{obj.dims[1]:.2f}x{obj.dims[2]:.2f}m, "
                              f"seen in {obj.n_frames_seen} frames")
            except Exception as e:
                print(f"  Per-frame object detection failed: {e}")

        # Combined point cloud (structural + objects)
        combined_parts = []
        combined_colors = []
        if structural_splat:
            combined_parts.append(structural_splat["xyz"])
            combined_colors.append(self._sh_to_rgb(structural_splat["sh_dc"]))
        if object_splat:
            combined_parts.append(object_splat["xyz"])
            combined_colors.append(self._sh_to_rgb(object_splat["sh_dc"]))

        if combined_parts:
            combined_xyz = np.concatenate(combined_parts, axis=0)
            combined_rgb = np.concatenate(combined_colors, axis=0)
            combined_path = str(output_path / "combined_points.ply")
            save_colored_point_cloud(combined_path, combined_xyz, combined_rgb)
            output_paths["combined_points"] = combined_path

        # Quality report
        report = {
            "n_frames_total": len(frame_data),
            "n_accepted": n_accepted,
            "n_rejected": n_rejected,
            "n_structural_gaussians": len(structural_splat["xyz"]) if structural_splat else 0,
            "n_object_gaussians": len(object_splat["xyz"]) if object_splat else 0,
            "dedup_voxel_size": dedup_voxel,
            "config": {
                "plane_distance_threshold": cfg.plane_distance_threshold,
                "min_opacity": cfg.min_opacity,
                "flatten_scale_dampen": cfg.flatten_scale_dampen,
                "room_margin": cfg.room_margin,
                "outside_room_reject": cfg.outside_room_reject,
                "min_correspondences": cfg.min_correspondences,
            },
            "frames": quality_reports,
        }
        report_path = str(output_path / "quality_report.json")
        with open(report_path, "w") as f:
            json.dump(report, f, indent=2)
        output_paths["quality_report"] = report_path

        print(f"\nMesh-from-Images complete:")
        for name, path in output_paths.items():
            print(f"  {name}: {path}")

        return {
            "output_paths": output_paths,
            "n_accepted": n_accepted,
            "n_rejected": n_rejected,
            "n_structural": len(structural_splat["xyz"]) if structural_splat else 0,
            "n_object": len(object_splat["xyz"]) if object_splat else 0,
        }

    @staticmethod
    def _load_sfm_cameras(json_path: str):
        """Load SfM cameras (reuses assembly.py logic)."""
        from classical_cv.assembly import load_sfm_cameras
        return load_sfm_cameras(json_path)

    def _load_planes(self, planes_json: str):
        """Load planes.json, populate self.grounding and self.room_cube."""
        with open(planes_json) as f:
            data = json.load(f)

        R_manhattan = np.array(data["manhattan_frame"], dtype=np.float64)
        planes = []
        roles = []
        for p in data["planes"]:
            planes.append({
                "normal": np.array(p["normal"], dtype=np.float64),
                "offset": float(p["offset"]),
                "manhattan_axis": int(p["manhattan_axis"]),
            })
            roles.append(p.get("role"))

        self.grounding = GroundingState(
            vertical_axis=data.get("vertical_axis"),
            floor_offset_world=data.get("floor_offset_world"),
            plane_roles=roles,
        )

        # Load starting cube if present
        if data.get("room_cube") is not None:
            self.room_cube = RoomCube.from_dict(data["room_cube"])
        else:
            self.room_cube = None

        return planes, R_manhattan

    @staticmethod
    def _load_room_mesh(mesh_ply: str):
        """Load room mesh vertices and faces from PLY."""
        verts = []
        faces = []
        with open(mesh_ply, "r") as f:
            n_verts = 0
            n_faces = 0
            in_header = True
            for line in f:
                line = line.strip()
                if in_header:
                    if line.startswith("element vertex"):
                        n_verts = int(line.split()[-1])
                    elif line.startswith("element face"):
                        n_faces = int(line.split()[-1])
                    elif line == "end_header":
                        in_header = False
                        continue
                    continue
                # Data section
                if n_verts > 0:
                    parts = line.split()
                    verts.append([float(parts[0]), float(parts[1]), float(parts[2])])
                    n_verts -= 1
                elif n_faces > 0:
                    parts = line.split()
                    # format: count idx0 idx1 idx2
                    faces.append([int(parts[1]), int(parts[2]), int(parts[3])])
                    n_faces -= 1

        return np.array(verts, dtype=np.float64), np.array(faces, dtype=np.int32)

    @staticmethod
    def _sh_to_rgb(sh_dc: np.ndarray) -> np.ndarray:
        """Convert SH DC coefficients to uint8 RGB."""
        colors_float = sh_dc * 0.2824 + 0.5  # SH DC to [0,1] approx
        return np.clip(colors_float * 255, 0, 255).astype(np.uint8)


def _save_mesh_ply_simple(vertices: np.ndarray, faces: np.ndarray, path: str):
    """Write a simple triangle mesh PLY (ASCII). No trimesh needed."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {len(vertices)}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write(f"element face {len(faces)}\n")
        f.write("property list uchar int vertex_indices\n")
        f.write("end_header\n")
        for v in vertices:
            f.write(f"{v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        for face in faces:
            f.write(f"3 {face[0]} {face[1]} {face[2]}\n")
