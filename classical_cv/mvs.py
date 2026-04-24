"""Multi-View Stereo -- rectified SGBM disparity + depth fusion."""

import cv2
import json
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .config import MVSConfig
from .utils.image_io import load_image, to_grayscale
from .utils.camera import CameraIntrinsics, CameraPose
from .utils.mesh_export import save_mesh, save_point_cloud, point_cloud_to_mesh
from .utils.visualization import plot_depth_map
from .result import ReconstructionResult


class MultiViewStereo:
    """Dense reconstruction via rectified stereo matching and depth fusion."""

    def __init__(self, config: MVSConfig = None):
        self.config = config or MVSConfig()

    def _rectify_pair(self, img1: np.ndarray, img2: np.ndarray,
                      pose1: CameraPose, pose2: CameraPose,
                      K: np.ndarray) -> Tuple:
        """Compute stereo rectification for an arbitrary image pair.

        Uses the known camera poses to compute the relative pose, then
        cv2.stereoRectify to produce rectification transforms that make
        epipolar lines horizontal.

        Returns:
            (img1_rect, img2_rect, Q, R1, R2, P1, P2, valid_roi1, valid_roi2, baseline)
            or None if rectification fails.
        """
        h, w = img1.shape[:2]

        # Relative pose: camera 2 in camera 1's frame
        # pose is world-to-camera: P_cam = R @ P_world + t
        # Relative: R_rel = R2 @ R1^T, t_rel = t2 - R_rel @ t1
        R_rel = pose2.R @ pose1.R.T
        t_rel = pose2.t.reshape(3, 1) - R_rel @ pose1.t.reshape(3, 1)

        baseline = np.linalg.norm(t_rel)
        if baseline < 1e-8:
            return None

        # Distortion coefficients (assume none)
        dist = np.zeros(5)

        try:
            R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(
                K, dist, K, dist,
                (w, h), R_rel, t_rel,
                alpha=0,  # crop to valid pixels only
                flags=cv2.CALIB_ZERO_DISPARITY,
            )
        except cv2.error:
            return None

        # Compute rectification maps
        map1x, map1y = cv2.initUndistortRectifyMap(K, dist, R1, P1, (w, h), cv2.CV_32FC1)
        map2x, map2y = cv2.initUndistortRectifyMap(K, dist, R2, P2, (w, h), cv2.CV_32FC1)

        img1_rect = cv2.remap(img1, map1x, map1y, cv2.INTER_LINEAR)
        img2_rect = cv2.remap(img2, map2x, map2y, cv2.INTER_LINEAR)

        return img1_rect, img2_rect, Q, R1, R2, P1, P2, roi1, roi2, baseline

    def _compute_disparity(self, img_left: np.ndarray, img_right: np.ndarray) -> np.ndarray:
        """Compute disparity map using SGBM with left-right consistency check.

        Returns disparity map where inconsistent pixels are set to -1.
        """
        cfg = self.config
        left_gray = to_grayscale(img_left)
        right_gray = to_grayscale(img_right)

        sgbm_left = cv2.StereoSGBM_create(
            minDisparity=cfg.sgbm_min_disparity,
            numDisparities=cfg.sgbm_num_disparities,
            blockSize=cfg.sgbm_block_size,
            P1=8 * cfg.sgbm_block_size ** 2,
            P2=32 * cfg.sgbm_block_size ** 2,
            disp12MaxDiff=1,
            uniquenessRatio=15,
            speckleWindowSize=200,
            speckleRange=1,
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
        )

        disp_left = sgbm_left.compute(left_gray, right_gray).astype(np.float32) / 16.0

        # Left-right consistency check: compute right disparity and reject
        # pixels where left and right disagree by more than 1 pixel.
        sgbm_right = cv2.StereoSGBM_create(
            minDisparity=-cfg.sgbm_num_disparities,
            numDisparities=cfg.sgbm_num_disparities,
            blockSize=cfg.sgbm_block_size,
            P1=8 * cfg.sgbm_block_size ** 2,
            P2=32 * cfg.sgbm_block_size ** 2,
            disp12MaxDiff=1,
            uniquenessRatio=15,
            speckleWindowSize=200,
            speckleRange=1,
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
        )
        disp_right = sgbm_right.compute(right_gray, left_gray).astype(np.float32) / 16.0

        # WLS filter if available (smooths while preserving edges)
        if cfg.use_wls_filter:
            try:
                wls = cv2.ximgproc.createDisparityWLSFilter(sgbm_left)
                wls.setLambda(cfg.wls_lambda)
                wls.setSigmaColor(cfg.wls_sigma)
                disp_left = wls.filter(disp_left, left_gray,
                                        disparity_map_right=disp_right)
            except AttributeError:
                pass

        # Left-right consistency (vectorized): for each pixel (x,y) in left
        # with disparity d, check that right image at (x-d, y) has disparity ~d.
        h, w = disp_left.shape
        x_coords = np.arange(w)[None, :].repeat(h, axis=0)  # (h, w)
        x_right = np.round(x_coords - disp_left).astype(int)

        valid_lr = (disp_left > 0) & (x_right >= 0) & (x_right < w)
        y_coords = np.arange(h)[:, None].repeat(w, axis=1)

        consistent = np.full((h, w), False)
        mask = valid_lr
        d_right_at = np.zeros((h, w))
        d_right_at[mask] = -disp_right[y_coords[mask], x_right[mask]]
        consistent[mask] = np.abs(disp_left[mask] - d_right_at[mask]) <= 1.5

        disp_left[~consistent] = -1
        return disp_left

    def _reproject_to_3d(self, disparity: np.ndarray, Q: np.ndarray,
                         R1: np.ndarray, pose1: CameraPose,
                         color_img: np.ndarray = None,
                         max_depth: float = None) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Reproject disparity map to 3D world points using the Q matrix.

        Q comes from stereoRectify and maps (x, y, disparity) -> (X, Y, Z)
        in the rectified camera 1 frame. We then un-rectify and transform
        to world coordinates.
        """
        max_depth = max_depth or self.config.depth_max

        # Reproject: returns (X, Y, Z, W) in rectified camera 1 frame
        pts_3d = cv2.reprojectImageTo3D(disparity, Q, handleMissingValues=True)

        # Mask invalid points
        valid_disp = disparity > 0
        z = pts_3d[:, :, 2]
        valid_depth = (z > 0) & (z < max_depth) & np.isfinite(z)
        valid = valid_disp & valid_depth

        if valid.sum() == 0:
            return np.zeros((0, 3)), None

        pts_rect = pts_3d[valid]  # Nx3 in rectified camera 1 frame

        # Un-rectify: R1 rotated camera 1 -> original camera 1
        # pts_cam1 = R1^T @ pts_rect
        pts_cam1 = (R1.T @ pts_rect.T).T

        # Transform to world: world = R^T @ (cam - t)
        R, t = pose1.R, pose1.t.reshape(3, 1)
        pts_world = (R.T @ (pts_cam1.T - t)).T

        colors = None
        if color_img is not None:
            colors = color_img[valid]

        return pts_world, colors

    def _select_stereo_pairs(self, poses: Dict[int, CameraPose],
                              matches: Dict = None) -> List[Tuple[int, int]]:
        """Select good stereo pairs based on baseline and viewing direction.

        Prefers pairs with moderate baseline (not too small, not too large)
        and similar viewing direction. Uses all overlapping pairs, not just
        consecutive ones.
        """
        indices = sorted(poses.keys())
        pairs = []

        for i_pos, i in enumerate(indices):
            ci = poses[i].camera_center.ravel()
            fi = poses[i].R[2, :]  # forward direction

            for j in indices[i_pos + 1:]:
                cj = poses[j].camera_center.ravel()
                fj = poses[j].R[2, :]

                baseline = np.linalg.norm(cj - ci)

                # Skip pairs with near-zero baseline
                if baseline < 0.05:
                    continue

                # Viewing direction similarity (dot product of forward vectors)
                view_sim = np.dot(fi, fj)

                # Want similar viewing direction (> 0.7 ~ within 45 deg)
                # but not identical (< 0.998 ~ at least 3.6 deg difference)
                if view_sim < 0.5:
                    continue

                # Score: prefer moderate baseline with similar viewing direction
                pairs.append((i, j, baseline, view_sim))

        # Sort by viewing similarity (prefer close views) then baseline
        pairs.sort(key=lambda x: (-x[3], x[2]))

        # Limit to avoid processing too many pairs
        max_pairs = min(len(indices) * 3, len(pairs))
        selected = [(i, j) for i, j, _, _ in pairs[:max_pairs]]

        return selected

    def _fuse_depth_maps(self, all_points: List[np.ndarray],
                         all_colors: List[Optional[np.ndarray]],
                         min_views: int = 2) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Fuse depth maps with multi-view consistency filtering.

        Uses a voxel grid to count how many stereo pairs produced a point
        in each voxel. Only keeps voxels with points from >= min_views pairs.
        """
        # Subsample each pair's contribution to keep memory manageable
        max_per_pair = 200_000
        for i in range(len(all_points)):
            if len(all_points[i]) > max_per_pair:
                idx = np.random.choice(len(all_points[i]), max_per_pair, replace=False)
                all_points[i] = all_points[i][idx]
                if all_colors[i] is not None:
                    all_colors[i] = all_colors[i][idx]

        # Tag each point with its source pair index
        pair_ids = []
        for i, pts in enumerate(all_points):
            pair_ids.append(np.full(len(pts), i, dtype=np.int32))

        points = np.vstack(all_points)
        pair_ids = np.concatenate(pair_ids)
        colors = None
        valid_colors = [c for c in all_colors if c is not None]
        if valid_colors:
            colors = np.vstack(valid_colors)

        print(f"    Raw points: {len(points):,}")

        # Multi-view consistency: voxelize and count unique source pairs per voxel
        voxel_size = self.config.fusion_voxel_size
        voxel_indices = np.floor(points / voxel_size).astype(np.int64)
        voxel_indices -= voxel_indices.min(axis=0)
        dims = voxel_indices.max(axis=0) + 1

        # Hash voxel indices
        keys = (voxel_indices[:, 0] * dims[1] * dims[2]
                + voxel_indices[:, 1] * dims[2]
                + voxel_indices[:, 2])

        # Count unique pairs per voxel
        from collections import defaultdict
        voxel_pairs = defaultdict(set)
        for idx in range(len(keys)):
            voxel_pairs[keys[idx]].add(pair_ids[idx])

        # Build mask: keep points in voxels with >= min_views contributing pairs
        multi_view_voxels = {k for k, v in voxel_pairs.items() if len(v) >= min_views}
        keep_mask = np.array([keys[i] in multi_view_voxels for i in range(len(keys))])

        points = points[keep_mask]
        if colors is not None:
            colors = colors[keep_mask]
        print(f"    After multi-view filter (>={min_views} pairs): {len(points):,}")

        # Statistical outlier removal + voxel downsampling
        try:
            import open3d as o3d
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(points)
            if colors is not None:
                pcd.colors = o3d.utility.Vector3dVector(colors[:, :3].astype(np.float64) / 255.0)

            pcd, inlier_idx = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
            print(f"    After statistical outlier removal: {len(inlier_idx):,}")

            pcd = pcd.voxel_down_sample(voxel_size)
            points = np.asarray(pcd.points)
            if colors is not None:
                colors = (np.asarray(pcd.colors) * 255).astype(np.uint8)
        except ImportError:
            if len(points) > 1_000_000:
                idx = np.random.choice(len(points), 1_000_000, replace=False)
                points = points[idx]
                if colors is not None:
                    colors = colors[idx]

        return points, colors

    def run(self, input_dir: str, output_dir: str = None,
            cameras: Dict[int, CameraPose] = None,
            visualize: bool = False) -> ReconstructionResult:
        """Run MVS pipeline with stereo rectification.

        Args:
            input_dir: Directory with images/ and optionally sfm_cameras.json.
            output_dir: Override output directory.
            cameras: Pre-computed camera poses (from SfM). If None, loads or runs SfM.
            visualize: Save depth map visualizations.

        Returns:
            ReconstructionResult with mesh and point cloud data.
        """
        output_dir = output_dir or self.config.output_dir
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        input_path = Path(input_dir)

        # Load or compute cameras
        intrinsics = None
        poses = {}

        cam_file = input_path / "cameras.json"
        sfm_cam_file = input_path / "sfm_cameras.json"

        if cameras is not None:
            poses = cameras
        elif cam_file.exists():
            with open(cam_file) as f:
                cam_data = json.load(f)
            intrinsics = CameraIntrinsics.from_dict(cam_data["intrinsics"])
            pose_list = cam_data["poses"]
            if isinstance(pose_list, list):
                poses = {i: CameraPose.from_dict(p) for i, p in enumerate(pose_list)}
            else:
                poses = {int(k): CameraPose.from_dict(v) for k, v in pose_list.items()}
        elif sfm_cam_file.exists():
            with open(sfm_cam_file) as f:
                cam_data = json.load(f)
            intrinsics = CameraIntrinsics.from_dict(cam_data["intrinsics"])
            poses = {int(k): CameraPose.from_dict(v) for k, v in cam_data["poses"].items()}
        else:
            print("No cameras found. Running SfM first...")
            from .sfm import StructureFromMotion
            sfm = StructureFromMotion()
            sfm_result = sfm.run(input_dir, output_dir=str(Path(output_dir) / "sfm"))
            poses = sfm_result.cameras or {}
            sfm_out = Path(output_dir) / "sfm" / "sfm_cameras.json"
            if sfm_out.exists():
                with open(sfm_out) as f:
                    cam_data = json.load(f)
                intrinsics = CameraIntrinsics.from_dict(cam_data["intrinsics"])

        # Load images
        img_dir = input_path / "images"
        if img_dir.exists():
            img_paths = sorted(img_dir.glob("*.png"))
            if not img_paths:
                img_paths = sorted(img_dir.glob("*.jpg"))
        else:
            img_paths = sorted(input_path.glob("*.png")) + sorted(input_path.glob("*.jpg"))
        images = [load_image(str(p)) for p in img_paths]

        if intrinsics is None:
            h, w = images[0].shape[:2]
            intrinsics = CameraIntrinsics.default_for_image(w, h)
        K = intrinsics.K

        print(f"MVS: {len(images)} images, {len(poses)} cameras")

        # Select stereo pairs (not just consecutive)
        pairs = self._select_stereo_pairs(poses)
        print(f"  Selected {len(pairs)} stereo pairs")

        # Process each pair with rectification
        all_points = []
        all_colors = []

        for pair_idx, (i, j) in enumerate(pairs):
            if i >= len(images) or j >= len(images):
                continue

            ci = poses[i].camera_center.ravel()
            cj = poses[j].camera_center.ravel()
            baseline = np.linalg.norm(cj - ci)

            print(f"  Pair ({i},{j}) [baseline={baseline:.3f}]...")

            # Rectify
            rect_result = self._rectify_pair(
                images[i], images[j], poses[i], poses[j], K
            )
            if rect_result is None:
                print(f"    Rectification failed, skipping")
                continue

            img1_rect, img2_rect, Q, R1, R2, P1, P2, roi1, roi2, _ = rect_result

            # Compute disparity on rectified images
            disparity = self._compute_disparity(img1_rect, img2_rect)

            # Reproject to 3D world coordinates
            pts, colors = self._reproject_to_3d(
                disparity, Q, R1, poses[i], images[i]
            )

            if len(pts) > 0:
                print(f"    {len(pts)} 3D points")
                all_points.append(pts)
                all_colors.append(colors)

                if visualize and pair_idx < 10:  # limit viz files
                    # Show disparity (more informative than depth for rectified pairs)
                    disp_viz = disparity.copy()
                    disp_viz[disp_viz <= 0] = 0
                    plot_depth_map(disp_viz,
                                   title=f"Disparity {i}-{j}",
                                   save_path=str(Path(output_dir) / f"disp_{i}_{j}.png"))
            else:
                print(f"    No valid points")

        if not all_points:
            raise RuntimeError("No valid depth maps produced.")

        # Fuse
        print("Fusing depth maps...")
        fused_points, fused_colors = self._fuse_depth_maps(all_points, all_colors)
        print(f"  Fused cloud: {len(fused_points)} points")

        # Save point cloud
        cloud_path = str(Path(output_dir) / "mvs_points.ply")
        save_point_cloud(fused_points, cloud_path, colors=fused_colors)

        # Surface reconstruction
        print("Surface reconstruction...")
        try:
            verts, faces = point_cloud_to_mesh(fused_points, method="poisson")
        except Exception as e:
            print(f"  Mesh reconstruction failed ({e}), using convex hull fallback.")
            import trimesh
            cloud = trimesh.PointCloud(fused_points)
            hull = cloud.convex_hull
            verts, faces = np.array(hull.vertices), np.array(hull.faces)

        mesh_path = str(Path(output_dir) / "mvs_mesh.ply")
        save_mesh(verts, faces, mesh_path)
        return ReconstructionResult(
            method="mvs",
            vertices=verts,
            faces=faces,
            point_cloud=fused_points,
            vertex_colors=fused_colors,
            mesh_path=mesh_path,
            auxiliary_paths={"point_cloud": cloud_path},
        )
