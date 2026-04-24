"""Structure from Motion -- incremental SfM pipeline."""

import cv2
import numpy as np
from pathlib import Path
from typing import List, Optional, Tuple

from .config import SfMConfig
from .utils.image_io import load_image, to_grayscale, load_images
from .utils.camera import CameraIntrinsics, CameraPose
from .utils.features import detect_and_describe, match_features, find_essential_matrix
from .utils.triangulation import (
    triangulate_points, filter_triangulated_points, triangulate_multiview
)
from .utils.mesh_export import save_point_cloud, point_cloud_to_mesh, save_mesh
from .utils.visualization import plot_point_cloud, plot_cameras
from .utils.tracks import TrackManager
from .result import ReconstructionResult

# Minimum triangulation angle in degrees to accept a new 3D point
_MIN_TRI_ANGLE_DEG = 1.0
_MAX_REPROJ_ERROR = 8.0


class StructureFromMotion:
    """Incremental Structure from Motion pipeline."""

    def __init__(self, config: SfMConfig = None):
        self.config = config or SfMConfig()

    def _detect_features(self, images: List[np.ndarray]):
        """Detect features in all images."""
        all_kps = []
        all_descs = []
        for i, img in enumerate(images):
            gray = to_grayscale(img)
            kps, descs = detect_and_describe(gray, self.config.feature_type,
                                             self.config.max_features)
            all_kps.append(kps)
            all_descs.append(descs)
            print(f"  Image {i}: {len(kps)} features")
        return all_kps, all_descs

    def _match_pairs(self, all_descs):
        """Match features between all image pairs."""
        n = len(all_descs)
        matches = {}
        for i in range(n):
            for j in range(i + 1, n):
                m = match_features(all_descs[i], all_descs[j],
                                   self.config.feature_type,
                                   self.config.ratio_threshold)
                if len(m) >= self.config.min_matches:
                    matches[(i, j)] = m
                    print(f"  Pair ({i},{j}): {len(m)} matches")
        return matches

    def _score_pair(self, all_kps, matches, pair):
        """Score an image pair for seed selection.

        Uses match_count * log(1 + displacement) so that displacement
        provides diminishing returns once baseline is sufficient,
        preventing far-apart low-match pairs from dominating.
        """
        i, j = pair
        m = matches[pair]
        pts1 = np.array([all_kps[i][match.queryIdx].pt for match in m])
        pts2 = np.array([all_kps[j][match.trainIdx].pt for match in m])
        displacements = np.linalg.norm(pts2 - pts1, axis=1)
        median_disp = float(np.median(displacements))
        return len(m) * np.log1p(median_disp)

    def _try_initialize_pair(self, all_kps, matches, pair, K):
        """Attempt initialization from a specific image pair.

        Returns (pair, pts3d, poses, inlier_match_indices) on success, or None.
        The inlier_match_indices maps into the original matches list to allow
        track registration of the surviving points.
        """
        i, j = pair
        m = matches[pair]
        pts1 = np.array([all_kps[i][match.queryIdx].pt for match in m])
        pts2 = np.array([all_kps[j][match.trainIdx].pt for match in m])

        E, inlier_mask = find_essential_matrix(pts1, pts2, K, self.config.ransac_threshold)
        if E is None:
            return None

        pts1_in = pts1[inlier_mask]
        pts2_in = pts2[inlier_mask]
        # Track which original match indices survived the inlier mask
        inlier_indices = np.where(inlier_mask)[0]

        if len(pts1_in) < 8:
            return None

        _, R, t, pose_mask = cv2.recoverPose(E, pts1_in, pts2_in, K)
        pose_mask = pose_mask.ravel() > 0

        if pose_mask.sum() < 8:
            return None

        pose0 = CameraPose(R=np.eye(3), t=np.zeros((3, 1)))
        pose1 = CameraPose(R=R, t=t)

        P0 = pose0.full_projection(K)
        P1 = pose1.full_projection(K)
        pts3d = triangulate_points(P0, P1, pts1_in[pose_mask], pts2_in[pose_mask])

        # Track which indices survived the pose mask
        surviving_indices = inlier_indices[pose_mask]

        valid = filter_triangulated_points(pts3d, P0, P1,
                                           pts1=pts1_in[pose_mask],
                                           pts2=pts2_in[pose_mask],
                                           max_reproj_error=4.0)
        pts3d = pts3d[valid]
        surviving_indices = surviving_indices[valid]

        return pair, pts3d, {i: pose0, j: pose1}, surviving_indices

    def _initialize(self, all_kps, matches, K, track_manager=None):
        """Initialize reconstruction by trying top candidate pairs.

        Returns (pair, pts3d, poses). If track_manager is provided,
        registers the seed triangulation in it.
        """
        pair_scores = {
            pair: self._score_pair(all_kps, matches, pair)
            for pair in matches
        }
        ranked = sorted(pair_scores, key=pair_scores.get, reverse=True)

        top_n = min(10, len(ranked))
        print(f"  Top {top_n} seed pair candidates (score = matches * log(1+disp)):")
        for pair in ranked[:top_n]:
            i, j = pair
            m = matches[pair]
            pts1 = np.array([all_kps[i][match.queryIdx].pt for match in m])
            pts2 = np.array([all_kps[j][match.trainIdx].pt for match in m])
            disp = float(np.median(np.linalg.norm(pts2 - pts1, axis=1)))
            print(f"    ({i},{j}): {len(m)} matches, {disp:.1f}px displacement, "
                  f"score={pair_scores[pair]:.0f}")

        best_result = None
        best_pts_count = 0
        candidates_tried = min(15, len(ranked))

        for pair in ranked[:candidates_tried]:
            i, j = pair
            print(f"  Trying pair ({i},{j})...")
            result = self._try_initialize_pair(all_kps, matches, pair, K)
            if result is None:
                print(f"    Failed (degenerate geometry)")
                continue
            _, pts3d, poses, _ = result
            print(f"    Triangulated {len(pts3d)} points")
            if len(pts3d) > best_pts_count:
                best_pts_count = len(pts3d)
                best_result = result

        if best_result is None:
            raise RuntimeError("Failed to initialize from any candidate pair")

        pair, pts3d, poses, surviving_indices = best_result
        print(f"  Best initialization: pair {pair} with {len(pts3d)} points")

        # Register seed points in TrackManager
        if track_manager is not None:
            init_i, init_j = pair
            m = matches[pair]
            for pt_idx, match_idx in enumerate(surviving_indices):
                match = m[match_idx]
                ti = track_manager.get_track_for_feature(init_i, match.queryIdx)
                if ti is not None:
                    track_manager.assign_point_3d(ti, pt_idx)

        return pair, pts3d, poses

    def _triangulation_angle(self, center1, center2, point_3d):
        """Compute the triangulation angle in degrees between two cameras and a 3D point."""
        v1 = point_3d - center1.ravel()
        v2 = point_3d - center2.ravel()
        n1 = np.linalg.norm(v1)
        n2 = np.linalg.norm(v2)
        if n1 < 1e-10 or n2 < 1e-10:
            return 0.0
        cos_angle = np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0)
        return np.degrees(np.arccos(cos_angle))

    def _register_via_essential(self, img_idx, all_kps, matches,
                                registered_poses, K):
        """Fallback registration via essential matrix when PnP fails.

        Finds the registered camera with the most matches to img_idx,
        computes essential matrix + recoverPose, and chains the relative
        pose onto the known camera's absolute pose.
        """
        # Find the registered camera with the most matches to this image
        best_other = None
        best_match_count = 0
        best_pair = None
        for (i, j), m in matches.items():
            if i == img_idx and j in registered_poses:
                if len(m) > best_match_count:
                    best_match_count = len(m)
                    best_other = j
                    best_pair = (i, j)
            elif j == img_idx and i in registered_poses:
                if len(m) > best_match_count:
                    best_match_count = len(m)
                    best_other = i
                    best_pair = (i, j)

        if best_other is None or best_match_count < 20:
            return None

        m = matches[best_pair]
        i, j = best_pair
        pts1 = np.array([all_kps[i][match.queryIdx].pt for match in m])
        pts2 = np.array([all_kps[j][match.trainIdx].pt for match in m])

        # Ensure pts_new and pts_other are correctly assigned
        if i == img_idx:
            pts_new, pts_other = pts1, pts2
        else:
            pts_new, pts_other = pts2, pts1

        E, inlier_mask = find_essential_matrix(pts_new, pts_other, K,
                                                self.config.ransac_threshold)
        if E is None:
            return None

        pts_new_in = pts_new[inlier_mask]
        pts_other_in = pts_other[inlier_mask]

        if len(pts_new_in) < 8:
            return None

        _, R_rel, t_rel, pose_mask = cv2.recoverPose(
            E, pts_new_in, pts_other_in, K
        )
        pose_mask = pose_mask.ravel() > 0

        if pose_mask.sum() < 8:
            return None

        # R_rel, t_rel describe the transform from the new camera to the
        # other camera's coordinate frame. Chain with other's world pose.
        # If other has pose (R_o, t_o): world_to_other = [R_o | t_o]
        # And relative: other_to_new = [R_rel | t_rel]
        # Then: world_to_new = R_rel @ R_o, t_rel + R_rel @ t_o
        # Wait -- recoverPose gives the pose of camera 2 relative to camera 1.
        # Camera 1 = other, Camera 2 = new (since we passed pts_new, pts_other
        # as pts1, pts2 to recoverPose)
        # Actually, recoverPose(E, pts1, pts2, K) returns R,t such that
        # pts2's camera is at [R|t] relative to pts1's camera.
        # pts1 = pts_new (new camera), pts2 = pts_other (known camera)
        # So [R|t] is other's pose relative to new's pose.
        # We need new's pose in world frame.
        # other_world = [R_o | t_o], new_relative = identity
        # other_relative = [R_rel | t_rel]
        # So: R_o = R_rel @ R_new_world => R_new_world = R_rel^T @ R_o
        # And: t_o = R_rel @ t_new_world + t_rel
        #      => t_new_world = R_rel^T @ (t_o - t_rel)

        pose_other = registered_poses[best_other]
        R_o = pose_other.R
        t_o = pose_other.t.reshape(3, 1)

        R_new = R_rel.T @ R_o
        t_new = R_rel.T @ (t_o - t_rel)

        return CameraPose(R=R_new, t=t_new)

    def _register_image(self, img_idx, all_kps, matches,
                        registered_poses, points_3d, K, track_manager):
        """Register a new image via PnP using aggregated 2D-3D correspondences.

        Uses TrackManager to gather correspondences from ALL registered cameras,
        then after PnP succeeds, triangulates new points using the recovered pose.
        """
        # Phase 1, Bug 4 fix: aggregate correspondences from all registered cameras
        pts_2d, pts_3d_corr, track_indices = track_manager.get_2d3d_correspondences(
            img_idx, all_kps[img_idx], points_3d
        )

        if len(pts_2d) < 4:
            return None, None

        pts_3d_f = pts_3d_corr.astype(np.float64)
        pts_2d_f = pts_2d.astype(np.float64)

        # Try multiple PnP methods -- EPnP is more robust for wide baselines
        best_inliers = None
        best_rvec = None
        best_tvec = None
        for pnp_method in [cv2.SOLVEPNP_EPNP, cv2.SOLVEPNP_ITERATIVE]:
            if len(pts_2d_f) < 6 and pnp_method == cv2.SOLVEPNP_ITERATIVE:
                continue
            try:
                s, rv, tv, inl = cv2.solvePnPRansac(
                    pts_3d_f, pts_2d_f, K, None,
                    flags=pnp_method,
                    reprojectionError=_MAX_REPROJ_ERROR,
                    iterationsCount=2000
                )
            except cv2.error:
                continue
            n_inl = len(inl) if inl is not None else 0
            if s and n_inl >= 4:
                if best_inliers is None or n_inl > len(best_inliers):
                    best_inliers = inl
                    best_rvec = rv
                    best_tvec = tv

        if best_inliers is None or len(best_inliers) < 4:
            # PnP failed -- try essential matrix fallback
            pose_new = self._register_via_essential(
                img_idx, all_kps, matches, registered_poses, K
            )
            if pose_new is None:
                return None, None
        else:
            rvec, tvec, inliers = best_rvec, best_tvec, best_inliers
            R_new, _ = cv2.Rodrigues(rvec)
            pose_new = CameraPose(R=R_new, t=tvec)

        # Phase 1, Bug 1 fix: triangulate new points using the REAL recovered pose
        new_center = pose_new.camera_center
        P_new = pose_new.full_projection(K)
        new_pts_list = []

        for (i, j), m in matches.items():
            # Determine if this pair involves img_idx and a registered camera
            if i == img_idx and j in registered_poses:
                other = j
            elif j == img_idx and i in registered_poses:
                other = i
            else:
                continue

            pose_other = registered_poses[other]
            P_other = pose_other.full_projection(K)
            other_center = pose_other.camera_center

            for match in m:
                if i == img_idx:
                    kp_new_idx = match.queryIdx
                    kp_other_idx = match.trainIdx
                else:
                    kp_new_idx = match.trainIdx
                    kp_other_idx = match.queryIdx

                # Check if this feature already has a 3D point
                ti = track_manager.get_track_for_feature(img_idx, kp_new_idx)
                if ti is not None and track_manager.tracks[ti].point_3d_idx >= 0:
                    continue

                pt_new_2d = np.array(all_kps[img_idx][kp_new_idx].pt)
                pt_other_2d = np.array(all_kps[other][kp_other_idx].pt)

                # Triangulate using real poses
                pt3d = triangulate_points(
                    P_new, P_other,
                    pt_new_2d.reshape(1, 2), pt_other_2d.reshape(1, 2)
                )[0]

                # Filter by triangulation angle
                angle = self._triangulation_angle(new_center, other_center, pt3d)
                if angle < _MIN_TRI_ANGLE_DEG:
                    continue

                # Filter by reprojection error in both views
                pt3d_h = np.append(pt3d, 1.0)
                proj_new = P_new @ pt3d_h
                proj_other = P_other @ pt3d_h
                if proj_new[2] <= 0 or proj_other[2] <= 0:
                    continue
                proj_new_2d = proj_new[:2] / proj_new[2]
                proj_other_2d = proj_other[:2] / proj_other[2]
                err_new = np.linalg.norm(proj_new_2d - pt_new_2d)
                err_other = np.linalg.norm(proj_other_2d - pt_other_2d)
                if err_new > _MAX_REPROJ_ERROR or err_other > _MAX_REPROJ_ERROR:
                    continue

                # Register new 3D point
                new_pt_idx = len(points_3d) + len(new_pts_list)
                new_pts_list.append(pt3d)
                if ti is not None:
                    track_manager.assign_point_3d(ti, new_pt_idx)

        new_pts = np.array(new_pts_list) if new_pts_list else np.zeros((0, 3))
        return pose_new, new_pts

    def _bundle_adjustment_full(self, poses, points_3d, K, track_manager, all_kps):
        """Full bundle adjustment with actual residuals.

        Uses TrackManager observations to build the residual function.
        Camera 0 is fixed at the origin (gauge freedom).
        """
        if not self.config.bundle_adjust:
            return poses, points_3d

        from scipy.optimize import least_squares
        from scipy import sparse

        cam_indices = sorted(poses.keys())
        cam_to_local = {ci: li for li, ci in enumerate(cam_indices)}
        n_cams = len(cam_indices)
        n_points = len(points_3d)

        if n_points == 0 or n_cams < 2:
            return poses, points_3d

        # Build observation list: (cam_local, point_idx, obs_x, obs_y)
        obs_list = []
        for track in track_manager.tracks:
            if track.point_3d_idx < 0 or track.point_3d_idx >= n_points:
                continue
            for img_idx, kp_idx in track.observations.items():
                if img_idx not in cam_to_local:
                    continue
                pt2d = all_kps[img_idx][kp_idx].pt
                obs_list.append((
                    cam_to_local[img_idx],
                    track.point_3d_idx,
                    pt2d[0], pt2d[1]
                ))

        if len(obs_list) < 6:
            return poses, points_3d

        obs_arr = np.array(obs_list)
        obs_cam = obs_arr[:, 0].astype(int)
        obs_pt = obs_arr[:, 1].astype(int)
        obs_xy = obs_arr[:, 2:4]
        n_obs = len(obs_list)

        # Pack parameters: cameras 1..n-1 (cam 0 fixed), then all 3D points
        # Camera params: 6 each (rvec3 + t3), skipping cam 0
        n_cam_params = (n_cams - 1) * 6
        n_pt_params = n_points * 3
        x0 = np.zeros(n_cam_params + n_pt_params, dtype=np.float64)

        # Pack camera params (skip camera 0)
        for li, ci in enumerate(cam_indices):
            if li == 0:
                continue  # fixed
            pose = poses[ci]
            rvec, _ = cv2.Rodrigues(pose.R)
            offset = (li - 1) * 6
            x0[offset:offset + 3] = rvec.ravel()
            x0[offset + 3:offset + 6] = pose.t.ravel()

        # Pack 3D points
        pt_offset = n_cam_params
        x0[pt_offset:] = points_3d.ravel()

        # Fixed camera 0 params
        pose0 = poses[cam_indices[0]]
        rvec0, _ = cv2.Rodrigues(pose0.R)
        t0 = pose0.t.ravel()

        def residuals(x):
            # Unpack cameras
            cam_rvecs = np.zeros((n_cams, 3))
            cam_tvecs = np.zeros((n_cams, 3))
            cam_rvecs[0] = rvec0.ravel()
            cam_tvecs[0] = t0
            for li in range(1, n_cams):
                offset = (li - 1) * 6
                cam_rvecs[li] = x[offset:offset + 3]
                cam_tvecs[li] = x[offset + 3:offset + 6]

            pts = x[pt_offset:].reshape(-1, 3)

            res = np.zeros(n_obs * 2)
            for idx in range(n_obs):
                ci = obs_cam[idx]
                pi = obs_pt[idx]
                R, _ = cv2.Rodrigues(cam_rvecs[ci])
                pt_cam = R @ pts[pi] + cam_tvecs[ci]
                if pt_cam[2] <= 0:
                    res[idx * 2] = 100.0
                    res[idx * 2 + 1] = 100.0
                    continue
                px = K[0, 0] * pt_cam[0] / pt_cam[2] + K[0, 2]
                py = K[1, 1] * pt_cam[1] / pt_cam[2] + K[1, 2]
                res[idx * 2] = px - obs_xy[idx, 0]
                res[idx * 2 + 1] = py - obs_xy[idx, 1]
            return res

        # Build Jacobian sparsity: each observation depends on 1 camera + 1 point
        A = sparse.lil_matrix((n_obs * 2, n_cam_params + n_pt_params), dtype=int)
        for idx in range(n_obs):
            ci = obs_cam[idx]
            pi = obs_pt[idx]
            # Camera block (skip cam 0 which is fixed)
            if ci > 0:
                cam_off = (ci - 1) * 6
                A[idx * 2, cam_off:cam_off + 6] = 1
                A[idx * 2 + 1, cam_off:cam_off + 6] = 1
            # Point block
            p_off = n_cam_params + pi * 3
            A[idx * 2, p_off:p_off + 3] = 1
            A[idx * 2 + 1, p_off:p_off + 3] = 1

        try:
            result = least_squares(
                residuals, x0,
                jac_sparsity=A,
                max_nfev=self.config.ba_max_iter,
                verbose=0,
                x_scale='jac',
                loss='huber',
                f_scale=1.0,
            )
            x_opt = result.x
        except Exception as e:
            print(f"  BA failed: {e}")
            return poses, points_3d

        # Unpack optimized parameters
        new_poses = {}
        for li, ci in enumerate(cam_indices):
            if li == 0:
                new_poses[ci] = poses[ci]  # fixed
                continue
            offset = (li - 1) * 6
            rvec = x_opt[offset:offset + 3]
            t = x_opt[offset + 3:offset + 6]
            R, _ = cv2.Rodrigues(rvec)
            new_poses[ci] = CameraPose(R=R, t=t.reshape(3, 1))

        new_points = x_opt[pt_offset:].reshape(-1, 3)
        return new_poses, new_points

    def _next_best_view(self, unregistered, points_3d, track_manager):
        """Select the unregistered image with the most 2D-3D correspondences.

        Returns a list of (img_idx, count) sorted by count descending.
        """
        scored = []
        for img_idx in unregistered:
            count = track_manager.count_correspondences(img_idx, points_3d)
            if count > 0:
                scored.append((img_idx, count))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored

    def _reinitialize_from_unregistered(self, unregistered, all_kps, matches,
                                         poses, points_3d, K, track_manager):
        """When main loop stalls, initialize a new sub-reconstruction from
        unregistered images and merge into the existing reconstruction.

        Finds the best pair among unregistered images, triangulates,
        then attempts to merge via shared 3D-2D correspondences.
        """
        # Find best pair among unregistered images
        unreg_pairs = {}
        for (i, j), m in matches.items():
            if i in unregistered and j in unregistered:
                unreg_pairs[(i, j)] = m

        if not unreg_pairs:
            return poses, points_3d, False

        # Score and try top candidates
        pair_scores = {}
        for pair in unreg_pairs:
            pair_scores[pair] = self._score_pair(all_kps, unreg_pairs, pair)
        ranked = sorted(pair_scores, key=pair_scores.get, reverse=True)

        for pair in ranked[:10]:
            i, j = pair
            result = self._try_initialize_pair(all_kps, matches, pair, K)
            if result is None:
                continue
            _, new_pts3d, new_poses, surviving_indices = result
            if len(new_pts3d) < 10:
                continue

            print(f"  Re-init from pair ({i},{j}): {len(new_pts3d)} points")

            # We need to place these new points in the existing coordinate frame.
            # Check if either image shares enough correspondences with existing 3D
            # to compute a similarity transform.
            for seed_img in [i, j]:
                pts_2d_exist, pts_3d_exist, _ = track_manager.get_2d3d_correspondences(
                    seed_img, all_kps[seed_img], points_3d
                )
                if len(pts_2d_exist) < 6:
                    continue

                # Try PnP against existing reconstruction to get the pose
                # in the existing coordinate frame
                for pnp_method in [cv2.SOLVEPNP_EPNP, cv2.SOLVEPNP_ITERATIVE]:
                    try:
                        s, rv, tv, inl = cv2.solvePnPRansac(
                            pts_3d_exist.astype(np.float64),
                            pts_2d_exist.astype(np.float64),
                            K, None,
                            flags=pnp_method,
                            reprojectionError=_MAX_REPROJ_ERROR,
                            iterationsCount=2000
                        )
                    except cv2.error:
                        continue
                    n_inl = len(inl) if inl is not None else 0
                    if s and n_inl >= 4:
                        R_new, _ = cv2.Rodrigues(rv)
                        poses[seed_img] = CameraPose(R=R_new, t=tv)

                        # Register the other image from the sub-pair
                        other = j if seed_img == i else i
                        other_pose_local = new_poses[other]

                        # Triangulate new points between seed and other
                        # using the real poses in existing frame
                        P_seed = poses[seed_img].full_projection(K)
                        seed_center = poses[seed_img].camera_center

                        # Get pose of other camera relative to existing frame
                        # via PnP against existing + newly triangulated
                        pose_other, other_new_pts = self._register_image(
                            other, all_kps, matches, poses, points_3d, K,
                            track_manager
                        )
                        if pose_other is not None:
                            poses[other] = pose_other
                            if len(other_new_pts) > 0:
                                points_3d = np.vstack([points_3d, other_new_pts])
                            print(f"    Merged: registered {seed_img} and {other}")
                            return poses, points_3d, True

                        # If other can't register via PnP, just register seed
                        print(f"    Merged: registered {seed_img}")
                        return poses, points_3d, True

            # If we can't merge via PnP, skip this pair
            continue

        return poses, points_3d, False

    def run(self, input_dir: str, output_dir: str = None,
            visualize: bool = False) -> ReconstructionResult:
        """Run incremental SfM.

        Args:
            input_dir: Directory with images/.
            output_dir: Override output directory.
            visualize: Save visualization plots.

        Returns:
            ReconstructionResult with mesh, point cloud, and camera data.
        """
        output_dir = output_dir or self.config.output_dir
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        input_path = Path(input_dir)

        # Load images
        img_dir = input_path / "images"
        if img_dir.exists():
            img_paths = sorted(img_dir.glob("*.png"))
            if not img_paths:
                img_paths = sorted(img_dir.glob("*.jpg"))
        else:
            img_paths = sorted(input_path.glob("*.png")) + sorted(input_path.glob("*.jpg"))

        images = [load_image(str(p)) for p in img_paths]
        print(f"SfM: {len(images)} images")

        h, w = images[0].shape[:2]
        intrinsics = CameraIntrinsics.default_for_image(w, h)
        K = intrinsics.K

        # Detect features
        print("Detecting features...")
        all_kps, all_descs = self._detect_features(images)

        # Match pairs
        print("Matching pairs...")
        matches = self._match_pairs(all_descs)
        if not matches:
            raise RuntimeError("No valid feature matches found")

        # Phase 0: Build tracks
        track_manager = TrackManager(len(images), [len(kps) for kps in all_kps])
        for (i, j), m in matches.items():
            track_manager.add_matches(i, j, m)
        track_manager.build_tracks()
        print(f"  Built {len(track_manager.tracks)} tracks")

        # Initialize
        print("Initializing...")
        (init_i, init_j), points_3d, poses = self._initialize(
            all_kps, matches, K, track_manager
        )

        # Log track assignment stats
        n_assigned = sum(1 for t in track_manager.tracks if t.point_3d_idx >= 0)
        print(f"  Tracks with 3D points: {n_assigned}/{len(track_manager.tracks)}")

        # Incremental registration with next-best-view selection (Phase 3)
        print("Registering additional views...")
        registered = {init_i, init_j}
        unregistered = set(range(len(images))) - registered
        registrations_since_ba = 0
        ba_interval = 5

        while unregistered:
            # Phase 3: Next-best-view selection
            candidates = self._next_best_view(unregistered, points_3d, track_manager)
            if not candidates:
                break

            progress = False
            for img_idx, corr_count in candidates:
                if img_idx in registered:
                    continue

                pose, new_pts = self._register_image(
                    img_idx, all_kps, matches, poses, points_3d, K, track_manager
                )
                if pose is not None:
                    poses[img_idx] = pose
                    if len(new_pts) > 0:
                        points_3d = np.vstack([points_3d, new_pts])
                    registered.add(img_idx)
                    unregistered.discard(img_idx)
                    registrations_since_ba += 1
                    progress = True
                    print(f"  Registered image {img_idx} "
                          f"({corr_count} correspondences): "
                          f"total {len(points_3d)} points, "
                          f"{len(poses)} cameras")

                    # Phase 2: Periodic bundle adjustment (deferred to end
                    # to avoid corrupting coordinate frame during growth)
                    if registrations_since_ba >= ba_interval:
                        registrations_since_ba = 0
                    break  # Re-evaluate next-best-view after each registration

            if not progress:
                # Phase 3: Try re-initialization from unregistered cluster
                print("  Stalled -- trying re-initialization from unregistered images...")
                poses, points_3d, reinit_ok = self._reinitialize_from_unregistered(
                    unregistered, all_kps, matches, poses, points_3d, K,
                    track_manager
                )
                if reinit_ok:
                    # Update registered/unregistered sets
                    for img_idx in list(unregistered):
                        if img_idx in poses:
                            registered.add(img_idx)
                            unregistered.discard(img_idx)
                    continue  # Go back to main loop

                # BA + retry as last resort
                if self.config.bundle_adjust:
                    print("  Running BA before final retry...")
                    poses, points_3d = self._bundle_adjustment_full(
                        poses, points_3d, K, track_manager, all_kps
                    )
                    retry_progress = False
                    retry_candidates = self._next_best_view(
                        unregistered, points_3d, track_manager
                    )
                    for img_idx, corr_count in retry_candidates:
                        pose, new_pts = self._register_image(
                            img_idx, all_kps, matches, poses, points_3d, K,
                            track_manager
                        )
                        if pose is not None:
                            poses[img_idx] = pose
                            if len(new_pts) > 0:
                                points_3d = np.vstack([points_3d, new_pts])
                            registered.add(img_idx)
                            unregistered.discard(img_idx)
                            retry_progress = True
                            print(f"  Retry registered image {img_idx}: "
                                  f"total {len(points_3d)} points")
                    if not retry_progress:
                        break
                else:
                    break

        # Final bundle adjustment
        if self.config.bundle_adjust:
            print("Final bundle adjustment...")
            poses, points_3d = self._bundle_adjustment_full(
                poses, points_3d, K, track_manager, all_kps
            )

        print(f"Final: {len(points_3d)} 3D points, {len(poses)} cameras")

        # Save outputs
        cloud_path = str(Path(output_dir) / "sfm_points.ply")
        save_point_cloud(points_3d, cloud_path)

        # Attempt mesh reconstruction
        mesh_path = ""
        verts = np.zeros((0, 3))
        faces = np.zeros((0, 3), dtype=np.int32)
        if len(points_3d) > 10:
            try:
                verts, faces = point_cloud_to_mesh(points_3d, method="poisson")
                mesh_path = str(Path(output_dir) / "sfm_mesh.ply")
                save_mesh(verts, faces, mesh_path)
            except Exception as e:
                print(f"  Mesh reconstruction failed ({e}), using convex hull fallback.")
                import trimesh
                cloud = trimesh.PointCloud(points_3d)
                hull = cloud.convex_hull
                verts, faces = np.array(hull.vertices), np.array(hull.faces)
                mesh_path = str(Path(output_dir) / "sfm_mesh.ply")
                save_mesh(verts, faces, mesh_path)

        # Visualizations
        if visualize:
            cam_list = [poses[k] for k in sorted(poses.keys())]
            plot_point_cloud(points_3d,
                             save_path=str(Path(output_dir) / "sfm_cloud.png"))
            plot_cameras(cam_list, points=points_3d,
                         save_path=str(Path(output_dir) / "sfm_cameras.png"))

        # Save cameras
        import json
        cam_data = {
            "intrinsics": intrinsics.to_dict(),
            "poses": {str(k): poses[k].to_dict() for k in sorted(poses.keys())},
        }
        cam_json_path = str(Path(output_dir) / "sfm_cameras.json")
        with open(cam_json_path, "w") as f:
            json.dump(cam_data, f, indent=2)

        return ReconstructionResult(
            method="sfm",
            vertices=verts,
            faces=faces,
            point_cloud=points_3d,
            cameras=poses,
            mesh_path=mesh_path,
            auxiliary_paths={
                "point_cloud": cloud_path,
                "cameras_json": cam_json_path,
            },
        )
