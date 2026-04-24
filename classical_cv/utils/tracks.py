"""Feature track management using union-find for SfM pipelines."""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass
class Track:
    """A feature track across multiple images.

    Each track groups 2D feature observations that correspond to
    the same physical 3D point.
    """
    observations: Dict[int, int]  # {image_idx: keypoint_idx}
    point_3d_idx: int = -1        # -1 if not yet triangulated


class TrackManager:
    """Manages feature tracks using union-find over a flat index space.

    Feature k in image i maps to flat index: sum(kps_counts[:i]) + k.
    """

    def __init__(self, num_images: int, keypoints_per_image: List[int]):
        self.num_images = num_images
        self.kps_counts = keypoints_per_image
        self._offsets = []
        total = 0
        for c in keypoints_per_image:
            self._offsets.append(total)
            total += c
        self._n = total
        self._parent = list(range(self._n))
        self._rank = [0] * self._n
        self.tracks: List[Track] = []
        self._built = False

    def _flat_idx(self, img_idx: int, kp_idx: int) -> int:
        return self._offsets[img_idx] + kp_idx

    def _find(self, x: int) -> int:
        while self._parent[x] != x:
            self._parent[x] = self._parent[self._parent[x]]  # path compression
            x = self._parent[x]
        return x

    def _union(self, a: int, b: int):
        ra, rb = self._find(a), self._find(b)
        if ra == rb:
            return
        if self._rank[ra] < self._rank[rb]:
            ra, rb = rb, ra
        self._parent[rb] = ra
        if self._rank[ra] == self._rank[rb]:
            self._rank[ra] += 1

    def add_matches(self, img_i: int, img_j: int, matches):
        """Union features linked by matches between two images.

        Args:
            img_i, img_j: Image indices.
            matches: List of cv2.DMatch (queryIdx for img_i, trainIdx for img_j).
        """
        self._built = False
        for m in matches:
            a = self._flat_idx(img_i, m.queryIdx)
            b = self._flat_idx(img_j, m.trainIdx)
            self._union(a, b)

    def build_tracks(self, min_length: int = 2) -> List[Track]:
        """Build track list from union-find components.

        Args:
            min_length: Minimum number of observations for a valid track.

        Returns:
            List of Track objects (also stored as self.tracks).
        """
        # Group flat indices by root
        components: Dict[int, List[int]] = {}
        for idx in range(self._n):
            root = self._find(idx)
            components.setdefault(root, []).append(idx)

        self.tracks = []
        self._flat_to_track: Dict[int, int] = {}

        for root, members in components.items():
            observations = {}
            for flat_idx in members:
                # Recover (image_idx, kp_idx) from flat index
                img_idx = 0
                for oi in range(self.num_images):
                    if oi + 1 < self.num_images and flat_idx >= self._offsets[oi + 1]:
                        continue
                    img_idx = oi
                    break
                kp_idx = flat_idx - self._offsets[img_idx]
                # Only keep one observation per image (first wins)
                if img_idx not in observations:
                    observations[img_idx] = kp_idx

            if len(observations) >= min_length:
                track_idx = len(self.tracks)
                self.tracks.append(Track(observations=observations))
                for flat_idx in members:
                    self._flat_to_track[flat_idx] = track_idx

        self._built = True
        return self.tracks

    def assign_point_3d(self, track_idx: int, point_3d_idx: int):
        """Assign a 3D point index to a track."""
        self.tracks[track_idx].point_3d_idx = point_3d_idx

    def get_track_for_feature(self, img_idx: int, kp_idx: int) -> Optional[int]:
        """Return the track index for a feature, or None."""
        flat = self._flat_idx(img_idx, kp_idx)
        root = self._find(flat)
        return self._flat_to_track.get(root)

    def get_2d3d_correspondences(
        self, img_idx: int, keypoints, points_3d: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, List[int]]:
        """Gather all 2D-3D correspondences for an unregistered image.

        Looks at every track visible in img_idx that already has a
        triangulated 3D point.

        Args:
            img_idx: The image to query.
            keypoints: List of cv2.KeyPoint for this image.
            points_3d: Nx3 array of all 3D points.

        Returns:
            (pts_2d, pts_3d, track_indices) -- matched arrays and track indices.
        """
        pts_2d = []
        pts_3d_out = []
        track_indices = []

        for ti, track in enumerate(self.tracks):
            if img_idx not in track.observations:
                continue
            if track.point_3d_idx < 0:
                continue
            if track.point_3d_idx >= len(points_3d):
                continue
            kp_idx = track.observations[img_idx]
            pts_2d.append(keypoints[kp_idx].pt)
            pts_3d_out.append(points_3d[track.point_3d_idx])
            track_indices.append(ti)

        if not pts_2d:
            return np.zeros((0, 2)), np.zeros((0, 3)), []

        return np.array(pts_2d), np.array(pts_3d_out), track_indices

    def get_untriangulated_pairs(
        self, img_idx: int, other_idx: int, matches
    ) -> List[Tuple[int, int, int]]:
        """Find matched features between two images where neither has a 3D point yet.

        Returns list of (match_idx, track_idx_or_none, is_new) tuples for features
        that could be triangulated.
        """
        results = []
        for mi, m in enumerate(matches):
            if img_idx < other_idx:
                kp_new = m.queryIdx
                kp_other = m.trainIdx
            else:
                kp_new = m.trainIdx
                kp_other = m.queryIdx

            ti = self.get_track_for_feature(img_idx, kp_new)
            if ti is not None and self.tracks[ti].point_3d_idx >= 0:
                continue  # already has a 3D point
            results.append((mi, kp_new, kp_other))
        return results

    def count_correspondences(self, img_idx: int, points_3d: np.ndarray) -> int:
        """Count how many 2D-3D correspondences exist for an image."""
        count = 0
        for track in self.tracks:
            if img_idx in track.observations and 0 <= track.point_3d_idx < len(points_3d):
                count += 1
        return count
