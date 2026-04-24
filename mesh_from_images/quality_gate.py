"""Per-frame quality scoring and accept/reject gating."""

import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List

from .room_bounds import is_inside_room


@dataclass
class FrameQuality:
    frame_idx: int
    n_total: int
    n_structural: int
    n_object: int
    n_inside: int
    n_outside: int
    accepted: bool
    reason: str = ""

    def to_dict(self) -> dict:
        return {
            "frame_idx": self.frame_idx,
            "n_total": self.n_total,
            "n_structural": self.n_structural,
            "n_object": self.n_object,
            "n_inside": self.n_inside,
            "n_outside": self.n_outside,
            "outside_ratio": round(self.n_outside / max(self.n_total, 1), 3),
            "accepted": self.accepted,
            "reason": self.reason,
        }


def evaluate_frame(
    xyz: np.ndarray,
    is_structural: np.ndarray,
    R_manhattan: np.ndarray,
    bounds_min: np.ndarray,
    bounds_max: np.ndarray,
    frame_idx: int,
    n_correspondences: int,
    min_inside_count: int = 500,
    outside_room_reject: float = 0.99,
    min_correspondences: int = 20,
) -> FrameQuality:
    """Evaluate whether a frame's Gaussians should be accepted.

    SHARP generates large numbers of background Gaussians (through windows,
    far walls, etc.), so even well-posed frames typically have 90-99% of
    Gaussians outside the room bounds.  The primary acceptance criterion is
    therefore *absolute count* of inside Gaussians (min_inside_count), not
    the outside fraction.  The fraction-based check (outside_room_reject)
    serves only as a hard safety net for catastrophically bad poses.

    Args:
        xyz: (N, 3) Gaussian centers in world frame (after transform).
        is_structural: (N,) bool mask.
        R_manhattan: (3, 3) Manhattan rotation.
        bounds_min: (3,) room lower bounds.
        bounds_max: (3,) room upper bounds.
        frame_idx: Image index for reporting.
        n_correspondences: Number of SfM scale correspondences.
        min_inside_count: Accept if at least this many Gaussians are inside.
        outside_room_reject: Hard reject if this fraction outside (bad pose).
        min_correspondences: Minimum correspondences to trust pose.

    Returns:
        FrameQuality with accept/reject decision.
    """
    n_total = len(xyz)
    n_structural = int(is_structural.sum())
    n_object = n_total - n_structural

    # Check room containment
    inside = is_inside_room(xyz, R_manhattan, bounds_min, bounds_max)
    n_inside = int(inside.sum())
    n_outside = n_total - n_inside

    # Decision 1: correspondence count (pose reliability)
    if n_correspondences < min_correspondences:
        return FrameQuality(
            frame_idx=frame_idx,
            n_total=n_total,
            n_structural=n_structural,
            n_object=n_object,
            n_inside=n_inside,
            n_outside=n_outside,
            accepted=False,
            reason=f"too few correspondences ({n_correspondences} < {min_correspondences})",
        )

    # Decision 2: hard reject if virtually nothing is inside (bad pose)
    outside_ratio = n_outside / max(n_total, 1)
    if outside_ratio > outside_room_reject:
        return FrameQuality(
            frame_idx=frame_idx,
            n_total=n_total,
            n_structural=n_structural,
            n_object=n_object,
            n_inside=n_inside,
            n_outside=n_outside,
            accepted=False,
            reason=f"too many outside room ({outside_ratio:.1%} > {outside_room_reject:.0%})",
        )

    # Decision 3: need a minimum number of inside Gaussians to be useful
    if n_inside < min_inside_count:
        return FrameQuality(
            frame_idx=frame_idx,
            n_total=n_total,
            n_structural=n_structural,
            n_object=n_object,
            n_inside=n_inside,
            n_outside=n_outside,
            accepted=False,
            reason=f"too few inside room ({n_inside} < {min_inside_count})",
        )

    return FrameQuality(
        frame_idx=frame_idx,
        n_total=n_total,
        n_structural=n_structural,
        n_object=n_object,
        n_inside=n_inside,
        n_outside=n_outside,
        accepted=True,
        reason="passed",
    )
