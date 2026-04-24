"""Scale normalization -- assign each room a consistent metric scale so
different rooms in a building come out at proportional sizes in assembly.

SHARP produces relative depth; SfM scale estimates vary per room. Left
alone, the same-sized rooms come out wildly different in the assembled
PLY. This module computes a `scale_to_meters` factor per room and writes
it into `room_legend.json`. Downstream consumers (layout editor, floor
assembly) apply the scale on load.

Three scale sources, in priority order:

    user_wall_length  > user_ceiling  > ceiling_prior  > none

    user_wall_length: `--wall-length north=4.2` -- user says wall named
        "north" is 4.2 m. Scale = 4.2 / detected_wall_length. (v2)
    user_ceiling:     `--ceiling-height 2.5` -- user says the actual
        ceiling is 2.5 m. Scale = 2.5 / detected_ceiling.
    ceiling_prior:    default. Assume ceiling is ~2.7 m (US residential
        average). Scale = 2.7 / detected_ceiling.
    none:             `--no-scale-normalize`. No scale written; legacy
        behavior.

If the detected ceiling is implausible (< 1.8 m or > 4.5 m), confidence
drops to "low" so downstream tools can surface the anomaly.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

DEFAULT_CEILING_PRIOR: float = 2.7   # US residential average
CEILING_PLAUSIBLE_RANGE: Tuple[float, float] = (1.8, 4.5)
MAX_PLAUSIBLE_SCALE: float = 5.0     # reject scales > 5x as "corrupt input"


@dataclass
class ScaleBlock:
    """The per-room `scale` section written into `room_legend.json`."""
    scale_to_meters: float
    method: str             # "user_ceiling" | "prior_ceiling" | "user_wall_length" | "none"
    confidence: str         # "high" | "medium" | "low"
    reference_value: float  # the real-world value used (e.g., 2.7)
    reference_what: str     # e.g., "ceiling_height"
    detected_value: float   # the scanned value that was scaled to reference_value
    warning: Optional[str] = None

    def to_dict(self) -> dict:
        d = {
            "scale_to_meters": round(self.scale_to_meters, 6),
            "method": self.method,
            "confidence": self.confidence,
            "reference_value": self.reference_value,
            "reference_what": self.reference_what,
            "detected_value": self.detected_value,
        }
        if self.warning:
            d["warning"] = self.warning
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "ScaleBlock":
        return cls(
            scale_to_meters=float(d["scale_to_meters"]),
            method=d["method"],
            confidence=d["confidence"],
            reference_value=float(d["reference_value"]),
            reference_what=d["reference_what"],
            detected_value=float(d.get("detected_value", 0.0)),
            warning=d.get("warning"),
        )


def compute_scale_to_meters(
    detected_ceiling: float,
    user_ceiling: Optional[float] = None,
    prior_ceiling: float = DEFAULT_CEILING_PRIOR,
) -> ScaleBlock:
    """Compute `scale_to_meters` and supporting metadata from an observed
    ceiling height.

    Args:
        detected_ceiling: Ceiling height reported by the mesh-from-images
            pipeline (raw scan units).
        user_ceiling: If set, use this as the real ceiling height. Takes
            priority over the prior.
        prior_ceiling: Fallback assumption. Default 2.7 m.

    Returns:
        ScaleBlock. If `detected_ceiling <= 0`, method = "none" and
        scale = 1.0 so no normalization is applied.
    """
    if detected_ceiling is None or detected_ceiling <= 0:
        return ScaleBlock(
            scale_to_meters=1.0, method="none", confidence="low",
            reference_value=0.0, reference_what="ceiling_height",
            detected_value=float(detected_ceiling or 0.0),
            warning="detected ceiling missing or non-positive",
        )

    if user_ceiling is not None and user_ceiling > 0:
        target = float(user_ceiling)
        method = "user_ceiling"
        confidence = "high"
    else:
        target = float(prior_ceiling)
        method = "prior_ceiling"
        confidence = "medium"

    scale = target / float(detected_ceiling)

    # Flag wildly unreasonable ceilings
    warning = None
    lo, hi = CEILING_PLAUSIBLE_RANGE
    if detected_ceiling < lo or detected_ceiling > hi:
        warning = (f"detected ceiling {detected_ceiling:.2f} m outside "
                   f"plausible range [{lo}, {hi}] -- scale may be unreliable")
        confidence = "low"
    if scale > MAX_PLAUSIBLE_SCALE or scale < 1.0 / MAX_PLAUSIBLE_SCALE:
        warning = (warning + "; " if warning else "") + \
                  (f"scale_to_meters={scale:.2f} outside "
                   f"[1/{MAX_PLAUSIBLE_SCALE}, {MAX_PLAUSIBLE_SCALE}] -- check input")
        confidence = "low"

    return ScaleBlock(
        scale_to_meters=float(scale),
        method=method,
        confidence=confidence,
        reference_value=target,
        reference_what="ceiling_height",
        detected_value=float(detected_ceiling),
        warning=warning,
    )


def add_scale_to_legend(
    legend: Dict,
    user_ceiling: Optional[float] = None,
    prior_ceiling: float = DEFAULT_CEILING_PRIOR,
    normalize: bool = True,
) -> Dict:
    """Compute scale_to_meters for a room legend and attach the scale
    block under `legend["scale"]`.

    Args:
        legend: room legend dict (from `build_room_legend`).
        user_ceiling: if set, use as the real ceiling height.
        prior_ceiling: fallback real ceiling height. Default 2.7 m.
        normalize: if False, write method="none" (no normalization).

    Returns:
        The same legend dict, mutated in place with a `scale` block.
    """
    if not normalize:
        legend["scale"] = ScaleBlock(
            scale_to_meters=1.0, method="none", confidence="high",
            reference_value=0.0, reference_what="ceiling_height",
            detected_value=float(legend.get("room", {}).get("room_height", 0.0)),
        ).to_dict()
        return legend

    detected = float(legend.get("room", {}).get("room_height", 0.0))
    block = compute_scale_to_meters(
        detected_ceiling=detected,
        user_ceiling=user_ceiling,
        prior_ceiling=prior_ceiling,
    )
    legend["scale"] = block.to_dict()
    return legend


def read_scale_from_legend(legend_or_path) -> float:
    """Return the `scale_to_meters` factor from a legend dict or file path.

    Returns 1.0 if missing (backward compatible with older legends).
    """
    if isinstance(legend_or_path, (str, Path)):
        try:
            with open(str(legend_or_path)) as f:
                legend = json.load(f)
        except Exception:
            return 1.0
    else:
        legend = legend_or_path or {}
    scale_block = legend.get("scale", {}) or {}
    try:
        return float(scale_block.get("scale_to_meters", 1.0))
    except (TypeError, ValueError):
        return 1.0


def scale_override_from_cli(spec: str) -> Tuple[str, float]:
    """Parse a `--scale-override room_id=VALUE` token.

    Raises ValueError on malformed input.
    """
    if "=" not in spec:
        raise ValueError(
            f"--scale-override expects 'room_id=VALUE', got: {spec!r}")
    room_id, value = spec.split("=", 1)
    return room_id.strip(), float(value)
