"""Ingest an ARKit capture session into the Mac pipeline.

The ARKit iOS app (see `arkit_capture/`) emits a `sfm_cameras.json`
that is *already* schema-compatible with the pipeline's SfM export --
same `intrinsics` + `poses` fields used by COLMAP export. This module
provides:

    1. Validation helpers for an ARKit-format JSON (ensures it's well
       formed before the pipeline tries to use it).
    2. A fallback converter for ARKit exports that come in camera-to-world
       form (if the Swift side didn't do the conversion) -- flipped into
       the world-to-camera convention the pipeline expects.
    3. A small CLI for convenience.

The expected on-disk layout of an ARKit session after unzipping:

    _input_imgs/my_session/
        photo_000.jpg
        photo_001.jpg
        ...
        sfm_cameras.json

and the pipeline is invoked as:

    python3 runners/run_sharp_assembly.py \
        --input _input_imgs/my_session/ \
        --sfm-json _input_imgs/my_session/sfm_cameras.json \
        --skip-sfm
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


def validate_arkit_export(data: dict) -> Tuple[bool, str]:
    """Return (ok, reason) after a lightweight schema check.

    Does NOT verify the geometry is sensible -- just that the required
    keys are present and have the right shapes.
    """
    if not isinstance(data, dict):
        return False, "top-level JSON is not an object"
    if data.get("source") != "arkit":
        # Not fatal -- accept any source, but warn
        pass
    intr = data.get("intrinsics")
    if not isinstance(intr, dict):
        return False, "missing or invalid `intrinsics` object"
    for k in ("fx", "fy", "cx", "cy", "width", "height"):
        if k not in intr:
            return False, f"intrinsics missing key: {k}"

    poses = data.get("poses")
    if not isinstance(poses, dict):
        return False, "missing or invalid `poses` object"
    if not poses:
        return False, "no poses -- empty session"

    for key, pose in poses.items():
        if not isinstance(pose, dict):
            return False, f"pose {key!r} is not an object"
        R = pose.get("R")
        t = pose.get("t")
        if not (isinstance(R, list) and len(R) == 3
                and all(isinstance(row, list) and len(row) == 3 for row in R)):
            return False, f"pose {key!r}: R must be a 3x3 list"
        if not (isinstance(t, list) and len(t) == 3):
            return False, f"pose {key!r}: t must be length 3"

    return True, "ok"


def invert_c2w_to_w2c(R_c2w: np.ndarray, t_c2w: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Convert a camera-to-world (R, t) pair into the world-to-camera
    convention the pipeline expects.

        R_w2c = R_c2w.T
        t_w2c = -R_c2w.T @ t_c2w

    `R_c2w` is (3, 3); `t_c2w` is (3,) or (3, 1). Returns shapes
    matching the pipeline: R is (3, 3), t is (3,).
    """
    R_c2w = np.asarray(R_c2w, dtype=np.float64).reshape(3, 3)
    t_c2w = np.asarray(t_c2w, dtype=np.float64).reshape(3)
    R_w2c = R_c2w.T
    t_w2c = -R_w2c @ t_c2w
    return R_w2c, t_w2c


def normalize_arkit_export(
    data: dict,
    convention: str = "auto",
) -> dict:
    """Return a copy of `data` with poses in world-to-camera convention.

    Args:
        data: parsed JSON from an ARKit session.
        convention: one of
            - "w2c" (already in pipeline convention; no change)
            - "c2w" (ARKit native; invert to w2c)
            - "auto" (use data["arkit"]["convention"] if present, else "w2c")

    The Swift SessionExport writes w2c directly, so "auto" defaults to
    w2c when the marker is missing. If a future tool emits c2w by
    accident this function can fix it post-hoc.
    """
    out = dict(data)  # shallow copy -- we'll rewrite `poses`
    if convention == "auto":
        convention = (data.get("arkit", {}).get("convention")
                      or "w2c").lower()
    if convention not in ("w2c", "c2w"):
        raise ValueError(f"invalid convention: {convention!r}")

    if convention == "w2c":
        return out

    new_poses: Dict[str, dict] = {}
    for key, pose in (data.get("poses") or {}).items():
        R = np.array(pose["R"], dtype=np.float64)
        t = np.array(pose["t"], dtype=np.float64)
        Rn, tn = invert_c2w_to_w2c(R, t)
        new_poses[key] = {"R": Rn.tolist(), "t": tn.tolist()}
    out["poses"] = new_poses
    # Mark conversion for debugging
    arkit = dict(out.get("arkit") or {})
    arkit["converted_from_c2w"] = True
    out["arkit"] = arkit
    return out


def load_arkit_json(path: str, convention: str = "auto") -> dict:
    """Read + validate + normalize an ARKit export file."""
    with open(path) as f:
        data = json.load(f)
    ok, reason = validate_arkit_export(data)
    if not ok:
        raise ValueError(f"invalid ARKit export at {path}: {reason}")
    return normalize_arkit_export(data, convention=convention)


def write_pipeline_sfm_json(arkit_data: dict, output_path: str) -> str:
    """Write an ARKit export as `sfm_cameras.json` the pipeline can use.

    For the MVP the schema is already compatible, so this is effectively
    just a pretty-print / strip-extras pass that produces a clean file.
    """
    pipeline_data = {
        "intrinsics": arkit_data["intrinsics"],
        "poses": arkit_data["poses"],
        "source": arkit_data.get("source", "arkit"),
    }
    # Preserve arkit session metadata if present (ignored by the pipeline
    # but useful to keep for debugging).
    if "arkit" in arkit_data:
        pipeline_data["arkit"] = arkit_data["arkit"]
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(pipeline_data, f, indent=2)
    return output_path


# -- CLI ----------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="Validate / normalize an ARKit capture session JSON "
                    "and optionally emit a pipeline sfm_cameras.json.")
    parser.add_argument("--input", "-i", required=True,
                        help="Path to the ARKit session sfm_cameras.json "
                             "(or arkit_session.json).")
    parser.add_argument("--output", "-o", default=None,
                        help="If set, write the normalized JSON to this "
                             "path. Otherwise just validate and report.")
    parser.add_argument("--convention", default="auto",
                        choices=["auto", "w2c", "c2w"],
                        help="Pose convention in the input file "
                             "(default: auto-detect).")
    args = parser.parse_args()

    data = load_arkit_json(args.input, convention=args.convention)
    print(f" {args.input}: {len(data['poses'])} poses, "
          f"intrinsics {data['intrinsics']['width']}x{data['intrinsics']['height']}")

    if args.output:
        path = write_pipeline_sfm_json(data, args.output)
        print(f"Wrote pipeline-compatible sfm_cameras.json -> {path}")


if __name__ == "__main__":
    main()
