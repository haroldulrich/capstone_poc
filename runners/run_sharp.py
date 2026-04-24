#!/usr/bin/env python3
"""
SHARP Runner -- Single-image to 3D Gaussian Splat (.ply)

Wraps Apple's SHARP CLI (https://github.com/apple/ml-sharp) which runs
locally on Apple Silicon via MPS. Produces .ply Gaussian splat files.

SHARP requires Python 3.13 + PyTorch 2.8, so it lives in a separate
conda env ('sharp3d'). This script calls the `sharp` binary via subprocess
and is compatible with the main project's Python 3.10 environment.

Usage:
    python run_sharp.py --image _input_imgs/doggy.png
    python run_sharp.py --image photo.jpg --output ./my_outputs
"""

import argparse
import os
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def find_sharp_binary():
    """Locate the sharp CLI binary.

    Checks:
    1. On the current PATH (works if sharp3d env is active)
    2. Inside the sharp3d conda environment
    """
    # Check PATH first
    sharp_path = shutil.which("sharp")
    if sharp_path:
        return sharp_path

    # Try to find it in the sharp3d conda env
    try:
        result = subprocess.run(
            ["conda", "info", "--base"],
            capture_output=True, text=True, check=True,
        )
        conda_base = result.stdout.strip()
        candidate = Path(conda_base) / "envs" / "sharp3d" / "bin" / "sharp"
        if candidate.exists():
            return str(candidate)
    except (subprocess.CalledProcessError, FileNotFoundError):
        pass

    return None


def _peak_rss_mb() -> float:
    """Peak RSS in MB."""
    usage = resource.getrusage(resource.RUSAGE_SELF)
    if sys.platform == "darwin":
        return usage.ru_maxrss / (1024 * 1024)
    return usage.ru_maxrss / 1024


SUBPROCESS_TIMEOUT = 600  # 10 minutes -- prevents hung GPU jobs from running forever


def run_sharp(image_path: str, output_dir: str, *, _exit_on_error: bool = True) -> dict:
    """Run SHARP predict on a single image.

    Returns a standardised result dict with timing, output files, and status.
    SHARP's `predict -i` expects a directory of images, so we create a
    temporary directory containing a symlink to the input image.
    """
    image_path = Path(image_path).resolve()
    if not image_path.exists():
        msg = f"Image not found: {image_path}"
        if _exit_on_error:
            print(f"Error: {msg}")
            sys.exit(1)
        return {"method": "sharp", "input": str(image_path), "success": False, "error": msg}

    sharp_bin = find_sharp_binary()
    if not sharp_bin:
        msg = "'sharp' CLI not found. Run setup_sharp.sh first."
        if _exit_on_error:
            print(f"Error: {msg}")
            sys.exit(1)
        return {"method": "sharp", "input": str(image_path), "success": False, "error": msg}

    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    mem_before = _peak_rss_mb()
    t0 = time.perf_counter()

    # SHARP expects a directory as input -- create a temp dir with a symlink
    with tempfile.TemporaryDirectory(prefix="sharp_input_") as tmpdir:
        link_path = Path(tmpdir) / image_path.name
        link_path.symlink_to(image_path)

        cmd = [
            sharp_bin, "predict",
            "-i", str(tmpdir),
            "-o", str(output_dir),
        ]

        # Use local model if registered (avoids CDN dependency)
        try:
            _project_root = str(Path(__file__).resolve().parent.parent)
            if _project_root not in sys.path:
                sys.path.insert(0, _project_root)
            from utils.model_registry import get_checkpoint_path
            local_ckpt = get_checkpoint_path("sharp")
            if local_ckpt and Path(local_ckpt).exists():
                cmd.extend(["-c", local_ckpt])
                print(f"Using local model: {Path(local_ckpt).name}")
        except Exception:
            pass  # Fall back to CDN download

        print(f"Running: {' '.join(cmd)}")
        print(f"Input image: {image_path}")
        print(f"Output directory: {output_dir}")
        print()

        try:
            subprocess.run(cmd, check=True, text=True, timeout=SUBPROCESS_TIMEOUT)
        except subprocess.TimeoutExpired:
            msg = f"SHARP timed out after {SUBPROCESS_TIMEOUT}s -- killed to prevent system hang"
            if _exit_on_error:
                print(f"Error: {msg}")
                sys.exit(1)
            return {"method": "sharp", "input": str(image_path), "success": False, "error": msg}
        except subprocess.CalledProcessError as e:
            msg = f"SHARP exited with code {e.returncode}"
            if _exit_on_error:
                print(f"Error: {msg}")
                sys.exit(e.returncode)
            return {"method": "sharp", "input": str(image_path), "success": False, "error": msg}

    elapsed = time.perf_counter() - t0
    mem_after = _peak_rss_mb()

    # Collect output files
    output_files = sorted(str(p) for p in output_dir.rglob("*.ply"))

    print(f"\nDone! Output saved to: {output_dir}")
    print("\nTo view the Gaussian splat (.ply):")
    print("  - Use a splat viewer such as https://antimatter15.com/splat/")
    print("  - Or open the .ply file in Blender or MeshLab")

    return {
        "method": "sharp",
        "input": str(image_path),
        "output_dir": str(output_dir),
        "output_files": output_files,
        "timing": {"total_s": round(elapsed, 2)},
        "peak_rss_mb": round(mem_after, 1),
        "rss_delta_mb": round(mem_after - mem_before, 1),
        "success": True,
    }


def main():
    parser = argparse.ArgumentParser(
        description="SHARP: Single-image to 3D Gaussian Splat (Apple Silicon)"
    )
    parser.add_argument(
        "--image", "-i",
        required=True,
        help="Path to input image",
    )
    parser.add_argument(
        "--output", "-o",
        default=None,
        help="Output directory (default: ./_sharp_outputs/<image_stem>/)",
    )

    args = parser.parse_args()

    image_stem = Path(args.image).stem
    output_dir = args.output or f"./_sharp_outputs/{image_stem}"

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from preflight import run_preflight, prompt_if_unhealthy

    snapshot = run_preflight("sharp", {
        "image": str(image_stem),
        "output_dir": output_dir,
        "timeout": SUBPROCESS_TIMEOUT,
    })
    if not prompt_if_unhealthy(snapshot):
        sys.exit(1)

    run_sharp(args.image, output_dir)

    from utils.run_logger import log_run
    log_run("sharp", {
        "image": str(image_stem),
    }, config={
        "output_dir": output_dir,
    }, output_dir=output_dir, system_health=True)


if __name__ == "__main__":
    main()
