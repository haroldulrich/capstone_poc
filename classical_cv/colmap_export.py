"""Convert COLMAP sparse reconstruction to the pipeline's sfm_cameras.json + sfm_points.ply format.

COLMAP text format (produced by `colmap model_converter --output_type TXT`):
    cameras.txt  -- camera model (SIMPLE_PINHOLE, PINHOLE, etc.)
    images.txt   -- per-image quaternion (qw,qx,qy,qz) + translation (tx,ty,tz) + filename
    points3D.txt -- 3D points with XYZ, RGB, reprojection error, track

Convention:
    COLMAP stores world-to-camera transforms: X_cam = R @ X_world + t
    This matches our CameraPose convention exactly.
"""

import json
import numpy as np
from pathlib import Path
from typing import Dict, Optional, Tuple

from .utils.camera import CameraIntrinsics, CameraPose


def quaternion_to_rotation_matrix(qw: float, qx: float, qy: float, qz: float) -> np.ndarray:
    """Convert quaternion (w, x, y, z) to 3x3 rotation matrix.

    COLMAP uses Hamilton convention: q = qw + qx*i + qy*j + qz*k
    """
    # Normalize
    n = np.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    qw, qx, qy, qz = qw / n, qx / n, qy / n, qz / n

    R = np.array([
        [1 - 2*(qy*qy + qz*qz), 2*(qx*qy - qz*qw),     2*(qx*qz + qy*qw)],
        [2*(qx*qy + qz*qw),     1 - 2*(qx*qx + qz*qz),  2*(qy*qz - qx*qw)],
        [2*(qx*qz - qy*qw),     2*(qy*qz + qx*qw),       1 - 2*(qx*qx + qy*qy)],
    ], dtype=np.float64)
    return R


def parse_colmap_cameras(cameras_path: Path) -> Dict[int, dict]:
    """Parse cameras.txt -> {camera_id: {model, width, height, params}}.

    Supported models:
        SIMPLE_PINHOLE: f, cx, cy
        PINHOLE: fx, fy, cx, cy
        SIMPLE_RADIAL: f, cx, cy, k1
        RADIAL: f, cx, cy, k1, k2
        OPENCV: fx, fy, cx, cy, k1, k2, p1, p2
    """
    cameras = {}
    with open(cameras_path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            cam_id = int(parts[0])
            model = parts[1]
            width = int(parts[2])
            height = int(parts[3])
            params = [float(p) for p in parts[4:]]
            cameras[cam_id] = {
                "model": model,
                "width": width,
                "height": height,
                "params": params,
            }
    return cameras


def colmap_camera_to_intrinsics(cam: dict) -> CameraIntrinsics:
    """Convert a COLMAP camera dict to CameraIntrinsics."""
    model = cam["model"]
    params = cam["params"]
    w, h = cam["width"], cam["height"]

    if model == "SIMPLE_PINHOLE":
        f, cx, cy = params[0], params[1], params[2]
        return CameraIntrinsics(fx=f, fy=f, cx=cx, cy=cy, width=w, height=h)
    elif model == "PINHOLE":
        fx, fy, cx, cy = params[0], params[1], params[2], params[3]
        return CameraIntrinsics(fx=fx, fy=fy, cx=cx, cy=cy, width=w, height=h)
    elif model in ("SIMPLE_RADIAL", "RADIAL"):
        f, cx, cy = params[0], params[1], params[2]
        return CameraIntrinsics(fx=f, fy=f, cx=cx, cy=cy, width=w, height=h)
    elif model == "OPENCV":
        fx, fy, cx, cy = params[0], params[1], params[2], params[3]
        return CameraIntrinsics(fx=fx, fy=fy, cx=cx, cy=cy, width=w, height=h)
    else:
        # Fallback: assume first param is focal length
        f = params[0]
        cx = w / 2.0
        cy = h / 2.0
        return CameraIntrinsics(fx=f, fy=f, cx=cx, cy=cy, width=w, height=h)


def parse_colmap_images(images_path: Path) -> Dict[str, dict]:
    """Parse images.txt -> {filename: {qw,qx,qy,qz, tx,ty,tz, camera_id, image_id}}.

    images.txt has pairs of lines per image:
        Line 1: IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME
        Line 2: POINTS2D[] as (X, Y, POINT3D_ID) -- we skip this
    """
    images = {}
    with open(images_path) as f:
        lines = [l.strip() for l in f if l.strip() and not l.startswith("#")]

    # Lines come in pairs: pose line, then 2D points line
    for i in range(0, len(lines), 2):
        parts = lines[i].split()
        image_id = int(parts[0])
        qw, qx, qy, qz = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
        tx, ty, tz = float(parts[5]), float(parts[6]), float(parts[7])
        camera_id = int(parts[8])
        # COLMAP may store relative paths (e.g. ../../../dir/frame.png) when
        # using symlinked image directories. Extract just the filename.
        name = Path(parts[9]).name

        images[name] = {
            "image_id": image_id,
            "qw": qw, "qx": qx, "qy": qy, "qz": qz,
            "tx": tx, "ty": ty, "tz": tz,
            "camera_id": camera_id,
        }
    return images


def parse_colmap_points3d(points_path: Path) -> np.ndarray:
    """Parse points3D.txt -> (N, 3) world-space points.

    Each line: POINT3D_ID X Y Z R G B ERROR TRACK[] ...
    """
    points = []
    colors = []
    with open(points_path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            x, y, z = float(parts[1]), float(parts[2]), float(parts[3])
            r, g, b = int(parts[4]), int(parts[5]), int(parts[6])
            points.append([x, y, z])
            colors.append([r, g, b])

    if not points:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.uint8)
    return np.array(points, dtype=np.float64), np.array(colors, dtype=np.uint8)


def convert_colmap_to_sfm(
    model_dir: str,
    image_dir: str,
    output_dir: str,
    *,
    colmap_bin: Optional[str] = None,
) -> Tuple[str, str]:
    """Convert COLMAP sparse model to pipeline sfm_cameras.json + sfm_points.ply.

    Args:
        model_dir: Path to COLMAP sparse model (contains cameras.bin, images.bin, points3D.bin)
        image_dir: Path to input images (to build index -> filename mapping)
        output_dir: Where to write sfm_cameras.json and sfm_points.ply

    Returns:
        (sfm_cameras_json_path, sfm_points_ply_path)
    """
    import subprocess
    import shutil

    model_dir = Path(model_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Convert COLMAP binary to text format
    txt_dir = model_dir / "txt"
    txt_dir.mkdir(exist_ok=True)

    if colmap_bin is None:
        colmap_bin = shutil.which("colmap") or "/opt/homebrew/bin/colmap"

    # Check if text files already exist
    cameras_txt = txt_dir / "cameras.txt"
    images_txt = txt_dir / "images.txt"
    points3d_txt = txt_dir / "points3D.txt"

    if not cameras_txt.exists():
        print(f"Converting COLMAP model to text format...")
        subprocess.run([
            colmap_bin, "model_converter",
            "--input_path", str(model_dir),
            "--output_path", str(txt_dir),
            "--output_type", "TXT",
        ], check=True, timeout=60)

    # Step 2: Parse COLMAP text files
    cameras = parse_colmap_cameras(cameras_txt)
    images = parse_colmap_images(images_txt)
    points_3d, point_colors = parse_colmap_points3d(points3d_txt)

    print(f"COLMAP model: {len(cameras)} camera(s), {len(images)} registered images, "
          f"{len(points_3d)} 3D points")

    # Step 3: Build filename -> image index mapping (same ordering as the pipeline uses)
    img_path = Path(image_dir)
    img_files = sorted(
        list(img_path.glob("*.png"))
        + list(img_path.glob("*.jpg"))
        + list(img_path.glob("*.jpeg"))
        + list(img_path.glob("*.heic"))
    )
    filename_to_idx = {f.name: i for i, f in enumerate(img_files)}

    # Step 4: Get intrinsics from the first camera (single_camera mode)
    first_cam = cameras[min(cameras.keys())]
    intrinsics = colmap_camera_to_intrinsics(first_cam)

    # Step 5: Build pose dict keyed by image index
    poses = {}
    unmatched = []
    for filename, img_data in images.items():
        if filename not in filename_to_idx:
            unmatched.append(filename)
            continue

        idx = filename_to_idx[filename]
        R = quaternion_to_rotation_matrix(
            img_data["qw"], img_data["qx"], img_data["qy"], img_data["qz"]
        )
        t = np.array([img_data["tx"], img_data["ty"], img_data["tz"]], dtype=np.float64)
        poses[idx] = CameraPose(R=R, t=t.reshape(3, 1))

    if unmatched:
        print(f"  Warning: {len(unmatched)} COLMAP images not found in {image_dir}: "
              f"{unmatched[:3]}...")

    print(f"Mapped {len(poses)}/{len(img_files)} images to pipeline indices")

    # Step 6: Write sfm_cameras.json
    cam_data = {
        "intrinsics": intrinsics.to_dict(),
        "poses": {str(k): poses[k].to_dict() for k in sorted(poses.keys())},
        "source": "colmap",
        "colmap_model": str(model_dir),
        "num_colmap_images": len(images),
        "num_colmap_points": len(points_3d),
    }
    cameras_json_path = str(output_dir / "sfm_cameras.json")
    with open(cameras_json_path, "w") as f:
        json.dump(cam_data, f, indent=2)
    print(f"Saved camera poses -> {cameras_json_path}")

    # Step 7: Write sfm_points.ply (colored point cloud)
    points_ply_path = str(output_dir / "sfm_points.ply")
    _save_colored_ply(points_3d, point_colors, points_ply_path)
    print(f"Saved point cloud ({len(points_3d)} points) -> {points_ply_path}")

    return cameras_json_path, points_ply_path


def convert_all_colmap_models(
    sparse_parent: str,
    image_dir: str,
    output_dir: str,
    *,
    colmap_bin: Optional[str] = None,
) -> Tuple[str, str]:
    """Convert all COLMAP sub-reconstructions and merge into one pipeline output.

    COLMAP often produces multiple sub-reconstructions (sparse/0/, sparse/1/, etc.)
    when it can't bridge all images into a single model. This function:
    1. Converts each sub-model to text format
    2. Uses the largest model as the primary coordinate frame
    3. Includes poses from secondary models tagged with their model index
    4. Merges all 3D points into one point cloud

    The primary model's poses are used directly. Secondary model poses are included
    with a warning that they're in a different coordinate frame -- downstream consumers
    should be aware that these frames may need alignment.

    Args:
        sparse_parent: Path to COLMAP sparse/ directory containing sub-models (0/, 1/, ...)
        image_dir: Path to input images
        output_dir: Where to write merged sfm_cameras.json and sfm_points.ply

    Returns:
        (sfm_cameras_json_path, sfm_points_ply_path)
    """
    import subprocess
    import shutil

    sparse_parent = Path(sparse_parent)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if colmap_bin is None:
        colmap_bin = shutil.which("colmap") or "/opt/homebrew/bin/colmap"

    # Find all sub-models
    model_dirs = sorted(sparse_parent.glob("[0-9]*"))
    if not model_dirs:
        raise FileNotFoundError(f"No COLMAP models found in {sparse_parent}")

    # Sort by images.bin size (proxy for most registered images) -- largest first
    model_dirs.sort(
        key=lambda d: (d / "images.bin").stat().st_size if (d / "images.bin").exists() else 0,
        reverse=True,
    )

    # Build filename -> image index mapping
    img_path = Path(image_dir)
    img_files = sorted(
        list(img_path.glob("*.png"))
        + list(img_path.glob("*.jpg"))
        + list(img_path.glob("*.jpeg"))
        + list(img_path.glob("*.heic"))
    )
    filename_to_idx = {f.name: i for i, f in enumerate(img_files)}

    all_poses = {}
    all_points = []
    all_colors = []
    intrinsics = None
    model_info = []

    for model_idx, model_dir in enumerate(model_dirs):
        # Convert to text
        txt_dir = model_dir / "txt"
        txt_dir.mkdir(exist_ok=True)
        cameras_txt = txt_dir / "cameras.txt"

        if not cameras_txt.exists():
            subprocess.run([
                colmap_bin, "model_converter",
                "--input_path", str(model_dir),
                "--output_path", str(txt_dir),
                "--output_type", "TXT",
            ], check=True, timeout=60)

        cameras = parse_colmap_cameras(cameras_txt)
        images = parse_colmap_images(txt_dir / "images.txt")
        points_3d, point_colors = parse_colmap_points3d(txt_dir / "points3D.txt")

        # Use first model's intrinsics
        if intrinsics is None and cameras:
            first_cam = cameras[min(cameras.keys())]
            intrinsics = colmap_camera_to_intrinsics(first_cam)

        # Map filenames to pipeline indices
        model_poses = {}
        for filename, img_data in images.items():
            if filename not in filename_to_idx:
                continue
            idx = filename_to_idx[filename]
            if idx in all_poses:
                continue  # Already registered in a higher-priority model

            R = quaternion_to_rotation_matrix(
                img_data["qw"], img_data["qx"], img_data["qy"], img_data["qz"]
            )
            t = np.array([img_data["tx"], img_data["ty"], img_data["tz"]], dtype=np.float64)
            model_poses[idx] = CameraPose(R=R, t=t.reshape(3, 1))

        is_primary = model_idx == 0
        label = "primary" if is_primary else f"secondary (model {model_dir.name})"
        print(f"  Model {model_dir.name} ({label}): {len(images)} images, "
              f"{len(points_3d)} points -> {len(model_poses)} new pipeline poses")

        all_poses.update(model_poses)

        # Only include points from primary model (secondary models are in different coord frame)
        if is_primary:
            all_points.append(points_3d)
            all_colors.append(point_colors)

        model_info.append({
            "model_dir": str(model_dir),
            "num_images": len(images),
            "num_points": len(points_3d),
            "num_new_poses": len(model_poses),
            "is_primary": is_primary,
        })

    # Merge points
    if all_points:
        merged_points = np.concatenate(all_points, axis=0)
        merged_colors = np.concatenate(all_colors, axis=0)
    else:
        merged_points = np.zeros((0, 3), dtype=np.float64)
        merged_colors = np.zeros((0, 3), dtype=np.uint8)

    print(f"Total: {len(all_poses)}/{len(img_files)} images mapped, "
          f"{len(merged_points)} 3D points")

    # Write outputs
    cam_data = {
        "intrinsics": intrinsics.to_dict() if intrinsics else {},
        "poses": {str(k): all_poses[k].to_dict() for k in sorted(all_poses.keys())},
        "source": "colmap_merged",
        "num_models": len(model_dirs),
        "models": model_info,
        "num_colmap_points": len(merged_points),
    }
    cameras_json_path = str(output_dir / "sfm_cameras.json")
    with open(cameras_json_path, "w") as f:
        json.dump(cam_data, f, indent=2)
    print(f"Saved merged camera poses -> {cameras_json_path}")

    points_ply_path = str(output_dir / "sfm_points.ply")
    _save_colored_ply(merged_points, merged_colors, points_ply_path)
    print(f"Saved point cloud ({len(merged_points)} points) -> {points_ply_path}")

    return cameras_json_path, points_ply_path


def _save_colored_ply(points: np.ndarray, colors: np.ndarray, path: str):
    """Write a simple colored PLY point cloud (ASCII)."""
    n = len(points)
    Path(path).parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {n}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        if len(colors) == n:
            f.write("property uchar red\n")
            f.write("property uchar green\n")
            f.write("property uchar blue\n")
        f.write("end_header\n")

        for i in range(n):
            x, y, z = points[i]
            if len(colors) == n:
                r, g, b = colors[i]
                f.write(f"{x:.6f} {y:.6f} {z:.6f} {r} {g} {b}\n")
            else:
                f.write(f"{x:.6f} {y:.6f} {z:.6f}\n")
