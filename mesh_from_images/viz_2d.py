"""2D visualization for SHARP reconstruction analysis.

Renders bird's eye (top-down) and diagnostic views of SHARP splats,
camera positions, coverage maps, and room structure. All outputs are
PNG images for visual inspection.

Uses numpy + cv2 only (no matplotlib required).
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple


def render_topdown(
    xyz: np.ndarray,
    colors: Optional[np.ndarray] = None,
    resolution: int = 800,
    bounds: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    vertical_axis: int = 1,
    point_size: int = 1,
    background: Tuple[int, int, int] = (255, 255, 255),
) -> np.ndarray:
    """Render a bird's eye view of 3D points.

    Projects points onto the horizontal plane (drops the vertical axis).

    Args:
        xyz: (N, 3) world-frame points.
        colors: (N, 3) uint8 RGB colors. If None, uses depth-based coloring.
        resolution: Output image size in pixels (square).
        bounds: (min_xyz, max_xyz) -- if None, auto-computed from data.
        vertical_axis: Which axis is up (0=X, 1=Y, 2=Z).
        point_size: Pixel size of each point.
        background: Background color (BGR).

    Returns:
        (resolution, resolution, 3) uint8 BGR image.
    """
    horiz = [i for i in range(3) if i != vertical_axis]
    h0, h1 = horiz

    pts_2d = xyz[:, [h0, h1]]  # (N, 2)

    if bounds is not None:
        bmin = bounds[0][[h0, h1]]
        bmax = bounds[1][[h0, h1]]
    else:
        margin = 0.05
        bmin = pts_2d.min(axis=0)
        bmax = pts_2d.max(axis=0)
        extent = bmax - bmin
        bmin -= extent * margin
        bmax += extent * margin

    # Scale to image coordinates
    extent = bmax - bmin
    scale = (resolution - 20) / max(extent.max(), 1e-6)

    img = np.full((resolution, resolution, 3), background, dtype=np.uint8)

    px = ((pts_2d[:, 0] - bmin[0]) * scale + 10).astype(int)
    py = ((pts_2d[:, 1] - bmin[1]) * scale + 10).astype(int)

    # Clip to image bounds
    valid = (px >= 0) & (px < resolution) & (py >= 0) & (py < resolution)
    px, py = px[valid], py[valid]

    if colors is not None:
        c = colors[valid]
        # Convert RGB to BGR for cv2
        c_bgr = c[:, ::-1] if c.shape[1] == 3 else c
    else:
        # Depth-based coloring (vertical axis value -> hue)
        depth = xyz[valid, vertical_axis]
        depth_norm = (depth - depth.min()) / max(depth.max() - depth.min(), 1e-6)
        c_bgr = np.zeros((len(depth), 3), dtype=np.uint8)
        c_bgr[:, 0] = (255 * (1 - depth_norm)).astype(np.uint8)  # blue = high
        c_bgr[:, 2] = (255 * depth_norm).astype(np.uint8)         # red = low

    for i in range(len(px)):
        cv2.circle(img, (px[i], py[i]), point_size, c_bgr[i].tolist(), -1)

    return img


def render_camera_diagram(
    positions: Dict[int, np.ndarray],
    forwards: Dict[int, np.ndarray],
    fov_deg: float = 55.0,
    resolution: int = 800,
    vertical_axis: int = 1,
    cone_length: float = 0.0,
) -> np.ndarray:
    """Render a camera positions + viewing cone diagram (top-down).

    Args:
        positions: {frame_idx: [x, y, z]} camera positions.
        forwards: {frame_idx: [fx, fy, fz]} viewing directions.
        fov_deg: Horizontal field of view for cone drawing.
        resolution: Output image size.
        vertical_axis: Which axis is up.
        cone_length: Length of viewing cones. 0 = auto from scene extent.

    Returns:
        (resolution, resolution, 3) uint8 BGR image.
    """
    horiz = [i for i in range(3) if i != vertical_axis]
    h0, h1 = horiz

    all_pts = np.array(list(positions.values()))
    pts_2d = all_pts[:, [h0, h1]]

    margin = 0.3
    bmin = pts_2d.min(axis=0)
    bmax = pts_2d.max(axis=0)
    extent = bmax - bmin
    if extent.max() < 1e-6:
        extent = np.array([1.0, 1.0])
    bmin -= extent * margin
    bmax += extent * margin

    if cone_length <= 0:
        cone_length = extent.max() * 0.3

    scale = (resolution - 40) / max((bmax - bmin).max(), 1e-6)

    img = np.full((resolution, resolution, 3), 255, dtype=np.uint8)

    # Draw each camera
    colors_list = [
        (255, 0, 0), (0, 180, 0), (0, 0, 255), (255, 128, 0),
        (128, 0, 255), (0, 200, 200), (200, 0, 128), (128, 128, 0),
    ]

    for idx in sorted(positions.keys()):
        pos = np.array(positions[idx])
        fwd = np.array(forwards[idx])

        px = int((pos[h0] - bmin[0]) * scale + 20)
        py = int((pos[h1] - bmin[1]) * scale + 20)

        color = colors_list[idx % len(colors_list)]

        # Camera dot
        cv2.circle(img, (px, py), 5, color, -1)

        # Viewing direction arrow
        fwd_2d = np.array([fwd[h0], fwd[h1]])
        fwd_len = np.linalg.norm(fwd_2d)
        if fwd_len > 1e-6:
            fwd_2d = fwd_2d / fwd_len
            end_x = int(px + fwd_2d[0] * cone_length * scale)
            end_y = int(py + fwd_2d[1] * cone_length * scale)
            cv2.arrowedLine(img, (px, py), (end_x, end_y), color, 2, tipLength=0.2)

            # FoV cone edges
            half_fov = np.radians(fov_deg / 2)
            for sign in [-1, 1]:
                angle = np.arctan2(fwd_2d[1], fwd_2d[0]) + sign * half_fov
                edge_x = int(px + np.cos(angle) * cone_length * scale)
                edge_y = int(py + np.sin(angle) * cone_length * scale)
                cv2.line(img, (px, py), (edge_x, edge_y), color, 1)

        # Label
        cv2.putText(img, str(idx), (px + 8, py - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

    return img


def render_coverage_heatmap(
    all_xyz: List[np.ndarray],
    resolution: int = 400,
    vertical_axis: int = 1,
) -> np.ndarray:
    """Render a coverage heatmap showing observation count per floor cell.

    Args:
        all_xyz: List of (N, 3) point arrays, one per frame.
        resolution: Grid resolution.
        vertical_axis: Up axis.

    Returns:
        (resolution, resolution, 3) uint8 BGR heatmap image.
    """
    horiz = [i for i in range(3) if i != vertical_axis]
    h0, h1 = horiz

    # Collect all points to find bounds
    combined = np.concatenate(all_xyz, axis=0)
    pts_2d = combined[:, [h0, h1]]

    bmin = pts_2d.min(axis=0)
    bmax = pts_2d.max(axis=0)
    extent = bmax - bmin
    if extent.max() < 1e-6:
        return np.zeros((resolution, resolution, 3), dtype=np.uint8)

    # Build count grid
    grid = np.zeros((resolution, resolution), dtype=np.float32)

    for xyz in all_xyz:
        p2d = xyz[:, [h0, h1]]
        gx = ((p2d[:, 0] - bmin[0]) / extent[0] * (resolution - 1)).astype(int)
        gy = ((p2d[:, 1] - bmin[1]) / extent[1] * (resolution - 1)).astype(int)
        valid = (gx >= 0) & (gx < resolution) & (gy >= 0) & (gy < resolution)
        for x, y in zip(gx[valid], gy[valid]):
            grid[y, x] += 1

    # Normalize to 0-255
    if grid.max() > 0:
        grid_norm = (grid / grid.max() * 255).astype(np.uint8)
    else:
        grid_norm = grid.astype(np.uint8)

    # Apply colormap
    heatmap = cv2.applyColorMap(grid_norm, cv2.COLORMAP_JET)

    # Black background where no data
    heatmap[grid_norm == 0] = [0, 0, 0]

    return heatmap


def render_depth_profile(
    horizontal_profile: np.ndarray,
    height: int = 200,
    width: int = 800,
    label: str = "",
) -> np.ndarray:
    """Render a horizontal depth profile as a line plot.

    Args:
        horizontal_profile: (N,) depth values per image column.
        height: Plot height.
        width: Plot width.
        label: Text label.

    Returns:
        (height, width, 3) uint8 BGR image.
    """
    img = np.full((height, width, 3), 255, dtype=np.uint8)

    valid = np.isfinite(horizontal_profile) & (horizontal_profile > 0)
    if valid.sum() < 2:
        return img

    profile = horizontal_profile.copy()
    profile[~valid] = np.nan

    # Scale to image
    x_scale = width / len(profile)
    d_min = np.nanmin(profile)
    d_max = np.nanmax(profile)
    d_range = max(d_max - d_min, 0.01)
    y_scale = (height - 20) / d_range

    # Draw line
    prev = None
    for i in range(len(profile)):
        if np.isnan(profile[i]):
            prev = None
            continue
        x = int(i * x_scale)
        y = height - 10 - int((profile[i] - d_min) * y_scale)
        if prev is not None:
            cv2.line(img, prev, (x, y), (0, 0, 200), 2)
        prev = (x, y)

    if label:
        cv2.putText(img, label, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

    return img


def save_2d_analysis(
    splats: Dict[int, Dict[str, np.ndarray]],
    poses: Dict[int, object],
    scales: Dict[int, float],
    output_dir: str,
    vertical_axis: int = 1,
    opacity_threshold: float = 0.5,
    depth_percentile: float = 90.0,
):
    """Run full 2D analysis and save all visualizations.

    Args:
        splats: {frame_idx: splat_dict} in camera frame.
        poses: {frame_idx: CameraPose}.
        scales: {frame_idx: scale}.
        output_dir: Directory for output PNGs.
    """
    out = Path(output_dir)
    (out / "per_frame").mkdir(parents=True, exist_ok=True)
    (out / "coverage").mkdir(parents=True, exist_ok=True)

    horiz = [i for i in range(3) if i != vertical_axis]

    # Collect world-frame points and camera info
    all_world_pts = []
    cam_positions = {}
    cam_forwards = {}

    for idx in sorted(set(splats.keys()) & set(poses.keys())):
        splat = splats[idx]
        pose = poses[idx]
        scale = scales.get(idx, 1.0)

        xyz = splat["xyz"].astype(np.float64)
        opacity = splat["opacity"].astype(np.float64)
        sigmoid_op = 1.0 / (1.0 + np.exp(-opacity))

        # Filter
        z = xyz[:, 2]
        mask = (sigmoid_op > opacity_threshold) & (z > 0.1)
        if mask.sum() < 50:
            continue
        xyz_fg = xyz[mask]
        z_cutoff = np.percentile(xyz_fg[:, 2], depth_percentile)
        xyz_fg = xyz_fg[xyz_fg[:, 2] < z_cutoff]

        # Transform to world
        R_c2w = pose.R.T
        t_c2w = (-pose.R.T @ pose.t.reshape(3, 1)).ravel()
        xyz_world = (R_c2w @ (xyz_fg * scale).T).T + t_c2w

        # Subsample for rendering
        if len(xyz_world) > 5000:
            xyz_world = xyz_world[np.random.choice(len(xyz_world), 5000, replace=False)]

        all_world_pts.append(xyz_world)
        cam_positions[idx] = t_c2w
        cam_forwards[idx] = pose.R.T[:, 2]

        # Per-frame top-down
        sh_dc = splat["sh_dc"][mask]
        if len(sh_dc) > len(xyz_world):
            sh_dc = sh_dc[:len(xyz_world)]
        colors = np.clip(sh_dc * 0.2824 + 0.5, 0, 1)
        colors = (colors * 255).astype(np.uint8)
        if len(colors) > len(xyz_world):
            colors = colors[np.random.choice(len(colors), len(xyz_world), replace=False)]

        frame_img = render_topdown(xyz_world, colors, resolution=600,
                                    vertical_axis=vertical_axis, point_size=2)
        cv2.imwrite(str(out / "per_frame" / f"frame_{idx:04d}_topdown.png"), frame_img)

    if not all_world_pts:
        print("  No frames produced world-frame points for 2D analysis")
        return

    # Camera diagram
    cam_img = render_camera_diagram(cam_positions, cam_forwards,
                                     resolution=800, vertical_axis=vertical_axis)
    cv2.imwrite(str(out / "coverage" / "camera_positions.png"), cam_img)

    # Coverage heatmap
    heat_img = render_coverage_heatmap(all_world_pts, resolution=600,
                                        vertical_axis=vertical_axis)
    cv2.imwrite(str(out / "coverage" / "coverage_heatmap.png"), heat_img)

    # Combined top-down (all frames merged)
    combined = np.concatenate(all_world_pts, axis=0)
    combined_img = render_topdown(combined, resolution=800,
                                   vertical_axis=vertical_axis, point_size=1)
    cv2.imwrite(str(out / "coverage" / "combined_topdown.png"), combined_img)

    # Color-coded by frame
    frame_colors = [
        [255, 0, 0], [0, 200, 0], [0, 0, 255], [255, 128, 0],
        [128, 0, 255], [0, 200, 200], [200, 0, 128], [128, 128, 0],
        [255, 200, 0], [0, 128, 255], [200, 100, 50], [100, 200, 50],
    ]
    all_colored_pts = []
    all_colors = []
    for i, pts in enumerate(all_world_pts):
        all_colored_pts.append(pts)
        c = frame_colors[i % len(frame_colors)]
        all_colors.append(np.tile(c, (len(pts), 1)).astype(np.uint8))

    if all_colored_pts:
        combined_c = np.concatenate(all_colored_pts)
        combined_colors = np.concatenate(all_colors)
        coded_img = render_topdown(combined_c, combined_colors, resolution=800,
                                    vertical_axis=vertical_axis, point_size=1)
        cv2.imwrite(str(out / "coverage" / "frames_color_coded.png"), coded_img)

    n_frames = len(all_world_pts)
    print(f"  2D analysis: {n_frames} frames, saved to {output_dir}/")
