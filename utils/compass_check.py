#!/usr/bin/env python3
"""Compass check -- quick summary of angular coverage from bird's eye data.

Shows which directions are covered, where the gaps are, and generates
a 360 deg coverage diagram.

Usage:
    python utils/compass_check.py
    python utils/compass_check.py --input _birds_eye_polygons/
    python utils/compass_check.py --input _birds_eye_polygons/ --diagram
"""

import json
import sys
import numpy as np
import cv2
from pathlib import Path


def load_angular_data(polygons_dir: str = "_birds_eye_polygons") -> list:
    """Load angular coverage data from polygons_report.json."""
    report_path = Path(polygons_dir) / "polygons_report.json"
    if not report_path.exists():
        print(f"Error: {report_path} not found")
        print(f"Run: python utils/birds_eye.py full --sfm-dir ... --sharp-dir ... --stationary")
        sys.exit(1)

    with open(report_path) as f:
        report = json.load(f)

    # Get per-frame data with azimuths
    frames = []
    for idx, fdata in report.get("frames", {}).items():
        if "azimuth_deg" in fdata:
            frames.append({
                "frame_idx": int(idx),
                "azimuth": fdata["azimuth_deg"],
                "elevation": fdata["elevation_deg"],
                "area": fdata.get("area", 0),
                "frame_name": fdata.get("frame_name", ""),
            })

    frames.sort(key=lambda f: f["azimuth"])
    return frames


def print_compass_summary(frames: list):
    """Print a text summary of angular coverage."""
    if not frames:
        print("No frames with angular data")
        return

    azimuths = [f["azimuth"] for f in frames]
    elevations = [f["elevation"] for f in frames]
    n = len(frames)

    print(f"\n{'=' * 60}")
    print(f"  COMPASS CHECK -- {n} frames")
    print(f"{'=' * 60}")

    # Coverage
    az_min, az_max = min(azimuths), max(azimuths)
    coverage = az_max - az_min
    gap = 360 - coverage

    print(f"\n  Azimuth range: {az_min:.0f} deg -> {az_max:.0f} deg")
    print(f"  Coverage:      {coverage:.0f} deg / 360 deg")
    print(f"  Main gap:      {gap:.0f} deg ({az_max:.0f} deg -> {az_min:.0f} deg going clockwise)")
    print(f"  Elevation:     {min(elevations):+.0f} deg to {max(elevations):+.0f} deg")

    # Per-frame listing
    print(f"\n  {'Frame':>6s}  {'Az':>6s}  {'El':>6s}  {'Area':>6s}  {'Compass':>8s}")
    print(f"  {'-' * 40}")

    compass_dirs = [
        (0, "N"), (45, "NE"), (90, "E"), (135, "SE"),
        (180, "S"), (225, "SW"), (270, "W"), (315, "NW"),
    ]

    for f in frames:
        # Nearest compass direction
        nearest = min(compass_dirs, key=lambda d: min(abs(f["azimuth"] - d[0]), 360 - abs(f["azimuth"] - d[0])))
        print(f"  {f['frame_idx']:>6d}  {f['azimuth']:>5.0f} deg  {f['elevation']:>+5.0f} deg  "
              f"{f['area']:>6.0f}  {nearest[1]:>8s}")

    # Gaps between consecutive frames
    print(f"\n  Gaps > 20 deg:")
    for i in range(len(frames)):
        j = (i + 1) % len(frames)
        if j == 0:
            gap_deg = (frames[j]["azimuth"] + 360) - frames[i]["azimuth"]
        else:
            gap_deg = frames[j]["azimuth"] - frames[i]["azimuth"]

        if gap_deg > 20:
            print(f"    {frames[i]['azimuth']:.0f} deg -> {frames[j]['azimuth']:.0f} deg = "
                  f"{gap_deg:.0f} deg gap (frames {frames[i]['frame_idx']} -> {frames[j]['frame_idx']})")

    # ASCII compass
    print(f"\n  360 deg coverage map (- = covered, * = gap):")
    print(f"  ", end="")
    for deg in range(0, 360, 10):
        covered = any(abs(f["azimuth"] - deg) < 18 for f in frames)  # ~35 deg FoV
        print("-" if covered else "*", end="")
    print(f"  (each dot = 10 deg)")
    print(f"   N        E        S        W        N")

    # Reconstruction feasibility
    print(f"\n  Reconstruction feasibility:")
    if coverage >= 300:
        print(f"    GOOD -- {coverage:.0f} deg coverage, near-complete room")
    elif coverage >= 200:
        print(f"    FAIR -- {coverage:.0f} deg coverage, most walls visible")
    elif coverage >= 120:
        print(f"    PARTIAL -- {coverage:.0f} deg coverage, some walls missing")
    else:
        print(f"    LIMITED -- {coverage:.0f} deg coverage, significant gaps")


def render_compass_diagram(
    frames: list,
    output_path: str,
    resolution: int = 600,
):
    """Render a full 360 deg compass diagram showing all frame coverages."""
    img = np.full((resolution, resolution, 3), 255, dtype=np.uint8)

    cx, cy = resolution // 2, resolution // 2
    r = resolution // 2 - 60

    # Draw compass circle
    cv2.circle(img, (cx, cy), r, (200, 200, 200), 1)
    cv2.circle(img, (cx, cy), r // 2, (230, 230, 230), 1)

    # N/E/S/W labels
    for label, angle_deg in [("N", 0), ("E", 90), ("S", 180), ("W", 270)]:
        a = np.radians(angle_deg - 90)
        lx = int(cx + (r + 25) * np.cos(a))
        ly = int(cy + (r + 25) * np.sin(a))
        cv2.putText(img, label, (lx - 8, ly + 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (100, 100, 100), 2)

        # Tick marks every 30 deg
    for deg in range(0, 360, 30):
        a = np.radians(deg - 90)
        x1 = int(cx + (r - 5) * np.cos(a))
        y1 = int(cy + (r - 5) * np.sin(a))
        x2 = int(cx + (r + 5) * np.cos(a))
        y2 = int(cy + (r + 5) * np.sin(a))
        cv2.line(img, (x1, y1), (x2, y2), (180, 180, 180), 1)
        # Degree label
        lx = int(cx + (r + 15) * np.cos(a))
        ly = int(cy + (r + 15) * np.sin(a))
        cv2.putText(img, f"{deg}", (lx - 10, ly + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.3, (180, 180, 180), 1)

    # Draw each frame as a colored wedge
    colors = [
        (255, 80, 80), (80, 200, 80), (80, 80, 255), (255, 180, 50),
        (180, 50, 255), (50, 220, 220), (220, 50, 150), (150, 180, 50),
        (255, 120, 120), (120, 255, 120), (120, 120, 255), (255, 200, 100),
    ]

    fov_half = 17.5  # ~35 deg per frame

    for i, f in enumerate(frames):
        az = f["azimuth"]
        color = colors[i % len(colors)]

        # Draw wedge
        az_rad = np.radians(az - 90)
        fov_rad = np.radians(fov_half)

        # Wedge edges
        for offset in [-fov_rad, fov_rad]:
            ex = int(cx + r * np.cos(az_rad + offset))
            ey = int(cy + r * np.sin(az_rad + offset))
            cv2.line(img, (cx, cy), (ex, ey), color, 1)

        # Wedge arc (filled)
        start = int(az - 90 - fov_half)
        end = int(az - 90 + fov_half)
        overlay = img.copy()
        cv2.ellipse(overlay, (cx, cy), (r, r), 0, start, end, color, -1)
        cv2.addWeighted(overlay, 0.15, img, 0.85, 0, img)

        # Arc outline
        cv2.ellipse(img, (cx, cy), (r, r), 0, start, end, color, 2)

        # Frame label at mid-angle
        mid_r = r * 0.7
        lx = int(cx + mid_r * np.cos(az_rad))
        ly = int(cy + mid_r * np.sin(az_rad))
        cv2.putText(img, str(f["frame_idx"]), (lx - 6, ly + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1)

    # Center dot
    cv2.circle(img, (cx, cy), 4, (0, 0, 0), -1)

    # Title
    azimuths = [f["azimuth"] for f in frames]
    coverage = max(azimuths) - min(azimuths)
    cv2.putText(img, f"Angular Coverage: {coverage:.0f}/360 deg, {len(frames)} frames",
                (10, resolution - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)

    cv2.imwrite(output_path, img)
    print(f"  Saved compass diagram -> {output_path}")


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Compass check -- angular coverage summary")
    parser.add_argument("--input", "-i", default="_birds_eye_polygons",
                        help="Directory with polygons_report.json")
    parser.add_argument("--diagram", action="store_true",
                        help="Generate a 360 deg compass diagram PNG")
    args = parser.parse_args()

    frames = load_angular_data(args.input)
    print_compass_summary(frames)

    if args.diagram:
        out_path = str(Path(args.input) / "compass_360.png")
        render_compass_diagram(frames, out_path)


if __name__ == "__main__":
    main()
