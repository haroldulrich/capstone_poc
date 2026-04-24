#!/usr/bin/env python3
"""Inspect PLY files -- print geometry stats, colors, bounding box, and diagnostics.

Quick terminal-based analysis of room scans, building assemblies, or any PLY mesh.

Usage:
    # Single file
    python utils/ply_inspect.py _mesh_from_images_output/room_annotated.ply

    # Multiple files (comparison table)
    python utils/ply_inspect.py _mesh_from_images_output/*.ply

    # All PLYs in a directory
    python utils/ply_inspect.py _building_output/

    # JSON output for scripting
    python utils/ply_inspect.py room_annotated.ply --json

    # Verbose -- per-axis histograms and color breakdown
    python utils/ply_inspect.py room_annotated.ply --verbose
"""

import json
import numpy as np
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def inspect_ply(ply_path: str, verbose: bool = False) -> dict:
    """Inspect a PLY file and return a stats dictionary.

    Args:
        ply_path: Path to PLY file.
        verbose: Include detailed breakdowns.

    Returns:
        Dictionary of stats about the PLY.
    """
    path = Path(ply_path)
    if not path.exists():
        return {"error": f"File not found: {ply_path}"}

    file_size = path.stat().st_size

    # Parse header
    n_verts = 0
    n_faces = 0
    properties = []
    has_color = False
    has_alpha = False
    has_normals = False
    ply_format = "unknown"
    header_lines = 0
    in_header = True

    with open(ply_path, "r", errors="replace") as f:
        for line in f:
            header_lines += 1
            line_s = line.strip()
            if not in_header:
                break
            if line_s.startswith("format"):
                ply_format = line_s.split(None, 1)[1] if len(line_s.split()) > 1 else "unknown"
            elif line_s.startswith("element vertex"):
                n_verts = int(line_s.split()[-1])
            elif line_s.startswith("element face"):
                n_faces = int(line_s.split()[-1])
            elif line_s.startswith("property"):
                properties.append(line_s)
                if "red" in line_s:
                    has_color = True
                if "alpha" in line_s:
                    has_alpha = True
                if "nx" in line_s:
                    has_normals = True
            elif line_s == "end_header":
                in_header = False

    info = {
        "file": str(path.name),
        "path": str(path),
        "file_size_bytes": file_size,
        "file_size": _human_size(file_size),
        "format": ply_format,
        "n_vertices": n_verts,
        "n_faces": n_faces,
        "has_color": has_color,
        "has_alpha": has_alpha,
        "has_normals": has_normals,
        "n_properties": len(properties),
        "properties": properties,
    }

    # For ASCII PLY, parse actual vertex data
    if "ascii" in ply_format.lower() and n_verts > 0:
        verts, colors = _parse_ascii_vertices(ply_path, n_verts, has_color, has_alpha)
        if len(verts) > 0:
            info.update(_geometry_stats(verts))
            if colors is not None:
                info.update(_color_stats(colors, verbose))
            if verbose:
                info["vertex_histograms"] = _axis_histograms(verts)
    elif n_verts > 0:
        # Try trimesh for binary
        try:
            import trimesh
            mesh = trimesh.load(ply_path, force="mesh")
            verts = np.array(mesh.vertices, dtype=np.float64)
            info.update(_geometry_stats(verts))
            if hasattr(mesh, "visual") and hasattr(mesh.visual, "vertex_colors"):
                vc = np.array(mesh.visual.vertex_colors, dtype=np.uint8)
                if vc.shape[1] >= 3:
                    info.update(_color_stats(vc[:, :4] if vc.shape[1] >= 4 else vc, verbose))
        except (ImportError, Exception):
            info["note"] = "Binary PLY -- install trimesh for full inspection"

    return info


def _parse_ascii_vertices(ply_path, n_verts, has_color, has_alpha):
    """Parse vertex positions and optional colors from ASCII PLY."""
    vertices = []
    colors = []
    in_header = True

    with open(ply_path, "r") as f:
        for line in f:
            line_s = line.strip()
            if in_header:
                if line_s == "end_header":
                    in_header = False
                continue
            if n_verts <= 0:
                break
            parts = line_s.split()
            if len(parts) < 3:
                continue
            try:
                vertices.append([float(parts[0]), float(parts[1]), float(parts[2])])
                if has_color and len(parts) >= 6:
                    r, g, b = int(parts[3]), int(parts[4]), int(parts[5])
                    a = int(parts[6]) if has_alpha and len(parts) >= 7 else 255
                    colors.append([r, g, b, a])
            except (ValueError, IndexError):
                break
            n_verts -= 1

    verts = np.array(vertices, dtype=np.float64) if vertices else np.zeros((0, 3))
    cols = np.array(colors, dtype=np.uint8) if colors else None
    return verts, cols


def _geometry_stats(verts: np.ndarray) -> dict:
    """Compute geometry statistics from vertex positions."""
    bmin = verts.min(axis=0)
    bmax = verts.max(axis=0)
    extent = bmax - bmin
    centroid = verts.mean(axis=0)

    # Detect vertical axis (smallest extent for rooms)
    vert_axis = int(np.argmin(extent)) if extent.min() < extent.max() * 0.5 else 1
    horiz = [i for i in range(3) if i != vert_axis]

    floor_area_approx = extent[horiz[0]] * extent[horiz[1]]
    volume_approx = float(np.prod(extent))

    return {
        "bbox_min": [round(float(v), 4) for v in bmin],
        "bbox_max": [round(float(v), 4) for v in bmax],
        "extent": [round(float(v), 4) for v in extent],
        "centroid": [round(float(v), 4) for v in centroid],
        "detected_vertical_axis": ["X", "Y", "Z"][vert_axis],
        "approx_floor_area": round(floor_area_approx, 2),
        "approx_volume": round(volume_approx, 2),
        "width": round(float(extent[horiz[0]]), 3),
        "depth": round(float(extent[horiz[1]]), 3),
        "height": round(float(extent[vert_axis]), 3),
    }


def _color_stats(colors: np.ndarray, verbose: bool = False) -> dict:
    """Analyze vertex color distribution."""
    n = len(colors)
    n_channels = colors.shape[1]

    # Unique colors
    color_tuples = [tuple(c) for c in colors.tolist()]
    unique = Counter(color_tuples)
    n_unique = len(unique)

    # Dominant colors (top 8)
    top_colors = unique.most_common(8)

    # Named color detection
    named = _classify_colors(top_colors, n)

    stats = {
        "n_unique_colors": n_unique,
        "color_channels": n_channels,
        "dominant_colors": [
            {"rgba": list(c), "count": cnt, "pct": round(100 * cnt / n, 1)}
            for c, cnt in top_colors
        ],
    }

    if named:
        stats["detected_features"] = named

    if verbose:
        # Per-channel stats
        for ch, name in enumerate(["R", "G", "B", "A"][:n_channels]):
            vals = colors[:, ch].astype(float)
            stats[f"{name}_range"] = [int(vals.min()), int(vals.max())]
            stats[f"{name}_mean"] = round(float(vals.mean()), 1)

        # Transparency stats
        if n_channels >= 4:
            opaque = np.sum(colors[:, 3] == 255)
            transparent = np.sum(colors[:, 3] < 255)
            stats["opaque_vertices"] = int(opaque)
            stats["semi_transparent_vertices"] = int(transparent)

    return {"color_stats": stats}


def _classify_colors(top_colors, total_verts):
    """Try to identify annotation features from color signatures."""
    features = []
    for (r, g, b, *a), count in top_colors:
        alpha = a[0] if a else 255
        pct = count / total_verts

        # Corner markers
        if r > 200 and g < 50 and b < 50 and alpha == 255:
            features.append(f"red markers ({count} verts, {pct:.0%})")
        elif r < 50 and g < 50 and b > 200 and alpha == 255:
            features.append(f"blue markers ({count} verts, {pct:.0%})")
        elif r < 50 and g > 150 and b < 50 and alpha == 255:
            features.append(f"green markers ({count} verts, {pct:.0%})")
        elif r > 200 and g > 200 and b < 50 and alpha == 255:
            features.append(f"yellow markers ({count} verts, {pct:.0%})")

        # Compass
        elif r > 200 and g < 100 and b < 100 and alpha == 255 and pct < 0.05:
            features.append(f"compass X-axis ({count} verts)")
        elif r < 100 and g < 100 and b > 200 and alpha == 255 and pct < 0.05:
            features.append(f"compass Z-axis ({count} verts)")

        # Scale bar
        elif r == 0 and g == 0 and b == 0 and alpha == 255:
            features.append(f"scale bar / black ({count} verts)")

        # Structural
        elif 170 <= r <= 210 and 170 <= g <= 210 and 170 <= b <= 210:
            features.append(f"wall grey ({count} verts, {pct:.0%})")
        elif 140 <= r <= 180 and 100 <= g <= 140 and 60 <= b <= 100:
            features.append(f"floor brown ({count} verts, {pct:.0%})")
        elif 170 <= r <= 210 and 180 <= g <= 220 and 200 <= b <= 240:
            features.append(f"ceiling blue ({count} verts, {pct:.0%})")

    return features


def _axis_histograms(verts: np.ndarray, bins: int = 10) -> dict:
    """Per-axis vertex distribution histograms."""
    result = {}
    for ax, name in enumerate(["X", "Y", "Z"]):
        vals = verts[:, ax]
        counts, edges = np.histogram(vals, bins=bins)
        result[name] = {
            "bin_edges": [round(float(e), 3) for e in edges],
            "counts": counts.tolist(),
        }
    return result


def _human_size(n_bytes: int) -> str:
    """Format bytes as human-readable string."""
    for unit in ["B", "KB", "MB", "GB"]:
        if n_bytes < 1024:
            return f"{n_bytes:.1f} {unit}" if unit != "B" else f"{n_bytes} {unit}"
        n_bytes /= 1024
    return f"{n_bytes:.1f} TB"


# -- Display --


def print_report(info: dict, verbose: bool = False):
    """Print a formatted inspection report."""
    if "error" in info:
        print(f"  ERROR: {info['error']}")
        return

    print(f"\n{'-' * 60}")
    print(f"  {info['file']}")
    print(f"{'-' * 60}")
    print(f"  Format:     {info['format']}")
    print(f"  Size:       {info['file_size']}")
    print(f"  Vertices:   {info['n_vertices']:,}")
    print(f"  Faces:      {info['n_faces']:,}")

    if "extent" in info:
        print(f"\n  Bounding Box:")
        print(f"    Min:      [{info['bbox_min'][0]:.3f}, {info['bbox_min'][1]:.3f}, {info['bbox_min'][2]:.3f}]")
        print(f"    Max:      [{info['bbox_max'][0]:.3f}, {info['bbox_max'][1]:.3f}, {info['bbox_max'][2]:.3f}]")
        print(f"    Extent:   [{info['extent'][0]:.3f}, {info['extent'][1]:.3f}, {info['extent'][2]:.3f}]")
        print(f"    Centroid: [{info['centroid'][0]:.3f}, {info['centroid'][1]:.3f}, {info['centroid'][2]:.3f}]")
        print(f"\n  Dimensions (detected vertical: {info['detected_vertical_axis']}):")
        print(f"    Width:    {info['width']:.3f}")
        print(f"    Depth:    {info['depth']:.3f}")
        print(f"    Height:   {info['height']:.3f}")
        print(f"    Floor area: ~{info['approx_floor_area']:.2f}")

    if info.get("has_color"):
        cs = info.get("color_stats", {})
        print(f"\n  Colors:")
        print(f"    Channels: {'RGBA' if info.get('has_alpha') else 'RGB'}")
        print(f"    Unique:   {cs.get('n_unique_colors', '?')}")

        if cs.get("dominant_colors"):
            print(f"    Top colors:")
            for dc in cs["dominant_colors"][:6]:
                rgba = dc["rgba"]
                bar = "" * max(1, int(dc["pct"] / 5))
                print(f"      ({rgba[0]:3d},{rgba[1]:3d},{rgba[2]:3d},{rgba[3]:3d}) "
                      f"{dc['pct']:5.1f}% {bar}  ({dc['count']:,})")

        if cs.get("detected_features"):
            print(f"    Detected features:")
            for feat in cs["detected_features"]:
                print(f"      - {feat}")

        if verbose:
            for ch in ["R", "G", "B", "A"]:
                key = f"{ch}_range"
                if key in cs:
                    print(f"    {ch}: range [{cs[key][0]}, {cs[key][1]}], mean {cs[f'{ch}_mean']}")
            if "opaque_vertices" in cs:
                print(f"    Opaque: {cs['opaque_vertices']:,}, "
                      f"Semi-transparent: {cs['semi_transparent_vertices']:,}")
    else:
        print(f"\n  Colors:     None")

    if info.get("has_normals"):
        print(f"  Normals:    Yes")

    print()


def print_comparison_table(infos: list):
    """Print a compact comparison table for multiple PLY files."""
    print(f"\n{'File':<30} {'Verts':>10} {'Faces':>10} {'Size':>10} "
          f"{'Colors':>7} {'WxDxH':>20}")
    print("-" * 95)
    for info in infos:
        if "error" in info:
            print(f"{info.get('file', '?'):<30} {'ERROR':>10}")
            continue
        name = info["file"][:29]
        colors = "RGBA" if info.get("has_alpha") else ("RGB" if info.get("has_color") else "--")
        if "extent" in info:
            dims = f"{info['width']:.1f}x{info['depth']:.1f}x{info['height']:.1f}"
        else:
            dims = "--"
        print(f"{name:<30} {info['n_vertices']:>10,} {info['n_faces']:>10,} "
              f"{info['file_size']:>10} {colors:>7} {dims:>20}")
    print()


# -- CLI --


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Inspect PLY files -- geometry stats, colors, bounding box",
    )
    parser.add_argument("input", nargs="+", help="PLY file(s) or directory")
    parser.add_argument("--json", action="store_true",
                        help="Output as JSON (for scripting)")
    parser.add_argument("--verbose", "-v", action="store_true",
                        help="Include per-axis histograms and full color breakdown")

    args = parser.parse_args()

    ply_files = []
    for inp in args.input:
        p = Path(inp)
        if p.is_dir():
            ply_files.extend(sorted(p.glob("*.ply")))
        elif p.is_file() and p.suffix == ".ply":
            ply_files.append(p)

    if not ply_files:
        print("No PLY files found")
        sys.exit(1)

    infos = [inspect_ply(str(f), verbose=args.verbose) for f in ply_files]

    if args.json:
        # Strip non-serializable items
        print(json.dumps(infos if len(infos) > 1 else infos[0], indent=2))
        return

    if len(infos) > 1:
        print_comparison_table(infos)

    for info in infos:
        print_report(info, verbose=args.verbose)


if __name__ == "__main__":
    main()
