"""Room boundary extraction from 2D point projections.

Supports both convex (rectangle, bay window) and concave (L-shape, U-shape)
room shapes using a grid-based occupancy approach.

Two methods:
    1. Convex hull + Douglas-Peucker simplification (fast, convex rooms only)
    2. Grid-based occupancy -> contour extraction -> simplification (any shape)

The grid-based approach:
    1. Project all high-opacity Gaussians to the floor plane (bird's eye)
    2. Discretize into a 2D occupancy grid (each cell = observed or not)
    3. Apply morphological closing to fill small gaps
    4. Extract the outer contour of the occupied region
    5. Simplify the contour with Douglas-Peucker
    6. This naturally handles L, U, T, and irregular room shapes
"""

import cv2
import numpy as np
from typing import Dict, List, Optional, Tuple


def extract_room_boundary_grid(
    points_2d: np.ndarray,
    grid_resolution: float = 0.1,
    simplify_pct: float = 2.0,
    closing_iterations: int = 3,
    min_occupancy: int = 3,
) -> Tuple[np.ndarray, dict]:
    """Extract room boundary from 2D projected points using grid occupancy.

    Works for any room shape including concave (L, U, T, irregular).

    Args:
        points_2d: (N, 2) points projected to floor plane.
        grid_resolution: Size of each grid cell in world units.
        simplify_pct: Douglas-Peucker simplification (% of perimeter). 0=off.
        closing_iterations: Morphological closing to fill small gaps.
        min_occupancy: Minimum points per cell to mark as occupied.

    Returns:
        (polygon_2d, info_dict):
            polygon_2d: (K, 2) simplified room boundary vertices in world coords.
            info_dict: metadata about the extraction.
    """
    if len(points_2d) < 10:
        return np.zeros((0, 2)), {"error": "too few points"}

    # Compute grid bounds
    pts_min = points_2d.min(axis=0)
    pts_max = points_2d.max(axis=0)
    extent = pts_max - pts_min

    # Add margin
    margin = extent * 0.05
    grid_min = pts_min - margin
    grid_max = pts_max + margin
    grid_extent = grid_max - grid_min

    # Grid dimensions
    nx = max(int(grid_extent[0] / grid_resolution) + 1, 10)
    ny = max(int(grid_extent[1] / grid_resolution) + 1, 10)

    # Cap grid size to prevent memory issues
    max_grid = 2000
    if nx > max_grid or ny > max_grid:
        scale_down = max(nx, ny) / max_grid
        grid_resolution *= scale_down
        nx = min(int(grid_extent[0] / grid_resolution) + 1, max_grid)
        ny = min(int(grid_extent[1] / grid_resolution) + 1, max_grid)

    # Build occupancy grid
    gx = ((points_2d[:, 0] - grid_min[0]) / grid_resolution).astype(int)
    gy = ((points_2d[:, 1] - grid_min[1]) / grid_resolution).astype(int)
    gx = np.clip(gx, 0, nx - 1)
    gy = np.clip(gy, 0, ny - 1)

    grid = np.zeros((ny, nx), dtype=np.int32)
    for x, y in zip(gx, gy):
        grid[y, x] += 1

    # Binary occupancy
    occupied = (grid >= min_occupancy).astype(np.uint8) * 255

    # Morphological closing to fill small gaps between frames
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    for _ in range(closing_iterations):
        occupied = cv2.morphologyEx(occupied, cv2.MORPH_CLOSE, kernel)

    # Optional: fill interior holes
    # Find contours, fill the largest one
    contours, _ = cv2.findContours(occupied, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return np.zeros((0, 2)), {"error": "no contours found"}

    # Use the largest contour (main room boundary)
    largest = max(contours, key=cv2.contourArea)

    # Simplify with Douglas-Peucker
    if simplify_pct > 0:
        perimeter = cv2.arcLength(largest, True)
        epsilon = perimeter * simplify_pct / 100.0
        simplified = cv2.approxPolyDP(largest, epsilon, True)
    else:
        simplified = largest

    # Convert grid coordinates back to world coordinates
    poly_grid = simplified.reshape(-1, 2).astype(np.float64)
    poly_world = poly_grid * grid_resolution + grid_min

    # Compute area
    area = cv2.contourArea(simplified) * (grid_resolution ** 2)

    info = {
        "n_vertices": len(poly_world),
        "area": float(area),
        "grid_resolution": grid_resolution,
        "grid_size": [nx, ny],
        "n_input_points": len(points_2d),
        "n_occupied_cells": int((occupied > 0).sum()),
        "closing_iterations": closing_iterations,
        "simplify_pct": simplify_pct,
        "method": "grid",
    }

    return poly_world, info


def extract_room_boundary_hull(
    points_2d: np.ndarray,
    simplify_pct: float = 2.0,
) -> Tuple[np.ndarray, dict]:
    """Extract room boundary using convex hull + simplification.

    Fast but only works for convex rooms (rectangle, bay window).
    Use extract_room_boundary_grid for concave rooms.

    Args:
        points_2d: (N, 2) points projected to floor plane.
        simplify_pct: Douglas-Peucker simplification (% of perimeter). 0=off.

    Returns:
        (polygon_2d, info_dict)
    """
    if len(points_2d) < 3:
        return np.zeros((0, 2)), {"error": "too few points"}

    pts = points_2d.astype(np.float32).reshape(-1, 1, 2)
    hull = cv2.convexHull(pts)

    if simplify_pct > 0 and len(hull) > 4:
        perimeter = cv2.arcLength(hull, True)
        epsilon = perimeter * simplify_pct / 100.0
        simplified = cv2.approxPolyDP(hull, epsilon, True)
    else:
        simplified = hull

    poly = simplified.reshape(-1, 2).astype(np.float64)
    area = float(cv2.contourArea(simplified))

    info = {
        "n_vertices": len(poly),
        "area": area,
        "n_input_points": len(points_2d),
        "simplify_pct": simplify_pct,
        "method": "hull",
    }

    return poly, info


def extract_room_boundary(
    points_2d: np.ndarray,
    method: str = "grid",
    simplify_pct: float = 2.0,
    grid_resolution: float = 0.1,
) -> Tuple[np.ndarray, dict]:
    """Extract room boundary with configurable method.

    Args:
        points_2d: (N, 2) floor-plane projected points.
        method: "grid" (handles concave) or "hull" (convex only, faster).
        simplify_pct: Polygon simplification (% of perimeter).
        grid_resolution: Grid cell size for grid method.

    Returns:
        (polygon_2d, info_dict)
    """
    if method == "grid":
        return extract_room_boundary_grid(
            points_2d, grid_resolution=grid_resolution,
            simplify_pct=simplify_pct,
        )
    else:
        return extract_room_boundary_hull(
            points_2d, simplify_pct=simplify_pct,
        )


def extrude_boundary_to_3d(
    polygon_2d: np.ndarray,
    floor_height: float,
    ceiling_height: float,
    vertical_axis: int = 1,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extrude a 2D room boundary polygon to a 3D room shell.

    Returns:
        (vertices, faces) -- vertices (V, 3), faces (F, 3)
    """
    n = len(polygon_2d)
    if n < 3:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64)

    horiz = [i for i in range(3) if i != vertical_axis]
    h0, h1 = horiz

    vertices = np.zeros((2 * n, 3), dtype=np.float64)
    for i in range(n):
        vertices[i, h0] = polygon_2d[i, 0]
        vertices[i, h1] = polygon_2d[i, 1]
        vertices[i, vertical_axis] = floor_height

        vertices[n + i, h0] = polygon_2d[i, 0]
        vertices[n + i, h1] = polygon_2d[i, 1]
        vertices[n + i, vertical_axis] = ceiling_height

    faces = []
    # Floor
    for i in range(1, n - 1):
        faces.append([0, i + 1, i])
    # Ceiling
    for i in range(1, n - 1):
        faces.append([n, n + i, n + i + 1])
    # Walls
    for i in range(n):
        j = (i + 1) % n
        faces.append([i, j, n + j])
        faces.append([i, n + j, n + i])

    return vertices, np.array(faces, dtype=np.int64)
