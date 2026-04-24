"""
Floor Plan Editor GUI -- draw building perimeter + interior walls + label rooms.

Adapted from the polygon tracer. Two drawing modes:
1. Perimeter mode: draw the outer building boundary (closed polygon)
2. Wall mode: draw interior wall lines dividing the perimeter into rooms
3. Label mode: click inside a region to assign a room ID

Export: floor_plan.json + 2D PNG + extruded 3D PLY/STL

Usage:
    python building_assembly/floor_plan_editor.py
    python building_assembly/floor_plan_editor.py --config building_config.json
    python building_assembly/floor_plan_editor.py --floor 0
"""

import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog
import numpy as np
import cv2
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

POINT_RADIUS = 5
CLOSE_THRESHOLD = 15
GRID_SIZE = 0.5  # snap grid in world units
DEFAULT_SCALE = 30  # pixels per world unit


class FloorPlanEditor:
    def __init__(self, root, config_path=None, floor_index=0):
        self.root = root
        self.root.title("Floor Plan Editor")

        self.floor_index = floor_index
        self.ceiling_height = 2.8

        # Drawing state
        self.mode = "perimeter"  # perimeter, wall, label
        self.perimeter_points = []
        self.perimeter_closed = False
        self.wall_lines = []  # list of (start, end) tuples
        self.current_wall_start = None
        self.rooms = []  # list of {id, label, polygon}
        self.room_names = []  # from config

        # View state
        self.scale = DEFAULT_SCALE
        self.offset = [400, 300]  # canvas center offset
        self._preview_line = None

        # Load config if provided
        if config_path and Path(config_path).exists():
            self._load_config(config_path)

        # -- toolbar --
        toolbar = tk.Frame(root)
        toolbar.pack(side=tk.TOP, fill=tk.X)

        tk.Button(toolbar, text="Perimeter", command=lambda: self.set_mode("perimeter"),
                  bg="#ffcccc").pack(side=tk.LEFT, padx=2, pady=4)
        tk.Button(toolbar, text="Walls", command=lambda: self.set_mode("wall"),
                  bg="#ccccff").pack(side=tk.LEFT, padx=2, pady=4)
        tk.Button(toolbar, text="Label Rooms", command=lambda: self.set_mode("label"),
                  bg="#ccffcc").pack(side=tk.LEFT, padx=2, pady=4)

        sep = tk.Frame(toolbar, width=2, bd=1, relief=tk.SUNKEN)
        sep.pack(side=tk.LEFT, fill=tk.Y, padx=6, pady=2)

        tk.Button(toolbar, text="Undo", command=self.undo).pack(side=tk.LEFT, padx=2, pady=4)
        tk.Button(toolbar, text="Clear All", command=self.clear).pack(side=tk.LEFT, padx=2, pady=4)

        sep2 = tk.Frame(toolbar, width=2, bd=1, relief=tk.SUNKEN)
        sep2.pack(side=tk.LEFT, fill=tk.Y, padx=6, pady=2)

        tk.Button(toolbar, text="Save", command=self.save).pack(side=tk.LEFT, padx=2, pady=4)
        tk.Button(toolbar, text="Load", command=self.load).pack(side=tk.LEFT, padx=2, pady=4)

        self.status = tk.Label(toolbar, text="Mode: PERIMETER -- click to draw building outline",
                               anchor=tk.W)
        self.status.pack(side=tk.LEFT, padx=10)

        # -- mode indicator --
        self.mode_label = tk.Label(root, text="MODE: PERIMETER", font=("Helvetica", 12, "bold"),
                                    fg="red", bg="#222")
        self.mode_label.pack(side=tk.TOP, fill=tk.X)

        # -- canvas --
        self.canvas = tk.Canvas(root, bg="#222", cursor="crosshair")
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.canvas.bind("<Button-1>", self.on_click)
        self.canvas.bind("<Motion>", self.on_motion)
        self.canvas.bind("<MouseWheel>", self.on_scroll)

        self._redraw()

    def _load_config(self, config_path):
        """Load room names from building config."""
        with open(config_path) as f:
            config = json.load(f)

        for floor in config.get("floors", []):
            if floor["floor_index"] == self.floor_index:
                self.room_names = [r.get("label", r["id"]) for r in floor.get("rooms", [])]
                self.ceiling_height = floor.get("height", 2.8)
                break

    # -- coordinate conversion --

    def world_to_canvas(self, wx, wz):
        cx = wx * self.scale + self.offset[0]
        cy = wz * self.scale + self.offset[1]
        return int(cx), int(cy)

    def canvas_to_world(self, cx, cy):
        wx = (cx - self.offset[0]) / self.scale
        wz = (cy - self.offset[1]) / self.scale
        # Snap to grid
        wx = round(wx / GRID_SIZE) * GRID_SIZE
        wz = round(wz / GRID_SIZE) * GRID_SIZE
        return wx, wz

    # -- drawing --

    def _redraw(self):
        self.canvas.delete("all")
        self._preview_line = None

        cw = self.canvas.winfo_width() or 800
        ch = self.canvas.winfo_height() or 600

        # Draw grid
        for x in range(-50, 51):
            cx, _ = self.world_to_canvas(x * GRID_SIZE, 0)
            if 0 <= cx <= cw:
                color = "#333" if x % 5 == 0 else "#2a2a2a"
                self.canvas.create_line(cx, 0, cx, ch, fill=color)
        for z in range(-50, 51):
            _, cy = self.world_to_canvas(0, z * GRID_SIZE)
            if 0 <= cy <= ch:
                color = "#333" if z % 5 == 0 else "#2a2a2a"
                self.canvas.create_line(0, cy, cw, cy, fill=color)

        # Draw origin
        ox, oy = self.world_to_canvas(0, 0)
        self.canvas.create_line(ox - 10, oy, ox + 10, oy, fill="red", width=2)
        self.canvas.create_line(ox, oy - 10, ox, oy + 10, fill="green", width=2)

        # Draw perimeter
        if len(self.perimeter_points) >= 2:
            for i in range(len(self.perimeter_points) - 1):
                p1 = self.world_to_canvas(*self.perimeter_points[i])
                p2 = self.world_to_canvas(*self.perimeter_points[i + 1])
                self.canvas.create_line(*p1, *p2, fill="red", width=3)
            if self.perimeter_closed:
                p1 = self.world_to_canvas(*self.perimeter_points[-1])
                p2 = self.world_to_canvas(*self.perimeter_points[0])
                self.canvas.create_line(*p1, *p2, fill="red", width=3)

                # Fill perimeter
                poly_pts = [coord for p in self.perimeter_points
                           for coord in self.world_to_canvas(*p)]
                self.canvas.create_polygon(poly_pts, fill="#333", outline="")

                # Redraw perimeter on top
                for i in range(len(self.perimeter_points)):
                    j = (i + 1) % len(self.perimeter_points)
                    p1 = self.world_to_canvas(*self.perimeter_points[i])
                    p2 = self.world_to_canvas(*self.perimeter_points[j])
                    self.canvas.create_line(*p1, *p2, fill="red", width=3)

        # Draw perimeter vertices
        for i, pt in enumerate(self.perimeter_points):
            cx, cy = self.world_to_canvas(*pt)
            color = "lime" if i == 0 and len(self.perimeter_points) >= 3 and not self.perimeter_closed else "red"
            r = POINT_RADIUS
            self.canvas.create_oval(cx - r, cy - r, cx + r, cy + r, fill=color, outline="white")

        # Draw interior walls (thick, bright, with endpoints)
        for start, end in self.wall_lines:
            p1 = self.world_to_canvas(*start)
            p2 = self.world_to_canvas(*end)
            self.canvas.create_line(*p1, *p2, fill="#8888ff", width=3)
            # Draw endpoints
            r = 4
            self.canvas.create_oval(p1[0]-r, p1[1]-r, p1[0]+r, p1[1]+r,
                                     fill="#aaaaff", outline="white")
            self.canvas.create_oval(p2[0]-r, p2[1]-r, p2[0]+r, p2[1]+r,
                                     fill="#aaaaff", outline="white")

        # Draw room labels at their click positions
        for room in self.rooms:
            # Use click_position if polygon is empty
            if room.get("click_position"):
                cx, cy = self.world_to_canvas(*room["click_position"])
            elif room.get("polygon") and len(room["polygon"]) >= 3:
                pts = np.array(room["polygon"])
                centroid = pts.mean(axis=0)
                cx, cy = self.world_to_canvas(*centroid)
            else:
                continue

            # Draw label background + text
            label = room["label"]
            self.canvas.create_rectangle(cx - 40, cy - 10, cx + 40, cy + 10,
                                          fill="#333", outline="yellow")
            self.canvas.create_text(cx, cy, text=label,
                                    fill="yellow", font=("Helvetica", 10, "bold"))

        # Draw wall start point if in wall mode
        if self.current_wall_start:
            cx, cy = self.world_to_canvas(*self.current_wall_start)
            self.canvas.create_oval(cx - 4, cy - 4, cx + 4, cy + 4,
                                     fill="cyan", outline="white")

    # -- interaction --

    def set_mode(self, mode):
        self.mode = mode
        self.current_wall_start = None
        self._preview_line = None
        colors = {"perimeter": "red", "wall": "blue", "label": "green"}
        self.mode_label.config(text=f"MODE: {mode.upper()}", fg=colors.get(mode, "white"))

        tips = {
            "perimeter": "Click to place building outline points. Click near green dot to close.",
            "wall": "Click to start an interior wall, click again to end it.",
            "label": "Click inside a room region to label it.",
        }
        self.status.config(text=tips.get(mode, ""))
        self._redraw()

    def on_click(self, event):
        wx, wz = self.canvas_to_world(event.x, event.y)

        if self.mode == "perimeter":
            self._click_perimeter(wx, wz)
        elif self.mode == "wall":
            self._click_wall(wx, wz)
        elif self.mode == "label":
            self._click_label(wx, wz)

    def _click_perimeter(self, wx, wz):
        if self.perimeter_closed:
            self.status.config(text="Perimeter closed. Switch to Wall or Label mode.")
            return

        # Snap to close?
        if len(self.perimeter_points) >= 3:
            fx, fz = self.perimeter_points[0]
            dist = np.hypot(wx - fx, wz - fz)
            if dist * self.scale < CLOSE_THRESHOLD:
                self.perimeter_closed = True
                self._redraw()
                self.status.config(text=f"Perimeter closed ({len(self.perimeter_points)} pts). "
                                        "Switch to Wall mode to add interior walls.")
                return

        self.perimeter_points.append((wx, wz))
        self._redraw()
        self.status.config(text=f"{len(self.perimeter_points)} perimeter points. "
                                "Click near green dot to close.")

    def _click_wall(self, wx, wz):
        if not self.perimeter_closed:
            self.status.config(text="Close the perimeter first before adding walls.")
            return

        if self.current_wall_start is None:
            self.current_wall_start = (wx, wz)
            self._redraw()
            self.status.config(text="Wall start set. Click to place wall end.")
        else:
            self.wall_lines.append((self.current_wall_start, (wx, wz)))
            self.current_wall_start = None
            self._redraw()
            self.status.config(text=f"{len(self.wall_lines)} interior walls. Click to add more.")

    def _compute_room_polygon(self, click_wx, click_wz):
        """Compute the room polygon enclosing the click point.

        Rasterizes the perimeter and interior walls onto a binary image,
        flood-fills from the click point, and extracts the contour as a
        world-coordinate polygon.

        Returns list of [x, z] points or [] on failure.
        """
        if len(self.perimeter_points) < 3 or not self.perimeter_closed:
            return []

        # Rasterize at high resolution for accuracy
        resolution = 1024
        pts = np.array(self.perimeter_points, dtype=np.float64)
        margin = 0.15
        bmin = pts.min(axis=0)
        bmax = pts.max(axis=0)
        extent = bmax - bmin
        extent = np.maximum(extent, 0.01)
        bmin -= extent * margin
        bmax += extent * margin

        scale = (resolution - 40) / max((bmax - bmin).max(), 1e-6)

        def to_px(wx, wz):
            return (int((wx - bmin[0]) * scale + 20),
                    int((wz - bmin[1]) * scale + 20))

        def from_px(px, py):
            return ((px - 20) / scale + bmin[0],
                    (py - 20) / scale + bmin[1])

        # Binary image: white inside perimeter, black outside
        img = np.zeros((resolution, resolution), dtype=np.uint8)
        peri_px = np.array([to_px(*p) for p in self.perimeter_points], dtype=np.int32)
        cv2.fillPoly(img, [peri_px], 255)

        # Draw interior walls as black lines (thick enough to block flood-fill)
        wall_thickness = max(int(0.15 * scale), 3)
        for start, end in self.wall_lines:
            p1 = to_px(*start)
            p2 = to_px(*end)
            cv2.line(img, p1, p2, 0, wall_thickness)

        # Also black out already-labeled room regions to prevent overlap
        for room in self.rooms:
            if room.get("polygon") and len(room["polygon"]) >= 3:
                rpx = np.array([to_px(*p) for p in room["polygon"]], dtype=np.int32)
                cv2.fillPoly(img, [rpx], 0)

        # Flood-fill from click point
        click_px = to_px(click_wx, click_wz)
        cx, cy = click_px

        # Check click is inside the perimeter
        if cx < 0 or cx >= resolution or cy < 0 or cy >= resolution:
            return []
        if img[cy, cx] == 0:
            # Click landed on a wall or outside -- try nearby pixels
            found = False
            for dx in range(-3, 4):
                for dy in range(-3, 4):
                    nx, ny = cx + dx, cy + dy
                    if 0 <= nx < resolution and 0 <= ny < resolution and img[ny, nx] == 255:
                        cx, cy = nx, ny
                        found = True
                        break
                if found:
                    break
            if not found:
                return []

        # Flood-fill into a separate mask
        mask = np.zeros((resolution + 2, resolution + 2), dtype=np.uint8)
        cv2.floodFill(img, mask, (cx, cy), 128)

        # Extract the flooded region
        flooded = (img == 128).astype(np.uint8) * 255
        contours, _ = cv2.findContours(flooded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if not contours:
            return []

        # Take the largest contour
        contour = max(contours, key=cv2.contourArea)

        # Simplify to reduce point count (epsilon = 0.5% of perimeter)
        epsilon = 0.005 * cv2.arcLength(contour, True)
        contour = cv2.approxPolyDP(contour, epsilon, True)

        # Convert back to world coordinates
        polygon = []
        for pt in contour.reshape(-1, 2):
            wx, wz = from_px(pt[0], pt[1])
            # Snap to grid
            wx = round(wx / GRID_SIZE) * GRID_SIZE
            wz = round(wz / GRID_SIZE) * GRID_SIZE
            polygon.append([wx, wz])

        # Validate: polygon should have >= 3 points and reasonable area
        if len(polygon) < 3:
            return []

        poly_arr = np.array(polygon, dtype=np.float32).reshape(-1, 1, 2)
        area = cv2.contourArea(poly_arr)
        perimeter_area = cv2.contourArea(
            np.array(self.perimeter_points, dtype=np.float32).reshape(-1, 1, 2))

        if area < perimeter_area * 0.01:
            # Too small -- likely a flood-fill artifact
            return []

        return polygon

    def _click_label(self, wx, wz):
        if not self.perimeter_closed:
            self.status.config(text="Close the perimeter and add walls first.")
            return

        # Suggest room name from config
        n_labeled = len(self.rooms)
        if self.room_names and n_labeled < len(self.room_names):
            suggested = self.room_names[n_labeled]
        else:
            suggested = f"Room {n_labeled + 1}"

        name = simpledialog.askstring("Room Label",
                                       f"Name for this room:",
                                       initialvalue=suggested)
        if name:
            room_id = name.lower().replace(" ", "_")
            polygon = self._compute_room_polygon(wx, wz)
            poly_note = f" ({len(polygon)} pts)" if polygon else " (no polygon)"
            self.rooms.append({
                "id": room_id,
                "label": name,
                "polygon": polygon,
                "click_position": [wx, wz],
            })
            self._redraw()
            self.status.config(text=f"Labeled '{name}' at [{wx:.1f}, {wz:.1f}]{poly_note}. "
                                    f"{len(self.rooms)} rooms labeled.")

    def on_motion(self, event):
        if self.mode == "perimeter" and not self.perimeter_closed and self.perimeter_points:
            lx, lz = self.perimeter_points[-1]
            sx, sy = self.world_to_canvas(lx, lz)
            if self._preview_line:
                self.canvas.coords(self._preview_line, sx, sy, event.x, event.y)
            else:
                self._preview_line = self.canvas.create_line(
                    sx, sy, event.x, event.y, fill="yellow", dash=(4, 4))

        elif self.mode == "wall" and self.current_wall_start:
            sx, sy = self.world_to_canvas(*self.current_wall_start)
            if self._preview_line:
                self.canvas.coords(self._preview_line, sx, sy, event.x, event.y)
            else:
                self._preview_line = self.canvas.create_line(
                    sx, sy, event.x, event.y, fill="cyan", dash=(4, 4))

    def on_scroll(self, event):
        if event.delta > 0:
            self.scale *= 1.1
        else:
            self.scale /= 1.1
        self.scale = max(5, min(200, self.scale))
        self._redraw()

    # -- actions --

    def undo(self):
        if self.mode == "perimeter":
            if self.perimeter_closed:
                self.perimeter_closed = False
            elif self.perimeter_points:
                self.perimeter_points.pop()
        elif self.mode == "wall":
            if self.current_wall_start:
                self.current_wall_start = None
            elif self.wall_lines:
                self.wall_lines.pop()
        elif self.mode == "label":
            if self.rooms:
                self.rooms.pop()
        self._preview_line = None
        self._redraw()

    def clear(self):
        self.perimeter_points.clear()
        self.perimeter_closed = False
        self.wall_lines.clear()
        self.current_wall_start = None
        self.rooms.clear()
        self._preview_line = None
        self._redraw()
        self.status.config(text="Cleared. Start with perimeter mode.")

    def save(self):
        if len(self.perimeter_points) < 3:
            messagebox.showwarning("Not enough", "Draw at least 3 perimeter points.")
            return

        default_dir = str(Path("_building_output").resolve())
        Path(default_dir).mkdir(parents=True, exist_ok=True)
        out_dir = filedialog.askdirectory(
            title="Save floor plan to folder",
            initialdir=default_dir,
        )
        if not out_dir:
            return

        from building_assembly.floor_plan import FloorPlan, RoomRegion, InteriorWall

        walls = [
            InteriorWall(start=list(s), end=list(e))
            for s, e in self.wall_lines
        ]

        room_regions = [
            RoomRegion(
                room_id=r["id"],
                label=r["label"],
                polygon=r.get("polygon", []) or [r.get("click_position", [0, 0])],
            )
            for r in self.rooms
        ]

        fp = FloorPlan(
            floor_index=self.floor_index,
            label=f"Floor {self.floor_index}",
            ceiling_height=self.ceiling_height,
            perimeter=list(self.perimeter_points),
            interior_walls=walls,
            rooms=room_regions,
        )

        # Save JSON
        fp.save(os.path.join(out_dir, f"floor_plan_{self.floor_index}.json"))

        # Save 2D render
        img = fp.render_2d(resolution=800)
        cv2.imwrite(os.path.join(out_dir, f"floor_plan_{self.floor_index}.png"), img)

        # Save 3D extrusion (plain)
        verts, faces = fp.extrude_to_3d()
        if len(verts) > 0:
            from mesh_from_images.pipeline import _save_mesh_ply_simple

            ply_path = os.path.join(out_dir, f"floor_plan_{self.floor_index}.ply")
            _save_mesh_ply_simple(verts, faces, ply_path)

            # Save annotated version with compass, corner markers, scale bar
            from mesh_from_images.room_annotations import (
                annotate_room_mesh, save_annotated_room_ply,
            )

            polygon_2d = np.array(self.perimeter_points, dtype=np.float64)

            ann_verts, ann_faces, ann_colors, legend = annotate_room_mesh(
                verts, faces,
                polygon_2d=polygon_2d,
                floor_height=0.0,
                ceiling_height=self.ceiling_height,
                camera_forward=None,
                vertical_axis=1,
            )

            ann_path = os.path.join(out_dir, f"floor_plan_{self.floor_index}_annotated.ply")
            save_annotated_room_ply(ann_verts, ann_faces, ann_colors, ann_path)

            # Save STL (plain, no annotations -- CAD tools prefer clean geometry)
            try:
                import trimesh
                trimesh.Trimesh(vertices=verts, faces=faces).export(
                    os.path.join(out_dir, f"floor_plan_{self.floor_index}.stl"))
            except ImportError:
                pass

        n_walls = len(self.wall_lines)
        n_rooms = len(self.rooms)
        messagebox.showinfo("Saved", (
            f"Floor plan saved to {out_dir}\n\n"
            f"floor_plan_{self.floor_index}.json (data)\n"
            f"floor_plan_{self.floor_index}.png (2D render)\n"
            f"floor_plan_{self.floor_index}.ply (3D plain)\n"
            f"floor_plan_{self.floor_index}_annotated.ply (3D with compass/markers)\n"
            f"floor_plan_{self.floor_index}.stl (CAD)\n\n"
            f"Perimeter: {len(self.perimeter_points)} points\n"
            f"Interior walls: {n_walls}\n"
            f"Rooms labeled: {n_rooms}"
        ))
        self.status.config(text=f"Saved to {out_dir}")

    def load(self):
        path = filedialog.askopenfilename(
            filetypes=[("Floor Plan JSON", "*.json")])
        if not path:
            return

        from building_assembly.floor_plan import FloorPlan
        fp = FloorPlan.load(path)

        self.floor_index = fp.floor_index
        self.ceiling_height = fp.ceiling_height
        self.perimeter_points = [tuple(p) for p in fp.perimeter]
        self.perimeter_closed = len(self.perimeter_points) >= 3
        self.wall_lines = [(tuple(w.start), tuple(w.end)) for w in fp.interior_walls]
        self.rooms = [{"id": r.room_id, "label": r.label, "polygon": r.polygon}
                      for r in fp.rooms]

        self._redraw()
        self.status.config(text=f"Loaded floor plan: {len(self.perimeter_points)} perimeter pts, "
                                f"{len(self.wall_lines)} walls, {len(self.rooms)} rooms")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Floor Plan Editor")
    parser.add_argument("--config", type=str, default=None,
                        help="Building config JSON (for room names)")
    parser.add_argument("--floor", type=int, default=0,
                        help="Floor index to edit (default: 0)")
    args = parser.parse_args()

    root = tk.Tk()
    root.geometry("1000x750")
    app = FloorPlanEditor(root, config_path=args.config, floor_index=args.floor)
    root.mainloop()


if __name__ == "__main__":
    main()
