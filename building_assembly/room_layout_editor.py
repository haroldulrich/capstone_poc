#!/usr/bin/env python3
"""Room Layout Editor -- arrange detected room designs into a building layout.

Bottom-up approach: imports room polygons from room_legend.json files,
displays them at their real detected scale, and lets the user drag and
rotate them into position. Shared walls between adjacent rooms are
detected and snapped automatically.

Modes:
  Move (M)   -- drag rooms to position, R or scroll to rotate
  Edge (S)   -- click edge to select, drag to resize (push/pull)
  Add (A)    -- click edge to split, drag to pull out new wall segment
  Delete (D) -- click vertex to remove (merges adjacent edges)
  Sketch (K) -- click-drag empty space to drop a placeholder room rectangle
               before any scans exist; Import Scans later to auto-fit scans
               into the placeholders.

Usage:
    python building_assembly/room_layout_editor.py
    python building_assembly/room_layout_editor.py --scans-dir _mesh_from_images_output/
    python building_assembly/room_layout_editor.py --load _building_output/room_layout.json
    python building_assembly/room_layout_editor.py --sketch
    python building_assembly/room_layout_editor.py --load sketch.json --fit \
        --scans _mesh_from_images_output/ --no-gui --output room_layout.json
"""

import math
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

# Tkinter is optional -- headless_fit and library imports must work without it.
try:
    import tkinter as tk
except ImportError:  # pragma: no cover -- exercised in headless/CI envs
    tk = None

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from building_assembly.room_layout import (
    RoomShape, RoomLayout,
    import_rooms_from_scans, auto_layout, auto_align_rooms,
    find_snap_edges, apply_best_snap,
    line_intersect as _line_intersect,
    delete_edge_safe,
    make_sketch_rectangle, fit_scan_to_sketch, apply_fit_to_sketch,
    match_sketches_to_scans,
    Opening, OPENING_KINDS, OPENING_COLORS, can_place_opening,
)


class RoomLayoutEditor:
    """Interactive 2D editor for arranging room polygons."""

    ROOM_FILLS = [
        "#E8D4C0", "#C0D4E8", "#D4E8C0", "#E8C0D4",
        "#D4C0E8", "#C0E8D4", "#E8E4C0", "#C0C8E8",
    ]
    ROOM_OUTLINE = "#444444"
    ROOM_SELECTED = "#0066CC"
    EDGE_SELECTED = "#CC3300"
    VERTEX_COLOR = "#CC3300"
    SNAP_COLOR = "#00CC44"
    GRID_COLOR = "#E8E8E8"
    DIM_COLOR = "#666699"
    LABEL_COLOR = "#333333"

    MODES = ["move", "edge", "add", "delete", "sketch", "add_opening", "move_opening"]
    SKETCH_FILL_STIPPLE = "gray25"
    SKETCH_OUTLINE = "#8844AA"
    # Minimum spacing between adjacent openings on the same wall (meters).
    OPENING_MIN_GAP = 0.01
    OPENING_HIT_PX = 10  # hit-test radius for right-click properties

    def __init__(self, root, rooms: List[RoomShape] = None, layout: RoomLayout = None):
        self.root = root
        self.root.title("Room Layout Editor")

        if layout:
            self.layout = layout
        else:
            self.layout = RoomLayout(rooms=rooms or [])

        # View state
        self.scale = 30.0
        self.offset_x = 400.0
        self.offset_z = 350.0

        # Interaction state
        self.mode = "move"
        self.selected_room = None
        self.selected_room_idx = None
        self.drag_start = None
        self.snap_candidates = []

        # Sketch-mode state: click-drag rectangle creation
        self.sketch_drag_origin = None  # (world_x, world_z) -- anchor for rubber-band
        self.sketch_preview = None      # (wx0, wz0, wx1, wz1) during drag

        # Opening-mode state: transient "add X" placement driven from menu
        self.pending_opening_kind = None  # "door" | "window" | "inset" | "cutout"
        self.previous_mode = "move"       # restored after opening is placed / Esc
        # Opening to relocate (set when "Move" picked from context menu)
        self.moving_opening = None        # (room_idx, opening_idx)
        # Mouse-hover indicator: opening currently under the cursor
        self.hovered_opening = None       # (room_idx, opening_idx)

        # Edge/vertex selection (supports multi-select with Shift)
        self.selected_edge = None       # (room_idx, edge_idx)
        self.selected_edges = []        # list of (room_idx, edge_idx) for multi-select
        self.selected_vertex = None     # (room_idx, vertex_idx)
        self.edge_drag_start = None
        self.edge_drag_origin = None    # original edge positions for ghost line

        # Undo stack
        self.undo_stack = []
        self.redo_stack = []

        # Grid snap
        self.grid_snap = False
        self.grid_size = 0.5

        # Store initial state for full reset
        self._initial_state = self.layout.to_dict()

        self._build_ui()

        # Defer initial zoom-to-fit until canvas is actually rendered
        self.root.after(100, self._initial_fit)

    def _build_ui(self):
        # Row 1: file actions + modes
        row1 = tk.Frame(self.root)
        row1.pack(fill=tk.X, padx=5, pady=(3, 0))

        tk.Button(row1, text="Save", command=self._save).pack(side=tk.LEFT, padx=2)
        tk.Button(row1, text="Assemble", command=self._assemble).pack(side=tk.LEFT, padx=2)
        tk.Label(row1, text=" | ").pack(side=tk.LEFT)

        self.mode_var = tk.StringVar(value="move")
        for mode, label in [("move", "Move (M)"), ("edge", "Vertex (S)"),
                             ("wall", "Wall (W)"), ("add", "Add (A)"),
                             ("sketch", "Sketch (K)")]:
            tk.Radiobutton(row1, text=label, variable=self.mode_var,
                           value=mode, command=self._mode_changed,
                           indicatoron=0, padx=5, pady=1).pack(side=tk.LEFT, padx=1)

        tk.Label(row1, text=" | ").pack(side=tk.LEFT)

        # Zoom
        tk.Button(row1, text="\u2212", command=lambda: self._zoom(0.7), width=2).pack(side=tk.LEFT)
        tk.Button(row1, text="+", command=lambda: self._zoom(1.3), width=2).pack(side=tk.LEFT)
        tk.Button(row1, text="Fit", command=self._zoom_to_fit).pack(side=tk.LEFT, padx=2)

        tk.Label(row1, text=" | ").pack(side=tk.LEFT)

        # More dropdown
        more_btn = tk.Menubutton(row1, text="More \u25bc", relief=tk.RAISED, padx=4, pady=1)
        more_btn.pack(side=tk.LEFT, padx=2)
        more_menu = tk.Menu(more_btn, tearoff=0)
        more_btn["menu"] = more_menu
        more_menu.add_command(label="Delete Vertex (D)", command=lambda: self._set_mode("delete"))
        more_menu.add_separator()

        # Add Opening  submenu (doors / windows / insets / cutouts)
        opening_menu = tk.Menu(more_menu, tearoff=0)
        opening_menu.add_command(label="Door",
                                 command=lambda: self._begin_add_opening("door"))
        opening_menu.add_command(label="Window",
                                 command=lambda: self._begin_add_opening("window"))
        opening_menu.add_command(label="Inset (recess)",
                                 command=lambda: self._begin_add_opening("inset"))
        opening_menu.add_separator()
        opening_menu.add_command(label="Cutout (generic)",
                                 command=lambda: self._begin_add_opening("cutout"))
        more_menu.add_cascade(label="Add Opening", menu=opening_menu)
        more_menu.add_separator()

        self.grid_var = tk.BooleanVar(value=False)
        more_menu.add_checkbutton(label="Grid Snap (G)", variable=self.grid_var,
                                  command=self._toggle_grid)
        more_menu.add_separator()
        more_menu.add_command(label="Reset All", command=self._reset_all)
        more_menu.add_separator()
        more_menu.add_command(label="Undo (Cmd+Z)", command=self._undo)
        more_menu.add_command(label="Redo (Cmd+Shift+Z)", command=self._redo)

        # Row 2: transform tools
        row2 = tk.Frame(self.root)
        row2.pack(fill=tk.X, padx=5, pady=(0, 3))

        tk.Label(row2, text="Rot:").pack(side=tk.LEFT)
        self.rot_var = tk.StringVar(value="0.0")
        self.rot_entry = tk.Entry(row2, textvariable=self.rot_var, width=6)
        self.rot_entry.pack(side=tk.LEFT, padx=2)
        self.rot_entry.bind("<Return>", self._on_rot_entry)
        tk.Button(row2, text="\u221245", command=lambda: self._rotate_by(-45)).pack(side=tk.LEFT)
        tk.Button(row2, text="+45", command=lambda: self._rotate_by(45)).pack(side=tk.LEFT)
        tk.Label(row2, text="  ").pack(side=tk.LEFT)
        tk.Button(row2, text="Align", command=self._auto_align).pack(side=tk.LEFT, padx=2)
        tk.Button(row2, text="Scale%", command=self._scale_selected).pack(side=tk.LEFT, padx=2)
        tk.Label(row2, text="  ").pack(side=tk.LEFT)
        tk.Button(row2, text="Set Size\u2026", command=self._set_sketch_size).pack(side=tk.LEFT, padx=2)
        tk.Button(row2, text="Import Scans\u2026", command=self._import_scans).pack(side=tk.LEFT, padx=2)

        # Status bar
        self.status_var = tk.StringVar(
            value="Mode: Move | Drag rooms, R/scroll rotate. S=edge, A=add vertex. Shift+click=multi-select edges.")
        tk.Label(self.root, textvariable=self.status_var, anchor=tk.W,
                 relief=tk.SUNKEN, font=("Helvetica", 10)).pack(fill=tk.X, side=tk.BOTTOM)

        # Main content: sidebar + canvas
        content = tk.Frame(self.root)
        content.pack(fill=tk.BOTH, expand=True)

        # Left sidebar -- room list
        sidebar = tk.Frame(content, width=180, bg="#F5F5F5", relief=tk.RIDGE, bd=1)
        sidebar.pack(side=tk.LEFT, fill=tk.Y)
        sidebar.pack_propagate(False)

        tk.Label(sidebar, text="Rooms", font=("Helvetica", 11, "bold"),
                 bg="#F5F5F5").pack(pady=(8, 4))

        self.room_listbox = tk.Listbox(sidebar, font=("Helvetica", 9),
                                        selectmode=tk.SINGLE, bg="white",
                                        activestyle="none")
        self.room_listbox.pack(fill=tk.BOTH, expand=True, padx=5, pady=2)
        self.room_listbox.bind("<<ListboxSelect>>", self._on_sidebar_select)

        # Room info label
        self.room_info_var = tk.StringVar(value="")
        tk.Label(sidebar, textvariable=self.room_info_var, font=("Helvetica", 8),
                 bg="#F5F5F5", justify=tk.LEFT, anchor=tk.W, wraplength=170).pack(
                     padx=5, pady=(2, 4), fill=tk.X)

        # Summary
        self.summary_var = tk.StringVar(value="")
        tk.Label(sidebar, textvariable=self.summary_var, font=("Helvetica", 8, "italic"),
                 bg="#F5F5F5", fg="#666666", anchor=tk.W).pack(padx=5, pady=(0, 8), fill=tk.X)

        self._update_sidebar()

        # Canvas
        self.canvas = tk.Canvas(content, bg="white", width=750, height=650)
        self.canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # Event bindings
        self.canvas.bind("<Button-1>", self._on_click)
        self.canvas.bind("<Shift-Button-1>", self._on_shift_click)
        self.canvas.bind("<B1-Motion>", self._on_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_release)
        self.canvas.bind("<MouseWheel>", self._on_scroll)
        self.canvas.bind("<Motion>", self._on_hover)
        self.root.bind("<m>", lambda e: self._set_mode("move"))
        self.root.bind("<s>", lambda e: self._set_mode("edge"))
        self.root.bind("<w>", lambda e: self._set_mode("wall"))
        self.root.bind("<a>", lambda e: self._set_mode("add"))
        self.root.bind("<d>", lambda e: self._set_mode("delete"))
        self.root.bind("<k>", lambda e: self._set_mode("sketch"))
        self.root.bind("<x>", lambda e: self._delete_selected_edge())
        self.root.bind("<r>", lambda e: self._rotate_by(90))
        self.root.bind("<g>", lambda e: self._toggle_grid())
        self.root.bind("<f>", lambda e: self._zoom_to_fit())
        self.root.bind("<Escape>", lambda e: self._escape())
        # Right-click -> opening properties (Button-2 macOS trackpad, Button-3 elsewhere)
        self.canvas.bind("<Button-2>", self._on_right_click)
        self.canvas.bind("<Button-3>", self._on_right_click)
        self.root.bind("<Command-z>", lambda e: self._undo())
        self.root.bind("<Control-z>", lambda e: self._undo())
        self.root.bind("<Command-Z>", lambda e: self._redo())
        self.root.bind("<Control-Z>", lambda e: self._redo())

    # -- Mode --

    def _set_mode(self, mode):
        self.mode = mode
        self.mode_var.set(mode)
        self.selected_edge = None
        self.selected_vertex = None
        labels = {"move": "Move | Drag rooms, R/scroll rotate",
                  "edge": "Vertex | Click vertex to drag corner, walls follow",
                  "wall": "Wall | Click wall to select, drag to push/pull (2 pts move)",
                  "add": "Add | Click edge to split and add vertex",
                  "delete": "Delete | Click vertex to remove",
                  "sketch": "Sketch | Click-drag empty space to drop a placeholder room",
                  "add_opening": (
                      f"Add {self.pending_opening_kind or 'opening'} | "
                      "Click a wall to place. Esc cancels."
                      if self.pending_opening_kind else "Add Opening | Click a wall."
                  ),
                  "move_opening": (
                      "Move opening | Click new position on the same wall. "
                      "Esc cancels."
                  )}
        self.status_var.set(f"Mode: {labels.get(mode, mode)}")
        self._draw()

    def _mode_changed(self):
        self._set_mode(self.mode_var.get())

    # -- Coordinates --

    def _world_to_canvas(self, x, z):
        return (x * self.scale + self.offset_x,
                -z * self.scale + self.offset_z)

    def _canvas_to_world(self, cx, cy):
        return ((cx - self.offset_x) / self.scale,
                -(cy - self.offset_z) / self.scale)

    def _snap_to_grid(self, x, z):
        if self.grid_snap:
            return (round(x / self.grid_size) * self.grid_size,
                    round(z / self.grid_size) * self.grid_size)
        return (x, z)

    # -- Drawing --

    def _draw(self):
        self.canvas.delete("all")
        self._draw_grid()
        self._update_sidebar()

        for i, room in enumerate(self.layout.rooms):
            is_sel = (i == self.selected_room_idx)
            self._draw_room(room, i, is_sel)

        # Snap guides
        for (x1, z1, x2, z2) in self.snap_candidates:
            cx1, cy1 = self._world_to_canvas(x1, z1)
            cx2, cy2 = self._world_to_canvas(x2, z2)
            self.canvas.create_line(cx1, cy1, cx2, cy2,
                                    fill=self.SNAP_COLOR, width=3, dash=(6, 3))

        # Sketch-mode rubber-band preview
        if self.sketch_preview is not None:
            x0, z0, x1, z1 = self.sketch_preview
            cx1, cy1 = self._world_to_canvas(x0, z0)
            cx2, cy2 = self._world_to_canvas(x1, z1)
            self.canvas.create_rectangle(
                cx1, cy1, cx2, cy2,
                outline=self.SKETCH_OUTLINE, width=2, dash=(6, 3))
            w = abs(x1 - x0)
            d = abs(z1 - z0)
            if w > 0.1 or d > 0.1:
                mx, my = (cx1 + cx2) / 2, (cy1 + cy2) / 2
                self.canvas.create_text(
                    mx, my, text=f"{w:.1f} x {d:.1f} m",
                    font=("Helvetica", 9, "bold"), fill=self.SKETCH_OUTLINE)

    def _draw_grid(self):
        w = self.canvas.winfo_width() or 800
        h = self.canvas.winfo_height() or 620
        x0, z0 = self._canvas_to_world(0, h)
        x1, z1 = self._canvas_to_world(w, 0)
        step = 1.0
        if self.scale < 15:
            step = 5.0
        x = math.floor(x0 / step) * step
        while x <= x1:
            cx, _ = self._world_to_canvas(x, 0)
            self.canvas.create_line(cx, 0, cx, h, fill=self.GRID_COLOR)
            x += step
        z = math.floor(min(z0, z1) / step) * step
        while z <= max(z0, z1):
            _, cy = self._world_to_canvas(0, z)
            self.canvas.create_line(0, cy, w, cy, fill=self.GRID_COLOR)
            z += step

    def _draw_room(self, room: RoomShape, index: int, selected: bool):
        tp = room.transformed_polygon
        canvas_pts = [self._world_to_canvas(p[0], p[1]) for p in tp]
        flat = [coord for pt in canvas_pts for coord in pt]

        fill = self.ROOM_FILLS[index % len(self.ROOM_FILLS)]
        outline = self.ROOM_SELECTED if selected else (
            self.SKETCH_OUTLINE if room.is_sketch else self.ROOM_OUTLINE)
        width = 3 if selected else 1

        poly_kwargs = {"fill": fill, "outline": outline, "width": width}
        if room.is_sketch:
            # Tkinter polygons don't accept 'dash', so use stipple to make
            # sketches visually distinct from scans. Render an extra dashed
            # outline as overlapping line segments.
            poly_kwargs["stipple"] = self.SKETCH_FILL_STIPPLE
        self.canvas.create_polygon(flat, **poly_kwargs)

        if room.is_sketch:
            for ei in range(len(canvas_pts)):
                x1, y1 = canvas_pts[ei]
                x2, y2 = canvas_pts[(ei + 1) % len(canvas_pts)]
                self.canvas.create_line(
                    x1, y1, x2, y2,
                    fill=outline, width=max(2, width), dash=(5, 3))

        # Dimension labels on each edge
        if selected or self.mode in ("edge", "wall", "add", "delete"):
            for ei in range(len(tp)):
                ej = (ei + 1) % len(tp)
                p1, p2 = tp[ei], tp[ej]
                length = float(np.linalg.norm(p2 - p1))
                if length < 0.1:
                    continue
                mid = (p1 + p2) / 2
                mx, my = self._world_to_canvas(mid[0], mid[1])

                # Offset label perpendicular to edge
                edge_dir = (p2 - p1) / length
                normal = np.array([-edge_dir[1], edge_dir[0]])
                ox, oy = normal[0] * 10, -normal[1] * 10

                is_sel_edge = (self.selected_edge == (index, ei) or
                               (index, ei) in self.selected_edges)
                color = self.EDGE_SELECTED if is_sel_edge else self.DIM_COLOR
                font_style = "bold" if is_sel_edge else ""

                self.canvas.create_text(
                    mx + ox, my + oy,
                    text=f"{length:.1f}m",
                    font=("Helvetica", 7, font_style), fill=color)

                # Highlight selected edge(s)
                if is_sel_edge:
                    cx1, cy1 = self._world_to_canvas(p1[0], p1[1])
                    cx2, cy2 = self._world_to_canvas(p2[0], p2[1])
                    self.canvas.create_line(cx1, cy1, cx2, cy2,
                                            fill=self.EDGE_SELECTED, width=4)

        # Draw ghost line for edge drag (original position)
        if selected and self.edge_drag_origin:
            for (gp1, gp2) in self.edge_drag_origin:
                gx1, gy1 = self._world_to_canvas(gp1[0], gp1[1])
                gx2, gy2 = self._world_to_canvas(gp2[0], gp2[1])
                self.canvas.create_line(gx1, gy1, gx2, gy2,
                                        fill="#AAAAAA", width=1, dash=(4, 4))

        # Draw vertices in edge/add/delete modes
        if selected and self.mode in ("edge", "wall", "add", "delete"):
            for vi, pt in enumerate(tp):
                vx, vy = self._world_to_canvas(pt[0], pt[1])
                r = 4
                is_sel_v = (self.selected_vertex == (index, vi))
                color = self.EDGE_SELECTED if is_sel_v else self.VERTEX_COLOR
                self.canvas.create_oval(vx-r, vy-r, vx+r, vy+r,
                                        fill=color, outline=color)

        # Openings -- colored segments on wall edges
        for oi, opn in enumerate(room.openings):
            if opn.wall_idx >= len(tp):
                continue
            p1 = tp[opn.wall_idx]
            p2 = tp[(opn.wall_idx + 1) % len(tp)]
            edge = p2 - p1
            wall_len = float(np.linalg.norm(edge))
            if wall_len < 1e-6:
                continue
            t_start, t_end = opn.span_on_wall(wall_len)
            a = p1 + t_start * edge
            b = p1 + t_end * edge
            ax, ay = self._world_to_canvas(a[0], a[1])
            bx, by = self._world_to_canvas(b[0], b[1])
            rgba = OPENING_COLORS.get(opn.kind, (128, 128, 128, 255))
            color = f"#{rgba[0]:02X}{rgba[1]:02X}{rgba[2]:02X}"
            is_hover = (self.hovered_opening == (index, oi))
            # Thicker segment, drawn on top of the wall line.
            self.canvas.create_line(
                ax, ay, bx, by,
                fill=color, width=7 if is_hover else 5)
            # Code letter + dimension at midpoint, offset perpendicular.
            mx = (ax + bx) / 2
            my = (ay + by) / 2
            code = opn.kind[0].upper()  # D / W / I / C
            edge_dir = (b - a)
            L = float(np.linalg.norm(edge_dir))
            if L > 1e-6:
                n = np.array([-edge_dir[1], edge_dir[0]]) / L
                ox, oy = n[0] * 12, -n[1] * 12
            else:
                ox, oy = 0, -12
            self.canvas.create_text(
                mx + ox, my + oy,
                text=f"{code} {opn.width:.2f}m",
                font=("Helvetica", 8, "bold"), fill=color)

            # Hover indicator: dashed halo + endpoint dots +  hint, so the
            # user can tell the opening is right-clickable.
            if is_hover:
                # Halo: extend slightly past the opening ends along the wall.
                halo_extend = 6  # px
                if L > 1e-6:
                    udx = (bx - ax) / L
                    udy = (by - ay) / L
                else:
                    udx, udy = 0, 0
                hx1, hy1 = ax - udx * halo_extend, ay - udy * halo_extend
                hx2, hy2 = bx + udx * halo_extend, by + udy * halo_extend
                self.canvas.create_line(
                    hx1, hy1, hx2, hy2,
                    fill="#FFCC33", width=11, dash=(4, 3))
                # Endpoint markers.
                for (px, py) in ((ax, ay), (bx, by)):
                    self.canvas.create_oval(
                        px - 4, py - 4, px + 4, py + 4,
                        outline="#FFCC33", width=2, fill="")
                # Edit hint near the dimension label.
                self.canvas.create_text(
                    mx + ox, my + oy + 12,
                    text="\u270e right-click",
                    font=("Helvetica", 7, "italic"), fill="#996600")

        # Label
        cx, cz = room.centroid
        lx, ly = self._world_to_canvas(cx, cz)
        self.canvas.create_text(lx, ly, text=room.label,
                                font=("Helvetica", 9, "bold"), fill=self.LABEL_COLOR)

        bounds = room.bounds
        w_m = bounds[2] - bounds[0]
        d_m = bounds[3] - bounds[1]
        self.canvas.create_text(lx, ly + 14,
                                text=f"{w_m:.1f}x{d_m:.1f}m  {room.area:.1f}m\u00b2  {room.rotation_deg:.0f}\u00b0",
                                font=("Helvetica", 7), fill="#666666")

    # -- Interaction: Move mode --

    def _on_click(self, event):
        if self.mode == "move":
            self._move_click(event)
        elif self.mode == "edge":
            self._edge_click(event)
        elif self.mode == "wall":
            self._wall_click(event)
        elif self.mode == "add":
            self._add_click(event)
        elif self.mode == "delete":
            self._delete_click(event)
        elif self.mode == "sketch":
            self._sketch_click(event)
        elif self.mode == "add_opening":
            self._add_opening_click(event)
        elif self.mode == "move_opening":
            self._move_opening_click(event)

    def _on_drag(self, event):
        if self.mode == "move":
            self._move_drag(event)
        elif self.mode == "edge":
            self._edge_drag(event)
        elif self.mode == "wall":
            self._edge_drag(event)  # reuse edge drag logic
        elif self.mode == "sketch":
            self._sketch_drag(event)

    def _on_release(self, event):
        if self.mode == "move":
            self._move_release(event)
        elif self.mode in ("edge", "wall"):
            self._edge_release(event)
        elif self.mode == "sketch":
            self._sketch_release(event)

    def _on_shift_click(self, event):
        """Shift+click: add/remove edge from multi-selection (edge mode)."""
        if self.mode != "edge":
            return
        wx, wz = self._canvas_to_world(event.x, event.y)
        hit = self._hit_test_edge(wx, wz)
        if hit:
            if hit in self.selected_edges:
                self.selected_edges.remove(hit)
            else:
                self.selected_edges.append(hit)
                # Also set the room as selected
                self.selected_room_idx = hit[0]
                self.selected_room = self.layout.rooms[hit[0]]
                self.rot_var.set(f"{self.selected_room.rotation_deg:.1f}")
            self.status_var.set(f"{len(self.selected_edges)} edges selected (Shift+click to add/remove)")
            self._draw()

    def _on_hover(self, event):
        """Track which opening (if any) the mouse is currently over.

        Only redraw when the hovered opening changes -- keeps cursor motion
        cheap. The on-canvas halo + hint is rendered in `_draw_room`.
        """
        wx, wz = self._canvas_to_world(event.x, event.y)
        hit = self._hit_test_opening(wx, wz)
        if hit != self.hovered_opening:
            self.hovered_opening = hit
            self._draw()

    def _on_scroll(self, event):
        if self.selected_room and self.mode == "move":
            # Scroll = fine rotation
            delta = 5.0 if event.delta > 0 else -5.0
            self._save_undo()
            self.selected_room.rotation_deg = (self.selected_room.rotation_deg + delta) % 360
            self.rot_var.set(f"{self.selected_room.rotation_deg:.1f}")
            self.status_var.set(f"Rotation: {self.selected_room.rotation_deg:.1f}\u00b0")
            self._draw()
        else:
            factor = 1.1 if event.delta > 0 else 0.9
            self._zoom(factor)

    # -- Move mode handlers --

    def _move_click(self, event):
        wx, wz = self._canvas_to_world(event.x, event.y)
        clicked_idx = self._hit_test_room(wx, wz)

        if clicked_idx is not None:
            self.selected_room_idx = clicked_idx
            self.selected_room = self.layout.rooms[clicked_idx]
            self.drag_start = (event.x, event.y,
                               self.selected_room.position[0],
                               self.selected_room.position[1])
            self.rot_var.set(f"{self.selected_room.rotation_deg:.1f}")
            self.status_var.set(
                f"Selected: {self.selected_room.label} | "
                f"{self.selected_room.n_walls} walls, {self.selected_room.area:.1f}m\u00b2")
        else:
            self.selected_room = None
            self.selected_room_idx = None
            self.drag_start = None
            self.status_var.set("Mode: Move | Click a room to select.")
        self._draw()

    def _move_drag(self, event):
        if not self.selected_room or not self.drag_start:
            return
        dx = (event.x - self.drag_start[0]) / self.scale
        dz = -(event.y - self.drag_start[1]) / self.scale
        nx, nz = self.drag_start[2] + dx, self.drag_start[3] + dz
        nx, nz = self._snap_to_grid(nx, nz)
        self.selected_room.position = [nx, nz]

        self.snap_candidates = []
        snaps = find_snap_edges(self.selected_room, self.layout.rooms)
        for shift, m_mid, o_mid in snaps:
            self.snap_candidates.append((
                float(o_mid[0] - shift[0]/2), float(o_mid[1] - shift[1]/2),
                float(o_mid[0] + shift[0]/2), float(o_mid[1] + shift[1]/2)))
        self._draw()

    def _move_release(self, event):
        if self.selected_room:
            self._save_undo()
            apply_best_snap(self.selected_room, self.layout.rooms)
            self.snap_candidates = []
            self._draw()

    # -- Edge select mode handlers --

    def _edge_click(self, event):
        """Edge mode = vertex drag only. Click a vertex to drag it."""
        wx, wz = self._canvas_to_world(event.x, event.y)
        vertex_hit = self._hit_test_vertex(wx, wz, threshold_px=14)

        if vertex_hit:
            ri, vi = vertex_hit
            self.selected_room_idx = ri
            self.selected_room = self.layout.rooms[ri]
            self.selected_vertex = vertex_hit
            self.selected_edge = None
            self.selected_edges = []
            self.edge_drag_start = (event.x, event.y)
            self.edge_drag_origin = None
            self.rot_var.set(f"{self.selected_room.rotation_deg:.1f}")
            self.status_var.set(
                f"Vertex {vi} | Drag to reposition. Adjacent walls follow.")
        else:
            # Click on room to select it (for rotation etc)
            self.selected_vertex = None
            self.selected_edge = None
            self.selected_edges = []
            ri = self._hit_test_room(wx, wz)
            if ri is not None:
                self.selected_room_idx = ri
                self.selected_room = self.layout.rooms[ri]
                self.rot_var.set(f"{self.selected_room.rotation_deg:.1f}")
            else:
                self.selected_room_idx = None
                self.selected_room = None
        self._draw()

    def _wall_click(self, event):
        """Wall mode click -- only selects edges for wall slide, never vertices."""
        wx, wz = self._canvas_to_world(event.x, event.y)
        hit = self._hit_test_edge(wx, wz)
        if hit:
            ri, ei = hit
            self.selected_room_idx = ri
            self.selected_room = self.layout.rooms[ri]
            self.selected_edge = (ri, ei)
            self.selected_vertex = None
            self.selected_edges = [(ri, ei)]
            self.edge_drag_start = (event.x, event.y)

            tp = self.selected_room.transformed_polygon
            p1, p2 = tp[ei], tp[(ei + 1) % len(tp)]
            self.edge_drag_origin = [(p1.copy(), p2.copy())]
            length = float(np.linalg.norm(p2 - p1))

            self.status_var.set(
                f"Wall {ei}: {length:.2f}m | Drag to slide. Shift+click to multi-select.")
            self.rot_var.set(f"{self.selected_room.rotation_deg:.1f}")
        else:
            self.selected_edge = None
            self.selected_edges = []
            self.selected_vertex = None
            self.edge_drag_origin = None
            ri = self._hit_test_room(wx, wz)
            if ri is not None:
                self.selected_room_idx = ri
                self.selected_room = self.layout.rooms[ri]
            else:
                self.selected_room_idx = None
                self.selected_room = None
        self._draw()

    def _edge_drag(self, event):
        """Drag edge (wall slide) or vertex (corner reposition).

        If a vertex is selected, drag it freely -- adjacent edges follow.
        If an edge is selected, slide it along its normal.
        """
        # Vertex drag mode
        if self.selected_vertex and self.edge_drag_start is not None:
            ri, vi = self.selected_vertex
            room = self.layout.rooms[ri]
            wx, wz = self._canvas_to_world(event.x, event.y)
            if self.grid_snap:
                wx, wz = self._snap_to_grid(wx, wz)
            local = self._world_to_local(room, np.array([wx, wz]))
            room.polygon[vi] = local
            self.status_var.set(
                f"Vertex {vi}: ({wx:.2f}, {wz:.2f})")
            self._draw()
            return

        if not self.selected_edges or self.edge_drag_start is None:
            return

        dx = (event.x - self.edge_drag_start[0]) / self.scale
        dy = -(event.y - self.edge_drag_start[1]) / self.scale
        drag_vec = np.array([dx, dy])

        for (ri, ei) in self.selected_edges:
            room = self.layout.rooms[ri]
            tp = room.transformed_polygon
            n = len(tp)

            p_cur = tp[ei]
            p_next = tp[(ei + 1) % n]
            edge_dir = p_next - p_cur
            edge_len = np.linalg.norm(edge_dir)
            if edge_len < 0.01:
                continue
            normal = np.array([-edge_dir[1], edge_dir[0]]) / edge_len

            dist = float(np.dot(drag_vec, normal))
            if self.grid_snap:
                dist = round(dist / self.grid_size) * self.grid_size
            if abs(dist) < 1e-6:
                continue

            # Compute the shift for the two edge vertices in local space
            # The wall moves along its normal -- only 2 vertices change
            world_shift = normal * dist
            local_shift = self._world_delta_to_local(room, world_shift)

            new_poly = [list(p) for p in room.polygon]
            new_poly[ei] = [room.polygon[ei][0] + local_shift[0],
                            room.polygon[ei][1] + local_shift[1]]
            j = (ei + 1) % n
            new_poly[j] = [room.polygon[j][0] + local_shift[0],
                           room.polygon[j][1] + local_shift[1]]
            room.polygon = new_poly

        self.edge_drag_start = (event.x, event.y)

        # Status
        if self.selected_edge:
            ri, ei = self.selected_edge
            tp = self.layout.rooms[ri].transformed_polygon
            p1n, p2n = tp[ei], tp[(ei + 1) % len(tp)]
            new_len = float(np.linalg.norm(p2n - p1n))
            total_drag = 0.0
            if self.edge_drag_origin:
                orig_mid = (self.edge_drag_origin[0][0] + self.edge_drag_origin[0][1]) / 2
                curr_mid = (p1n + p2n) / 2
                total_drag = float(np.linalg.norm(curr_mid - orig_mid))
            self.status_var.set(
                f"Edge: {new_len:.2f}m | Moved {total_drag:.2f}m | "
                f"{len(self.selected_edges)} edge(s)")

        self._draw()

    def _world_to_local(self, room, world_pt):
        """Convert a world 2D point back to room-local polygon coordinates."""
        pt = np.array(world_pt, dtype=np.float64)
        pt[0] -= room.position[0]
        pt[1] -= room.position[1]
        if room.rotation_deg != 0:
            center = np.array(room.rotation_center or
                              np.array(room.polygon).mean(axis=0).tolist(),
                              dtype=np.float64)
            angle = np.radians(-room.rotation_deg)
            cos_a, sin_a = np.cos(angle), np.sin(angle)
            rel = pt - center
            pt = np.array([rel[0] * cos_a - rel[1] * sin_a,
                           rel[0] * sin_a + rel[1] * cos_a]) + center
        return [float(pt[0]), float(pt[1])]

    def _world_delta_to_local(self, room, world_delta):
        """Convert a world-space displacement vector to local coords (rotation only)."""
        d = np.array(world_delta, dtype=np.float64)
        if room.rotation_deg != 0:
            angle = np.radians(-room.rotation_deg)
            cos_a, sin_a = np.cos(angle), np.sin(angle)
            d = np.array([d[0] * cos_a - d[1] * sin_a,
                          d[0] * sin_a + d[1] * cos_a])
        return d

    def _edge_release(self, event):
        if self.selected_edges or self.selected_vertex:
            self._save_undo()
            # Walls may have shrunk during the drag. Clamp opening widths to
            # fit the new lengths; drop any that can no longer fit at all.
            if self.selected_room is not None:
                dropped = self._clamp_openings_after_drag(self.selected_room)
                if dropped:
                    self.status_var.set(
                        f"Dropped {dropped} opening(s) that no longer fit.")
        self.edge_drag_start = None
        self.edge_drag_origin = None
        self._draw()

    def _clamp_openings_after_drag(self, room: RoomShape) -> int:
        """Clamp opening widths to fit walls after a vertex/edge drag.

        Openings keep their wall_idx and t_center (since drags preserve
        normalized position). Width is capped at 95% of the new wall
        length; any opening on a wall shorter than 0.2 m is dropped.
        Returns the number of dropped openings.
        """
        tp = room.transformed_polygon
        kept: List[Opening] = []
        dropped = 0
        for opn in room.openings:
            if opn.wall_idx >= len(tp):
                dropped += 1
                continue
            p1 = tp[opn.wall_idx]
            p2 = tp[(opn.wall_idx + 1) % len(tp)]
            wall_len = float(np.linalg.norm(p2 - p1))
            if wall_len < 0.2:
                dropped += 1
                continue
            max_w = 0.95 * wall_len
            if opn.width > max_w:
                opn.width = max(0.1, max_w)
            # Pull t_center back so the opening stays inside the wall.
            half = (opn.width / 2.0) / wall_len
            if opn.t_center - half < 0:
                opn.t_center = half + 1e-4
            elif opn.t_center + half > 1:
                opn.t_center = 1 - half - 1e-4
            kept.append(opn)
        room.openings = kept
        return dropped

    # -- Add mode: split edge --

    def _add_click(self, event):
        wx, wz = self._canvas_to_world(event.x, event.y)
        hit = self._hit_test_edge(wx, wz)
        if not hit:
            return
        ri, ei = hit
        room = self.layout.rooms[ri]

        self._save_undo()

        # Capture opening world-positions before we change the polygon.
        captured = self._capture_opening_world_centers(room)

        # Insert a new vertex at the click point (in local coords)
        tp = room.transformed_polygon
        p1, p2 = tp[ei], tp[(ei + 1) % len(tp)]
        # Project click onto edge
        edge = p2 - p1
        t = np.clip(np.dot(np.array([wx, wz]) - p1, edge) / np.dot(edge, edge), 0.1, 0.9)
        new_pt_world = p1 + t * edge

        # Convert back to local coords (undo position + rotation)
        local = np.array([new_pt_world[0] - room.position[0],
                          new_pt_world[1] - room.position[1]])
        if room.rotation_deg != 0:
            angle = np.radians(-room.rotation_deg)
            cos_a, sin_a = np.cos(angle), np.sin(angle)
            center = np.array(room.polygon).mean(axis=0)
            rel = local - center
            local = np.array([rel[0]*cos_a - rel[1]*sin_a,
                              rel[0]*sin_a + rel[1]*cos_a]) + center

        room.polygon.insert(ei + 1, [float(local[0]), float(local[1])])
        room.n_walls = len(room.polygon)

        # Re-anchor openings: they migrate to whichever child wall contains
        # their original world-space midpoint. Any that no longer fit are dropped.
        kept, dropped = self._resnap_openings_to_polygon(room, captured)

        self.selected_room_idx = ri
        self.selected_room = room
        msg = f"Added vertex on edge {ei} of {room.label}"
        if dropped:
            msg += f" ({dropped} opening(s) dropped -- no longer fit)"
        self.status_var.set(msg)
        self._draw()

    # -- Delete mode: remove vertex --

    def _delete_click(self, event):
        wx, wz = self._canvas_to_world(event.x, event.y)
        hit = self._hit_test_vertex(wx, wz)
        if not hit:
            return
        ri, vi = hit
        room = self.layout.rooms[ri]

        if len(room.polygon) <= 3:
            self.status_var.set("Cannot delete -- room needs at least 3 vertices")
            return

        self._save_undo()
        room.polygon.pop(vi)
        room.n_walls = len(room.polygon)

        self.selected_room_idx = ri
        self.selected_room = room
        self.status_var.set(f"Removed vertex {vi} from {room.label}")
        self._draw()

    def _delete_selected_edge(self):
        """Delete the currently selected edge (collapses 2 vertices -> 1)."""
        if not self.selected_edge:
            self.status_var.set(
                "Select a wall first: use Wall mode (W), click an edge, then X to delete it")
            return

        ri, ei = self.selected_edge
        room = self.layout.rooms[ri]

        # Warn if the wall (or the one that gets merged with it) carries
        # openings. Per spec: deleting an edge removes any openings that
        # lived on it; neighbors are re-anchored to the nearest surviving
        # wall by world position.
        doomed_walls = {ei, (ei + 1) % len(room.polygon)}
        affected = [o for o in room.openings if o.wall_idx in doomed_walls]
        if affected:
            from tkinter import messagebox
            if not messagebox.askyesno(
                "Delete wall with openings?",
                f"This wall has {len(affected)} opening(s) that will be "
                "removed. Continue?"):
                return

        result = delete_edge_safe(room.polygon, ei)

        if not result["ok"]:
            self.status_var.set(f"Cannot delete edge: {result['reason']}")
            return

        self._save_undo()
        # Drop openings on the deleted wall up-front; remaining ones are
        # re-snapped to the new polygon by world position.
        survivors = [o for o in room.openings if o.wall_idx not in doomed_walls]
        room.openings = survivors
        captured = self._capture_opening_world_centers(room)
        room.polygon = result["new_polygon"]
        room.n_walls = len(room.polygon)
        kept, dropped = self._resnap_openings_to_polygon(room, captured)
        if dropped:
            print(f"  Dropped {dropped} opening(s) that no longer fit.")

        area_pct = (result["area_after"] / max(result["area_before"], 0.01)) * 100
        self.selected_edge = None
        self.selected_edges = []
        self.selected_room_idx = ri
        self.selected_room = room
        self.status_var.set(
            f"Deleted edge {ei} from {room.label} "
            f"(area: {result['area_before']:.1f} -> {result['area_after']:.1f}, "
            f"{area_pct:.0f}%)")
        self._draw()

    # -- Sketch mode: drop placeholder rectangles --

    def _sketch_click(self, event):
        """Start a click-drag on empty canvas to create a new sketch rectangle.

        Clicking on an existing room selects it (for rotate/resize/set-size)
        instead of starting a new sketch.
        """
        wx, wz = self._canvas_to_world(event.x, event.y)
        hit_idx = self._hit_test_room(wx, wz)
        if hit_idx is not None:
            # Select existing room -- reuse move-mode behavior for drag/rotate.
            self.selected_room_idx = hit_idx
            self.selected_room = self.layout.rooms[hit_idx]
            self.drag_start = (event.x, event.y,
                               self.selected_room.position[0],
                               self.selected_room.position[1])
            self.rot_var.set(f"{self.selected_room.rotation_deg:.1f}")
            self.sketch_drag_origin = None
            self.status_var.set(
                f"Selected: {self.selected_room.label} | "
                f"{'SKETCH' if self.selected_room.is_sketch else 'scan'}")
            self._draw()
            return

        # Empty space -- begin rubber-band for new sketch.
        if self.grid_snap:
            wx, wz = self._snap_to_grid(wx, wz)
        self.sketch_drag_origin = (wx, wz)
        self.sketch_preview = (wx, wz, wx, wz)
        self.selected_room = None
        self.selected_room_idx = None
        self.status_var.set("Sketch | Drag to size the rectangle, release to drop")
        self._draw()

    def _sketch_drag(self, event):
        # If an existing room is selected, route to move-mode drag.
        if self.sketch_drag_origin is None:
            if self.selected_room and self.drag_start:
                self._move_drag(event)
            return

        wx, wz = self._canvas_to_world(event.x, event.y)
        if self.grid_snap:
            wx, wz = self._snap_to_grid(wx, wz)
        x0, z0 = self.sketch_drag_origin
        self.sketch_preview = (x0, z0, wx, wz)
        self._draw()

    def _sketch_release(self, event):
        if self.sketch_drag_origin is None:
            # Not drawing -- might be the tail of a move-mode drag on selected room.
            if self.selected_room and self.drag_start:
                self._move_release(event)
            return

        wx, wz = self._canvas_to_world(event.x, event.y)
        if self.grid_snap:
            wx, wz = self._snap_to_grid(wx, wz)
        x0, z0 = self.sketch_drag_origin
        w = abs(wx - x0)
        d = abs(wz - z0)
        cx = (x0 + wx) / 2
        cz = (z0 + wz) / 2

        self.sketch_drag_origin = None
        self.sketch_preview = None

        # Reject if drag was too small -- a single click shouldn't make a
        # near-zero-size rectangle. Use a minimum of 0.5 m on both sides.
        MIN_SIZE = 0.5
        if w < MIN_SIZE or d < MIN_SIZE:
            self.status_var.set("Sketch rectangle too small -- drag further to create.")
            self._draw()
            return

        self._save_undo()
        room_id = self._unique_sketch_id()
        label = f"Sketch {sum(1 for r in self.layout.rooms if r.is_sketch) + 1}"
        sketch = make_sketch_rectangle(room_id, label, (cx, cz), (w, d))
        self.layout.rooms.append(sketch)
        self.selected_room = sketch
        self.selected_room_idx = len(self.layout.rooms) - 1
        self.status_var.set(
            f"Sketch room added: {label} ({w:.1f}x{d:.1f} m). "
            f"Press K to add more, or Set Size... for exact dimensions.")
        self._draw()

    def _unique_sketch_id(self) -> str:
        existing = {r.room_id for r in self.layout.rooms}
        i = 1
        while f"sketch_{i}" in existing:
            i += 1
        return f"sketch_{i}"

    def _set_sketch_size(self):
        """Prompt for exact WxD dimensions on the selected sketch room."""
        from tkinter import simpledialog, messagebox
        if not self.selected_room:
            messagebox.showinfo("Set Size", "Select a sketch room first.")
            return
        if not self.selected_room.is_sketch:
            messagebox.showinfo(
                "Set Size",
                "This room has already been replaced by a scan -- use Scale% instead.")
            return

        current = self.selected_room.sketch_size or [4.0, 3.0]
        text = simpledialog.askstring(
            "Set Sketch Size",
            "Enter width x depth in meters (e.g. 4.0 x 3.0):",
            initialvalue=f"{current[0]:.1f} x {current[1]:.1f}")
        if not text:
            return
        try:
            parts = text.lower().replace("x", "x").split("x")
            w = float(parts[0].strip())
            d = float(parts[1].strip())
        except (ValueError, IndexError):
            messagebox.showerror("Set Size", f"Could not parse '{text}'.")
            return
        if w < 0.5 or d < 0.5:
            messagebox.showerror("Set Size", "Dimensions must be at least 0.5 m.")
            return

        self._save_undo()
        hx, hz = w / 2, d / 2
        self.selected_room.polygon = [[-hx, -hz], [hx, -hz], [hx, hz], [-hx, hz]]
        self.selected_room.sketch_size = [w, d]
        self.selected_room.area = w * d
        self.selected_room.wall_lengths = [w, d, w, d]
        self.selected_room.rotation_center = None  # recompute from new polygon
        self.status_var.set(
            f"Resized {self.selected_room.label} to {w:.1f} x {d:.1f} m.")
        self._draw()

    # -- Opening mode: place doors / windows / insets / cutouts --

    def _begin_add_opening(self, kind: str):
        """Enter transient add-opening mode from the More v submenu."""
        if kind not in OPENING_KINDS:
            return
        self.pending_opening_kind = kind
        # Remember where to return after placement / cancel.
        if self.mode != "add_opening":
            self.previous_mode = self.mode
        self._set_mode("add_opening")
        self.status_var.set(
            f"Add {kind.title()} | Click a wall to place ({self._default_size_str(kind)}). "
            "Esc cancels.")

    def _default_size_str(self, kind: str) -> str:
        from building_assembly.room_layout import OPENING_DEFAULTS
        d = OPENING_DEFAULTS[kind]
        return f"{d['width']:.1f}x{d['height']:.1f} m"

    def _add_opening_click(self, event):
        """Place the pending opening on whichever wall was clicked."""
        if not self.pending_opening_kind:
            self._cancel_add_opening()
            return

        wx, wz = self._canvas_to_world(event.x, event.y)
        hit = self._hit_test_edge(wx, wz, threshold_px=12)
        if not hit:
            self.status_var.set(
                f"Add {self.pending_opening_kind.title()} | Click directly on "
                "a wall edge. Esc cancels.")
            return

        ri, ei = hit
        room = self.layout.rooms[ri]
        tp = room.transformed_polygon
        p1, p2 = tp[ei], tp[(ei + 1) % len(tp)]
        edge = p2 - p1
        wall_len = float(np.linalg.norm(edge))
        if wall_len < 0.1:
            self.status_var.set("Wall is too short for an opening.")
            return

        # Project click onto the edge to get t_center in [0, 1].
        t = float(np.clip(np.dot(np.array([wx, wz]) - p1, edge) /
                          np.dot(edge, edge), 0.0, 1.0))

        kind = self.pending_opening_kind
        opn = Opening.make_default(kind, wall_idx=ei, t_center=t)

        ok, reason = can_place_opening(
            wall_length=wall_len,
            existing=room.openings,
            wall_idx=ei,
            new_t_center=t,
            new_width=opn.width,
            min_gap=self.OPENING_MIN_GAP,
        )
        if not ok:
            # Try a small auto-shift to the nearest valid spot before giving up.
            shifted = self._nudge_to_valid_t(
                wall_len, room.openings, ei, t, opn.width)
            if shifted is None:
                self.status_var.set(f"Cannot place {kind}: {reason}")
                return
            t = shifted
            opn.t_center = t

        self._save_undo()
        room.openings.append(opn)
        self.selected_room_idx = ri
        self.selected_room = room
        self.status_var.set(
            f"Added {kind} at t={t:.2f} on wall {ei} of {room.label} "
            f"({opn.width:.2f}x{opn.height:.2f} m). "
            "Right-click to edit or delete.")
        self._cancel_add_opening(restore_mode=True, redraw=True)

    def _nudge_to_valid_t(
        self, wall_len, existing, wall_idx, t_center, width,
        step: float = 0.01, max_shift_m: float = 0.2,
    ):
        """Search up to +/-max_shift_m for a valid t_center. None if no fit."""
        step_norm = step / wall_len
        max_steps = int((max_shift_m / wall_len) / step_norm) + 1
        for s in range(1, max_steps + 1):
            for delta in (+s * step_norm, -s * step_norm):
                t_try = t_center + delta
                ok, _ = can_place_opening(
                    wall_len, existing, wall_idx, t_try, width,
                    min_gap=self.OPENING_MIN_GAP)
                if ok:
                    return t_try
        return None

    def _cancel_add_opening(self, restore_mode: bool = True, redraw: bool = False):
        """Clear pending placement and return to the previous mode."""
        self.pending_opening_kind = None
        if restore_mode and self.previous_mode and self.previous_mode != "add_opening":
            self._set_mode(self.previous_mode)
        elif redraw:
            self._draw()

    # -- Opening: migration helpers for wall edits --

    def _capture_opening_world_centers(self, room: RoomShape):
        """Record each opening's current world-space midpoint.

        Call this *before* mutating `room.polygon`. Returns a list of
        (opening, world_xy, wall_length_before) so `_resnap_openings_to_polygon`
        can place them back after the polygon has changed.
        """
        tp = room.transformed_polygon
        out = []
        for opn in list(room.openings):
            if opn.wall_idx >= len(tp):
                continue
            p1 = tp[opn.wall_idx]
            p2 = tp[(opn.wall_idx + 1) % len(tp)]
            edge = p2 - p1
            wall_len = float(np.linalg.norm(edge))
            if wall_len < 1e-6:
                continue
            center = p1 + opn.t_center * edge
            out.append((opn, np.array(center), wall_len))
        return out

    def _resnap_openings_to_polygon(
        self, room: RoomShape, captured, max_snap_dist: float = 0.3,
    ):
        """Reassign wall_idx + t_center for each captured opening.

        Each opening is re-anchored to the closest wall in the (possibly
        changed) polygon that is within `max_snap_dist` meters AND can still
        fit the opening's width. Openings that don't fit anywhere are
        dropped; returns (kept, dropped) counts.
        """
        tp = room.transformed_polygon
        new_list: List[Opening] = []
        dropped = 0
        for opn, world_center, _old_len in captured:
            best = None
            best_dist = float("inf")
            for ei in range(len(tp)):
                a = tp[ei]
                b = tp[(ei + 1) % len(tp)]
                edge = b - a
                wall_len = float(np.linalg.norm(edge))
                if wall_len < 1e-6:
                    continue
                t = float(np.clip(
                    np.dot(world_center - a, edge) / np.dot(edge, edge),
                    0.0, 1.0))
                proj = a + t * edge
                d = float(np.linalg.norm(world_center - proj))
                if d < best_dist:
                    best_dist = d
                    best = (ei, t, wall_len)
            if best is None or best_dist > max_snap_dist:
                dropped += 1
                continue

            ei, t, wall_len = best
            # Clamp width to fit the new wall if needed (95% max).
            max_width = max(0.1, 0.95 * wall_len)
            w = min(opn.width, max_width)
            # Pick nearest valid t_center given the (possibly reduced) width.
            others = new_list  # openings already re-placed
            ok, _ = can_place_opening(
                wall_len, [o for o in others if o.wall_idx == ei],
                ei, t, w, min_gap=self.OPENING_MIN_GAP)
            if not ok:
                shifted = self._nudge_to_valid_t(
                    wall_len, [o for o in others if o.wall_idx == ei],
                    ei, t, w)
                if shifted is None:
                    dropped += 1
                    continue
                t = shifted

            opn.wall_idx = ei
            opn.t_center = t
            opn.width = w
            new_list.append(opn)

        room.openings = new_list
        return len(new_list), dropped

    # -- Opening: right-click for properties / delete --

    def _on_right_click(self, event):
        """Right-click near an opening -> context menu (Edit / Move / Delete)."""
        wx, wz = self._canvas_to_world(event.x, event.y)
        hit = self._hit_test_opening(wx, wz)
        if not hit:
            return
        ri, oi = hit
        self._show_opening_context_menu(ri, oi, event.x_root, event.y_root)

    def _show_opening_context_menu(self, ri: int, oi: int,
                                    screen_x: int, screen_y: int):
        opn = self.layout.rooms[ri].openings[oi]
        menu = tk.Menu(self.canvas, tearoff=0)
        menu.add_command(
            label=f"Edit {opn.kind}\u2026",
            command=lambda: self._edit_opening_size(ri, oi))
        menu.add_command(
            label=f"Move {opn.kind}",
            command=lambda: self._begin_move_opening(ri, oi))
        menu.add_separator()
        menu.add_command(
            label=f"Delete {opn.kind}",
            command=lambda: self._delete_opening(ri, oi))
        try:
            menu.tk_popup(screen_x, screen_y)
        finally:
            menu.grab_release()

    def _hit_test_opening(self, wx, wz):
        """Return (room_idx, opening_idx) for opening near (wx, wz), or None."""
        threshold = self.OPENING_HIT_PX / self.scale
        best = None
        best_dist = threshold
        for ri, room in enumerate(self.layout.rooms):
            tp = room.transformed_polygon
            for oi, opn in enumerate(room.openings):
                if opn.wall_idx >= len(tp):
                    continue
                p1 = tp[opn.wall_idx]
                p2 = tp[(opn.wall_idx + 1) % len(tp)]
                edge = p2 - p1
                wall_len = float(np.linalg.norm(edge))
                if wall_len < 1e-6:
                    continue
                t_start, t_end = opn.span_on_wall(wall_len)
                # Distance from click to the midpoint of the opening span.
                mid_world = p1 + ((t_start + t_end) / 2.0) * edge
                d = float(np.linalg.norm(np.array([wx, wz]) - mid_world))
                if d < best_dist:
                    best_dist = d
                    best = (ri, oi)
        return best

    def _edit_opening_size(self, ri: int, oi: int):
        """Edit the width / height / sill of an existing opening."""
        from tkinter import simpledialog, messagebox
        room = self.layout.rooms[ri]
        opn = room.openings[oi]
        tp = room.transformed_polygon
        p1, p2 = tp[opn.wall_idx], tp[(opn.wall_idx + 1) % len(tp)]
        wall_len = float(np.linalg.norm(p2 - p1))

        new_w = simpledialog.askfloat(
            f"Edit {opn.kind}",
            f"Width (m) -- wall is {wall_len:.2f} m:",
            initialvalue=opn.width, minvalue=0.1, maxvalue=wall_len)
        if new_w is None:
            return
        new_h = simpledialog.askfloat(
            f"Edit {opn.kind}", "Height (m):",
            initialvalue=opn.height, minvalue=0.1, maxvalue=5.0)
        if new_h is None:
            return
        new_sill = simpledialog.askfloat(
            f"Edit {opn.kind}", "Sill height (m from floor, 0 for doors):",
            initialvalue=opn.sill_height, minvalue=0.0, maxvalue=5.0)
        if new_sill is None:
            return

        # Re-check overlap with the new width against the other openings.
        others = [o for i, o in enumerate(room.openings) if i != oi]
        ok, reason = can_place_opening(
            wall_len, others, opn.wall_idx, opn.t_center, new_w,
            min_gap=self.OPENING_MIN_GAP)
        if not ok:
            messagebox.showerror(
                "Edit Opening",
                f"Width {new_w:.2f} m does not fit: {reason}")
            return

        self._save_undo()
        opn.width = float(new_w)
        opn.height = float(new_h)
        opn.sill_height = float(new_sill)
        self.status_var.set(
            f"Updated {opn.kind} on wall {opn.wall_idx}: "
            f"{opn.width:.2f}x{opn.height:.2f} m (sill {opn.sill_height:.2f})")
        self._draw()

    def _delete_opening(self, ri: int, oi: int):
        """Remove an opening immediately (no confirm -- Undo is one shortcut away)."""
        self._save_undo()
        room = self.layout.rooms[ri]
        kind = room.openings[oi].kind
        room.openings.pop(oi)
        # Clear hover state if it pointed at the now-gone opening.
        if self.hovered_opening == (ri, oi):
            self.hovered_opening = None
        self.status_var.set(f"Deleted {kind} from {room.label}.")
        self._draw()

    def _begin_move_opening(self, ri: int, oi: int):
        """Enter transient move-opening mode; next click sets new t_center."""
        self.moving_opening = (ri, oi)
        if self.mode != "move_opening":
            self.previous_mode = self.mode
        opn = self.layout.rooms[ri].openings[oi]
        self._set_mode("move_opening")
        self.status_var.set(
            f"Move {opn.kind} | Click new position on wall {opn.wall_idx}. "
            "Esc cancels.")

    def _move_opening_click(self, event):
        """Place the moving opening at a clicked spot on the same wall."""
        if not self.moving_opening:
            self._set_mode(self.previous_mode or "move")
            return
        ri, oi = self.moving_opening
        room = self.layout.rooms[ri]
        if oi >= len(room.openings):
            self._cancel_move_opening()
            return
        opn = room.openings[oi]
        tp = room.transformed_polygon
        if opn.wall_idx >= len(tp):
            self._cancel_move_opening()
            return
        p1 = tp[opn.wall_idx]
        p2 = tp[(opn.wall_idx + 1) % len(tp)]
        edge = p2 - p1
        wall_len = float(np.linalg.norm(edge))
        if wall_len < 1e-6:
            self._cancel_move_opening()
            return

        wx, wz = self._canvas_to_world(event.x, event.y)
        t = float(np.clip(np.dot(np.array([wx, wz]) - p1, edge) /
                          np.dot(edge, edge), 0.0, 1.0))

        others = [o for i, o in enumerate(room.openings) if i != oi]
        ok, reason = can_place_opening(
            wall_len, others, opn.wall_idx, t, opn.width,
            min_gap=self.OPENING_MIN_GAP)
        if not ok:
            shifted = self._nudge_to_valid_t(
                wall_len, others, opn.wall_idx, t, opn.width)
            if shifted is None:
                self.status_var.set(f"Cannot move there: {reason}")
                return
            t = shifted

        self._save_undo()
        opn.t_center = t
        self.moving_opening = None
        self.status_var.set(
            f"Moved {opn.kind} to t={t:.2f} on wall {opn.wall_idx}.")
        self._set_mode(self.previous_mode or "move")

    def _cancel_move_opening(self):
        self.moving_opening = None
        self._set_mode(self.previous_mode or "move")

    # -- Hit testing --

    def _hit_test_room(self, wx, wz) -> Optional[int]:
        from building_assembly.floor_assembly import _points_in_polygon
        for i in reversed(range(len(self.layout.rooms))):
            tp = self.layout.rooms[i].transformed_polygon
            mask = _points_in_polygon(np.array([[wx, wz]], dtype=np.float64), tp)
            if mask[0]:
                return i
        return None

    def _hit_test_edge(self, wx, wz, threshold_px=8) -> Optional[Tuple[int, int]]:
        threshold = threshold_px / self.scale
        best = None
        best_dist = threshold

        for ri, room in enumerate(self.layout.rooms):
            tp = room.transformed_polygon
            for ei in range(len(tp)):
                p1, p2 = tp[ei], tp[(ei + 1) % len(tp)]
                # Point-to-segment distance
                edge = p2 - p1
                edge_len_sq = np.dot(edge, edge)
                if edge_len_sq < 1e-8:
                    continue
                t = np.clip(np.dot(np.array([wx, wz]) - p1, edge) / edge_len_sq, 0, 1)
                proj = p1 + t * edge
                dist = float(np.linalg.norm(np.array([wx, wz]) - proj))
                if dist < best_dist:
                    best_dist = dist
                    best = (ri, ei)
        return best

    def _hit_test_vertex(self, wx, wz, threshold_px=10) -> Optional[Tuple[int, int]]:
        threshold = threshold_px / self.scale
        for ri, room in enumerate(self.layout.rooms):
            tp = room.transformed_polygon
            for vi, pt in enumerate(tp):
                dist = float(np.linalg.norm(np.array([wx, wz]) - pt))
                if dist < threshold:
                    return (ri, vi)
        return None

    # -- Rotation --

    def _rotate_by(self, degrees):
        if self.selected_room:
            self._save_undo()
            self.selected_room.rotation_deg = (self.selected_room.rotation_deg + degrees) % 360
            self.rot_var.set(f"{self.selected_room.rotation_deg:.1f}")
            self.status_var.set(f"Rotation: {self.selected_room.rotation_deg:.1f}\u00b0")
            self._draw()

    def _on_rot_entry(self, event):
        if self.selected_room:
            try:
                val = float(self.rot_var.get()) % 360
                self._save_undo()
                self.selected_room.rotation_deg = val
                self.rot_var.set(f"{val:.1f}")
                self._draw()
            except ValueError:
                pass

    # -- Undo/Redo --

    def _save_undo(self):
        state = self.layout.to_dict()
        self.undo_stack.append(state)
        self.redo_stack.clear()
        if len(self.undo_stack) > 50:
            self.undo_stack.pop(0)

    def _undo(self):
        if not self.undo_stack:
            return
        self.redo_stack.append(self.layout.to_dict())
        state = self.undo_stack.pop()
        self.layout = RoomLayout.from_dict(state)
        self.selected_room = None
        self.selected_room_idx = None
        self.selected_edge = None
        self.status_var.set("Undo")
        self._draw()

    def _redo(self):
        if not self.redo_stack:
            return
        self.undo_stack.append(self.layout.to_dict())
        state = self.redo_stack.pop()
        self.layout = RoomLayout.from_dict(state)
        self.selected_room = None
        self.selected_room_idx = None
        self.selected_edge = None
        self.status_var.set("Redo")
        self._draw()

    # -- Grid / Zoom --

    def _toggle_grid(self):
        self.grid_snap = not self.grid_snap
        self.grid_var.set(self.grid_snap)
        self.status_var.set(f"Grid snap: {'ON' if self.grid_snap else 'OFF'}")

    def _update_sidebar(self):
        """Refresh the sidebar room list and summary."""
        self.room_listbox.delete(0, tk.END)
        total_area = 0.0
        n_sketches = 0
        for i, room in enumerate(self.layout.rooms):
            marker = "\u2022 " if i == self.selected_room_idx else "  "
            badge = " [SKETCH]" if room.is_sketch else ""
            self.room_listbox.insert(
                tk.END,
                f"{marker}{room.label}{badge} ({room.area:.0f}m\u00b2)")
            total_area += room.area
            if room.is_sketch:
                n_sketches += 1

        if self.selected_room_idx is not None:
            self.room_listbox.selection_set(self.selected_room_idx)

        # Update info for selected room
        if self.selected_room:
            r = self.selected_room
            info = (
                f"{r.label}{' [SKETCH]' if r.is_sketch else ''}\n"
                f"Walls: {r.n_walls}\n"
                f"Area: {r.area:.1f} m\u00b2\n"
                f"Pos: ({r.position[0]:.1f}, {r.position[1]:.1f})\n"
                f"Rot: {r.rotation_deg:.1f}\u00b0")
            if r.fit_residual is not None:
                info += f"\nFit residual: {r.fit_residual:.2f} m"
            self.room_info_var.set(info)
        else:
            self.room_info_var.set("Click a room to see details")

        sketch_note = f", {n_sketches} sketch" if n_sketches else ""
        self.summary_var.set(
            f"{len(self.layout.rooms)} rooms{sketch_note}, "
            f"{total_area:.0f} m\u00b2 total")

    def _on_sidebar_select(self, event):
        """Handle click on sidebar room list."""
        sel = self.room_listbox.curselection()
        if sel:
            idx = sel[0]
            if 0 <= idx < len(self.layout.rooms):
                self.selected_room_idx = idx
                self.selected_room = self.layout.rooms[idx]
                self.rot_var.set(f"{self.selected_room.rotation_deg:.1f}")
                self._update_sidebar()
                self._draw()

    def _zoom(self, factor):
        self.scale *= factor
        self.scale = max(5.0, min(200.0, self.scale))
        self._draw()

    def _initial_fit(self):
        """Called after window renders to set the initial view."""
        self._zoom_to_fit()
        self._draw()

    def _zoom_to_fit(self):
        if not self.layout.rooms:
            return
        all_pts = []
        for r in self.layout.rooms:
            all_pts.extend(r.transformed_polygon.tolist())
        pts = np.array(all_pts)
        bmin, bmax = pts.min(axis=0), pts.max(axis=0)
        extent = bmax - bmin
        # Use actual canvas size, with sensible fallbacks
        self.root.update_idletasks()
        w = self.canvas.winfo_width()
        h = self.canvas.winfo_height()
        if w < 50:
            w = 900
        if h < 50:
            h = 650
        margin = 0.7  # leave some padding
        if extent.max() > 0:
            self.scale = min(w * margin, h * margin) / extent.max()
            self.scale = max(5.0, min(200.0, self.scale))
        center = (bmin + bmax) / 2
        self.offset_x = w / 2 - center[0] * self.scale
        self.offset_z = h / 2 + center[1] * self.scale

    def _scale_selected(self):
        """Scale the selected room uniformly by a percentage."""
        if not self.selected_room:
            self.status_var.set("Select a room first, then Scale%")
            return

        from tkinter import simpledialog
        pct = simpledialog.askfloat(
            "Scale Room",
            f"Scale {self.selected_room.label} by percentage:\n"
            f"(100 = no change, 50 = half size, 200 = double)",
            initialvalue=100.0, minvalue=10.0, maxvalue=500.0)

        if pct is None or pct == 100.0:
            return

        self._save_undo()
        factor = pct / 100.0
        poly = self.selected_room.polygon
        center = np.array(poly, dtype=np.float64).mean(axis=0)

        new_poly = []
        for p in poly:
            rel = np.array(p) - center
            new_poly.append([float(center[0] + rel[0] * factor),
                             float(center[1] + rel[1] * factor)])

        self.selected_room.polygon = new_poly
        self.selected_room.area *= (factor * factor)
        self.status_var.set(f"Scaled {self.selected_room.label} to {pct:.0f}%")
        self._draw()

    def _auto_align(self):
        """Auto-rotate all rooms so their topmost longest wall is horizontal."""
        self._save_undo()
        auto_align_rooms(self.layout.rooms)
        for r in self.layout.rooms:
            self.rot_var.set(f"{r.rotation_deg:.1f}")
        self.status_var.set("Aligned rooms -- topmost longest wall is now horizontal")
        self._draw()

    def _reset_all(self):
        """Re-import rooms from scan legends (discard all edits)."""
        from tkinter import messagebox
        if not messagebox.askyesno("Reset All",
                                    "Discard all edits and re-import from room scans?"):
            return
        self._save_undo()

        # Re-import fresh from legends
        fresh_rooms = []
        for room in self.layout.rooms:
            if room.legend_path and Path(room.legend_path).exists():
                reimported = import_rooms_from_scans(str(Path(room.legend_path).parent.parent))
                for r in reimported:
                    if r.room_id == room.room_id:
                        fresh_rooms.append(r)
                        break
                else:
                    fresh_rooms.append(room)  # fallback: keep current
            else:
                fresh_rooms.append(room)

        auto_align_rooms(fresh_rooms)
        auto_layout(fresh_rooms)
        self.layout = RoomLayout(rooms=fresh_rooms, label=self.layout.label,
                                  ceiling_height=self.layout.ceiling_height)
        self.selected_room = None
        self.selected_room_idx = None
        self.selected_edge = None
        self.selected_edges = []
        self.selected_vertex = None
        self.status_var.set("Re-imported from room scans")
        self._zoom_to_fit()
        self._draw()

    def _escape(self):
        """Esc: cancel any pending placement / move, else deselect."""
        if self.mode == "move_opening" or self.moving_opening:
            self.moving_opening = None
            restore = self.previous_mode or "move"
            self._set_mode(restore)
            self.status_var.set(f"Move cancelled -- back to {restore} mode.")
            return
        if self.mode == "add_opening" or self.pending_opening_kind:
            self.pending_opening_kind = None
            restore = self.previous_mode or "move"
            self._set_mode(restore)
            self.status_var.set(f"Cancelled -- back to {restore} mode.")
            return
        self._deselect()

    def _deselect(self):
        self.selected_room = None
        self.selected_room_idx = None
        self.selected_edge = None
        self.selected_vertex = None
        self.snap_candidates = []
        self._draw()

    def _reset_positions(self):
        self._save_undo()
        auto_layout(self.layout.rooms)
        self._draw()

    # -- Save / Assemble --

    def _save(self):
        from tkinter import filedialog
        default_dir = str(Path("_building_output").resolve())
        Path(default_dir).mkdir(parents=True, exist_ok=True)
        path = filedialog.asksaveasfilename(
            title="Save room layout",
            initialdir=default_dir,
            defaultextension=".json",
            filetypes=[("JSON", "*.json")],
            initialfile="room_layout.json",
        )
        if path:
            self.layout.save(path)
            self.status_var.set(f"Saved layout to {path}")

    def _import_scans(self):
        """Ask for a scans dir and fit each scan into its matching sketch."""
        from tkinter import filedialog, messagebox
        scans_dir = filedialog.askdirectory(
            title="Select scans directory (contains room_legend.json subdirs)",
            initialdir=str(Path("_mesh_from_images_output").resolve()),
        )
        if not scans_dir:
            return
        scan_rooms = import_rooms_from_scans(scans_dir)
        if not scan_rooms:
            messagebox.showinfo(
                "Import Scans",
                f"No room legends found under {scans_dir}.")
            return

        sketches = [r for r in self.layout.rooms if r.is_sketch]
        matched, un_sk, un_sc = match_sketches_to_scans(sketches, scan_rooms)

        if not matched and sketches:
            # Offer manual mapping if there are sketches but nothing auto-matched
            if not messagebox.askyesno(
                "Import Scans",
                f"No sketches auto-matched any scan. Assign all {len(un_sk)} "
                f"sketch(es) manually?"):
                return
            matched = self._manual_match_dialog(un_sk, un_sc)

        self._save_undo()
        n_fit = 0
        high_residuals = []
        for sk, sc in matched:
            result = fit_scan_to_sketch(sk, sc.polygon, allow_scale=True)
            if not result["ok"]:
                high_residuals.append((sk.room_id, result["reason"]))
                continue
            apply_fit_to_sketch(
                sk, result,
                scan_path=sc.scan_path,
                legend_path=sc.legend_path,
            )
            # Carry over area / walls from the scan for legend accuracy.
            sk.label = sc.label
            sk.area = sc.area
            sk.n_walls = sc.n_walls
            sk.wall_lengths = sc.wall_lengths
            n_fit += 1
            if result["residual"] > 0.5:
                high_residuals.append(
                    (sk.room_id, f"residual {result['residual']:.2f} m"))

        summary = (
            f"Imported {n_fit} scan(s) into sketches. "
            f"{len(un_sk)} sketch(es) unmatched, {len(un_sc)} scan(s) unused."
        )
        if high_residuals:
            details = "\n".join(f"  - {rid}: {why}" for rid, why in high_residuals)
            messagebox.showwarning("Import Scans", summary + "\n\nReview:\n" + details)
        else:
            messagebox.showinfo("Import Scans", summary)
        self.status_var.set(summary)
        self._draw()

    def _manual_match_dialog(self, sketches, scans):
        """Simple manual matching via a sequence of list prompts.

        Returns a list of (sketch, scan) pairs. A full table UI is deferred
        -- this fallback keeps the feature usable until then.
        """
        from tkinter import simpledialog, messagebox
        pairs = []
        remaining = list(scans)
        for sk in sketches:
            if not remaining:
                break
            options = "\n".join(f"{i+1}: {s.label} ({s.room_id})"
                                for i, s in enumerate(remaining))
            prompt = (
                f"Sketch '{sk.label}' ({sk.room_id}) -- pick a scan number "
                f"(0 to skip):\n\n{options}")
            choice = simpledialog.askinteger(
                "Assign scan", prompt, minvalue=0, maxvalue=len(remaining))
            if not choice:
                continue
            pairs.append((sk, remaining.pop(choice - 1)))
        return pairs

    def _assemble(self):
        out_dir = Path("_building_output")
        out_dir.mkdir(parents=True, exist_ok=True)
        layout_path = str(out_dir / "room_layout.json")
        self.layout.save(layout_path)
        self.status_var.set(f"Layout saved. Run: python runners/run_building_assembly.py --layout {layout_path}")

        print(f"\nLayout saved to {layout_path}")
        print(f"Rooms: {len(self.layout.rooms)}")
        for r in self.layout.rooms:
            print(f"  {r.room_id}: pos=({r.position[0]:.1f}, {r.position[1]:.1f}), "
                  f"rot={r.rotation_deg:.1f}\u00b0, {r.n_walls} walls")
        print(f"\nTo assemble:")
        print(f"  python runners/run_building_assembly.py --layout {layout_path}")


# -- CLI --


def headless_fit(
    layout_path: str,
    scans_dir: str,
    output_path: str,
    allow_scale: bool = True,
    verbose: bool = True,
) -> dict:
    """Load a sketch layout, fit scans into each sketch, save the result.

    Runs without a Tk display so it can be used in batch / CI contexts.
    Returns a summary dict suitable for logging or testing.
    """
    layout = RoomLayout.load(layout_path)
    scan_rooms = import_rooms_from_scans(scans_dir)
    sketches = [r for r in layout.rooms if r.is_sketch]

    matched, un_sk, un_sc = match_sketches_to_scans(sketches, scan_rooms)

    n_fit = 0
    flagged = []
    for sk, sc in matched:
        result = fit_scan_to_sketch(sk, sc.polygon, allow_scale=allow_scale)
        if not result["ok"]:
            flagged.append({"room_id": sk.room_id, "reason": result["reason"]})
            continue
        apply_fit_to_sketch(sk, result,
                            scan_path=sc.scan_path, legend_path=sc.legend_path)
        sk.label = sc.label
        sk.area = sc.area
        sk.n_walls = sc.n_walls
        sk.wall_lengths = sc.wall_lengths
        n_fit += 1
        if result["residual"] > 0.5:
            flagged.append({"room_id": sk.room_id,
                            "reason": f"residual {result['residual']:.2f} m"})

    layout.save(output_path)

    summary = {
        "n_matched": len(matched),
        "n_fit": n_fit,
        "n_unmatched_sketches": len(un_sk),
        "n_unused_scans": len(un_sc),
        "flagged": flagged,
        "output": output_path,
    }
    if verbose:
        print(f"Matched {len(matched)}, fit {n_fit}, unmatched {len(un_sk)}, "
              f"unused {len(un_sc)}")
        for f in flagged:
            print(f"  ! {f['room_id']}: {f['reason']}")
        print(f"Saved -> {output_path}")
    return summary


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Room Layout Editor")
    parser.add_argument("--scans-dir", default="_mesh_from_images_output",
                        help="Directory with room scan subdirs")
    parser.add_argument("--load", type=str, default=None,
                        help="Load a previously saved layout JSON")
    parser.add_argument("--sketch", action="store_true",
                        help="Start with an empty canvas in sketch mode")
    parser.add_argument("--fit", action="store_true",
                        help="Batch-fit scans into a sketch layout (headless if --no-gui)")
    parser.add_argument("--no-gui", action="store_true",
                        help="Run headless -- useful with --fit in CI/batch")
    parser.add_argument("--scans", default=None,
                        help="Alias for --scans-dir (prefer this in new invocations)")
    parser.add_argument("--output", default=None,
                        help="Output path for --fit (default: overwrite --load)")
    args = parser.parse_args()

    scans_dir = args.scans or args.scans_dir

    # Headless batch fit
    if args.fit and args.no_gui:
        if not args.load:
            print("--fit --no-gui requires --load <sketch_layout.json>")
            sys.exit(2)
        output = args.output or args.load
        headless_fit(args.load, scans_dir, output)
        return

    if args.sketch:
        layout = RoomLayout(rooms=[], label="Sketch Layout")
        print("Starting with empty sketch canvas. Press K to drop rectangles.")
    elif args.load:
        layout = RoomLayout.load(args.load)
        print(f"Loaded layout: {len(layout.rooms)} rooms from {args.load}")
    else:
        rooms = import_rooms_from_scans(scans_dir)
        if not rooms:
            print(f"No room legends found in {scans_dir}/")
            print("Run the mesh-from-images pipeline first, "
                  "or pass --sketch to start with an empty canvas.")
            sys.exit(1)

        print(f"Imported {len(rooms)} rooms:")
        for r in rooms:
            print(f"  {r.room_id}: {r.n_walls} walls, area={r.area:.1f}")

        auto_align_rooms(rooms)
        auto_layout(rooms)
        layout = RoomLayout(rooms=rooms)

    root = tk.Tk()
    root.geometry("1000x750")
    editor = RoomLayoutEditor(root, layout=layout)
    if args.sketch:
        editor._set_mode("sketch")
    if args.fit:
        editor._import_scans()
    root.mainloop()


if __name__ == "__main__":
    main()
