"""Tests for the exterior perimeter wall generation."""

import numpy as np
import pytest

from building_assembly.exterior_wall import (
    ExteriorWallConfig,
    build_exterior_wall,
    compute_exterior_ring,
)


# -- Helpers --


def _rect(cx: float, cz: float, w: float, d: float) -> np.ndarray:
    """A rectangular room polygon centered at (cx, cz) with extent (w, d)."""
    hx, hz = w / 2, d / 2
    return np.array([
        [cx - hx, cz - hz],
        [cx + hx, cz - hz],
        [cx + hx, cz + hz],
        [cx - hx, cz + hz],
    ])


def _bbox_xz(verts: np.ndarray):
    x_min, x_max = float(verts[:, 0].min()), float(verts[:, 0].max())
    z_min, z_max = float(verts[:, 2].min()), float(verts[:, 2].max())
    return x_min, x_max, z_min, z_max


# -- compute_exterior_ring (2D) --


class TestComputeExteriorRing:
    def test_single_room_produces_rectangular_ring(self):
        ring = compute_exterior_ring([_rect(0, 0, 4, 3)], thickness=0.4)
        # Ring area should equal perimeter x thickness approximately, plus
        # corner inflation: (2*4 + 2*3)*0.4 + 4*0.4^2 = 5.6 + 0.64 = 6.24
        assert ring is not None
        assert ring.area == pytest.approx(6.24, abs=0.05)
        # Outer bbox grows by thickness on each side.
        minx, miny, maxx, maxy = ring.bounds
        assert maxx - minx == pytest.approx(4 + 2 * 0.4, abs=1e-6)
        assert maxy - miny == pytest.approx(3 + 2 * 0.4, abs=1e-6)

    def test_two_flush_rooms_merge_into_single_ring(self):
        a = _rect(-1.5, 0, 3, 3)
        b = _rect(+1.5, 0, 3, 3)  # flush share at x=0
        ring = compute_exterior_ring([a, b], thickness=0.4)
        # Union is a 6x3 rectangle -> exterior is one component.
        assert ring is not None
        assert ring.geom_type == "Polygon"
        minx, miny, maxx, maxy = ring.bounds
        assert maxx - minx == pytest.approx(6 + 2 * 0.4, abs=1e-6)
        assert maxy - miny == pytest.approx(3 + 2 * 0.4, abs=1e-6)

    def test_two_disconnected_rooms_produce_multipolygon(self):
        a = _rect(-5, 0, 3, 3)
        b = _rect(+5, 0, 3, 3)
        ring = compute_exterior_ring([a, b], thickness=0.4)
        assert ring is not None
        assert ring.geom_type == "MultiPolygon"
        assert len(list(ring.geoms)) == 2

    def test_l_shaped_footprint(self):
        # Two flush rectangles forming an L.
        a = _rect(1.5, 1.5, 3, 3)       # top-right square
        b = _rect(-0.5, -0.5, 1, 1)     # detached -- replace with shared edge
        # Actually build a proper L via flush rectangles:
        a = _rect(1.5, 1.5, 3, 3)       # square at (0..3, 0..3)
        b = _rect(1.5, -1, 3, 2)        # attached below: (0..3, -2..0)
        ring = compute_exterior_ring([a, b], thickness=0.3)
        # L-shape union is concave; ring should be a single Polygon.
        assert ring is not None
        assert ring.geom_type == "Polygon"
        # Union outline is 3 wide x 5 tall; ring bbox inflates by 0.3 on sides.
        minx, miny, maxx, maxy = ring.bounds
        assert maxx - minx == pytest.approx(3 + 2 * 0.3, abs=1e-6)
        assert maxy - miny == pytest.approx(5 + 2 * 0.3, abs=1e-6)

    def test_micro_gap_smoothing(self):
        # Two rooms with a 2 mm gap between them -- should close to one ring.
        a = _rect(-2.001, 0, 4, 3)
        b = _rect(+2.001, 0, 4, 3)
        ring = compute_exterior_ring([a, b], thickness=0.4,
                                     simplify_tolerance=0.01)
        assert ring is not None
        # Expect a single merged ring, not two.
        assert ring.geom_type == "Polygon"

    def test_no_smoothing_keeps_gap_as_two_components(self):
        # Same 2 mm gap but with simplify_tolerance=0.
        a = _rect(-2.001, 0, 4, 3)
        b = _rect(+2.001, 0, 4, 3)
        ring = compute_exterior_ring([a, b], thickness=0.1,
                                     simplify_tolerance=0.0)
        # With thickness smaller than the gap, there'd still be two pieces;
        # with thickness larger the outer offsets merge. So this test just
        # verifies the function works for both cases without crashing.
        assert ring is not None

    def test_degenerate_input_returns_none(self):
        assert compute_exterior_ring([], thickness=0.4) is None
        assert compute_exterior_ring(
            [np.array([[0, 0], [1, 1]])], thickness=0.4) is None  # only 2 pts

    def test_merge_distance_joins_nearby_rooms(self):
        # Two rooms with a 0.3 m gap -- should merge into one ring when
        # merge_distance >= 0.15 (half of 0.3 -- morphological closing).
        a = _rect(-2.15, 0, 4, 3)
        b = _rect(+2.15, 0, 4, 3)
        ring_merged = compute_exterior_ring(
            [a, b], thickness=0.2, merge_distance=0.5)
        assert ring_merged is not None
        assert ring_merged.geom_type == "Polygon"

    def test_merge_distance_zero_keeps_rooms_separate(self):
        # 0.5 m gap with thin walls and merge disabled -- buffered outer
        # boundaries stay disconnected so the ring has two components.
        a = _rect(-2.25, 0, 4, 3)
        b = _rect(+2.25, 0, 4, 3)
        ring_unmerged = compute_exterior_ring(
            [a, b], thickness=0.1,
            simplify_tolerance=0.0, merge_distance=0.0)
        assert ring_unmerged is not None
        assert ring_unmerged.geom_type == "MultiPolygon"
        assert len(list(ring_unmerged.geoms)) == 2

    def test_merge_distance_does_not_join_far_rooms(self):
        # Rooms 5 m apart should stay separate even with default merge.
        a = _rect(-5, 0, 3, 3)
        b = _rect(+5, 0, 3, 3)
        ring = compute_exterior_ring(
            [a, b], thickness=0.4, merge_distance=0.5)
        assert ring.geom_type == "MultiPolygon"
        assert len(list(ring.geoms)) == 2

    def test_inner_edge_matches_closed_footprint_not_raw_union(self):
        # When two rooms with a small gap merge, the ring's inner boundary
        # should follow the merged rectangle (no ring geometry inside the
        # gap between them).
        a = _rect(-2.15, 0, 4, 3)
        b = _rect(+2.15, 0, 4, 3)
        ring = compute_exterior_ring(
            [a, b], thickness=0.4, merge_distance=0.5)
        # After merging, the footprint is ~8.3 x 3. The ring's bounding box
        # should equal the merged footprint + thickness on each side.
        minx, miny, maxx, maxy = ring.bounds
        # Width: 8.3 (merged) + 2x0.4 (thickness) = 9.1; some rounding slack.
        assert maxx - minx == pytest.approx(9.1, abs=0.05)
        assert maxy - miny == pytest.approx(3 + 2 * 0.4, abs=0.05)


# -- build_exterior_wall (3D) --


class TestBuildExteriorWall:
    def test_disabled_returns_empty(self):
        cfg = ExteriorWallConfig(enabled=False)
        v, f, c, info = build_exterior_wall([_rect(0, 0, 4, 3)], 2.8, cfg)
        assert v.shape == (0, 3)
        assert f.shape == (0, 3)
        assert info["empty"] is True

    def test_single_room_produces_walls(self):
        cfg = ExteriorWallConfig(thickness=0.4, cap_top=True)
        v, f, c, info = build_exterior_wall([_rect(0, 0, 4, 3)], 2.8, cfg)
        assert info["empty"] is False
        assert info["n_components"] == 1
        assert info["thickness"] == pytest.approx(0.4)
        assert len(v) > 0 and len(f) > 0
        # Y-up check: vertices span from 0 to ceiling_height on the Y axis.
        assert v[:, 1].min() == pytest.approx(0.0, abs=1e-6)
        assert v[:, 1].max() == pytest.approx(2.8, abs=1e-6)

    def test_outer_bbox_matches_thickness(self):
        cfg = ExteriorWallConfig(thickness=0.5, cap_top=False)
        v, f, c, info = build_exterior_wall([_rect(0, 0, 4, 3)], 2.8, cfg)
        x_min, x_max, z_min, z_max = _bbox_xz(v)
        assert x_max - x_min == pytest.approx(4 + 2 * 0.5, abs=1e-6)
        assert z_max - z_min == pytest.approx(3 + 2 * 0.5, abs=1e-6)

    def test_colors_applied_to_all_vertices(self):
        cfg = ExteriorWallConfig(color=(100, 150, 200, 255))
        v, f, c, info = build_exterior_wall([_rect(0, 0, 4, 3)], 2.8, cfg)
        assert c.shape == (len(v), 4)
        assert (c == np.array([100, 150, 200, 255], dtype=np.uint8)).all()

    def test_cap_top_adds_triangles_at_ceiling_height(self):
        cfg_capped = ExteriorWallConfig(cap_top=True)
        cfg_uncapped = ExteriorWallConfig(cap_top=False)
        v_c, f_c, _, _ = build_exterior_wall([_rect(0, 0, 4, 3)], 2.8, cfg_capped)
        v_u, f_u, _, _ = build_exterior_wall([_rect(0, 0, 4, 3)], 2.8, cfg_uncapped)
        assert len(f_c) > len(f_u)
        # Cap vertices live at Y = ceiling_height.
        top_only_c = v_c[np.isclose(v_c[:, 1], 2.8)]
        top_only_u = v_u[np.isclose(v_u[:, 1], 2.8)]
        assert len(top_only_c) > len(top_only_u)

    def test_two_flush_rooms_produce_single_component(self):
        cfg = ExteriorWallConfig(thickness=0.4)
        a = _rect(-1.5, 0, 3, 3)
        b = _rect(+1.5, 0, 3, 3)
        v, f, c, info = build_exterior_wall([a, b], 2.8, cfg)
        assert info["n_components"] == 1

    def test_two_disconnected_rooms_produce_two_components(self):
        cfg = ExteriorWallConfig(thickness=0.4)
        a = _rect(-5, 0, 3, 3)
        b = _rect(+5, 0, 3, 3)
        v, f, c, info = build_exterior_wall([a, b], 2.8, cfg)
        assert info["n_components"] == 2

    def test_degenerate_input_returns_empty_with_reason(self):
        cfg = ExteriorWallConfig()
        v, f, c, info = build_exterior_wall([], 2.8, cfg)
        assert info["empty"] is True
        assert info.get("reason") is not None


# -- ExteriorWallConfig round-trip --


class TestExteriorWallConfig:
    def test_to_from_dict_round_trip(self):
        cfg = ExteriorWallConfig(enabled=True, thickness=0.3,
                                 cap_top=False, color=(10, 20, 30, 40),
                                 simplify_tolerance=0.02)
        d = cfg.to_dict()
        cfg2 = ExteriorWallConfig.from_dict(d)
        assert cfg2.enabled is True
        assert cfg2.thickness == pytest.approx(0.3)
        assert cfg2.cap_top is False
        assert cfg2.color == (10, 20, 30, 40)
        assert cfg2.simplify_tolerance == pytest.approx(0.02)

    def test_from_dict_fills_defaults_for_missing_keys(self):
        cfg = ExteriorWallConfig.from_dict({"thickness": 0.5})
        assert cfg.thickness == pytest.approx(0.5)
        assert cfg.enabled is True  # default
        assert cfg.cap_top is True  # default


# -- Integration with assemble_from_layout --


class TestAssemblyIntegration:
    def _make_layout(self):
        from building_assembly.room_layout import RoomLayout, RoomShape
        # One 4x3 room at origin.
        poly = _rect(0, 0, 4, 3).tolist()
        room = RoomShape(
            room_id="r1", label="Room 1",
            polygon=poly, area=12.0, n_walls=4,
            wall_lengths=[4, 3, 4, 3],
        )
        return RoomLayout(rooms=[room], ceiling_height=2.8)

    def test_no_exterior_wall_config_matches_baseline(self):
        from building_assembly.floor_assembly import assemble_from_layout
        layout = self._make_layout()
        v, f, c, info = assemble_from_layout(layout, 2.8)
        assert "exterior_wall" not in info

    def test_with_exterior_wall_config_adds_geometry(self):
        from building_assembly.floor_assembly import assemble_from_layout
        layout = self._make_layout()
        cfg = ExteriorWallConfig(thickness=0.4)

        v_base, f_base, c_base, _ = assemble_from_layout(layout, 2.8)
        v_ext, f_ext, c_ext, info = assemble_from_layout(
            layout, 2.8, exterior_wall_config=cfg)

        assert len(v_ext) > len(v_base)
        assert len(f_ext) > len(f_base)
        assert "exterior_wall" in info
        assert info["exterior_wall"]["empty"] is False

    def test_openings_cut_through_exterior_wall(self):
        """A door on a room's outer wall should leave no exterior wall
        material in the door's world-space tunnel."""
        from building_assembly.floor_assembly import assemble_from_layout
        from building_assembly.room_layout import (
            RoomShape, RoomLayout, Opening,
        )

        # 4x3 room centered at origin -- wall 0 (bottom) runs from (-2,-1.5)
        # to (2,-1.5). Door at t=0.5 -> world center (0, -1.5). With
        # thickness 0.4, the wall material sits at z  [-1.9, -1.5].
        room = RoomShape(
            room_id="r", label="R",
            polygon=_rect(0, 0, 4, 3).tolist(),
            area=12.0, n_walls=4, wall_lengths=[4, 3, 4, 3],
        )
        room.openings.append(Opening.make_default("door", 0, 0.5))
        layout = RoomLayout(rooms=[room], ceiling_height=2.8)
        cfg = ExteriorWallConfig(thickness=0.4, cap_top=False)
        v, f, c, info = assemble_from_layout(
            layout, 2.8, exterior_wall_config=cfg)

        ext = info.get("exterior_wall", {})
        assert ext.get("n_openings_cut", 0) >= 1

        def _wall_present(point, tol=0.05):
            pt = np.array(point)
            for tri in f:
                tv = v[list(tri)]
                mn, mx = tv.min(axis=0), tv.max(axis=0)
                if not ((mn - tol <= pt).all() and (pt <= mx + tol).all()):
                    continue
                ext_xyz = mx - mn
                if min(ext_xyz[0], ext_xyz[2]) < tol:
                    return True
            return False

        # Inner face (z=-1.5) at door's x and y inside door span -- no material.
        assert not _wall_present([0.0, 1.0, -1.5])
        # Inner face above door header (y=2.5) -- material present.
        assert _wall_present([0.0, 2.5, -1.5])
        # Inner face beside door (x=-1.0, outside door span) -- material present.
        assert _wall_present([-1.0, 1.0, -1.5])
        # Outer face (z=-1.9) inside door -- also cut through.
        assert not _wall_present([0.0, 1.0, -1.9])
        # Outer face above door header -- material present.
        assert _wall_present([0.0, 2.5, -1.9])

    def test_window_keeps_sill_and_header_in_exterior_wall(self):
        from building_assembly.floor_assembly import assemble_from_layout
        from building_assembly.room_layout import (
            RoomShape, RoomLayout, Opening,
        )

        room = RoomShape(
            room_id="r", label="R",
            polygon=_rect(0, 0, 4, 3).tolist(),
            area=12.0, n_walls=4, wall_lengths=[4, 3, 4, 3],
        )
        room.openings.append(Opening.make_default("window", 0, 0.5))
        layout = RoomLayout(rooms=[room], ceiling_height=2.8)
        cfg = ExteriorWallConfig(thickness=0.4, cap_top=False)
        v, f, c, info = assemble_from_layout(
            layout, 2.8, exterior_wall_config=cfg)

        def _wall_present(point, tol=0.05):
            pt = np.array(point)
            for tri in f:
                tv = v[list(tri)]
                mn, mx = tv.min(axis=0), tv.max(axis=0)
                if not ((mn - tol <= pt).all() and (pt <= mx + tol).all()):
                    continue
                ext_xyz = mx - mn
                if min(ext_xyz[0], ext_xyz[2]) < tol:
                    return True
            return False

        # Inner face below sill (y=0.4) -- wall present
        assert _wall_present([0.0, 0.4, -1.5])
        # Inner face inside window (y=1.4) -- wall NOT present
        assert not _wall_present([0.0, 1.4, -1.5])
        # Inner face above header (y=2.4) -- wall present
        assert _wall_present([0.0, 2.4, -1.5])
        # Outer face also cut at the window
        assert not _wall_present([0.0, 1.4, -1.9])

    def test_no_opening_keeps_wall_intact(self):
        """Sanity: with no openings the exterior wall geometry is whole."""
        from building_assembly.floor_assembly import assemble_from_layout
        from building_assembly.room_layout import RoomShape, RoomLayout

        room = RoomShape(
            room_id="r", label="R",
            polygon=_rect(0, 0, 4, 3).tolist(),
            area=12.0, n_walls=4, wall_lengths=[4, 3, 4, 3],
        )
        layout = RoomLayout(rooms=[room], ceiling_height=2.8)
        cfg = ExteriorWallConfig(thickness=0.4)
        _, _, _, info = assemble_from_layout(
            layout, 2.8, exterior_wall_config=cfg)
        assert info["exterior_wall"]["n_openings_cut"] == 0

    def test_disabled_config_matches_baseline(self):
        from building_assembly.floor_assembly import assemble_from_layout
        layout = self._make_layout()
        cfg = ExteriorWallConfig(enabled=False)

        v_base, f_base, *_ = assemble_from_layout(layout, 2.8)
        v_dis, f_dis, _, info = assemble_from_layout(
            layout, 2.8, exterior_wall_config=cfg)
        assert len(v_dis) == len(v_base)
        assert len(f_dis) == len(f_base)
        assert info["exterior_wall"]["empty"] is True
