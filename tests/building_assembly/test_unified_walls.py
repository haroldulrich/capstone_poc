"""Tests for the unified wall mesh builder."""

import numpy as np
import pytest

from building_assembly.room_layout import RoomShape, RoomLayout, Opening
from building_assembly.unified_walls import (
    WallConfig, compute_wall_polygon, build_unified_wall_mesh,
)


def _rect(cx, cz, w, d):
    hx, hz = w / 2, d / 2
    return np.array([[cx - hx, cz - hz], [cx + hx, cz - hz],
                     [cx + hx, cz + hz], [cx - hx, cz + hz]])


def _make_room(room_id, cx, cz, w, d):
    poly = _rect(cx, cz, w, d).tolist()
    return RoomShape(room_id=room_id, label=room_id,
                     polygon=poly, area=w * d, n_walls=4,
                     wall_lengths=[w, d, w, d])


# -- compute_wall_polygon (2D) --


class TestWallPolygon:
    def test_single_room(self):
        wp = compute_wall_polygon([_rect(0, 0, 4, 3)], 0.12, 0.4)
        assert wp is not None
        # Exterior wall total thickness = 0.4 m; interior shrink = 0.06 m
        # Outer boundary extent: 4 + 2*(0.4 - 0.06) = 4.68 m wide
        # Inner hole (interior space): 4 - 2*0.06 = 3.88 m wide
        minx, miny, maxx, maxy = wp.bounds
        assert maxx - minx == pytest.approx(4.68, abs=0.02)
        assert maxy - miny == pytest.approx(3.68, abs=0.02)
        # Ring-ish area: outer area - inner area
        outer_area = 4.68 * 3.68
        inner_area = (4 - 2 * 0.06) * (3 - 2 * 0.06)
        expected = outer_area - inner_area
        assert wp.area == pytest.approx(expected, rel=0.05)

    def test_two_flush_rooms_have_shared_wall(self):
        # A: [-2,-1.5]..[2,1.5] (4x3)   B: [2,-1.5]..[6,1.5] (4x3), shared at x=2
        a = _rect(0, 0, 4, 3)
        b = _rect(4, 0, 4, 3)
        wp = compute_wall_polygon([a, b], interior_thickness=0.12,
                                   exterior_thickness=0.4)
        assert wp is not None
        # There should be wall material at the shared boundary around x=2.
        # Probe a point at (2.0, 0.0) -- the center of the shared wall.
        from shapely.geometry import Point
        assert wp.contains(Point(2.0, 0.0))
        # And away from both room boundaries (at x=0, center of A) -- no wall.
        assert not wp.contains(Point(0.0, 0.0))

    def test_disconnected_rooms_give_two_components(self):
        a = _rect(0, 0, 3, 3)
        b = _rect(10, 0, 3, 3)
        wp = compute_wall_polygon([a, b], interior_thickness=0.12,
                                   exterior_thickness=0.4)
        # Two separate buildings, each with its own wall ring.
        assert wp.geom_type == "MultiPolygon"
        assert len(list(wp.geoms)) == 2

    def test_empty_input(self):
        assert compute_wall_polygon([], 0.12, 0.4) is None

    def test_too_small_room_does_not_crash(self):
        tiny = _rect(0, 0, 0.1, 0.1)  # smaller than interior_thickness
        wp = compute_wall_polygon([tiny], interior_thickness=0.12,
                                   exterior_thickness=0.4)
        assert wp is not None  # outer envelope still exists


# -- build_unified_wall_mesh (3D) --


class TestBuildUnifiedWallMesh:
    def _simple_layout(self):
        r = _make_room("r", 0, 0, 4, 3)
        return RoomLayout(rooms=[r], ceiling_height=2.8)

    def test_produces_geometry(self):
        cfg = WallConfig(interior_thickness=0.12, exterior_thickness=0.4,
                         cap_top=True)
        layout = self._simple_layout()
        v, f, c, info = build_unified_wall_mesh(layout, cfg)
        assert info["empty"] is False
        assert len(v) > 0 and len(f) > 0
        assert info["n_components"] == 1

    def test_wall_height_matches_ceiling(self):
        cfg = WallConfig(cap_top=False)
        layout = self._simple_layout()
        v, f, c, info = build_unified_wall_mesh(layout, cfg)
        # Y extent covers 0 to 2.8
        assert v[:, 1].min() == pytest.approx(0.0, abs=1e-6)
        assert v[:, 1].max() == pytest.approx(2.8, abs=1e-6)

    def test_cap_adds_geometry_at_ceiling(self):
        cfg_no = WallConfig(cap_top=False)
        cfg_yes = WallConfig(cap_top=True)
        layout = self._simple_layout()
        v_no, f_no, *_ = build_unified_wall_mesh(layout, cfg_no)
        v_yes, f_yes, *_ = build_unified_wall_mesh(layout, cfg_yes)
        assert len(v_yes) > len(v_no)
        assert len(f_yes) > len(f_no)
        # Cap vertices at y = 2.8
        top_no = (np.isclose(v_no[:, 1], 2.8)).sum()
        top_yes = (np.isclose(v_yes[:, 1], 2.8)).sum()
        assert top_yes > top_no

    def test_door_creates_hole_through_all_layers(self):
        """A door should punch a hole visible from inside, outside, AND
        from above through the cap."""
        cfg = WallConfig(interior_thickness=0.12, exterior_thickness=0.4,
                         cap_top=True)
        r = _make_room("r", 0, 0, 4, 3)
        # Door at wall 0 (bottom edge, z=-1.5) at t=0.5 -> world (0, -1.5)
        r.openings.append(Opening.make_default("door", 0, 0.5))
        layout = RoomLayout(rooms=[r], ceiling_height=2.8)

        v, f, c, info = build_unified_wall_mesh(layout, cfg)
        assert info["n_openings_cut"] == 1

        # Probe: at (0, 1.0, -1.68) -- halfway through the wall thickness at
        # door height. Should have NO wall material here in a well-cut door.
        # Use the bbox-heuristic from test_openings.
        def _wall_at(point, tol=0.05):
            pt = np.array(point)
            for tri in f:
                tv = v[list(tri)]
                mn, mx = tv.min(axis=0), tv.max(axis=0)
                if not ((mn - tol <= pt).all() and (pt <= mx + tol).all()):
                    continue
                ext = mx - mn
                # Vertical wall face (thin in x or z)
                if min(ext[0], ext[2]) < tol:
                    return True
            return False

        # With exterior_thickness=0.4 and interior_thickness=0.12:
        #   Inner face (of exterior wall, facing building interior) at
        #     z = -1.5 + interior_t/2 = -1.44
        #   Outer face at z = -1.5 - (exterior_t - interior_t/2) = -1.84
        INNER = -1.44
        OUTER = -1.84

        # Inside the door (door span x  [-0.45, +0.45], y  [0, 2.1]):
        # both inner and outer faces should have the cut -- no wall face at
        # the door's x=0, y=1.0.
        assert not _wall_at([0, 1.0, INNER])
        assert not _wall_at([0, 1.0, OUTER])

        # Above the door at the header band (y=2.5): wall faces should be
        # present at both inner and outer planes, because this band has no
        # active opening.
        assert _wall_at([0, 2.5, INNER])
        assert _wall_at([0, 2.5, OUTER])

        # Beside the door (x=-1.0, outside door span): wall present at
        # both inner and outer at door height.
        assert _wall_at([-1.0, 1.0, INNER])
        assert _wall_at([-1.0, 1.0, OUTER])

    def test_two_flush_rooms_produce_shared_wall(self):
        """Two adjacent rooms should have wall material between them."""
        cfg = WallConfig()
        a = _make_room("a", 0, 0, 4, 3)
        b = _make_room("b", 4, 0, 4, 3)
        layout = RoomLayout(rooms=[a, b], ceiling_height=2.8)
        v, f, c, info = build_unified_wall_mesh(layout, cfg)
        # One combined building = 1 component
        assert info["n_components"] == 1

    def test_disconnected_rooms_produce_two_components(self):
        cfg = WallConfig()
        a = _make_room("a", 0, 0, 3, 3)
        b = _make_room("b", 10, 0, 3, 3)
        layout = RoomLayout(rooms=[a, b], ceiling_height=2.8)
        v, f, c, info = build_unified_wall_mesh(layout, cfg)
        assert info["n_components"] == 2


# -- WallConfig round-trip --


class TestWallConfig:
    def test_round_trip(self):
        cfg = WallConfig(interior_thickness=0.1, exterior_thickness=0.5,
                         cap_top=False, use_unified=True)
        d = cfg.to_dict()
        cfg2 = WallConfig.from_dict(d)
        assert cfg2.interior_thickness == pytest.approx(0.1)
        assert cfg2.exterior_thickness == pytest.approx(0.5)
        assert cfg2.cap_top is False
        assert cfg2.use_unified is True
