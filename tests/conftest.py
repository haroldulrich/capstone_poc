"""Shared fixtures for classical CV tests."""

import sys
from pathlib import Path

import numpy as np
import pytest

# Ensure project root is importable
sys.path.insert(0, str(Path(__file__).parent.parent))


@pytest.fixture(scope="session")
def sphere_data(tmp_path_factory):
    """Generate small sphere test data (session-scoped, created once)."""
    from runners.generate_test_data import save_test_data
    out = str(tmp_path_factory.mktemp("test_data"))
    save_test_data(out, "sphere", num_views=8, resolution=128, num_lights=6)
    return str(Path(out) / "sphere")


@pytest.fixture(scope="session")
def cube_data(tmp_path_factory):
    """Generate small cube test data (session-scoped, created once)."""
    from runners.generate_test_data import save_test_data
    out = str(tmp_path_factory.mktemp("test_data"))
    save_test_data(out, "cube", num_views=8, resolution=128, num_lights=6)
    return str(Path(out) / "cube")


@pytest.fixture
def output_dir(tmp_path):
    """Per-test temporary output directory."""
    return str(tmp_path / "output")


@pytest.fixture(scope="session")
def ground_truth_sphere():
    """Trimesh sphere for comparison."""
    import trimesh
    return trimesh.creation.icosphere(subdivisions=3, radius=0.5)


@pytest.fixture(scope="session")
def ground_truth_cube():
    """Trimesh cube for comparison."""
    import trimesh
    return trimesh.creation.box(extents=(0.8, 0.8, 0.8))
