"""Mesh-from-Images pipeline.

Combines PlaneReconstruction room shell with SHARP Gaussian splats:
classify structural vs object Gaussians, flatten structural onto planes,
clip objects to room volume, and output separated PLY files.
"""

from .config import MeshFromImagesConfig
from .pipeline import MeshFromImages, GroundingState

__all__ = ["MeshFromImagesConfig", "MeshFromImages", "GroundingState"]
