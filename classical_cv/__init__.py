"""
Classical Computer Vision methods for 3D reconstruction.

Available methods:
  - sfm: Structure from Motion (incremental)
  - mvs: Multi-View Stereo (SGBM + depth fusion)
  - visual_hull: Voxel carving from silhouettes
  - space_carving: Photo-consistency voxel carving
  - sfs: Shape from Shading (Horn's method)
  - photometric: Photometric Stereo (Woodham's method)
  - plane_recon: Plane-based room reconstruction
"""

METHOD_REGISTRY = {
    "sfm": ("classical_cv.sfm", "StructureFromMotion"),
    "mvs": ("classical_cv.mvs", "MultiViewStereo"),
    "visual_hull": ("classical_cv.visual_hull", "VisualHull"),
    "space_carving": ("classical_cv.space_carving", "SpaceCarving"),
    "sfs": ("classical_cv.shape_from_shading", "ShapeFromShading"),
    "photometric": ("classical_cv.photometric_stereo", "PhotometricStereo"),
    "plane_recon": ("classical_cv.plane_recon", "PlaneReconstruction"),
}


def get_method(name):
    """Lazily import and return a method class by name."""
    import importlib
    if name not in METHOD_REGISTRY:
        raise ValueError(f"Unknown method '{name}'. Choose from: {list(METHOD_REGISTRY.keys())}")
    module_path, class_name = METHOD_REGISTRY[name]
    module = importlib.import_module(module_path)
    return getattr(module, class_name)
