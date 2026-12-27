"""Layered Representations from a Single Image.

Separates a single RGB image into a depth-ordered stack of semantically grouped
RGBA layers with optional background inpainting and per-layer intrinsic
appearance (albedo / shading) decomposition.
"""

from .decomposition import LayerResult, LayeredScene, LayeredDecomposer
from .metrics import compute_image_metrics

__all__ = [
    "LayerResult",
    "LayeredScene",
    "LayeredDecomposer",
    "compute_image_metrics",
]
__version__ = "1.0.0"
