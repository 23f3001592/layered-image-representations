"""Helpers for splitting a single RGB image into ordered RGBA layers."""

from .decomposition import LayerResult, LayeredScene, LayeredDecomposer
from .metrics import compute_image_metrics

__all__ = [
    "LayerResult",
    "LayeredScene",
    "LayeredDecomposer",
    "compute_image_metrics",
]
__version__ = "1.0.0"
