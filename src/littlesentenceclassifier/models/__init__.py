r"""Model assembly: hybrid backbone, pooling head, and the Lightning module."""

from .classifier import minSentenceClassifier
from .components import (
    DynamicChunker,
    HybridBackboneBlock,
    LIVConvMixer,
    MinGRUMixer,
    MinGRUScan,
    SandwichResidual,
    SwiGLUFeedForward,
)
from .head import AttentivePooler, PredictionMLP

__all__ = [
    "AttentivePooler",
    "DynamicChunker",
    "HybridBackboneBlock",
    "LIVConvMixer",
    "MinGRUMixer",
    "MinGRUScan",
    "PredictionMLP",
    "SandwichResidual",
    "SwiGLUFeedForward",
    "minSentenceClassifier",
]
