from __future__ import annotations

from ..core import PRUNER_REGISTRY
from .config import DepthLayerConfig, EstimatorSpec, WidthChannelConfig
from .depth import DepthLayerPruner
from .types import PruningResult
from .width import WidthChannelPruner, WidthPruner

create_pruner = PRUNER_REGISTRY.create
available_pruners = PRUNER_REGISTRY.names

__all__ = [
    "DepthLayerConfig",
    "DepthLayerPruner",
    "EstimatorSpec",
    "PruningResult",
    "WidthChannelConfig",
    "WidthChannelPruner",
    "WidthPruner",
    "available_pruners",
    "create_pruner",
]
