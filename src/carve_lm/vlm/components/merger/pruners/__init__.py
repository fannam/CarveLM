from __future__ import annotations

from ..core import PRUNER_REGISTRY
from .bridge import BridgeChannelPruner
from .config import BridgeChannelConfig, EstimatorSpec, WidthConfig
from .types import PruningResult
from .width import WidthPruner

create_pruner = PRUNER_REGISTRY.create
available_pruners = PRUNER_REGISTRY.names

__all__ = [
    "BridgeChannelConfig",
    "BridgeChannelPruner",
    "EstimatorSpec",
    "PruningResult",
    "WidthConfig",
    "WidthPruner",
    "available_pruners",
    "create_pruner",
]
