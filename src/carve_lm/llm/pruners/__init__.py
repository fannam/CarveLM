"""
Tri-level structured pruners for decoder-only LLMs.

Levels
------
* element  (Level 1) – neurons, embedding channels, attention heads, GQA groups
  (``WidthPruner``, ``WidthGroupPruner``, ``WidthChannelPruner``)
* layer    (Level 2) – attention sublayer and MLP sublayer within a decoder block
  (``ComponentPruner``)
* block    (Level 3) – decoder depth (``DepthBlockPruner``, ``DepthLayerPruner``)

The implementation is shared with the VLM-language namespace; see
:mod:`carve_lm._pruning`.
"""
from __future__ import annotations

from carve_lm._pruning.config import DepthLayerConfig, EstimatorSpec, WidthChannelConfig, WidthGroupConfig
from carve_lm._pruning.facade import DepthLayerPruner, WidthChannelPruner, WidthGroupPruner
from carve_lm._pruning.pruner_base import ComponentPruner, DepthBlockPruner
from carve_lm._pruning.types import PruningResult
from carve_lm._pruning.width import BaseElementPruningStrategy, WidthPruner

from ..core import PRUNER_REGISTRY

for _name, _cls in (
    ("width", WidthPruner),
    ("width.group", WidthGroupPruner),
    ("width.channel", WidthChannelPruner),
    ("component", ComponentPruner),
    ("depth.block", DepthBlockPruner),
    ("depth.layer", DepthLayerPruner),
):
    PRUNER_REGISTRY.register(_name, _cls)

# create_pruner("width", model, device="cpu") -> pruner instance
create_pruner = PRUNER_REGISTRY.create
available_pruners = PRUNER_REGISTRY.names

__all__ = [
    # Config / result types
    "DepthLayerConfig",
    "EstimatorSpec",
    "PruningResult",
    "WidthChannelConfig",
    "WidthGroupConfig",
    # Level 1 – element
    "BaseElementPruningStrategy",
    "WidthChannelPruner",
    "WidthGroupPruner",
    "WidthPruner",
    # Level 2 – layer
    "ComponentPruner",
    # Level 3 – block
    "DepthBlockPruner",
    "DepthLayerPruner",
    # Factory helpers
    "available_pruners",
    "create_pruner",
]
