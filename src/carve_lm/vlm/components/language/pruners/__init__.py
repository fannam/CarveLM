"""
Tri-level structured pruners for the language decoder of multimodal models.

Same pruners as :mod:`carve_lm.llm.pruners`; the structured pruners save
their manifest as ``vlm_pruner_manifest.json``.
"""
from __future__ import annotations

from carve_lm._pruning import facade as _facade
from carve_lm._pruning.config import DepthLayerConfig, EstimatorSpec, WidthChannelConfig, WidthGroupConfig
from carve_lm._pruning.pruner_base import ComponentPruner, DepthBlockPruner
from carve_lm._pruning.types import PruningResult
from carve_lm._pruning.width import BaseElementPruningStrategy, WidthPruner

from ..core import PRUNER_REGISTRY

MANIFEST_FILENAME = "vlm_pruner_manifest.json"


class WidthGroupPruner(_facade.WidthGroupPruner):
    __doc__ = _facade.WidthGroupPruner.__doc__
    _manifest_filename = MANIFEST_FILENAME


class WidthChannelPruner(_facade.WidthChannelPruner):
    __doc__ = _facade.WidthChannelPruner.__doc__
    _manifest_filename = MANIFEST_FILENAME


class DepthLayerPruner(_facade.DepthLayerPruner):
    __doc__ = _facade.DepthLayerPruner.__doc__
    _manifest_filename = MANIFEST_FILENAME


for _name, _cls in (
    ("width", WidthPruner),
    ("width.group", WidthGroupPruner),
    ("width.channel", WidthChannelPruner),
    ("component", ComponentPruner),
    ("depth.block", DepthBlockPruner),
    ("depth.layer", DepthLayerPruner),
):
    PRUNER_REGISTRY.register(_name, _cls)

create_pruner = PRUNER_REGISTRY.create
available_pruners = PRUNER_REGISTRY.names

__all__ = [
    "BaseElementPruningStrategy",
    "ComponentPruner",
    "DepthBlockPruner",
    "DepthLayerConfig",
    "DepthLayerPruner",
    "EstimatorSpec",
    "MANIFEST_FILENAME",
    "PruningResult",
    "WidthChannelConfig",
    "WidthChannelPruner",
    "WidthGroupConfig",
    "WidthGroupPruner",
    "WidthPruner",
    "available_pruners",
    "create_pruner",
]
