"""
Tri-level importance estimators for decoder-language pruning, shared by the
LLM and VLM-language namespaces.

Levels
------
* element  (Level 1) – neurons, embedding channels, attention heads, GQA groups
* layer    (Level 2) – attention sublayer and MLP sublayer within a decoder block
* block    (Level 3) – contiguous decoder blocks

Adapters are resolved from the shared decoder adapter registry
(:mod:`carve_lm._adapters`), so one implementation serves plain LLMs and the
language decoder of multimodal models.
"""
from __future__ import annotations

from .activation import ActivationEstimator
from .base import _BaseEstimator
from .magnitude import MagnitudeChannelEstimator, MagnitudeEstimator, MagnitudeGroupEstimator
from .perplexity import LayerPerplexityEstimator, PerplexityEstimator
from .random import RandomGroupEstimator
from .registry import ESTIMATOR_REGISTRY, available_estimators, create_estimator
from .similarity import BlockSimilarityEstimator, LayerSimilarityEstimator
from .taylor import TaylorGroupEstimator


class SimilarityEstimator(_BaseEstimator):
    """Facade exposing both layer-wise and block-wise similarity scoring."""

    def estimate_layers(self, dataloader):
        estimator = LayerSimilarityEstimator(self.model, device=self.device, model_adapter=self.adapter)
        return estimator.estimate(dataloader)

    def estimate_blocks(self, dataloader, *, block_size: int):
        estimator = BlockSimilarityEstimator(
            self.model,
            block_size=block_size,
            device=self.device,
            model_adapter=self.adapter,
        )
        return estimator.estimate(dataloader)


__all__ = [
    "ESTIMATOR_REGISTRY",
    # Level 1 – element
    "ActivationEstimator",
    "MagnitudeChannelEstimator",
    "MagnitudeEstimator",
    "MagnitudeGroupEstimator",
    "RandomGroupEstimator",
    "TaylorGroupEstimator",
    # Level 2 – layer
    "LayerPerplexityEstimator",
    "LayerSimilarityEstimator",
    # Level 3 – block
    "BlockSimilarityEstimator",
    "PerplexityEstimator",
    # Facade
    "SimilarityEstimator",
    # Factory helpers
    "available_estimators",
    "create_estimator",
]
