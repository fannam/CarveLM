"""
Tri-level importance estimators for structured pruning of a VLM language decoder.

Levels
------
* element  (Level 1) – neurons, embedding channels, attention heads, GQA groups
* layer    (Level 2) – attention sublayer and MLP sublayer within a decoder block
* block    (Level 3) – contiguous decoder blocks

The implementation is shared with the other decoder namespace; see
:mod:`carve_lm._estimation`.
"""
from __future__ import annotations

from carve_lm._estimation import (
    ESTIMATOR_REGISTRY,
    ActivationEstimator,
    BlockSimilarityEstimator,
    LayerPerplexityEstimator,
    LayerSimilarityEstimator,
    MagnitudeChannelEstimator,
    MagnitudeEstimator,
    MagnitudeGroupEstimator,
    PerplexityEstimator,
    RandomGroupEstimator,
    SimilarityEstimator,
    TaylorGroupEstimator,
    available_estimators,
    create_estimator,
)

__all__ = [
    "ActivationEstimator",
    "BlockSimilarityEstimator",
    "ESTIMATOR_REGISTRY",
    "LayerPerplexityEstimator",
    "LayerSimilarityEstimator",
    "MagnitudeChannelEstimator",
    "MagnitudeEstimator",
    "MagnitudeGroupEstimator",
    "PerplexityEstimator",
    "RandomGroupEstimator",
    "SimilarityEstimator",
    "TaylorGroupEstimator",
    "available_estimators",
    "create_estimator",
]
