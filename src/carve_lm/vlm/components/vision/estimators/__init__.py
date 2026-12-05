from __future__ import annotations

from ..core import ESTIMATOR_REGISTRY
from .activation import ActivationEstimator
from .magnitude import MagnitudeEstimator
from .random import RandomEstimator
from .similarity import BlockSimilarityEstimator, LayerSimilarityEstimator

create_estimator = ESTIMATOR_REGISTRY.create
available_estimators = ESTIMATOR_REGISTRY.names


__all__ = [
    "ActivationEstimator",
    "BlockSimilarityEstimator",
    "LayerSimilarityEstimator",
    "MagnitudeEstimator",
    "RandomEstimator",
    "available_estimators",
    "create_estimator",
]
