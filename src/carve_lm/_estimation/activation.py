from __future__ import annotations

from .base import _BaseActivationElementEstimator
from .registry import ESTIMATOR_REGISTRY


@ESTIMATOR_REGISTRY.register("activation.element")
class ActivationEstimator(_BaseActivationElementEstimator):
    """Adapter-backed activation estimator for element-level scores."""

