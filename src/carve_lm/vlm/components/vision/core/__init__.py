from __future__ import annotations

from carve_lm._core.registry import Registry

ESTIMATOR_REGISTRY: Registry[type] = Registry("vision estimator")
PRUNER_REGISTRY: Registry[type] = Registry("vision pruner")

__all__ = [
    "ESTIMATOR_REGISTRY",
    "PRUNER_REGISTRY",
    "Registry",
]
