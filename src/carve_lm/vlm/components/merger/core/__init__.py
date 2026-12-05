from __future__ import annotations

from carve_lm._core.registry import Registry

ESTIMATOR_REGISTRY: Registry[type] = Registry("merger estimator")
PRUNER_REGISTRY: Registry[type] = Registry("merger pruner")

__all__ = [
    "ESTIMATOR_REGISTRY",
    "PRUNER_REGISTRY",
    "Registry",
]
