from __future__ import annotations

from carve_lm._core.registry import Registry

ESTIMATOR_REGISTRY: Registry[type] = Registry("estimator")

# create_estimator("magnitude.element", model, device="cpu") -> estimator instance
create_estimator = ESTIMATOR_REGISTRY.create
available_estimators = ESTIMATOR_REGISTRY.names
