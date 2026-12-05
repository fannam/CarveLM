from __future__ import annotations

from .config import EstimatorSpec


def estimate_scores(
    model,
    adapter,
    context,
    estimator: EstimatorSpec,
    dataloader,
    *,
    device: str,
) -> dict[str, float]:
    """Score every group in ``context`` with the estimator named by ``estimator``."""
    # Imported lazily: the estimators import pruning utilities from this package.
    from carve_lm._estimation import create_estimator

    estimator_instance = create_estimator(estimator.name, model, device=device, model_adapter=adapter)
    estimate_fn = getattr(estimator_instance, "estimate", None)
    if estimate_fn is None:
        raise TypeError(
            f"Estimator '{estimator.name}' does not expose an estimate(context=..., dataloader=...) method."
        )
    return estimate_fn(context=context, dataloader=dataloader, **estimator.kwargs)
