from __future__ import annotations

from .base import _BaseBlockPerplexityEstimator, _BaseLayerPerplexityEstimator
from .registry import ESTIMATOR_REGISTRY


@ESTIMATOR_REGISTRY.register("perplexity.layer")
class LayerPerplexityEstimator(_BaseLayerPerplexityEstimator):
    """
    Perplexity-delta importance estimator for attention and MLP sublayers.

    Temporarily replaces each attention or MLP sublayer with an identity
    module and measures the perplexity increase. Higher delta means the
    component is more important for next-token prediction.
    """


@ESTIMATOR_REGISTRY.register("perplexity.block")
class PerplexityEstimator(_BaseBlockPerplexityEstimator):
    """
    Perplexity-delta importance estimator for contiguous decoder blocks.

    Temporarily replaces each candidate block with identity modules and
    measures how much perplexity increases.  Higher delta → block is more
    important for language modelling → keep it.
    """
