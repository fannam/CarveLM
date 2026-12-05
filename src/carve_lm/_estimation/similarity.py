from __future__ import annotations

from .base import _BaseSimilarityBlockEstimator, _BaseSimilarityLayerEstimator
from .registry import ESTIMATOR_REGISTRY


@ESTIMATOR_REGISTRY.register("similarity.layer")
class LayerSimilarityEstimator(_BaseSimilarityLayerEstimator):
    """
    Cosine-distance importance estimator for attention and MLP sublayers.

    Scores each sublayer by how much the residual stream changes when the
    sublayer is active (1 - cosine_sim between input and input+output).
    Higher score → sublayer changes the representation more → more important.
    """


@ESTIMATOR_REGISTRY.register("similarity.block")
class BlockSimilarityEstimator(_BaseSimilarityBlockEstimator):
    """
    Cosine-distance importance estimator for contiguous decoder blocks.

    For each possible starting index, scores the block of `block_size`
    consecutive decoder layers by the cosine distance between the block
    input and the block output.  Lower score → block barely changes the
    representation → safer to prune.
    """
