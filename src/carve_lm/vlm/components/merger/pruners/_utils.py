from __future__ import annotations

from ...vision.pruners._utils import (
    append_pruning_history,
    clone_or_share,
    slice_linear,
    sorted_topk_indices,
)


def slice_merger_outputs(model, merger_adapter, residual_indices) -> None:
    """Keep only ``residual_indices`` of every merger output (main and deepstack), i.e. the
    language hidden channels that vision features are written into."""
    residual_indices = list(residual_indices)
    for merger in merger_adapter.get_mergers(model):
        fc2 = merger_adapter.get_projections(merger).fc2
        merger_adapter.set_projection(merger, "fc2", slice_linear(fc2, out_indices=residual_indices, in_indices=None))
    merger_adapter.patch_output_hidden_size(model, len(residual_indices))


__all__ = [
    "slice_merger_outputs",
    "append_pruning_history",
    "clone_or_share",
    "slice_linear",
    "sorted_topk_indices",
]
