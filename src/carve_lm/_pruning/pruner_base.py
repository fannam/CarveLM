from __future__ import annotations

import copy
import logging

from transformers import PreTrainedModel

from carve_lm._adapters import resolve_model_adapter

from ._protocol import ModelAdapter as BaseModelAdapter
from .utils import reindex_kept_layers

logger = logging.getLogger(__name__)


class _BasePruner:
    _resolve_model_adapter = staticmethod(resolve_model_adapter)

    def __init__(
        self,
        model: PreTrainedModel,
        device: str = "cuda",
        model_adapter: BaseModelAdapter | str | None = None,
    ):
        self.adapter = type(self)._resolve_model_adapter(model, model_adapter)
        self.model = model
        self.device = device


class ComponentPruner(_BasePruner):
    """
    Level-2 (layer-level) pruner: replaces the lowest-importance attention or
    MLP sublayers with identity pass-throughs, scored by any layer-level
    estimator (e.g. ``similarity.layer``). Shapes are unchanged, so pruned
    models save with ``save_pretrained`` and reload via the auto-model helpers.
    """

    def __init__(
        self,
        model: PreTrainedModel,
        device: str = "cuda",
        model_adapter: BaseModelAdapter | str | None = None,
    ):
        super().__init__(model=model, device=device, model_adapter=model_adapter)

    @staticmethod
    def _get_keep_indices(scores, keep_k: int) -> set[int]:
        if keep_k < 0:
            raise ValueError("keep_k must be non-negative")
        ranked_indices = sorted(range(len(scores)), key=lambda idx: scores[idx], reverse=True)
        return set(ranked_indices[:keep_k])

    def prune(self, importance_scores: dict[str, list], prune_counts: dict[str, int]):
        layers = self.adapter.get_layers(self.model)
        attention_scores = importance_scores.get("attention", [])
        mlp_scores = importance_scores.get("mlp", [])
        num_layers = len(layers)

        attention_prune_count = prune_counts.get("attention", 0)
        mlp_prune_count = prune_counts.get("mlp", 0)
        if not 0 <= attention_prune_count <= num_layers:
            raise ValueError(f"attention prune count must be between 0 and {num_layers}")
        if not 0 <= mlp_prune_count <= num_layers:
            raise ValueError(f"mlp prune count must be between 0 and {num_layers}")
        if attention_scores and len(attention_scores) != num_layers:
            raise ValueError(f"attention importance must contain {num_layers} scores")
        if mlp_scores and len(mlp_scores) != num_layers:
            raise ValueError(f"mlp importance must contain {num_layers} scores")
        if attention_prune_count and not attention_scores:
            raise ValueError("attention importance scores are required to prune attention layers")
        if mlp_prune_count and not mlp_scores:
            raise ValueError("mlp importance scores are required to prune MLP layers")

        attention_layers_to_prune = set()
        if attention_scores:
            keep_attention = self._get_keep_indices(attention_scores, num_layers - attention_prune_count)
            attention_layers_to_prune = set(range(num_layers)) - keep_attention
        mlp_layers_to_prune = set()
        if mlp_scores:
            keep_mlp = self._get_keep_indices(mlp_scores, num_layers - mlp_prune_count)
            mlp_layers_to_prune = set(range(num_layers)) - keep_mlp
        return self.prune_layers(attention=attention_layers_to_prune, mlp=mlp_layers_to_prune)

    def prune_layers(self, attention=(), mlp=()):
        """Replace exactly these sublayers with identities, no scoring involved.

        ``attention`` / ``mlp``: decoder-layer indices whose attention / MLP
        sublayer is removed. Returns a pruned copy; the input model is unchanged.
        """
        num_layers = len(self.adapter.get_layers(self.model))
        attention_layers = sorted({int(idx) for idx in attention})
        mlp_layers = sorted({int(idx) for idx in mlp})
        for name, indices in (("attention", attention_layers), ("mlp", mlp_layers)):
            if indices and not (0 <= indices[0] and indices[-1] < num_layers):
                raise ValueError(f"{name} layer indices must be in [0, {num_layers - 1}].")

        pruned_model = copy.deepcopy(self.model)
        layers = self.adapter.get_layers(pruned_model)
        for layer_idx in attention_layers:
            self.adapter.set_attention_module(layers[layer_idx], self.adapter.make_identity_attention())
        for layer_idx in mlp_layers:
            self.adapter.set_mlp_module(layers[layer_idx], self.adapter.make_identity_mlp())
        pruned_model.config.attention_layer_to_prune = attention_layers
        pruned_model.config.mlp_layer_to_prune = mlp_layers

        logger.info("Pruned attention layers: %s", attention_layers)
        logger.info("Pruned MLP layers: %s", mlp_layers)
        return pruned_model


class DepthBlockPruner(_BasePruner):
    """
    Level-3 depth pruner: greedily selects non-overlapping low-importance
    windows of ``block_size`` consecutive decoder layers and deletes them.
    """

    def __init__(
        self,
        original_model: PreTrainedModel,
        device: str = "cpu",
        model_adapter: BaseModelAdapter | str | None = None,
    ):
        super().__init__(model=original_model, device=device, model_adapter=model_adapter)
        self.original_model = original_model
        self.original_num_layers = len(self.adapter.get_layers(original_model))

    def _select_non_overlapping_blocks(
        self,
        block_importance: list,
        num_blocks_to_prune: int,
        block_size: int,
    ) -> tuple[list[int], list[int]]:
        sorted_starts = sorted(
            range(len(block_importance)),
            key=lambda start_idx: block_importance[start_idx],
        )
        selected_starts = []
        occupied_layers: set[int] = set()

        for start_idx in sorted_starts:
            candidate_layers = range(start_idx, start_idx + block_size)
            if any(layer_idx in occupied_layers for layer_idx in candidate_layers):
                continue
            selected_starts.append(start_idx)
            occupied_layers.update(candidate_layers)
            if len(selected_starts) == num_blocks_to_prune:
                break

        if len(selected_starts) != num_blocks_to_prune:
            raise ValueError(
                f"Unable to select {num_blocks_to_prune} non-overlapping blocks of size "
                f"{block_size} from {self.original_num_layers} layers."
            )

        return sorted(selected_starts), sorted(occupied_layers)

    def prune(self, block_importance: list, num_block_to_prune: int, block_size: int = 1):
        if not isinstance(block_size, int) or block_size < 1:
            raise ValueError("block_size must be a positive integer")
        if block_size > self.original_num_layers:
            raise ValueError(
                f"block_size must be less than or equal to {self.original_num_layers}"
            )

        expected_scores = self.original_num_layers - block_size + 1
        if len(block_importance) != expected_scores:
            raise ValueError(
                f"block_importance must contain {expected_scores} scores for block_size={block_size}"
            )
        if not 1 <= num_block_to_prune <= expected_scores:
            raise ValueError(
                f"num_block_to_prune must be in [1, {expected_scores}] for block_size={block_size}"
            )

        block_start_indices, layers_to_prune = self._select_non_overlapping_blocks(
            block_importance=block_importance,
            num_blocks_to_prune=num_block_to_prune,
            block_size=block_size,
        )
        pruned_model = self.prune_layers(layers_to_prune)
        pruned_model.config.block_start_indices_to_prune = block_start_indices
        pruned_model.config.pruned_block_size = block_size
        return pruned_model

    def prune_layers(self, layer_indices):
        """Delete exactly these decoder layers (any set, contiguous or not), no scoring involved.

        Kept layers are renumbered and per-layer config lists remapped. Returns a
        pruned copy; the input model is unchanged.
        """
        layers_to_prune = sorted({int(idx) for idx in layer_indices})
        if not layers_to_prune:
            raise ValueError("layer_indices must name at least one layer.")
        if layers_to_prune[0] < 0 or layers_to_prune[-1] >= self.original_num_layers:
            raise ValueError(f"Layer indices must be in [0, {self.original_num_layers - 1}].")
        if len(layers_to_prune) == self.original_num_layers:
            raise ValueError("Cannot remove every decoder layer.")

        pruned_model = copy.deepcopy(self.original_model)
        layers = self.adapter.get_layers(pruned_model)
        for layer_idx in reversed(layers_to_prune):
            del layers[layer_idx]

        removed = set(layers_to_prune)
        kept_indices = [idx for idx in range(self.original_num_layers) if idx not in removed]
        reindex_kept_layers(pruned_model, self.adapter.get_layers(pruned_model), kept_indices)
        self.adapter.set_num_hidden_layers(pruned_model.config, len(kept_indices))
        pruned_model.config.block_layers_to_prune = layers_to_prune
        return pruned_model
