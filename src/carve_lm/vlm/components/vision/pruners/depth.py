from __future__ import annotations

from carve_lm._pruning.executors import (
    build_layerwise_plan,
    kept_layer_indices_from_plan,
    layerwise_plan_from_selected,
)
from carve_lm._pruning.selection import ExplicitSelectionMixin
from carve_lm._pruning.types import DiscoveryContext, LayerMetadata, PruningPlan, PruningResult

from ..adapters import BaseVisionAdapter, resolve_model_adapter
from ..core import PRUNER_REGISTRY
from ._utils import append_pruning_history, clone_or_share
from .config import DepthLayerConfig
from .manifest import build_manifest, load_pruned_result, save_pruned_result


@PRUNER_REGISTRY.register("depth.layer")
class DepthLayerPruner(ExplicitSelectionMixin):
    config_cls = DepthLayerConfig
    canonical_name = "depth.layer"
    legacy_mode = "layer"

    def __init__(
        self,
        model,
        config: DepthLayerConfig | None = None,
        device: str = "cpu",
        model_adapter: BaseVisionAdapter | str | None = None,
    ):
        self.model = model
        self.device = device
        self.adapter = resolve_model_adapter(model, model_adapter)
        self.config = config or DepthLayerConfig(
            target_num_layers=len(self.adapter.get_blocks(model)),
            keep_strategy="prefix",
        )
        self._last_context: DiscoveryContext | None = None
        self._last_plan: PruningPlan | None = None
        self._last_result: PruningResult | None = None

    def discover(self, example_batch=None) -> DiscoveryContext:
        del example_batch
        blocks = self.adapter.get_blocks(self.model)
        if len(blocks) == 0:
            raise ValueError("Model does not contain any visual blocks.")

        layer_metadata = tuple(
            LayerMetadata(
                layer_idx=block_idx,
                num_attention_heads=self.adapter.num_attention_heads(self.model, block),
                num_key_value_heads=self.adapter.num_attention_heads(self.model, block),
                head_dim=self.adapter.head_dim(self.model, block),
                intermediate_size=self.adapter.get_mlp_intermediate_size(block),
                hidden_size=self.adapter.hidden_size(self.model, block),
            )
            for block_idx, block in enumerate(blocks)
        )
        first = layer_metadata[0]
        self._last_context = DiscoveryContext(
            mode="layer",
            family_key=self.adapter.name,
            model_class_path=self.adapter.model_class_path(self.model),
            config_class_path=self.adapter.config_class_path(self.model),
            base_config=self.adapter.config_to_dict(self.model),
            groups=tuple(),
            layer_metadata=layer_metadata,
            hidden_size=first.hidden_size,
            num_attention_heads=first.num_attention_heads,
            num_key_value_heads=first.num_key_value_heads,
            head_dim=first.head_dim,
            metadata={"component": "vision", "keep_strategy": self.config.keep_strategy},
        )
        return self._last_context

    def select(self, layer_scores=None) -> PruningPlan:
        """Choose which vision blocks to keep; see ``DepthLayerConfig.keep_strategy``."""
        if self._last_context is None:
            self.discover()
        self._last_plan = build_layerwise_plan(
            self.model,
            self.adapter,
            self.config,
            layer_scores,
            group_prefix="vision.layer",
            num_layers=len(self.adapter.get_blocks(self.model)),
        )
        return self._last_plan

    def _num_layers(self) -> int:
        return len(self.adapter.get_blocks(self.model))

    def _candidate_group_ids(self) -> tuple[str, ...]:
        return tuple(f"vision.layer.{idx}" for idx in range(self._num_layers()))

    def _normalize_group_id(self, group_id) -> str:
        return f"vision.layer.{group_id}" if isinstance(group_id, int) else str(group_id)

    def _plan_from_selected(self, selected_ids, scores, metadata) -> PruningPlan:
        indices = [int(group_id.rsplit(".", 1)[1]) for group_id in selected_ids]
        layer_scores = {int(key.rsplit(".", 1)[1]): value for key, value in scores.items()} if scores else None
        return layerwise_plan_from_selected(
            self._num_layers(), indices, layer_scores, group_prefix="vision.layer", metadata=metadata
        )

    def apply(self, plan: PruningPlan | None = None) -> PruningResult:
        if self._last_context is None:
            self.discover()
        if plan is None:
            plan = self._last_plan if self._last_plan is not None else self.select()
        pruned_model = clone_or_share(self.model, self.config.clone_model).to(self.device)
        blocks = self.adapter.get_blocks(pruned_model)
        keep_indices = kept_layer_indices_from_plan(plan)
        self.adapter.set_blocks(pruned_model, [blocks[idx] for idx in keep_indices])
        self.adapter.patch_num_hidden_layers(pruned_model, len(keep_indices))
        append_pruning_history(pruned_model, plan)
        result = PruningResult(
            model=pruned_model,
            context=self._last_context,
            plan=plan,
            manifest=build_manifest(
                mode=self.legacy_mode,
                canonical_pruner=self.canonical_name,
                adapter_name=self.adapter.name,
                config=self.config,
                context=self._last_context,
                plan=plan,
                pruned_model=pruned_model,
            ),
        )
        self._last_result = result
        return result

    def run(self, layer_scores=None) -> PruningResult:
        self.discover()
        self.select(layer_scores)
        return self.apply()

    def save_pruned(self, output_dir, result: PruningResult | None = None):
        result = self._last_result if result is None else result
        if result is None:
            raise ValueError("No pruning result is available to save.")
        return save_pruned_result(output_dir, result)

    @classmethod
    def load_pruned(cls, output_dir, device: str | None = None, dtype=None, *, trusted_modules=()) -> PruningResult:
        """Reload a saved pruning result; see ``carve_lm._pruning.manifest.load_pruned_result``."""
        return load_pruned_result(cls, output_dir, device=device, dtype=dtype, trusted_modules=trusted_modules)


__all__ = ["DepthLayerPruner"]
