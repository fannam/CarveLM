"""Structured pruners: discover coupled parameter groups, score, select, apply, persist."""

from __future__ import annotations

from carve_lm._adapters import resolve_model_adapter

from .config import DepthLayerConfig, WidthChannelConfig, WidthGroupConfig
from .discovery import discover_blockwise, discover_channelwise
from .estimation import estimate_scores
from .executors import (
    apply_blockwise_plan,
    apply_channelwise_plan,
    apply_layerwise_plan,
    blockwise_plan_from_selected,
    build_layerwise_plan,
    channelwise_plan_from_selected,
    layerwise_plan_from_selected,
    select_blockwise_plan,
    select_channelwise_plan,
)
from .manifest import MANIFEST_FILENAME, build_manifest, load_pruned_result, save_pruned_result
from .selection import ExplicitSelectionMixin
from .types import DiscoveryContext, PruningPlan, PruningResult


class _BaseStructuredPruner(ExplicitSelectionMixin):
    """Shared ``discover → estimate → select → apply`` workflow.

    Each step can be driven by the user: ``estimate`` uses the configured
    estimator, but ``select(scores)`` accepts any scores; ``select`` applies the
    configured policy, but ``select_groups(keep=/prune=)`` takes an explicit
    choice; ``apply`` accepts any plan.

    Subclasses provide the mode-specific steps through ``_discover``,
    ``_select_plan``, ``_plan_from_selected``, ``_candidate_group_ids`` and
    ``_apply_plan``.
    """

    config_cls = None
    canonical_name = None
    legacy_mode = None

    # Overridable hooks (the VLM-language pruners override the manifest name).
    _resolve_model_adapter = staticmethod(resolve_model_adapter)
    _estimate_scores = staticmethod(estimate_scores)
    _manifest_filename = MANIFEST_FILENAME

    def __init__(self, model, config, device: str = "cpu", model_adapter=None):
        self.model = model
        self.config = config
        self.device = device
        self.adapter = type(self)._resolve_model_adapter(model, model_adapter)
        self._last_context: DiscoveryContext | None = None
        self._last_scores: dict[str, float] | None = None
        self._last_plan: PruningPlan | None = None
        self._last_result: PruningResult | None = None

    # -- mode-specific steps -------------------------------------------------
    def _discover(self, example_batch=None) -> DiscoveryContext:
        raise NotImplementedError

    def _select_plan(self, scores) -> PruningPlan:
        raise NotImplementedError

    def _apply_plan(self, plan: PruningPlan):
        raise NotImplementedError

    # -- workflow ------------------------------------------------------------
    def discover(self, example_batch=None) -> DiscoveryContext:
        self._last_context = self._discover(example_batch)
        return self._last_context

    def estimate(self, dataloader) -> dict[str, float]:
        self._last_scores = type(self)._estimate_scores(
            self.model,
            self.adapter,
            self._ensure_context(),
            self.config.estimator,
            dataloader,
            device=self.device,
        )
        return self._last_scores

    def select(self, scores=None) -> PruningPlan:
        scores = self._last_scores if scores is None else scores
        if scores is None:
            raise ValueError("scores must be provided or estimated first.")
        self._ensure_context()
        self._last_plan = self._select_plan(scores)
        return self._last_plan

    def apply(self, plan: PruningPlan | None = None) -> PruningResult:
        plan = self._last_plan if plan is None else plan
        if plan is None:
            raise ValueError("plan must be provided or selected first.")
        context = self._ensure_context()
        self._last_plan = plan
        pruned_model = self._apply_plan(plan)
        self._last_result = PruningResult(
            model=pruned_model,
            context=context,
            plan=plan,
            manifest=build_manifest(
                mode=self.legacy_mode,
                canonical_pruner=self.canonical_name,
                adapter_name=self.adapter.name,
                config=self.config,
                context=context,
                plan=plan,
                pruned_model=pruned_model,
            ),
        )
        return self._last_result

    def run(self, example_batch, dataloader) -> PruningResult:
        self.discover(example_batch)
        self.estimate(dataloader)
        self.select()
        return self.apply()

    # -- persistence ---------------------------------------------------------
    def save_pruned(self, output_dir, result: PruningResult | None = None):
        result = self._last_result if result is None else result
        if result is None:
            raise ValueError("No pruning result is available to save.")
        return save_pruned_result(output_dir, result, filename=type(self)._manifest_filename)

    @classmethod
    def load_pruned(cls, output_dir, device: str | None = None, dtype=None, *, trusted_modules=()) -> PruningResult:
        """Reload a result saved by :meth:`save_pruned`.

        Only classes from ``transformers``, ``carve_lm`` and ``trusted_modules``
        (e.g. the package defining a custom model) are imported from the manifest.
        """
        return load_pruned_result(
            cls,
            output_dir,
            device=device,
            dtype=dtype,
            filename=cls._manifest_filename,
            trusted_modules=trusted_modules,
        )


class WidthGroupPruner(_BaseStructuredPruner):
    """
    Structured width pruner that discovers coupled parameter groups
    (GQA-aware attention groups, coupled MLP gate/up/down rows) and prunes
    by group-level importance scores.
    """

    config_cls = WidthGroupConfig
    canonical_name = "width.group"
    legacy_mode = "block"

    def _discover(self, example_batch=None) -> DiscoveryContext:
        return discover_blockwise(self.model, self.adapter, example_batch=example_batch)

    def _select_plan(self, scores) -> PruningPlan:
        return select_blockwise_plan(self._last_context, scores, self.config)

    def _plan_from_selected(self, selected_ids, scores, metadata) -> PruningPlan:
        return blockwise_plan_from_selected(self._last_context, selected_ids, scores, metadata)

    def _apply_plan(self, plan: PruningPlan):
        return apply_blockwise_plan(self.model, self.adapter, self._last_context, plan, self.config)


class WidthChannelPruner(_BaseStructuredPruner):
    """
    Structured width pruner over the residual stream: removes hidden (embedding)
    channels everywhere they appear, leaving attention heads, ``head_dim`` and
    rotary embeddings intact.
    """

    config_cls = WidthChannelConfig
    canonical_name = "width.channel"
    legacy_mode = "channel"

    def _discover(self, example_batch=None) -> DiscoveryContext:
        return discover_channelwise(self.model, self.adapter, example_batch=example_batch)

    def _select_plan(self, scores) -> PruningPlan:
        return select_channelwise_plan(self._last_context, scores, self.config)

    def _plan_from_selected(self, selected_ids, scores, metadata) -> PruningPlan:
        return channelwise_plan_from_selected(self._last_context, selected_ids, scores, metadata)

    def _apply_plan(self, plan: PruningPlan):
        return apply_channelwise_plan(self.model, self.adapter, self._last_context, plan, self.config)


class DepthLayerPruner(_BaseStructuredPruner):
    """
    Depth pruner that keeps ``config.target_num_layers`` decoder layers —
    the highest-scoring ones (``keep_strategy="importance"``) or the first
    ones (``keep_strategy="prefix"``).
    """

    config_cls = DepthLayerConfig
    canonical_name = "depth.layer"
    legacy_mode = "layer"

    def _discover(self, example_batch=None) -> DiscoveryContext:
        del example_batch
        block_context = discover_blockwise(self.model, self.adapter)
        return DiscoveryContext(
            mode="layer",
            family_key=block_context.family_key,
            model_class_path=block_context.model_class_path,
            config_class_path=block_context.config_class_path,
            base_config=block_context.base_config,
            groups=tuple(),
            layer_metadata=block_context.layer_metadata,
            hidden_size=block_context.hidden_size,
            num_attention_heads=block_context.num_attention_heads,
            num_key_value_heads=block_context.num_key_value_heads,
            head_dim=block_context.head_dim,
            metadata={"discovery_kind": "adapter_rules"},
        )

    def select(self, layer_scores=None) -> PruningPlan:
        """Choose which layers to keep.

        ``layer_scores``: one importance score per decoder layer (sequence or
        ``{layer_idx: score}``), higher = more important — e.g. the output of
        the ``similarity.block`` / ``perplexity.block`` estimators with
        ``block_size=1``. Required when ``keep_strategy='importance'``.
        """
        self._ensure_context()
        self._last_plan = build_layerwise_plan(self.model, self.adapter, self.config, layer_scores)
        return self._last_plan

    def _num_layers(self) -> int:
        return len(self.adapter.get_layers(self.model))

    def _candidate_group_ids(self) -> tuple[str, ...]:
        return tuple(f"layer.{idx}" for idx in range(self._num_layers()))

    def _normalize_group_id(self, group_id) -> str:
        return f"layer.{group_id}" if isinstance(group_id, int) else str(group_id)

    def _plan_from_selected(self, selected_ids, scores, metadata) -> PruningPlan:
        indices = [int(group_id.rsplit(".", 1)[1]) for group_id in selected_ids]
        layer_scores = {int(key.rsplit(".", 1)[1]): value for key, value in scores.items()} if scores else None
        return layerwise_plan_from_selected(self._num_layers(), indices, layer_scores, metadata=metadata)

    def apply(self, plan: PruningPlan | None = None) -> PruningResult:
        if plan is None and self._last_plan is None:
            self.select()
        return super().apply(plan)

    def _apply_plan(self, plan: PruningPlan):
        return apply_layerwise_plan(self.model, self.adapter, plan, self.config)

    def run(self, layer_scores=None) -> PruningResult:
        self.discover()
        self.select(layer_scores)
        return self.apply()


__all__ = [
    "DepthLayerPruner",
    "WidthChannelPruner",
    "WidthGroupPruner",
]
