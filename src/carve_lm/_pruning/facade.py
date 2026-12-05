from __future__ import annotations

from .config import DepthLayerConfig, WidthChannelConfig, WidthGroupConfig
from .discovery import discover_blockwise, discover_channelwise
from .executors import (
    apply_blockwise_plan,
    apply_channelwise_plan,
    apply_layerwise_plan,
    build_layerwise_plan,
    select_blockwise_plan,
    select_channelwise_plan,
)
from .manifest import MANIFEST_FILENAME, build_manifest, load_pruned_result, save_pruned_result
from .types import DiscoveryContext, PruningPlan, PruningResult


class _BaseStructuredPruner:
    config_cls = None
    canonical_name = None
    legacy_mode = None

    # Domain hooks — each domain sets these on its facade subclasses. The engine
    # never imports a concrete adapter resolver, estimator factory, or manifest
    # filename; the LLM and VLM shims inject them here.
    _resolve_model_adapter = None
    _estimate_scores = None
    _manifest_filename = MANIFEST_FILENAME

    def __init__(self, model, config, device: str = "cpu", model_adapter=None):
        self.model = model
        self.config = config
        self.device = device
        self.adapter = type(self)._resolve_model_adapter(model, model_adapter)
        self.spec = self.adapter
        self._last_context: DiscoveryContext | None = None
        self._last_scores: dict[str, float] | None = None
        self._last_plan: PruningPlan | None = None
        self._last_result: PruningResult | None = None

    def _score(self, dataloader) -> dict[str, float]:
        return type(self)._estimate_scores(
            self.model,
            self.adapter,
            self._last_context,
            self.config.estimator,
            dataloader,
            device=self.device,
        )

    def save_pruned(self, output_dir, result: PruningResult | None = None):
        result = self._last_result if result is None else result
        if result is None:
            raise ValueError("No pruning result is available to save.")
        return save_pruned_result(output_dir, result, filename=type(self)._manifest_filename)

    @classmethod
    def load_pruned(cls, output_dir, device: str | None = None, dtype=None) -> PruningResult:
        return load_pruned_result(cls, output_dir, device=device, dtype=dtype, filename=cls._manifest_filename)


class WidthGroupPruner(_BaseStructuredPruner):
    config_cls = WidthGroupConfig
    canonical_name = "width.group"
    legacy_mode = "block"

    def discover(self, example_batch=None) -> DiscoveryContext:
        self._last_context = discover_blockwise(self.model, self.adapter, example_batch=example_batch)
        return self._last_context

    def estimate(self, dataloader) -> dict[str, float]:
        if self._last_context is None:
            self.discover()
        self._last_scores = self._score(dataloader)
        return self._last_scores

    def select(self, scores: dict[str, float] | None = None) -> PruningPlan:
        scores = self._last_scores if scores is None else scores
        if scores is None:
            raise ValueError("scores must be provided or estimated first.")
        if self._last_context is None:
            self.discover()
        self._last_plan = select_blockwise_plan(self._last_context, scores, self.config)
        return self._last_plan

    def apply(self, plan: PruningPlan | None = None) -> PruningResult:
        plan = self._last_plan if plan is None else plan
        if plan is None:
            raise ValueError("plan must be provided or selected first.")
        if self._last_context is None:
            self.discover()
        pruned_model = apply_blockwise_plan(
            self.model,
            self.adapter,
            self._last_context,
            plan,
            self.config,
        )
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

    def run(self, example_batch, dataloader) -> PruningResult:
        self.discover(example_batch)
        self.estimate(dataloader)
        self.select()
        return self.apply()


class WidthChannelPruner(_BaseStructuredPruner):
    config_cls = WidthChannelConfig
    canonical_name = "width.channel"
    legacy_mode = "channel"

    def discover(self, example_batch=None) -> DiscoveryContext:
        self._last_context = discover_channelwise(self.model, self.adapter, example_batch=example_batch)
        return self._last_context

    def estimate(self, dataloader) -> dict[str, float]:
        if self._last_context is None:
            self.discover()
        self._last_scores = self._score(dataloader)
        return self._last_scores

    def select(self, scores: dict[str, float] | None = None) -> PruningPlan:
        scores = self._last_scores if scores is None else scores
        if scores is None:
            raise ValueError("scores must be provided or estimated first.")
        if self._last_context is None:
            self.discover()
        self._last_plan = select_channelwise_plan(self._last_context, scores, self.config)
        return self._last_plan

    def apply(self, plan: PruningPlan | None = None) -> PruningResult:
        plan = self._last_plan if plan is None else plan
        if plan is None:
            raise ValueError("plan must be provided or selected first.")
        if self._last_context is None:
            self.discover()
        pruned_model = apply_channelwise_plan(
            self.model,
            self.adapter,
            self._last_context,
            plan,
            self.config,
        )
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

    def run(self, example_batch, dataloader) -> PruningResult:
        self.discover(example_batch)
        self.estimate(dataloader)
        self.select()
        return self.apply()


class DepthLayerPruner(_BaseStructuredPruner):
    config_cls = DepthLayerConfig
    canonical_name = "depth.layer"
    legacy_mode = "layer"

    def _layer_context(self) -> DiscoveryContext:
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

    def discover(self, example_batch=None) -> DiscoveryContext:
        del example_batch
        self._last_context = self._layer_context()
        return self._last_context

    def select(self, layer_scores=None) -> PruningPlan:
        """Choose which layers to keep.

        ``layer_scores``: one importance score per decoder layer (sequence or
        ``{layer_idx: score}``), higher = more important — e.g. the output of
        the ``similarity.block`` / ``perplexity.block`` estimators with
        ``block_size=1``. Required when ``keep_strategy='importance'``.
        """
        if self._last_context is None:
            self.discover()
        self._last_plan = build_layerwise_plan(self.model, self.adapter, self.config, layer_scores)
        return self._last_plan

    def apply(self, plan: PruningPlan | None = None) -> PruningResult:
        if self._last_context is None:
            self._last_context = self._layer_context()
        if plan is None:
            plan = self._last_plan if self._last_plan is not None else self.select()
        self._last_plan = plan
        pruned_model = apply_layerwise_plan(
            self.model,
            self.adapter,
            plan,
            self.config,
        )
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


__all__ = [
    "DepthLayerPruner",
    "WidthChannelPruner",
    "WidthGroupPruner",
]
