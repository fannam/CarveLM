# Changelog

## 0.2.0

This release fixes several correctness bugs and removes the compatibility
layers that accumulated during 0.1.x. It contains breaking changes; the
"Removed" table lists every replacement.

### Fixed

- **Depth pruning keeps the right layers.** `DepthLayerPruner` now keeps the
  highest-scoring layers (`keep_strategy="importance"`, the new default) instead
  of always truncating to the first N. Pass scores to `select(layer_scores)` /
  `run(layer_scores)`; use `keep_strategy="prefix"` for the old behaviour.
- **Depth-pruned models generate and reload correctly.** Removing decoder layers
  (`DepthBlockPruner`, `DepthLayerPruner`) now renumbers `layer_idx` and remaps
  `layer_types` / `max_window_layers`. Before, `generate(use_cache=True)` raised
  `IndexError` on Llama and `from_pretrained` rejected pruned Qwen2/Qwen3 configs.
- **`width.channel` no longer breaks RoPE models.** It used to remove channels
  *inside* every attention head without touching the rotary embedding, so
  pruned Llama/Mistral/Qwen models crashed on their first forward (and Qwen3,
  whose `head_dim` is independent of `hidden_size`, failed during pruning). It
  now removes residual-stream channels only (`channel.hidden<i>` groups);
  heads, `head_dim` and RoPE are untouched, and the result reloads with plain
  `from_pretrained`. Plans saved with the old `channel.bundle<i>` groups cannot
  be replayed.
- **Language hidden-size pruning on a VLM keeps image inputs working.** The
  structured `width.channel` pruner and `WidthPruner.prune_embeddings` now also
  trim the vision mergers' outputs (main and deepstack) to the kept channels,
  so image features still match the language embeddings. Text-only pruning
  previously left the merger at the old width, and every image input failed.
  `prune_embeddings` now shares the structured implementation; before, it could
  not prune Qwen2.5-VL at all, because HF derives that model's text `head_dim`
  from `hidden_size`.
- **Vision `width.channel` works on real Qwen2.5-VL / Qwen3-VL towers.** Units
  are whole rotary frequencies (4 channels per head), the rotary table keeps
  the original frequencies of the kept channels, and the patch-embedding width
  and Qwen3-VL's learned position embedding are updated.
- `ComponentPruner` no longer writes `attention_layer_to_prune` /
  `mlp_layer_to_prune` onto the *input* model's config.
- Estimators read head counts per layer from the projection shapes, so they work
  on width-pruned models (including non-uniform, globally pruned ones) and
  ignore stale config values.
- `load_quantized` restores each layer's original dtype (bf16/fp16 models no
  longer come back with fp32 scales).
- GPTQ follows the reference column-by-column algorithm, keeps the configured
  granularity and scheme, supports `act_order`, and raises instead of silently
  skipping error compensation when the Hessian is singular.

### Added

- **Users decide every pruning step.** All structured pruners (LLM, VLM
  language, vision and merger) gain `select_groups(keep=...)` /
  `select_groups(prune=...)`, which turns an explicit choice into a plan with
  no ratio or ranking applied; the plan saves and reloads like any other.
  `DepthBlockPruner.prune_layers(indices)` and
  `ComponentPruner.prune_layers(attention=..., mlp=...)` remove exactly the given
  layers/sublayers.
- `WidthGroupConfig.scope` (`"family"` default, `"global"`, `"layer"` for a
  uniform per-layer width) and per-family ratios
  (`pruning_ratio={"attention": 0.1, "mlp": 0.3}`).

- `QuantizedLinear` runs a real INT8 matmul (`torch._int_mm`) for symmetric
  W8A8 per-channel/per-tensor layers on CUDA (`layer.kernel == "int8_mm"`).
  Combine with `torch.compile` for a speedup over fp16 (2.5–2.7× at 256+
  tokens on a 4096×4096 layer, RTX 5070). Other formats still dequantize on
  the fly (`"simulated"`) and the README now says so.
- `set_dequantized_cache(model)` / `QuantizedLinear.cache_dequantized` keep a
  dequantized weight for repeated simulated inference.
- `get_quantization_summary` reports each layer's kernel.
- `tests/slow/` checks pruning quality on a real checkpoint (`pytest -m slow`,
  or the manually triggered `slow` CI job).

### Security

- Pruned and quantized models are saved as `model.safetensors` /
  `quantized_model.safetensors` instead of pickled `torch.save` files. Legacy
  `.pt` files from 0.1 still load, with `torch.load(weights_only=True)`.
- `load_pruned` only imports classes named in a manifest from `transformers`
  and `carve_lm`. Models defined elsewhere need
  `load_pruned(..., trusted_modules=("my_package",))`.

### Changed

- Requires `torch>=2.6` and `transformers>=5.0`.
- LLM and VLM-language adapters, estimators and pruners now have a single
  implementation (`carve_lm._adapters`, `carve_lm._estimation`,
  `carve_lm._pruning`). Both public namespaces re-export it. The decoder adapter
  registry is shared, so `resolve_model_adapter` from either namespace finds
  LLM and VLM decoders.
- `Registry` no longer supports aliases; `create_*` / `available_*` helpers are
  `Registry.create` / `Registry.names(prefix)`. `available_*(include_aliases=...)`
  is gone.
- `WidthPruner.prune_attention_group(group_importance, target_group)` requires
  `group_importance`; the per-head form was deprecated in 0.1.
- `VLMMeasurer` loads any VLM via `AutoModelForImageTextToText`.
- Library messages go through `logging` instead of `print`.
- `scripts/recovery/finetune_llama.py` and `finetune_qwen.py` are now
  `finetune.py --preset {llama,qwen}`. Padding no longer contributes to the
  loss, W&B is used only when `WANDB_API_KEY` is set, and a stray `[PAD]` token
  is no longer added without resizing the embeddings.
- The package version is single-sourced from `carve_lm.__version__`;
  `safetensors` is a declared dependency.

### Removed

| Removed | Use instead |
|---------|-------------|
| `carve_lm.llm.pruners.structured.*`, `carve_lm.llm.pruners._engine.*` (and VLM-language equivalents) | `carve_lm.llm.pruners` / `carve_lm.vlm.components.language.pruners` |
| `StructuredBlockPruner`, `StructuredChannelPruner`, `StructuredLayerPruner` | `WidthGroupPruner`, `WidthChannelPruner`, `DepthLayerPruner` |
| `BlockWiseConfig`, `ChannelWiseConfig`, `LayerWiseConfig` | `WidthGroupConfig`, `WidthChannelConfig`, `DepthLayerConfig` |
| `ImportanceConfig`, `importance=` config field, `estimate_importance` | `EstimatorSpec` via `estimator=`; `carve_lm._pruning.estimation.estimate_scores` |
| `ElementPruner`, `LayerPruner`, `BlockPruner` and their `Llama3*` / `Qwen2*` / `Mistral*` variants | `WidthPruner`, `ComponentPruner`, `DepthBlockPruner` |
| `ActivationElementEstimator`, `WeightMagnitudeElementEstimator`, `SimilarityLayerEstimator`, `SimilarityBlockEstimator`, `PerplexityLayerEstimator`, `BlockPerplexityEstimator` and their family variants (`Llama3*`, `Qwen2*`, `Mistral*`, `Qwen2_5_VL*`, `Qwen3VL*`) | `ActivationEstimator`, `MagnitudeEstimator`, `LayerSimilarityEstimator`, `BlockSimilarityEstimator`, `LayerPerplexityEstimator`, `PerplexityEstimator` |
| Registry aliases `element`, `layer`, `block`, `element.activation`, `element.weight_magnitude`, `layer.similarity`, `block.similarity`, `layer.perplexity`, `block.perplexity` | `width`, `component`, `depth.block`, `activation.element`, `magnitude.element`, `similarity.layer`, `similarity.block`, `perplexity.layer`, `perplexity.block` |
| `available_element_pruning_strategies()` | `WidthPruner(...).available_strategies()` |
| `carve_lm.llm.adapters.{base,decoder,registry,model_adapters,llama,qwen2,qwen3,mistral}` modules | import from `carve_lm.llm.adapters` |
| `carve_lm.*.estimators._base`, `.element`, `.layer`, `.block` modules | import from `carve_lm.llm.estimators` |
| `WidthGroupConfig(global_pruning=...)` | `scope="global"` (`True`) / `scope="family"` (`False`, the default); saved manifests are translated automatically |
| `TeacherCorrection`, `*.distillation.teacher_correction`, `scripts/recovery/teacher_correction_accelerate.py` | `SupervisedFineTuner`, `scripts/recovery/supervised_finetune_accelerate.py` |
| Loading pruning manifests with `version: 1` | Re-save with 0.1.x as version 2 before upgrading |
