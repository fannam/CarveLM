# CarveLM

Tri-level structured pruning library for LLM and VLM transformer models, published as `carve-lm`.

![Framework Overview](docs/assets/tri-level-framework.png)

## Install

```bash
git clone https://github.com/fannam/CarveLM.git
cd CarveLM
pip install -e .
```

Optional extras:

```bash
pip install -e ".[train]"      # accelerate, datasets, PEFT, wandb — recovery workflows
pip install -e ".[dev]"        # pytest, ruff, build, twine
pip install -e ".[notebooks]"  # jupyter
```

## Package Map

| Module | Description |
|--------|-------------|
| `carve_lm.llm.adapters` | LLM adapter contracts and registry. Concrete adapters: `LlamaModelAdapter`, `Qwen2ModelAdapter`, `Qwen3ModelAdapter`, `MistralModelAdapter`, `GenericDecoderModelAdapter`. |
| `carve_lm.llm.core` | LLM registries (`ESTIMATOR_REGISTRY`, `PRUNER_REGISTRY`), identity pass-through layers, and scoring helpers. |
| `carve_lm.llm.estimators` | **Tri-level** LLM importance estimators. Factory: `create_estimator`. |
| `carve_lm.llm.pruners` | **Tri-level** LLM structured pruners. Config types and `create_pruner` factory. |
| `carve_lm.vlm.components.language.adapters` | Decoder-language adapter contracts and registry for multimodal models. Qwen2.5-VL and Qwen3-VL adapters are registered when the local `transformers` build exposes them. |
| `carve_lm.vlm.components.language.estimators` | Tri-level VLM estimators for decoder-side pruning on the language component. |
| `carve_lm.vlm.components.language.pruners` | Tri-level VLM pruners for decoder-side pruning on the language component. |
| `carve_lm.vlm.components.vision.*` | Vision-component adapters, estimators, and pruners for Qwen-style visual transformers. |
| `carve_lm.vlm.components.merger.*` | Patch-merger adapters, estimators, and pruners for Qwen-style multimodal bridge modules. |
| `carve_lm.llm.distillation` | LLM knowledge-distillation helpers: `LogitsDistiller`, `HybridDistiller`, and `HybridOTDistiller`. |
| `carve_lm.llm.finetuning` | LLM training helpers: `SupervisedFineTuner` and `LoRAFineTuner` (requires `[train]`). |
| `carve_lm.llm.quantization` | LLM post-training quantization helpers: RTN (INT8/INT4 packed), SmoothQuant (W8A8), GPTQ, and AWQ. |
| `carve_lm.vlm.quantization` | VLM post-training quantization helpers with component-level targeting (`language`, `vision`, `merger`). |
| `carve_lm.llm.evaluation` | Text-generation latency and throughput measurement via `LLMMeasurer`. |
| `carve_lm.llm.auto_model` | Reload component-pruned LLMs. `PrunedAutoModelForCausalLM` replays the identity-passthrough attention/MLP sublayers recorded on the config after a normal HF load. |
| `carve_lm.vlm.distillation` | VLM recovery helpers with multimodal batch forwarding for decoder-side distillation. |
| `carve_lm.vlm.finetuning` | VLM training helpers: `SupervisedFineTuner` and `LoRAFineTuner` (requires `[train]`). |
| `carve_lm.vlm.evaluation` | Multimodal generation latency and throughput measurement via `VLMMeasurer`. |
| `carve_lm.vlm.auto_model` | Reload component-pruned VLMs. `PrunedVLMAutoModel` / `apply_component_pruning_from_config` restore the pruned language-decoder layout after a normal HF load. |

## Architecture

The LLM and VLM stacks are thin, model-family-specific layers over shared,
model-agnostic cores:

| Shared core | What it holds | How a domain plugs in |
|-------------|---------------|-----------------------|
| `carve_lm._adapters` | Every decoder adapter (Llama, Qwen2/3, Mistral, the language decoder of Qwen2.5-VL/Qwen3-VL, and the generic `decoder_layout` fallback) in one registry. | `llm.adapters` and `vlm.components.language.adapters` re-export it; `resolve_model_adapter` works for either kind of model. |
| `carve_lm._estimation` | All decoder importance estimators and their registry. | Re-exported unchanged by `llm.estimators` and `vlm.components.language.estimators`. |
| `carve_lm._pruning` | The structured-pruning engine — discovery, selection, executors, manifest/persistence, the width/component/depth pruners, and the element pruning strategies. | Both domains register the same pruners; the VLM-language structured pruners only change the manifest filename. |
| `carve_lm._core` | `Registry`, `AdapterRegistry`, identity pass-through layers, and scoring helpers. | Used by every namespace, including the vision and merger components. |
| `carve_lm._quantization` | Model quantization engine — INT8/INT4 packed layers (`QuantizedLinear`), RTN, SmoothQuant (W8A8), GPTQ, AWQ, and quantization manifests. | LLM and VLM namespaces re-export quantizers with domain-appropriate module defaults and component filtering. |
| `carve_lm._distillation` | The knowledge-distillation core — logits, hybrid feature, hybrid-OT distillers, and batch/loss helpers. | Each domain re-exports the distillers; only the multimodal data collator (`data.py`) stays domain-specific. |
| `carve_lm._finetuning` | Training core — supervised fine-tuning and PEFT LoRA adapter training. | LLM and VLM namespaces re-export the same trainers. |

The upshot: adapters, estimation, pruning, knowledge-distillation, and
supervised fine-tuning logic live in exactly one place, so a fix or feature
reaches LLM and VLM at once. A model family is supported by writing an
**adapter** (see below) — never by copying the engine. The batch helpers are
written for the general (multimodal) case and degrade gracefully to plain
text-only models, so the same code path serves both.

`SupervisedFineTuner` optimizes the model's loss from dataset `labels`; it does
not use a teacher model. Teacher/student loss matching belongs to the
`*.distillation` namespaces.

## LoRA Fine-Tuning

`LoRAFineTuner` applies a PEFT `LoraConfig` before using the same supervised
training loop as `SupervisedFineTuner`. Only LoRA adapters are trainable and
`save_model` writes adapter weights plus their PEFT config.

```python
from peft import LoraConfig, TaskType

from carve_lm.llm.finetuning import LoRAFineTuner

lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
)
trainer = LoRAFineTuner(
    model=model,
    lora_config=lora_config,
    train_loader=train_loader,
    val_loader=eval_loader,
    tokenizer=tokenizer,
    config={"num_epochs": 3, "learning_rate": 2e-4},
)
trainer.train()
trainer.save_model("artifacts/lora")
```

Choose `target_modules` for model architecture. Same API is available from
`carve_lm.vlm.finetuning` for PEFT-supported VLMs.

## Post-Training Quantization

CarveLM provides pure PyTorch post-training quantization supporting weight-only and weight-activation precision:

- **RTN (Round-To-Nearest)**: Data-free weight-only quantization (INT8 and packed INT4) with per-channel or per-group scaling.
- **SmoothQuant (W8A8)**: Data-driven activation-weight smoothing to handle activation outliers for 8-bit inference.
- **GPTQ**: Second-order Hessian error compensation for accurate low-bit weight quantization.
- **AWQ (Activation-aware Weight Quantization)**: Salient weight protection via per-channel activation grid search for low-bit quantization.

```python
from transformers import AutoModelForCausalLM
from carve_lm.llm.quantization import (
    WeightQuantConfig,
    quantize_llm,
    save_quantized,
    load_quantized,
)

model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-3.2-1B")

# Quantize linear layers to 4-bit packed weights with per-group scaling
config = WeightQuantConfig(
    bits=4,
    granularity="per_group",
    group_size=128,
    pack_weights=True,
)
quantized_model, result = quantize_llm(model, config=config)

# Save and reload quantized models
save_quantized(quantized_model, "artifacts/llama_int4", config=config, result=result)
reloaded = load_quantized("artifacts/llama_int4", base_model=model)
```

For multimodal models, `carve_lm.vlm.quantization.quantize_vlm` supports component-level selection (`language`, `vision`, `merger`).

### What quantization does and does not speed up

Quantized layers are `QuantizedLinear` modules. Each reports the kernel it runs
(`layer.kernel`, also listed by `get_quantization_summary`):

| Format | Kernel | Effect |
|--------|--------|--------|
| Symmetric W8A8 (`bits=8, act_bits=8`), per-channel or per-tensor, CUDA, feature sizes divisible by 8 (SmoothQuant's default) | `int8_mm`: real INT8 matmul via `torch._int_mm` | Smaller weights. **Faster only under `torch.compile`**: on an RTX 5070, a 4096×4096 layer ran 2.5–2.7× faster than fp16 at 256+ tokens per batch. In eager mode the activation-quantize passes cancel the gain (about fp16 speed). |
| Everything else: weight-only INT8/INT4 (RTN, GPTQ, AWQ), per-group scales, asymmetric, CPU | `simulated`: dequantize the weight, then a float matmul | Smaller checkpoints and lower weight memory, **but slower than the original model**: every forward dequantizes the weight. Use it to measure quantized accuracy, or export to a dedicated inference engine for speed. `set_dequantized_cache(model)` keeps one float copy per layer, which recovers fp speed for repeated evaluation at the cost of the memory saving. |


## Tri-level Framework

Pruning operates at three independent levels:

| Level | Target | Pruners | Estimators |
|-------|--------|---------|------------|
| **Element** (L1) | Attention heads, GQA groups, MLP neurons, embedding channels | `WidthGroupPruner`, `WidthChannelPruner` | `activation.*`, `magnitude.*`, `taylor.*`, `random.*` |
| **Layer** (L2) | Attention or MLP sublayer within a decoder block | `ComponentPruner` | `similarity.layer` |
| **Block** (L3) | Contiguous decoder blocks | `DepthBlockPruner`, `DepthLayerPruner` | `similarity.block`, `perplexity.block` |

### Registered estimators and pruners by component

Names are the registry keys accepted by `create_estimator` / `create_pruner`
(and the `EstimatorSpec` name). The decoder-side stacks (LLM and VLM language)
are fully symmetric.

| Component | Estimators | Pruners |
|-----------|------------|---------|
| `carve_lm.llm` (decoder) | `activation.element`, `magnitude.{element,group,channel}`, `taylor.group`, `random.group`, `similarity.{layer,block}`, `perplexity.{layer,block}` | `width`, `width.group`, `width.channel`, `component`, `depth.block`, `depth.layer` |
| `carve_lm.vlm.components.language` (decoder) | same as LLM | same as LLM |
| `carve_lm.vlm.components.vision` | `activation.element`, `magnitude.element`, `random.element`, `similarity.{layer,block}` | `width`, `width.channel`, `depth.layer` |
| `carve_lm.vlm.components.merger` | `activation.element`, `magnitude.element`, `random.element` | `width`, `width.bridge` |

Notes on estimator meaning:

- **`activation.*`** — data-driven; runs the model over a calibration
  `dataloader` and scores channels/heads by activation magnitude.
- **`magnitude.*`** — data-free; scores from weight norms (`l1`/`l2`).
- **`taylor.group`** — first/second-order salience from causal-LM loss gradients

> **Choosing a width estimator.** `width.group` defaults to the data-free `magnitude.group`. On a real
> checkpoint (SmolLM2-135M, 25% of MLP neurons removed, no recovery training) it raised perplexity from
> 9.4 to about 45,000, worse than random selection (about 30). Weight norms barely track a neuron's actual
> contribution there. `taylor.group` (needs `labels` in the calibration batches) gave 15.6. Prefer it, or
> `activation.element` scores, whenever you have calibration data. `tests/slow/` (`pytest -m slow`)
> reproduces these numbers.
  (decoder-side only, where a task loss exists).
- **`random.*`** — reproducible random baseline for measuring how much a real
  estimator actually buys you.
- **`similarity.layer` / `similarity.block`** — cosine distance between a
  sublayer/block input and output; low change ⇒ safe to drop.
- **`perplexity.layer` / `perplexity.block`** — perplexity increase when a
  sublayer/block is replaced by identity; higher ⇒ more important.

## Supported Models

Natively registered adapters:

- `carve_lm.llm.adapters`
- **Llama** (`LlamaForCausalLM`) — Llama 2 / 3 family
- **Qwen2** (`Qwen2ForCausalLM`) — Qwen 2 / 2.5 family
- **Qwen3** (`Qwen3ForCausalLM`) — Qwen 3 family
- **Mistral** (`MistralForCausalLM`) — Mistral family

- `carve_lm.vlm.components.language.adapters`
- **Qwen2.5-VL** (`Qwen2_5_VLForConditionalGeneration`) — decoder-side, vision-component, and merger-component pruning when supported by the installed `transformers`.
- **Qwen3-VL** (`Qwen3VLForConditionalGeneration`) — decoder-side, vision-component, and merger-component pruning when supported by the installed `transformers`.

Any LLM that follows the standard HuggingFace decoder layout (`model.model.layers[*].{self_attn, mlp, input_layernorm, post_attention_layernorm}`) is automatically picked up by `GenericDecoderModelAdapter`.

Custom adapters can be registered at runtime:

```python
from carve_lm.llm.adapters import register_model_adapter, DecoderModelAdapter
from transformers import MyModelForCausalLM

class MyModelAdapter(DecoderModelAdapter):
    def __init__(self):
        super().__init__(name="my_model", model_cls=MyModelForCausalLM)

register_model_adapter(MyModelAdapter())
```

## Quick Start

Classic estimator + pruner flow:

```python
from transformers import AutoModelForCausalLM

from carve_lm.llm.estimators import create_estimator
from carve_lm.llm.pruners import create_pruner

model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-3.2-1B")

estimator = create_estimator("magnitude.element", model, device="cpu")
pruner = create_pruner("width", model, device="cpu")

head_scores = estimator.estimate_attention_heads(agg="l1")
pruned_model = pruner.prune_attention_query(
    head_importance=head_scores,
    target_num_attention_heads=model.config.num_attention_heads // 2,
)
```

Structured pruning flow (GQA-aware):

```python
from carve_lm.llm.pruners import (
    EstimatorSpec,
    WidthGroupConfig,
    WidthGroupPruner,
)

pruner = WidthGroupPruner(
    model,
    WidthGroupConfig(
        pruning_ratio=0.2,
        estimator=EstimatorSpec("magnitude.group", {"norm": "l1"}),
    ),
    device="cpu",
)

context = pruner.discover()
scores = pruner.estimate(dataloader=None)
plan = pruner.select(scores)
result = pruner.apply(plan)

pruner.save_pruned("artifacts/block", result)
reloaded = WidthGroupPruner.load_pruned("artifacts/block", device="cpu")
```

## Canonical Pruning API

```python
from carve_lm.llm.pruners import (
    DepthLayerConfig,
    EstimatorSpec,
    PruningResult,
    WidthChannelConfig,
    WidthChannelPruner,
    WidthGroupConfig,
    WidthGroupPruner,
)
```

Structured block-wise attention groups are GQA-aware:

- **MHA**: one head is one atomic attention group
- **GQA/MQA**: one atomic group = one KV group + all attached query heads + the matching `o_proj` slice

Structured MLP groups are always coupled:

- one `gate_proj` row + one `up_proj` row + one `down_proj` column

### You decide what gets pruned

Every pruning decision can be made by you. The library's choices are defaults
and recommendations, never the only path. Each step of a structured pruner
(`discover → estimate → select → apply`) can be replaced:

| Step | Library default | Your choice |
|------|-----------------|-------------|
| Score units | `estimate()` with `config.estimator` | Any registered estimator via `EstimatorSpec`, or pass your own `{group_id: score}` to `select(scores)` (higher = keep) |
| Turn scores into a selection | `select()` with the config policy | Policy options: `pruning_ratio` (a float, or `{"attention": .., "mlp": ..}`), `scope="family"`/`"global"`/`"layer"`, `attention_layers`/`mlp_layers`, `min_keep_per_layer`, `round_to`, `keep_strategy` |
| Decide unit by unit | none | `select_groups(keep=[...])` or `select_groups(prune=[...])`, using ids listed by `discover()` (layer indices for depth). Any schedule you compute (per-layer ratios, hand-picked layers, a custom criterion) becomes a plan. |
| Apply | `apply(plan)` | Any plan. Explicit plans save and reload through the manifest like any other. |

```python
pruner = WidthGroupPruner(model, WidthGroupConfig(pruning_ratio=0.0))
context = pruner.discover()
# e.g. your own non-uniform schedule: drop 40% of MLP neurons in the last 8 layers only
plan = pruner.select_groups(prune=my_choice_of_group_ids)
result = pruner.apply(plan)

DepthLayerPruner(model, DepthLayerConfig(target_num_layers=1)).select_groups(keep=[0, 3, 5])
DepthBlockPruner(model).prune_layers([10, 11, 12, 13])          # any layers, contiguous or not
ComponentPruner(model).prune_layers(attention=[4], mlp=[7, 9])  # identity-replace sublayers
```

The VLM vision/merger pruners (`width.channel`, `width`, `width.bridge`,
vision `depth.layer`) offer the same `select_groups`. The element-level
`WidthPruner` methods already take your scores and targets directly.

## Reloading Pruned Models

There are two persistence paths, matching the two ways a model can be pruned:

**Width / block pruning changes tensor shapes.** Use the pruner's own
`save_pruned` / `load_pruned`, which write a manifest plus the resized weights
and rebuild the pruned architecture on load (see the Quick Start above).

**Component (layer) pruning keeps shapes** — it swaps whole attention/MLP
sublayers for identity pass-throughs and records their indices on the config.
Such models save with the normal HuggingFace `save_pretrained`, and reload with
a CarveLM auto-model that replays the identity layout:

```python
from carve_lm.llm.pruners import ComponentPruner
from carve_lm.llm.auto_model import PrunedAutoModelForCausalLM

pruned = ComponentPruner(model, device="cpu").prune(
    importance_scores={"attention": attn_scores, "mlp": mlp_scores},
    prune_counts={"attention": 2, "mlp": 2},
)
pruned.save_pretrained("artifacts/component")

# Reload: attention/MLP layers recorded on the config become identity modules again.
reloaded = PrunedAutoModelForCausalLM.from_pretrained("artifacts/component")
```

For multimodal models the analogous loader restores the pruned **language**
decoder of a VLM:

```python
from carve_lm.vlm.auto_model import PrunedVLMAutoModel, apply_component_pruning_from_config

reloaded = PrunedVLMAutoModel.from_pretrained("artifacts/vlm_component")
# or, to replay onto an already-loaded model in place:
apply_component_pruning_from_config(model, model_adapter="qwen2_5_vl")
```

## Examples

- [examples/pruning/basic_usage.py](examples/pruning/basic_usage.py)
- [examples/structured/llm_pruner_usage.py](examples/structured/llm_pruner_usage.py)
- [examples/evaluation/measure_latency.py](examples/evaluation/measure_latency.py)

## Recovery Scripts

Post-pruning supervised fine-tuning and knowledge-distillation scripts live under `scripts/recovery/`:

- `finetune.py --preset {llama,qwen}` — recovery fine-tuning on WikiText (any setting can be overridden; W&B logging only when `WANDB_API_KEY` is set)
- `supervised_finetune_accelerate.py` — supervised fine-tuning with Accelerate

## Development

```bash
pip install -e ".[dev,train]"
ruff check .
pytest
```
