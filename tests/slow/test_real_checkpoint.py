"""Pruning quality on a small *trained* checkpoint (opt-in: ``pytest -m slow``).

Synthetic models check shapes; only real weights show whether pruning keeps the
model useful. SmolLM2-135M (Llama architecture, 30 layers, GQA 9/3, ~270 MB) is
the smallest widely available trained Llama. Thresholds are loose multiples of
the unpruned perplexity, measured once with headroom.
"""

from __future__ import annotations

import math

import pytest
import torch
from torch.utils.data import DataLoader

pytestmark = pytest.mark.slow

transformers = pytest.importorskip("transformers")

CHECKPOINT = "HuggingFaceTB/SmolLM2-135M"
TEXT = (
    "The quick brown fox jumps over the lazy dog. Machine learning models are trained on large datasets "
    "to recognize patterns. Paris is the capital of France, and Berlin is the capital of Germany. The sun "
    "rises in the east and sets in the west. Water boils at one hundred degrees Celsius at sea level. "
    "Photosynthesis converts light energy into chemical energy in plants."
)


@pytest.fixture(scope="module")
def checkpoint():
    tokenizer = transformers.AutoTokenizer.from_pretrained(CHECKPOINT)
    model = transformers.AutoModelForCausalLM.from_pretrained(CHECKPOINT, dtype=torch.float32).eval()
    input_ids = tokenizer(TEXT, return_tensors="pt").input_ids
    batch = {"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids), "labels": input_ids}
    return model, tokenizer, batch


def _perplexity(model, batch) -> float:
    with torch.no_grad():
        return math.exp(model(input_ids=batch["input_ids"], labels=batch["labels"]).loss.item())


def _loader(batch):
    return DataLoader([{key: value[0] for key, value in batch.items()}], batch_size=1)


def test_importance_depth_pruning_keeps_quality_and_generates(checkpoint, tmp_path):
    from carve_lm.llm.estimators import BlockSimilarityEstimator
    from carve_lm.llm.pruners import DepthLayerConfig, DepthLayerPruner

    model, tokenizer, batch = checkpoint
    base = _perplexity(model, batch)
    scores = BlockSimilarityEstimator(model, block_size=1, device="cpu").estimate(_loader(batch))

    pruner = DepthLayerPruner(model, DepthLayerConfig(target_num_layers=27))
    result = pruner.run(scores)
    prefix = DepthLayerPruner(model, DepthLayerConfig(target_num_layers=27, keep_strategy="prefix")).run()

    pruned = _perplexity(result.model, batch)
    # Measured: base 9.4, importance 15.7, prefix (the 0.1 behaviour) ~2500.
    assert pruned < 3 * base
    assert pruned < _perplexity(prefix.model, batch) / 10

    prompt = tokenizer("Paris is the capital of", return_tensors="pt").input_ids
    with torch.no_grad():
        cached = result.model.generate(prompt, max_new_tokens=8, do_sample=False, use_cache=True)
        uncached = result.model.generate(prompt, max_new_tokens=8, do_sample=False, use_cache=False)
    assert torch.equal(cached, uncached)

    # transformers classes load without trusted_modules.
    pruner.save_pruned(tmp_path, result)
    loaded = DepthLayerPruner.load_pruned(tmp_path, device="cpu")
    assert _perplexity(loaded.model, batch) == pytest.approx(pruned, rel=1e-4)


def test_taylor_group_pruning_keeps_quality_and_matches_masking(checkpoint, tmp_path):
    from carve_lm.llm.pruners import EstimatorSpec, WidthGroupConfig, WidthGroupPruner

    model, _, batch = checkpoint
    base = _perplexity(model, batch)
    pruner = WidthGroupPruner(
        model,
        WidthGroupConfig(
            pruning_ratio=0.25,
            attention_layers=(),
            estimator=EstimatorSpec("taylor.group", {"variant": "param_first"}),
        ),
    )
    result = pruner.run(batch, _loader(batch))
    pruned = _perplexity(result.model, batch)
    # Measured: base 9.4 -> 15.6 after removing 25% of MLP neurons with no recovery training.
    # (magnitude.group, the config default, scores ~45000 here: worse than random selection.)
    assert pruned < 2 * base

    # Physically removing neurons must equal zeroing their contribution in the original model.
    masked = type(model)(model.config).eval()
    masked.load_state_dict(model.state_dict())
    with torch.no_grad():
        for group_id in result.plan.pruned_group_ids:
            _, layer, neuron = group_id.split(".")
            masked.model.layers[int(layer[5:])].mlp.down_proj.weight[:, int(neuron[6:])] = 0
    assert _perplexity(masked, batch) == pytest.approx(pruned, rel=1e-3)

    pruner.save_pruned(tmp_path, result)
    loaded = WidthGroupPruner.load_pruned(tmp_path, device="cpu")
    assert _perplexity(loaded.model, batch) == pytest.approx(pruned, rel=1e-4)


def test_channel_pruning_with_activation_scores(checkpoint, tmp_path):
    from carve_lm.llm.estimators import ActivationEstimator
    from carve_lm.llm.pruners import WidthChannelConfig, WidthChannelPruner

    model, tokenizer, batch = checkpoint
    base = _perplexity(model, batch)
    loader = DataLoader([{"input_ids": batch["input_ids"][0], "attention_mask": batch["attention_mask"][0]}])
    # One activation-norm tensor per normalisation site; a channel's score is their sum.
    per_site = ActivationEstimator(model, device="cpu").estimate_embedding_channels(loader)
    channel_scores = torch.stack(list(per_site.values())).sum(dim=0).tolist()

    pruner = WidthChannelPruner(model, WidthChannelConfig(pruning_ratio=0.05))
    pruner.discover()
    result = pruner.apply(pruner.select({f"channel.hidden{i}": float(v) for i, v in enumerate(channel_scores)}))
    pruned = _perplexity(result.model, batch)
    # Measured: 9.4 -> 18.4 (magnitude.channel: ~1700, random: ~35). RoPE models stay valid.
    assert pruned < 3 * base

    prompt = tokenizer("Paris is the capital of", return_tensors="pt").input_ids
    with torch.no_grad():
        cached = result.model.generate(prompt, max_new_tokens=8, do_sample=False, use_cache=True)
        uncached = result.model.generate(prompt, max_new_tokens=8, do_sample=False, use_cache=False)
    assert torch.equal(cached, uncached)

    result.model.save_pretrained(tmp_path / "hf")
    reloaded = transformers.AutoModelForCausalLM.from_pretrained(tmp_path / "hf").eval()
    assert _perplexity(reloaded, batch) == pytest.approx(pruned, rel=1e-4)
