"""Estimators must read dimensions from the (possibly pruned) modules, not stale config values."""

from __future__ import annotations

import pytest
import torch
from torch.utils.data import DataLoader
from transformers import LlamaConfig, LlamaForCausalLM

from carve_lm.llm.estimators import ActivationEstimator, MagnitudeEstimator
from carve_lm.llm.pruners import WidthPruner


def _tiny_llama():
    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=32,
    )
    return LlamaForCausalLM(config).eval()


@pytest.fixture
def group_pruned_llama():
    model = _tiny_llama()
    scores = MagnitudeEstimator(model, device="cpu").estimate_attention_groups(agg="l1")
    pruned = WidthPruner(model, device="cpu").prune_attention_group(group_importance=scores, target_group=1)
    # A stale config is what external tooling / partial saves often leave behind.
    pruned.config.num_attention_heads = 4
    pruned.config.num_key_value_heads = 2
    return pruned


def test_magnitude_estimator_uses_module_dimensions_after_group_pruning(group_pruned_llama):
    estimator = MagnitudeEstimator(group_pruned_llama, device="cpu")
    heads = estimator.estimate_attention_heads(agg="l1")
    groups = estimator.estimate_attention_groups(agg="l1")
    assert all(scores.numel() == 2 for scores in heads.values())
    assert all(scores.numel() == 1 for scores in groups.values())


def test_activation_estimator_uses_module_dimensions_after_group_pruning(group_pruned_llama):
    loader = DataLoader([{"input_ids": torch.tensor([1, 2, 3, 4])}], batch_size=1)
    estimator = ActivationEstimator(group_pruned_llama, device="cpu")
    heads = estimator.estimate_attention_heads(loader, agg="l2")
    assert all(scores.numel() == 2 for scores in heads.values())


def test_estimators_follow_non_uniform_layers_after_global_group_pruning():
    from carve_lm.llm.pruners import EstimatorSpec, WidthGroupConfig, WidthGroupPruner

    model = _tiny_llama()
    pruner = WidthGroupPruner(
        model,
        WidthGroupConfig(
            pruning_ratio=0.25,
            mlp_layers=(),
            global_pruning=True,
            estimator=EstimatorSpec("magnitude.group", {"norm": "l1"}),
        ),
    )
    context = pruner.discover()
    scores = {group.group_id: 1.0 for group in context.groups}
    scores["attention.layer0.group0"] = 0.0
    pruned = pruner.apply(pruner.select(scores)).model

    layers = pruned.model.layers
    assert layers[0].self_attn.k_proj.out_features != layers[1].self_attn.k_proj.out_features

    groups = MagnitudeEstimator(pruned, device="cpu").estimate_attention_groups(agg="l1")
    assert [scores.numel() for scores in groups.values()] == [1, 2]

    loader = DataLoader([{"input_ids": torch.tensor([1, 2, 3, 4])}], batch_size=1)
    heads = ActivationEstimator(pruned, device="cpu").estimate_attention_heads(loader, agg="l2")
    assert [scores.numel() for scores in heads.values()] == [2, 4]
