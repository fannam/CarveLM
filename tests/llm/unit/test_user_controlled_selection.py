"""Users decide what is pruned: configurable policies and explicit selection."""

from __future__ import annotations

from collections import Counter

import pytest
import torch
from tests.fixtures.synthetic_models import SyntheticCausalLM, SyntheticConfig
from transformers import LlamaConfig, LlamaForCausalLM

from carve_lm.llm.pruners import (
    ComponentPruner,
    DepthBlockPruner,
    DepthLayerConfig,
    DepthLayerPruner,
    WidthChannelConfig,
    WidthChannelPruner,
    WidthGroupConfig,
    WidthGroupPruner,
)

INPUT = torch.tensor([[1, 2, 3, 4, 5]])


def _llama(num_layers: int = 4) -> LlamaForCausalLM:
    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
    )
    return LlamaForCausalLM(config).eval()


def _skewed_scores(context):
    """MLP neurons in layer 0 look unimportant, so cross-layer ranking concentrates there."""
    return {
        group.group_id: (0.01 if group.layer_idx == 0 else 1.0) * (1 + group.local_idx)
        for group in context.groups
    }


def _pruned_per_layer(plan, family):
    return Counter(
        int(group_id.split(".")[1][len("layer"):]) for group_id in plan.pruned_group_ids if group_id.startswith(family)
    )


# -- policy options --------------------------------------------------------------------------------


def test_layer_scope_prunes_every_layer_equally():
    pruner = WidthGroupPruner(_llama(), WidthGroupConfig(pruning_ratio=0.25, attention_layers=(), scope="layer"))
    context = pruner.discover()
    plan = pruner.select(_skewed_scores(context))
    assert _pruned_per_layer(plan, "mlp") == {0: 12, 1: 12, 2: 12, 3: 12}


def test_family_scope_ranks_across_layers():
    pruner = WidthGroupPruner(_llama(), WidthGroupConfig(pruning_ratio=0.25, attention_layers=()))
    context = pruner.discover()
    plan = pruner.select(_skewed_scores(context))
    assert _pruned_per_layer(plan, "mlp") == {0: 47, 1: 1}  # min_keep_per_layer=1 stops layer 0 at 47


def test_per_family_ratios():
    pruner = WidthGroupPruner(_llama(), WidthGroupConfig(pruning_ratio={"attention": 0.5, "mlp": 0.0}, scope="layer"))
    context = pruner.discover()
    plan = pruner.select({group.group_id: float(group.local_idx) for group in context.groups})
    assert _pruned_per_layer(plan, "attention") == {0: 1, 1: 1, 2: 1, 3: 1}
    assert not _pruned_per_layer(plan, "mlp")


def test_policy_option_validation_and_legacy_manifest_key():
    with pytest.raises(ValueError, match="single pruning_ratio"):
        WidthGroupConfig(pruning_ratio={"mlp": 0.2}, scope="global")
    with pytest.raises(ValueError, match="scope"):
        WidthGroupConfig(pruning_ratio=0.2, scope="per_layer")
    with pytest.raises(ValueError, match="keys"):
        WidthGroupConfig(pruning_ratio={"mlps": 0.2})
    assert WidthGroupConfig.from_dict({"pruning_ratio": 0.2, "global_pruning": True}).scope == "global"
    assert WidthGroupConfig.from_dict({"pruning_ratio": 0.2, "global_pruning": False}).scope == "family"
    config = WidthGroupConfig(pruning_ratio={"attention": 0.1, "mlp": 0.3}, scope="layer")
    assert WidthGroupConfig.from_dict(config.to_dict()) == config


# -- explicit selection ----------------------------------------------------------------------------


def test_width_group_explicit_prune_removes_exactly_those_units_and_reloads(tmp_path):
    model = _llama()
    pruner = WidthGroupPruner(model, WidthGroupConfig(pruning_ratio=0.0))
    pruner.discover()
    chosen = ["attention.layer1.group0", "mlp.layer2.neuron3", "mlp.layer2.neuron40"]
    plan = pruner.select_groups(prune=chosen)
    assert set(plan.pruned_group_ids) == set(chosen)
    assert plan.metadata["selection"] == "explicit"

    result = pruner.apply(plan)
    layers = result.model.model.layers
    assert layers[1].self_attn.k_proj.out_features == 8
    assert layers[0].self_attn.k_proj.out_features == 16
    assert layers[2].mlp.up_proj.out_features == 46
    torch.testing.assert_close(layers[2].mlp.up_proj.weight[3], model.model.layers[2].mlp.up_proj.weight[4])

    pruner.save_pruned(tmp_path, result)
    loaded = WidthGroupPruner.load_pruned(tmp_path, device="cpu")
    torch.testing.assert_close(loaded.model(INPUT).logits, result.model(INPUT).logits)


def test_explicit_keep_is_the_complement_of_prune():
    pruner = WidthGroupPruner(_llama(), WidthGroupConfig(pruning_ratio=0.0))
    context = pruner.discover()
    pruned = {"mlp.layer0.neuron0", "attention.layer3.group1"}
    keep = [group.group_id for group in context.groups if group.group_id not in pruned]
    assert set(pruner.select_groups(keep=keep).pruned_group_ids) == pruned


def test_explicit_selection_is_validated():
    pruner = WidthGroupPruner(_llama(), WidthGroupConfig(pruning_ratio=0.0))
    pruner.discover()
    with pytest.raises(ValueError, match="exactly one"):
        pruner.select_groups()
    with pytest.raises(ValueError, match="exactly one"):
        pruner.select_groups(keep=[], prune=[])
    with pytest.raises(ValueError, match="Unknown group ids: mlp.layer9.neuron0"):
        pruner.select_groups(prune=["mlp.layer9.neuron0"])
    with pytest.raises(ValueError, match="at least one attention group"):
        pruner.select_groups(prune=["attention.layer0.group0", "attention.layer0.group1"])


def test_width_channel_explicit_selection():
    # Synthetic model: width.channel does not yet handle rotary embeddings (HF Llama/Qwen).
    pruner = WidthChannelPruner(SyntheticCausalLM(SyntheticConfig()), WidthChannelConfig(pruning_ratio=0.0))
    context = pruner.discover()
    keep = [group.group_id for group in context.groups[::2]]
    result = pruner.apply(pruner.select_groups(keep=keep))
    assert result.plan.metadata["selected_channel_indices"] == [group.local_idx for group in context.groups[::2]]
    assert result.model.config.hidden_size == sum(group.width for group in context.groups[::2])
    assert result.model(input_ids=torch.tensor([[0, 1, 2]]))["logits"].shape[:2] == (1, 3)


def test_depth_layer_explicit_keep_any_layers_and_reload(tmp_path):
    model = _llama(num_layers=6)
    pruner = DepthLayerPruner(model, DepthLayerConfig(target_num_layers=1))
    plan = pruner.select_groups(keep=[0, 3, "layer.5"])
    assert plan.metadata["selected_layer_indices"] == [0, 3, 5]
    result = pruner.apply(plan)
    kept = result.model.model.layers[1].mlp.up_proj.weight
    torch.testing.assert_close(kept, model.model.layers[3].mlp.up_proj.weight)
    assert [layer.self_attn.layer_idx for layer in result.model.model.layers] == [0, 1, 2]

    pruner.save_pruned(tmp_path, result)
    loaded = DepthLayerPruner.load_pruned(tmp_path, device="cpu")
    torch.testing.assert_close(loaded.model(INPUT).logits, result.model(INPUT).logits)


def test_depth_block_pruner_removes_exactly_given_layers():
    model = _llama(num_layers=6)
    pruned = DepthBlockPruner(model, device="cpu").prune_layers([1, 4])
    assert pruned.config.num_hidden_layers == 4
    torch.testing.assert_close(pruned.model.layers[2].mlp.up_proj.weight, model.model.layers[3].mlp.up_proj.weight)
    with torch.no_grad():
        cached = pruned.generate(INPUT, max_new_tokens=3, do_sample=False, use_cache=True)
        uncached = pruned.generate(INPUT, max_new_tokens=3, do_sample=False, use_cache=False)
    assert torch.equal(cached, uncached)
    with pytest.raises(ValueError):
        DepthBlockPruner(model, device="cpu").prune_layers(range(6))


def test_component_pruner_removes_exactly_given_sublayers():
    model = _llama()
    pruned = ComponentPruner(model, device="cpu").prune_layers(attention=[1], mlp=[0, 3])
    assert pruned.config.attention_layer_to_prune == [1]
    assert pruned.config.mlp_layer_to_prune == [0, 3]
    assert isinstance(pruned.model.layers[2].mlp, type(model.model.layers[2].mlp))
    assert not isinstance(pruned.model.layers[0].mlp, type(model.model.layers[0].mlp))
    assert pruned(INPUT).logits.shape == (1, 5, 64)
