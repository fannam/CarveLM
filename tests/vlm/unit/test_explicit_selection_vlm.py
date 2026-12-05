"""Explicit selection on the VLM component pruners gives the same result as the
equivalent policy selection."""

from __future__ import annotations

import torch
from tests.vlm.fixtures.synthetic_vlm import make_synthetic_qwen2_5_vl

from carve_lm.vlm.components.merger.pruners import BridgeChannelConfig, BridgeChannelPruner
from carve_lm.vlm.components.merger.pruners import WidthConfig as MergerWidthConfig
from carve_lm.vlm.components.merger.pruners import WidthPruner as MergerWidthPruner
from carve_lm.vlm.components.vision.pruners import DepthLayerConfig as VisionDepthLayerConfig
from carve_lm.vlm.components.vision.pruners import DepthLayerPruner as VisionDepthLayerPruner
from carve_lm.vlm.components.vision.pruners import WidthChannelConfig as VisionWidthChannelConfig
from carve_lm.vlm.components.vision.pruners import WidthChannelPruner as VisionWidthChannelPruner


def _logits(model):
    return model(
        input_ids=torch.tensor([[1, 2, 3, 4]], dtype=torch.long),
        attention_mask=torch.ones(1, 4, dtype=torch.long),
        pixel_values=torch.arange(32, dtype=torch.float32).reshape(1, 4, 8),
    )["logits"]


def _assert_explicit_matches_policy(pruner_cls, config, model, scores_fn):
    policy = pruner_cls(model, config, device="cpu", model_adapter="qwen2_5_vl")
    context = policy.discover()
    policy_result = policy.apply(policy.select(scores_fn(context)))

    explicit = pruner_cls(model, config, device="cpu", model_adapter="qwen2_5_vl")
    explicit.discover()
    plan = explicit.select_groups(prune=policy_result.plan.pruned_group_ids)
    assert plan.selected_group_ids == policy_result.plan.selected_group_ids
    assert plan.metadata["selection"] == "explicit"
    torch.testing.assert_close(_logits(explicit.apply(plan).model), _logits(policy_result.model))


def test_vision_channel_explicit_selection():
    _assert_explicit_matches_policy(
        VisionWidthChannelPruner,
        VisionWidthChannelConfig(pruning_ratio=0.5),
        make_synthetic_qwen2_5_vl(vision_depth=1),
        lambda context: {group.group_id: float(group.local_idx % 3) for group in context.groups},
    )


def test_merger_width_explicit_selection():
    _assert_explicit_matches_policy(
        MergerWidthPruner,
        MergerWidthConfig(pruning_ratio=0.5),
        make_synthetic_qwen2_5_vl(),
        lambda context: {group.group_id: float(-group.local_idx) for group in context.groups},
    )


def test_bridge_explicit_selection():
    _assert_explicit_matches_policy(
        BridgeChannelPruner,
        BridgeChannelConfig(pruning_ratio=0.5),
        make_synthetic_qwen2_5_vl(num_hidden_layers=1),
        lambda context: {group.group_id: float(group.local_idx in {1, 3, 5, 7}) for group in context.groups},
    )


def test_vision_depth_explicit_keep_by_index():
    model = make_synthetic_qwen2_5_vl(vision_depth=3)
    pruner = VisionDepthLayerPruner(
        model, VisionDepthLayerConfig(target_num_layers=1), device="cpu", model_adapter="qwen2_5_vl"
    )
    plan = pruner.select_groups(keep=[0, 2])
    result = pruner.apply(plan)
    assert len(result.model.model.visual.blocks) == 2
    assert result.model.model.visual.blocks[1] is not model.model.visual.blocks[2]
    torch.testing.assert_close(
        result.model.model.visual.blocks[1].attn.qkv.weight, model.model.visual.blocks[2].attn.qkv.weight
    )
    assert _logits(result.model).shape[0] == 1
