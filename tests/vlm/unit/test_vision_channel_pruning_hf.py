"""Vision hidden-channel pruning on real Qwen VL towers (2D rotary position embeddings)."""

from __future__ import annotations

import pytest
import torch
from tests.vlm.fixtures.hf_tiny_vlm import GRID, image_logits, tiny_qwen2_5_vl, tiny_qwen3_vl

from carve_lm.vlm.components.vision.pruners import WidthChannelConfig, WidthChannelPruner, WidthPruner

FAMILIES = {"qwen2_5_vl": tiny_qwen2_5_vl, "qwen3_vl": tiny_qwen3_vl}


def _rotary_angles(model) -> torch.Tensor:
    """Per-token rotary angle of every channel in a vision head (what cos/sin are taken of)."""
    half = model.model.visual.rot_pos_emb(GRID)
    return torch.cat([half, half], dim=-1)


@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_vision_channel_pruning_keeps_rotary_angles_and_runs(family, tmp_path):
    model = FAMILIES[family]()
    pruner = WidthChannelPruner(model, WidthChannelConfig(pruning_ratio=0.5), device="cpu", model_adapter=family)
    context = pruner.discover()
    result = pruner.apply(pruner.select({group.group_id: float(group.local_idx % 3) for group in context.groups}))
    pruned = result.model

    assert pruned.config.vision_config.hidden_size == 16
    kept = result.plan.metadata["selected_channel_indices"]
    assert len(kept) == 4
    # Every kept channel rotates by exactly the angle it had in the original model.
    torch.testing.assert_close(_rotary_angles(pruned), _rotary_angles(model)[:, kept])

    logits = image_logits(pruned)
    assert torch.isfinite(logits).all()

    # Width-pruned VLMs reload through the manifest, which replays the rotary change.
    replayed = WidthChannelPruner.load_pruned(pruner.save_pruned(tmp_path / "carve", result), device="cpu")
    torch.testing.assert_close(image_logits(replayed.model), logits)
    torch.testing.assert_close(_rotary_angles(replayed.model), _rotary_angles(pruned))


def test_explicit_channels_must_keep_whole_rotary_groups():
    model = tiny_qwen2_5_vl()
    pruner = WidthPruner(model, device="cpu", model_adapter="qwen2_5_vl")
    with pytest.raises(ValueError, match="rotary"):
        pruner.prune_hidden_channels(keep_channel_indices=[0, 1, 2, 3])
    pruned = pruner.prune_hidden_channels(keep_channel_indices=[0, 2, 4, 6])  # frequency 0 of head_dim 8
    assert torch.isfinite(image_logits(pruned)).all()
