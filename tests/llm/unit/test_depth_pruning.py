from __future__ import annotations

from pathlib import Path

import pytest
import torch
from tests.fixtures.synthetic_models import SyntheticCausalLM, SyntheticConfig

from carve_lm.llm.pruners import DepthLayerConfig, DepthLayerPruner


def make_model(num_hidden_layers: int) -> SyntheticCausalLM:
    torch.manual_seed(0)
    return SyntheticCausalLM(SyntheticConfig(num_hidden_layers=num_hidden_layers))


def _layer_fingerprints(model) -> list[torch.Tensor]:
    return [layer.self_attn.q_proj.weight.detach().clone() for layer in model.model.layers]


def test_importance_strategy_keeps_highest_scoring_layers_in_order():
    model = make_model(6)
    original = _layer_fingerprints(model)
    pruner = DepthLayerPruner(model, DepthLayerConfig(target_num_layers=3))

    result = pruner.run(layer_scores=[9.0, 0.1, 5.0, 0.2, 0.3, 7.0])

    assert result.plan.metadata["selected_layer_indices"] == [0, 2, 5]
    assert result.plan.metadata["pruned_layer_indices"] == [1, 3, 4]
    assert result.model.config.num_hidden_layers == 3
    kept = _layer_fingerprints(result.model)
    for kept_weight, original_idx in zip(kept, [0, 2, 5], strict=True):
        torch.testing.assert_close(kept_weight, original[original_idx])


def test_importance_strategy_accepts_mapping_scores():
    model = make_model(4)
    pruner = DepthLayerPruner(model, DepthLayerConfig(target_num_layers=2))
    result = pruner.run(layer_scores={0: 0.0, 1: 3.0, 2: 1.0, 3: 2.0})
    assert result.plan.metadata["selected_layer_indices"] == [1, 3]


def test_importance_strategy_requires_scores():
    pruner = DepthLayerPruner(make_model(3), DepthLayerConfig(target_num_layers=2))
    with pytest.raises(ValueError, match="layer_scores"):
        pruner.run()


def test_importance_strategy_rejects_wrong_score_count():
    pruner = DepthLayerPruner(make_model(3), DepthLayerConfig(target_num_layers=2))
    with pytest.raises(ValueError, match="3 scores"):
        pruner.run(layer_scores=[1.0, 2.0])


def test_prefix_strategy_keeps_first_layers():
    model = make_model(4)
    result = DepthLayerPruner(model, DepthLayerConfig(target_num_layers=2, keep_strategy="prefix")).run()
    assert result.plan.metadata["selected_layer_indices"] == [0, 1]


def test_unknown_keep_strategy_is_rejected():
    with pytest.raises(ValueError, match="keep_strategy"):
        DepthLayerConfig(target_num_layers=2, keep_strategy="suffix")


def test_importance_pruned_model_roundtrips_through_manifest(tmp_path: Path):
    model = make_model(5)
    pruner = DepthLayerPruner(model, DepthLayerConfig(target_num_layers=2))
    result = pruner.run(layer_scores=[0.0, 4.0, 0.0, 0.0, 3.0])
    sample = {"input_ids": torch.tensor([[0, 1, 2]], dtype=torch.long)}
    expected = result.model(**sample)["logits"]

    pruner.save_pruned(tmp_path / "depth", result)
    loaded = DepthLayerPruner.load_pruned(tmp_path / "depth", device="cpu", trusted_modules=("tests",))

    assert loaded.plan.metadata["selected_layer_indices"] == [1, 4]
    torch.testing.assert_close(loaded.model(**sample)["logits"], expected)
