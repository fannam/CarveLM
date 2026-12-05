from __future__ import annotations

import pytest
import torch
import torch.nn as nn
from tests.fixtures.synthetic_models import SyntheticCausalLM, SyntheticConfig

from carve_lm._quantization.config import GPTQConfig
from carve_lm._quantization.methods.gptq import GPTQQuantizer
from carve_lm._quantization.modules import QuantizedLinear
from carve_lm._quantization.quantizer import AutoQuantizer


def test_gptq_layer_and_model_quantization():
    torch.manual_seed(42)
    config = SyntheticConfig(
        hidden_size=16,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=24,
        vocab_size=32,
        head_dim=4,
    )
    model = SyntheticCausalLM(config)

    calibration_data = [{"input_ids": torch.randint(0, 32, (2, 8))} for _ in range(4)]

    gptq_config = GPTQConfig(
        bits=4,
        block_size=16,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )

    quantizer = AutoQuantizer(gptq_config)
    quantized_model, result = quantizer.quantize(
        model,
        dataloader=calibration_data,
        num_calibration_batches=4,
    )

    assert result.quantized_layers_count > 0

    input_ids = torch.randint(0, 32, (2, 8))
    outputs = quantized_model(input_ids=input_ids)
    assert outputs["logits"].shape == (2, 8, 32)



def _correlated_inputs(in_features: int, n: int = 512) -> torch.Tensor:
    torch.manual_seed(0)
    basis = torch.randn(in_features, in_features)
    scales = torch.logspace(0, -2, in_features)
    return (torch.randn(n, in_features) * scales) @ basis


def _output_error(layer: nn.Module, reference: nn.Linear, x: torch.Tensor) -> float:
    with torch.no_grad():
        return (layer(x) - reference(x)).pow(2).mean().item()


@pytest.mark.parametrize(
    "overrides",
    [
        {"granularity": "per_channel"},
        {"granularity": "per_group", "group_size": 16},
        {"granularity": "per_tensor"},
        {"granularity": "per_channel", "scheme": "asymmetric"},
        {"granularity": "per_group", "group_size": 16, "scheme": "asymmetric", "pack_weights": False},
        {"granularity": "per_channel", "act_order": True},
    ],
)
def test_gptq_beats_round_to_nearest_on_correlated_inputs(overrides):
    torch.manual_seed(1)
    in_features, out_features = 64, 32
    linear = nn.Linear(in_features, out_features)
    x = _correlated_inputs(in_features)
    cfg = GPTQConfig(bits=4, block_size=16, **overrides)

    gptq_layer = GPTQQuantizer(cfg).quantize_layer(linear, [x], cfg)
    rtn_layer = QuantizedLinear.from_float(linear, cfg)

    assert gptq_layer.granularity.value == cfg.granularity.value
    assert _output_error(gptq_layer, linear, x) < 0.8 * _output_error(rtn_layer, linear, x)


def test_gptq_keeps_its_own_integer_grid():
    """The stored weights must be exactly what GPTQ chose, not a re-quantization of them."""
    torch.manual_seed(2)
    linear = nn.Linear(32, 8, bias=False)
    x = _correlated_inputs(32)
    cfg = GPTQConfig(bits=4, block_size=8, granularity="per_group", group_size=8)
    layer = GPTQQuantizer(cfg).quantize_layer(linear, [x], cfg)

    requantized = QuantizedLinear.from_float(layer.to_float(), cfg)
    torch.testing.assert_close(requantized.dequantize_weight(), layer.dequantize_weight())


def test_gptq_handles_dead_input_columns():
    linear = nn.Linear(16, 4)
    x = _correlated_inputs(16)
    x[:, 3] = 0.0
    cfg = GPTQConfig(bits=4, block_size=8)
    layer = GPTQQuantizer(cfg).quantize_layer(linear, [x], cfg)
    assert torch.isfinite(layer.dequantize_weight()).all()


def test_gptq_requires_calibration_inputs():
    cfg = GPTQConfig(bits=4)
    with pytest.raises(ValueError, match="calibration"):
        GPTQQuantizer(cfg).quantize_layer(nn.Linear(8, 4), [], cfg)


def test_gptq_rejects_act_order_with_groups():
    cfg = GPTQConfig(bits=4, granularity="per_group", group_size=8, act_order=True)
    with pytest.raises(ValueError, match="act_order"):
        GPTQQuantizer(cfg).quantize_layer(nn.Linear(16, 4), [torch.randn(4, 16)], cfg)
