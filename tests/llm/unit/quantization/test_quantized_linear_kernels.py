from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from carve_lm._quantization.config import QuantConfig, QuantGranularity
from carve_lm._quantization.modules import QuantizedLinear, set_dequantized_cache

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _w8a8(linear: nn.Linear, **overrides) -> QuantizedLinear:
    config = QuantConfig(bits=8, act_bits=8, granularity=QuantGranularity.PER_CHANNEL, **overrides)
    return QuantizedLinear.from_float(linear, config)


def _simulated_reference(layer: QuantizedLinear, x: torch.Tensor) -> torch.Tensor:
    cpu = QuantizedLinear.from_float(nn.Linear(layer.in_features, layer.out_features), QuantConfig(
        bits=layer.bits, act_bits=layer.act_bits, granularity=layer.granularity,
    ))
    cpu.load_state_dict({k: v.cpu() for k, v in layer.state_dict().items()})
    assert cpu.kernel == "simulated"
    return cpu(x.cpu().float())


def test_cpu_layers_report_simulated_kernel():
    layer = _w8a8(nn.Linear(64, 32))
    assert layer.supports_int8_mm
    assert layer.kernel == "simulated"
    assert "kernel=simulated" in repr(layer)


@pytest.mark.parametrize(
    "overrides, in_features",
    [
        ({"granularity": QuantGranularity.PER_GROUP, "group_size": 32}, 64),
        ({"act_bits": None}, 64),
        ({"bits": 4}, 64),
        ({}, 60),
    ],
)
def test_formats_without_integer_kernel(overrides, in_features):
    config = dict(bits=8, act_bits=8, granularity=QuantGranularity.PER_CHANNEL)
    config.update(overrides)
    layer = QuantizedLinear.from_float(nn.Linear(in_features, 32), QuantConfig(**config))
    assert not layer.supports_int8_mm


@requires_cuda
@pytest.mark.parametrize("rows", [1, 5, 17, 64])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_int8_mm_matches_simulated_path(rows, dtype):
    torch.manual_seed(0)
    linear = nn.Linear(256, 128, bias=True)
    layer = _w8a8(linear).to("cuda", dtype)
    assert layer.kernel == "int8_mm"

    x = torch.randn(2, rows, 256, device="cuda", dtype=dtype)
    actual = layer(x)
    assert actual.shape == (2, rows, 128)
    assert actual.dtype == dtype
    expected = _simulated_reference(layer, x)
    torch.testing.assert_close(actual.float().cpu(), expected, rtol=2e-2, atol=2e-2)


@requires_cuda
def test_int8_mm_honours_input_scale():
    torch.manual_seed(0)
    linear = nn.Linear(64, 64)
    scale = torch.rand(64) + 0.5
    scaled = nn.Linear(64, 64)
    scaled.load_state_dict({"weight": linear.weight * scale, "bias": linear.bias})
    layer = QuantizedLinear.from_float(
        scaled, QuantConfig(bits=8, act_bits=8, granularity=QuantGranularity.PER_CHANNEL), input_scale=scale
    ).cuda()
    x = torch.randn(32, 64, device="cuda")
    torch.testing.assert_close(layer(x).cpu(), linear(x.cpu()), rtol=0.05, atol=0.05)


def test_dequantized_cache_is_reused_and_invalidated():
    torch.manual_seed(0)
    layer = QuantizedLinear.from_float(nn.Linear(16, 8), QuantConfig(bits=4, granularity="per_group", group_size=8))
    x = torch.randn(3, 16)
    baseline = layer(x)
    assert layer._dequantized_cache is None

    assert set_dequantized_cache(nn.Sequential(layer)) == 1
    torch.testing.assert_close(layer(x), baseline)
    cached = layer._dequantized_cache
    assert cached is not None
    layer(x)
    assert layer._dequantized_cache is cached

    other = QuantizedLinear.from_float(nn.Linear(16, 8), QuantConfig(bits=4, granularity="per_group", group_size=8))
    layer.load_state_dict(other.state_dict())
    torch.testing.assert_close(layer(x), other(x))

    set_dequantized_cache(layer, enabled=False)
    assert layer._dequantized_cache is None
