from __future__ import annotations

import tempfile

import torch
from tests.fixtures.synthetic_models import SyntheticCausalLM, SyntheticConfig

from carve_lm._quantization.config import WeightQuantConfig
from carve_lm._quantization.manifest import load_quantized, save_quantized
from carve_lm.llm.quantization import quantize_llm


def test_quantization_save_and_load_roundtrip():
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
    cfg = WeightQuantConfig(bits=8, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
    quantized_model, result = quantize_llm(model, config=cfg)

    input_ids = torch.randint(0, 32, (2, 8))
    orig_quant_logits = quantized_model(input_ids=input_ids)["logits"]

    with tempfile.TemporaryDirectory() as tmp_dir:
        save_quantized(quantized_model, tmp_dir, config=cfg, result=result)

        # Instantiate fresh unquantized model and reload
        fresh_model = SyntheticCausalLM(config)
        reloaded_model = load_quantized(tmp_dir, base_model=fresh_model, device="cpu")

        reloaded_logits = reloaded_model(input_ids=input_ids)["logits"]
        assert torch.allclose(orig_quant_logits, reloaded_logits, atol=1e-5)


def _bf16_quantized_model():
    torch.manual_seed(0)
    config = SyntheticConfig(hidden_size=16, num_attention_heads=4, num_key_value_heads=2, head_dim=4,
                             intermediate_size=24, vocab_size=32)
    model = SyntheticCausalLM(config).to(torch.bfloat16)
    cfg = WeightQuantConfig(bits=8, target_modules=["q_proj", "o_proj"])
    quantized_model, result = quantize_llm(model, config=cfg)
    return config, cfg, quantized_model, result


def test_load_quantized_preserves_bf16_dtype(tmp_path):
    config, cfg, quantized_model, result = _bf16_quantized_model()
    save_quantized(quantized_model, tmp_path, config=cfg, result=result)

    fresh = SyntheticCausalLM(config).to(torch.bfloat16)
    reloaded = load_quantized(tmp_path, base_model=fresh, device="cpu")

    q_proj = reloaded.model.layers[0].self_attn.q_proj
    assert q_proj.scales.dtype == torch.bfloat16
    input_ids = torch.randint(0, 32, (1, 5))
    torch.testing.assert_close(reloaded(input_ids=input_ids)["logits"], quantized_model(input_ids=input_ids)["logits"])


def test_load_quantized_legacy_manifest_falls_back_to_base_model_dtype(tmp_path):
    import json

    config, cfg, quantized_model, result = _bf16_quantized_model()
    save_quantized(quantized_model, tmp_path, config=cfg, result=result)
    manifest_path = tmp_path / "quantization_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    for meta in manifest["quantized_modules"].values():
        meta.pop("dtype")
    manifest_path.write_text(json.dumps(manifest))

    fresh = SyntheticCausalLM(config).to(torch.bfloat16)
    reloaded = load_quantized(tmp_path, base_model=fresh, device="cpu")
    assert reloaded.model.layers[0].self_attn.q_proj.scales.dtype == torch.bfloat16


def test_quantized_weights_are_safetensors_and_legacy_pt_loads(tmp_path):
    from carve_lm._quantization.manifest import (
        LEGACY_QUANTIZATION_WEIGHTS_NAME,
        QUANTIZATION_WEIGHTS_NAME,
    )

    config, cfg, quantized_model, result = _bf16_quantized_model()
    save_quantized(quantized_model, tmp_path, config=cfg, result=result)
    assert (tmp_path / QUANTIZATION_WEIGHTS_NAME).exists()

    (tmp_path / QUANTIZATION_WEIGHTS_NAME).unlink()
    torch.save(quantized_model.state_dict(), tmp_path / LEGACY_QUANTIZATION_WEIGHTS_NAME)
    reloaded = load_quantized(
        tmp_path, base_model=SyntheticCausalLM(config).to(torch.bfloat16), device="cpu"
    )
    for (name, expected), (_, actual) in zip(
        quantized_model.state_dict().items(), reloaded.state_dict().items(), strict=True
    ):
        torch.testing.assert_close(actual, expected, msg=name)
