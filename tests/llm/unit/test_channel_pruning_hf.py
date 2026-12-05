"""width.channel on real Hugging Face decoders (all use rotary position embeddings)."""

from __future__ import annotations

import pytest
import torch
import transformers

from carve_lm.llm.pruners import WidthChannelConfig, WidthChannelPruner

INPUT = torch.tensor([[1, 2, 3, 4, 5, 6]])
COMMON = dict(
    vocab_size=64,
    hidden_size=32,
    intermediate_size=48,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
)
FAMILIES = {
    "llama": (transformers.LlamaConfig, transformers.LlamaForCausalLM, {}),
    "mistral": (transformers.MistralConfig, transformers.MistralForCausalLM, {}),
    "qwen2": (transformers.Qwen2Config, transformers.Qwen2ForCausalLM, {}),
    # Qwen3: head_dim is independent of hidden_size, and q_norm/k_norm act on head_dim.
    "qwen3": (transformers.Qwen3Config, transformers.Qwen3ForCausalLM, {"head_dim": 16}),
}


def _model(family: str):
    config_cls, model_cls, extra = FAMILIES[family]
    torch.manual_seed(0)
    return model_cls(config_cls(**COMMON, **extra)).eval()


@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_channel_pruning_keeps_rope_models_working(family, tmp_path):
    model = _model(family)
    head_dim = model.model.layers[0].self_attn.head_dim
    pruner = WidthChannelPruner(model, WidthChannelConfig(pruning_ratio=0.5))
    context = pruner.discover()
    result = pruner.apply(pruner.select({group.group_id: float(group.local_idx % 5) for group in context.groups}))
    pruned = result.model

    assert pruned.config.hidden_size == 16
    attention = pruned.model.layers[0].self_attn
    assert attention.head_dim == head_dim
    assert attention.q_proj.weight.shape == (4 * head_dim, 16)
    assert attention.o_proj.weight.shape == (16, 4 * head_dim)

    logits = pruned(INPUT).logits
    assert torch.isfinite(logits).all()
    with torch.no_grad():
        cached = pruned.generate(INPUT, max_new_tokens=4, do_sample=False, use_cache=True)
        uncached = pruned.generate(INPUT, max_new_tokens=4, do_sample=False, use_cache=False)
    assert torch.equal(cached, uncached)

    pruned.save_pretrained(tmp_path / "hf")
    reloaded = type(pruned).from_pretrained(tmp_path / "hf").eval()
    torch.testing.assert_close(reloaded(INPUT).logits, logits)

    pruner.save_pruned(tmp_path / "carve", result)
    replayed = WidthChannelPruner.load_pruned(tmp_path / "carve", device="cpu")
    torch.testing.assert_close(replayed.model(INPUT).logits, logits)


def test_channel_pruning_removes_only_residual_channels():
    model = _model("llama")
    pruner = WidthChannelPruner(model, WidthChannelConfig(pruning_ratio=0.0))
    pruner.discover()
    keep = [f"channel.hidden{idx}" for idx in (0, 5, 6, 31)]
    pruned = pruner.apply(pruner.select_groups(keep=keep)).model
    torch.testing.assert_close(
        pruned.model.embed_tokens.weight, model.model.embed_tokens.weight[:, [0, 5, 6, 31]]
    )
    torch.testing.assert_close(
        pruned.model.layers[1].self_attn.q_proj.weight, model.model.layers[1].self_attn.q_proj.weight[:, [0, 5, 6, 31]]
    )
    torch.testing.assert_close(
        pruned.model.layers[1].mlp.down_proj.weight, model.model.layers[1].mlp.down_proj.weight[[0, 5, 6, 31]]
    )
    torch.testing.assert_close(pruned.model.rotary_emb.inv_freq, model.model.rotary_emb.inv_freq)
