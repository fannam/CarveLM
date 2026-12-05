"""Tiny randomly initialised *real* Hugging Face Qwen VL models (no download)."""

from __future__ import annotations

import torch
import transformers

IMAGE_TOKEN = 150
GRID = torch.tensor([[1, 2, 2]])
INPUT_IDS = torch.tensor([[1, 152, IMAGE_TOKEN, IMAGE_TOKEN, IMAGE_TOKEN, IMAGE_TOKEN, 3, 4]])
_TEXT = dict(vocab_size=200, hidden_size=32, intermediate_size=48, num_hidden_layers=2, num_attention_heads=4,
             num_key_value_heads=2)
_VISION = dict(depth=2, hidden_size=32, intermediate_size=48, num_heads=4, out_hidden_size=32, patch_size=2,
               temporal_patch_size=1, spatial_merge_size=1, in_channels=3)


def tiny_qwen2_5_vl():
    torch.manual_seed(0)
    config = transformers.Qwen2_5_VLConfig(
        text_config={**_TEXT, "rope_scaling": {"type": "mrope", "mrope_section": [2, 1, 1]}},
        vision_config={**_VISION, "window_size": 4, "fullatt_block_indexes": [1]},
        image_token_id=IMAGE_TOKEN, video_token_id=151, vision_start_token_id=152,
    )
    return transformers.Qwen2_5_VLForConditionalGeneration(config).eval()


def tiny_qwen3_vl():
    torch.manual_seed(0)
    config = transformers.Qwen3VLConfig(
        text_config={**_TEXT, "head_dim": 8,
                     "rope_scaling": {"rope_type": "default", "mrope_section": [2, 1, 1], "mrope_interleaved": True}},
        vision_config={**_VISION, "num_position_embeddings": 16, "deepstack_visual_indexes": [0]},
        image_token_id=IMAGE_TOKEN, video_token_id=151, vision_start_token_id=152,
    )
    return transformers.Qwen3VLForConditionalGeneration(config).eval()


def image_logits(model) -> torch.Tensor:
    pixel_values = torch.randn(4, 3 * 2 * 2, generator=torch.Generator().manual_seed(1))
    kwargs = {}
    if "qwen3" in type(model).__name__.lower():
        kwargs["mm_token_type_ids"] = (INPUT_IDS == IMAGE_TOKEN).long()
    with torch.no_grad():
        return model(input_ids=INPUT_IDS, pixel_values=pixel_values, image_grid_thw=GRID, **kwargs).logits
