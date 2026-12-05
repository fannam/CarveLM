from __future__ import annotations

from transformers import Qwen2_5_VLForConditionalGeneration

from ..base import BaseVisionAdapter


class Qwen2_5_VLVisionAdapter(BaseVisionAdapter):
    def __init__(self):
        super().__init__(name="qwen2_5_vl", model_cls=Qwen2_5_VLForConditionalGeneration)
