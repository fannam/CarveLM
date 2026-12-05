"""Model weight files for saved pruning / quantization artifacts.

Weights are written as safetensors (no pickle). Artifacts from carve-lm 0.1
used ``torch.save``; those are still readable, with ``weights_only=True``.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
from safetensors.torch import load_model, save_model


def save_model_state(model: nn.Module, path: str | Path) -> Path:
    """Write ``model``'s state dict to ``path`` (safetensors; tied weights are stored once)."""
    path = Path(path)
    save_model(model, str(path))
    return path


def load_model_state(model: nn.Module, path: str | Path, *, legacy_path: str | Path | None = None, device="cpu"):
    """Load weights saved by :func:`save_model_state` (or a legacy ``torch.save`` file) into ``model``."""
    path = Path(path)
    if path.exists():
        load_model(model, str(path), strict=True, device=str(device))
        return model
    if legacy_path is not None and Path(legacy_path).exists():
        state = torch.load(legacy_path, map_location=device, weights_only=True)
        model.load_state_dict(state)
        return model
    raise FileNotFoundError(f"No weights found at {path}" + (f" or {legacy_path}" if legacy_path else ""))
