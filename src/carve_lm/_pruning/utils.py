from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from .types import SliceSpec


def clone_or_share(model, clone_model: bool):
    if clone_model:
        return copy.deepcopy(model)
    return model


def get_module_by_path(root, path: str):
    current = root
    if not path:
        return current
    for part in path.split("."):
        if part.isdigit():
            current = current[int(part)]
            continue
        current = getattr(current, part)
    return current


def set_module_by_path(root, path: str, module) -> None:
    if not path:
        raise ValueError("Cannot replace the root module in-place.")
    parts = path.split(".")
    parent = get_module_by_path(root, ".".join(parts[:-1])) if len(parts) > 1 else root
    leaf = parts[-1]
    if leaf.isdigit():
        parent[int(leaf)] = module
    else:
        setattr(parent, leaf, module)


def _decoder_configs(config) -> list:
    configs = [config]
    text_config = getattr(config, "text_config", None)
    if text_config is not None and text_config is not config:
        configs.append(text_config)
    return configs


def reindex_kept_layers(model, layers, kept_original_indices) -> None:
    """Fix per-layer metadata after removing decoder layers.

    ``layers`` is the new (already shortened) layer stack and
    ``kept_original_indices`` gives, for each entry, the index it had before
    pruning. This:

    * renumbers every integer ``layer_idx`` attribute inside each kept layer
      (attention modules use it to address their KV-cache slot), and
    * remaps per-layer config lists (``layer_types``) and ``max_window_layers``
      on the model config and, for multimodal models, its ``text_config``.

    Without this, generation with a KV cache indexes past the end of the
    cache and HuggingFace refuses to save/reload configs whose
    ``layer_types`` length differs from ``num_hidden_layers``.
    """
    kept = [int(idx) for idx in kept_original_indices]
    if len(kept) != len(layers):
        raise ValueError("Got {} kept indices for {} layers.".format(len(kept), len(layers)))

    for new_idx, layer in enumerate(layers):
        for module in layer.modules():
            if isinstance(getattr(module, "layer_idx", None), int):
                module.layer_idx = new_idx

    config = getattr(model, "config", None)
    if config is None:
        return
    for cfg in _decoder_configs(config):
        layer_types = getattr(cfg, "layer_types", None)
        if isinstance(layer_types, (list, tuple)) and len(layer_types) > max(kept, default=-1):
            cfg.layer_types = [layer_types[idx] for idx in kept]
        max_window_layers = getattr(cfg, "max_window_layers", None)
        if isinstance(max_window_layers, int):
            cfg.max_window_layers = sum(1 for idx in kept if idx < max_window_layers)


def resolve_slice_tensor(model, slice_spec: SliceSpec) -> torch.Tensor:
    module = get_module_by_path(model, slice_spec.module_path)
    tensor = getattr(module, slice_spec.param_name)
    index = torch.tensor(slice_spec.indices, device=tensor.device, dtype=torch.long)
    return torch.index_select(tensor, dim=slice_spec.axis, index=index)


def copy_tensor_slice(tensor: torch.Tensor, axis: int, indices: list[int]) -> torch.Tensor:
    index = torch.tensor(indices, device=tensor.device, dtype=torch.long)
    return torch.index_select(tensor, dim=axis, index=index).clone()


def move_batch_to_device(batch: dict[str, Any], device: str) -> dict[str, Any]:
    return {
        key: value.to(device) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


def prepare_causal_lm_batch(batch: dict[str, Any], device: str) -> dict[str, Any]:
    moved = move_batch_to_device(batch, device)
    if "input_ids" not in moved:
        raise ValueError("Batch must contain input_ids for causal language modeling.")

    labels = moved.get("labels")
    if labels is None:
        labels = moved["input_ids"].clone()
    else:
        labels = labels.clone()

    attention_mask = moved.get("attention_mask")
    if attention_mask is not None:
        labels = labels.masked_fill(attention_mask == 0, -100)
    moved["labels"] = labels
    return moved


def compute_causal_lm_loss(outputs, batch: dict[str, Any]) -> torch.Tensor:
    if isinstance(outputs, dict):
        if "loss" in outputs and outputs["loss"] is not None:
            return outputs["loss"]
        logits = outputs["logits"]
    else:
        if getattr(outputs, "loss", None) is not None:
            return outputs.loss
        logits = outputs.logits

    labels = batch["labels"]
    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()
    return F.cross_entropy(
        shift_logits.reshape(-1, shift_logits.size(-1)),
        shift_labels.reshape(-1),
    )


def json_dump(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def json_load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))
