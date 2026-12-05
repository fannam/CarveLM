from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import torch.nn as nn

from carve_lm._core.objects import import_trusted_class, object_path
from carve_lm._core.state import load_model_state, save_model_state

from .types import DiscoveryContext, PruningPlan, PruningResult
from .utils import json_dump, json_load

# Decoder pruners save under this name; the VLM-language pruners override it
# through the facade's ``_manifest_filename`` attribute.
MANIFEST_FILENAME = "llm_pruner_manifest.json"
STATE_FILENAME = "model.safetensors"
LEGACY_STATE_FILENAME = "model_state.pt"


def build_manifest(
    *,
    mode: str,
    canonical_pruner: str,
    adapter_name: str,
    config,
    context: DiscoveryContext,
    plan: PruningPlan,
    pruned_model,
) -> dict[str, Any]:
    return {
        "version": 2,
        "pruning_mode": mode,
        "canonical_pruner": canonical_pruner,
        "adapter_name": adapter_name,
        "family_key": context.family_key,
        "model_class_path": context.model_class_path,
        "config_class_path": context.config_class_path,
        "base_config": context.base_config,
        "config_class": object_path(config.__class__),
        "config_payload": config.to_dict(),
        "discovery_context": context.to_dict(),
        "plan": plan.to_dict(),
        "pruning_history": list(getattr(pruned_model.config, "pruning_history", [])),
    }


def save_pruned_result(output_dir, result: PruningResult, *, filename: str = MANIFEST_FILENAME) -> Path:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    save_model_state(result.model, output_path / STATE_FILENAME)
    json_dump(output_path / filename, result.manifest)
    return output_path


def load_pruned_result(
    pruner_cls,
    output_dir,
    device: str | None = None,
    dtype=None,
    *,
    filename: str = MANIFEST_FILENAME,
    trusted_modules=(),
) -> PruningResult:
    """Rebuild a pruned model from ``output_dir``.

    The base architecture is instantiated from the manifest, the saved plan is
    replayed to reproduce the pruned shapes, then the saved weights are loaded.
    Classes named in the manifest are only imported from ``transformers``,
    ``carve_lm`` and ``trusted_modules``.
    """
    output_path = Path(output_dir)
    manifest = json_load(output_path / filename)
    if manifest.get("version", 1) < 2:
        raise ValueError(
            f"{output_path / filename} is a version-1 manifest, which carve-lm 0.2 cannot load. "
            "Load and re-save it with carve-lm 0.1.x first."
        )

    model_cls = import_trusted_class(manifest["model_class_path"], trusted_modules, base=nn.Module)
    config_cls = import_trusted_class(manifest["config_class_path"], trusted_modules)
    pruner_config_cls = import_trusted_class(manifest["config_class"])
    config = _config_from_dict(pruner_config_cls, manifest["config_payload"])
    if dataclasses.is_dataclass(config) and hasattr(config, "clone_model"):
        # The freshly built base model is throwaway: prune it in place instead of copying it.
        config = dataclasses.replace(config, clone_model=False)

    base_config = _config_from_dict(config_cls, manifest["base_config"])
    model = _instantiate_model(model_cls, base_config, device=device, dtype=dtype)

    pruner = pruner_cls(model=model, config=config, device=device or "cpu")
    pruner._last_context = DiscoveryContext.from_dict(manifest["discovery_context"])
    plan = PruningPlan.from_dict(manifest["plan"])
    pruner._last_plan = plan
    result = pruner.apply(plan)
    load_model_state(
        result.model,
        output_path / STATE_FILENAME,
        legacy_path=output_path / LEGACY_STATE_FILENAME,
        device=device or "cpu",
    )
    result.manifest = manifest
    pruner._last_result = result
    return result


def _config_from_dict(config_cls, payload: dict[str, Any]):
    if hasattr(config_cls, "from_dict") and callable(getattr(config_cls, "from_dict")):
        return config_cls.from_dict(payload)
    try:
        return config_cls(**payload)
    except TypeError:
        config = config_cls()
        for key, value in payload.items():
            setattr(config, key, value)
        return config


def _instantiate_model(model_cls, config, device: str | None = None, dtype=None):
    model = model_cls(config)
    if device is not None:
        model = model.to(device)
    if dtype is not None:
        model = model.to(dtype=dtype)
    return model
