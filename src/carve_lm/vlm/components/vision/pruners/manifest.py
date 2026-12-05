"""Persistence for vision-component pruners: the shared pruning manifest under its own filename."""

from __future__ import annotations

from carve_lm._pruning.manifest import STATE_FILENAME, build_manifest
from carve_lm._pruning.manifest import load_pruned_result as _load_pruned_result
from carve_lm._pruning.manifest import save_pruned_result as _save_pruned_result

MANIFEST_FILENAME = "vlm_vision_pruner_manifest.json"


def save_pruned_result(output_dir, result):
    return _save_pruned_result(output_dir, result, filename=MANIFEST_FILENAME)


def load_pruned_result(pruner_cls, output_dir, device=None, dtype=None, *, trusted_modules=()):
    return _load_pruned_result(
        pruner_cls,
        output_dir,
        device=device,
        dtype=dtype,
        filename=MANIFEST_FILENAME,
        trusted_modules=trusted_modules,
    )


__all__ = ["MANIFEST_FILENAME", "STATE_FILENAME", "build_manifest", "load_pruned_result", "save_pruned_result"]
