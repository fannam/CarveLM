"""Dotted ``module:qualname`` references used in saved manifests."""

from __future__ import annotations

import importlib
from typing import Any


def object_path(obj: Any) -> str:
    return f"{obj.__module__}:{obj.__qualname__}"


def import_object(path: str) -> Any:
    module_name, _, qualname = path.partition(":")
    target = importlib.import_module(module_name)
    for part in qualname.split("."):
        target = getattr(target, part)
    return target
