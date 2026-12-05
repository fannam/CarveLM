from __future__ import annotations

from importlib import import_module

__all__ = [
    "adapters",
    "auto_model",
    "core",
    "distillation",
    "estimators",
    "evaluation",
    "finetuning",
    "pruners",
    "quantization",
]


def __getattr__(name: str):
    if name in __all__:
        return import_module(f".{name}", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
