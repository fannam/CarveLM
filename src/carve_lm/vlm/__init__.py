from __future__ import annotations

from importlib import import_module

__all__ = [
    "auto_model",
    "components",
    "distillation",
    "evaluation",
    "finetuning",
    "quantization",
]


def __getattr__(name: str):
    if name in __all__:
        return import_module(f".{name}", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
