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


# Manifests name the classes to rebuild a saved model with. Importing an
# arbitrary ``module:attr`` from a file is code execution, so loaders only
# accept these packages plus any the caller explicitly trusts.
TRUSTED_MODULE_PREFIXES = ("transformers", "carve_lm")


def import_trusted_class(path: str, trusted_modules=(), *, base: type | None = None) -> type:
    """Import the class at ``module:qualname`` if its module is trusted.

    ``trusted_modules`` extends :data:`TRUSTED_MODULE_PREFIXES` (e.g. the
    package that defines your custom model). ``base`` additionally requires the
    class to subclass it.
    """
    module_name = path.partition(":")[0]
    allowed = TRUSTED_MODULE_PREFIXES + tuple(trusted_modules)
    if not any(module_name == prefix or module_name.startswith(prefix + ".") for prefix in allowed):
        raise ValueError(
            f"Refusing to import {path!r} from a saved manifest: module {module_name!r} is not trusted. "
            f"Pass trusted_modules=({module_name.split('.')[0]!r},) if you trust this artifact."
        )
    obj = import_object(path)
    if not isinstance(obj, type):
        raise TypeError(f"{path!r} must name a class, got {type(obj).__name__}.")
    if base is not None and not issubclass(obj, base):
        raise TypeError(f"{path!r} must be a subclass of {base.__name__}.")
    return obj
