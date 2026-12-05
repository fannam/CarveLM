from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


def _validate_ratio(name: str, value: float) -> None:
    if not 0.0 <= value < 1.0:
        raise ValueError(f"{name} must be in [0.0, 1.0).")


def _normalize_layers(value):
    if value is None:
        return None
    return tuple(sorted({int(layer_idx) for layer_idx in value}))


@dataclass(frozen=True)
class EstimatorSpec:
    name: str
    kwargs: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("name must be a non-empty estimator registry key.")
        object.__setattr__(self, "kwargs", dict(self.kwargs))

    def to_dict(self) -> dict:
        return {"name": self.name, "kwargs": dict(self.kwargs)}

    @classmethod
    def from_dict(cls, payload: dict) -> EstimatorSpec:
        return cls(
            name=payload["name"],
            kwargs=dict(payload.get("kwargs", {})),
        )


WIDTH_GROUP_SCOPES = ("family", "global", "layer")
WIDTH_GROUP_FAMILIES = ("attention", "mlp")


@dataclass(frozen=True)
class WidthGroupConfig:
    """Policy for ``width.group`` (attention KV groups and MLP neurons).

    Every choice here is a policy the user picks; the defaults are only defaults.
    To decide unit by unit instead, use ``WidthGroupPruner.select_groups``.

    * ``pruning_ratio``: fraction of units to remove. A float applies to both
      families; ``{"attention": 0.1, "mlp": 0.3}`` sets them separately (a
      missing family is not pruned). A mapping requires ``scope`` other than
      ``"global"``.
    * ``scope``: which units compete for removal. ``"family"`` (default) ranks
      attention groups across all layers, and MLP neurons across all layers;
      ``"global"`` ranks both families in one pool; ``"layer"`` prunes the same
      fraction from every layer.
    * ``attention_layers`` / ``mlp_layers``: restrict pruning to these layers
      (``None`` = all, ``()`` = none).
    * ``min_keep_per_layer``: units each layer keeps per family, in any scope.
    * ``estimator``: how ``estimate()`` scores units; ignored when you pass
      your own scores to ``select``.
    """

    pruning_ratio: float | dict[str, float]
    attention_layers: tuple[int, ...] | None = None
    mlp_layers: tuple[int, ...] | None = None
    scope: str = "family"
    min_keep_per_layer: int = 1
    estimator: EstimatorSpec = field(
        default_factory=lambda: EstimatorSpec("magnitude.group", {"norm": "l1"})
    )
    clone_model: bool = True

    def __post_init__(self) -> None:
        ratio = self.pruning_ratio
        if isinstance(ratio, dict):
            unknown = set(ratio) - set(WIDTH_GROUP_FAMILIES)
            if unknown:
                raise ValueError(f"pruning_ratio keys must be in {WIDTH_GROUP_FAMILIES}, got {sorted(unknown)}.")
            for family, value in ratio.items():
                _validate_ratio(f"pruning_ratio[{family!r}]", float(value))
            object.__setattr__(self, "pruning_ratio", {family: float(value) for family, value in ratio.items()})
        else:
            _validate_ratio("pruning_ratio", ratio)
        if self.scope not in WIDTH_GROUP_SCOPES:
            raise ValueError(f"scope must be one of {WIDTH_GROUP_SCOPES}, got {self.scope!r}.")
        if self.scope == "global" and isinstance(self.pruning_ratio, dict):
            raise ValueError("scope='global' ranks both families together, so it needs a single pruning_ratio.")
        object.__setattr__(self, "attention_layers", _normalize_layers(self.attention_layers))
        object.__setattr__(self, "mlp_layers", _normalize_layers(self.mlp_layers))
        if self.min_keep_per_layer < 0:
            raise ValueError("min_keep_per_layer must be non-negative.")
        estimator = self.estimator
        if isinstance(estimator, dict):
            estimator = EstimatorSpec.from_dict(estimator)
        object.__setattr__(self, "estimator", estimator)

    def ratio_for(self, family: str) -> float:
        if isinstance(self.pruning_ratio, dict):
            return self.pruning_ratio.get(family, 0.0)
        return self.pruning_ratio

    def to_dict(self) -> dict:
        return {
            "pruning_ratio": self.pruning_ratio,
            "attention_layers": self.attention_layers,
            "mlp_layers": self.mlp_layers,
            "scope": self.scope,
            "min_keep_per_layer": self.min_keep_per_layer,
            "estimator": self.estimator.to_dict(),
            "clone_model": self.clone_model,
        }

    @classmethod
    def from_dict(cls, payload: dict) -> WidthGroupConfig:
        payload = dict(payload)
        if "global_pruning" in payload:  # manifests written by carve-lm 0.1
            payload.setdefault("scope", "global" if payload.pop("global_pruning") else "family")
        if "estimator" in payload:
            payload["estimator"] = EstimatorSpec.from_dict(payload["estimator"])
        return cls(**payload)


@dataclass(frozen=True)
class WidthChannelConfig:
    pruning_ratio: float
    round_to: int | None = None
    estimator: EstimatorSpec = field(
        default_factory=lambda: EstimatorSpec("magnitude.channel", {"norm": "l1"})
    )
    clone_model: bool = True

    def __post_init__(self) -> None:
        _validate_ratio("pruning_ratio", self.pruning_ratio)
        if self.round_to is not None and self.round_to <= 0:
            raise ValueError("round_to must be positive when provided.")
        estimator = self.estimator
        if isinstance(estimator, dict):
            estimator = EstimatorSpec.from_dict(estimator)
        object.__setattr__(self, "estimator", estimator)

    def to_dict(self) -> dict:
        return {
            "pruning_ratio": self.pruning_ratio,
            "round_to": self.round_to,
            "estimator": self.estimator.to_dict(),
            "clone_model": self.clone_model,
        }

    @classmethod
    def from_dict(cls, payload: dict) -> WidthChannelConfig:
        payload = dict(payload)
        if "estimator" in payload:
            payload["estimator"] = EstimatorSpec.from_dict(payload["estimator"])
        return cls(**payload)


DEPTH_KEEP_STRATEGIES = frozenset({"importance", "prefix"})


@dataclass(frozen=True)
class DepthLayerConfig:
    """Depth-pruning config: keep ``target_num_layers`` decoder layers.

    ``keep_strategy``:

    * ``"importance"`` (default) keeps the ``target_num_layers`` layers with the
      highest importance scores (higher = more important), preserving their
      original order. Scores must be passed to ``select``/``run``.
    * ``"prefix"`` keeps the first ``target_num_layers`` layers.
    """

    target_num_layers: int
    keep_strategy: str = "importance"
    clone_model: bool = True

    def __post_init__(self) -> None:
        if self.target_num_layers <= 0:
            raise ValueError("target_num_layers must be positive.")
        if self.keep_strategy not in DEPTH_KEEP_STRATEGIES:
            raise ValueError(
                f"keep_strategy must be one of {sorted(DEPTH_KEEP_STRATEGIES)}, got {self.keep_strategy!r}."
            )

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict) -> DepthLayerConfig:
        return cls(**payload)
