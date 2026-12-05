from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


def _validate_ratio(name: str, value: float) -> None:
    if not 0.0 <= value < 1.0:
        raise ValueError("{} must be in [0.0, 1.0).".format(name))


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
    def from_dict(cls, payload: dict) -> "EstimatorSpec":
        return cls(
            name=payload["name"],
            kwargs=dict(payload.get("kwargs", {})),
        )


@dataclass(frozen=True)
class WidthGroupConfig:
    pruning_ratio: float
    attention_layers: tuple[int, ...] | None = None
    mlp_layers: tuple[int, ...] | None = None
    global_pruning: bool = False
    min_keep_per_layer: int = 1
    estimator: EstimatorSpec = field(
        default_factory=lambda: EstimatorSpec("magnitude.group", {"norm": "l1"})
    )
    clone_model: bool = True

    def __post_init__(self) -> None:
        _validate_ratio("pruning_ratio", self.pruning_ratio)
        object.__setattr__(self, "attention_layers", _normalize_layers(self.attention_layers))
        object.__setattr__(self, "mlp_layers", _normalize_layers(self.mlp_layers))
        if self.min_keep_per_layer < 0:
            raise ValueError("min_keep_per_layer must be non-negative.")
        estimator = self.estimator
        if isinstance(estimator, dict):
            estimator = EstimatorSpec.from_dict(estimator)
        object.__setattr__(self, "estimator", estimator)

    def to_dict(self) -> dict:
        data = {
            "pruning_ratio": self.pruning_ratio,
            "attention_layers": self.attention_layers,
            "mlp_layers": self.mlp_layers,
            "global_pruning": self.global_pruning,
            "min_keep_per_layer": self.min_keep_per_layer,
            "estimator": self.estimator.to_dict(),
            "clone_model": self.clone_model,
        }
        return data

    @classmethod
    def from_dict(cls, payload: dict) -> "WidthGroupConfig":
        payload = dict(payload)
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
    def from_dict(cls, payload: dict) -> "WidthChannelConfig":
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
                "keep_strategy must be one of {}, got {!r}.".format(sorted(DEPTH_KEEP_STRATEGIES), self.keep_strategy)
            )

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict) -> "DepthLayerConfig":
        return cls(**payload)
