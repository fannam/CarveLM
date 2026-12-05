"""Model-agnostic building blocks shared by every CarveLM namespace."""

from __future__ import annotations

from .identity import AttentionPasser, FeedForwardPasser, IdentityLayer
from .registry import AdapterRegistry, Registry
from .scoring import calculate_embedding_channels_global_score, calculate_importance

__all__ = [
    "AdapterRegistry",
    "AttentionPasser",
    "FeedForwardPasser",
    "IdentityLayer",
    "Registry",
    "calculate_embedding_channels_global_score",
    "calculate_importance",
]
