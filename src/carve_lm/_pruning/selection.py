"""User-directed selection: turn an explicit keep/prune choice into a pruning plan.

Every structured pruner offers two ways to decide what is removed:

* ``select(scores)`` applies the configured policy (ratio, scope, rounding ...)
  to importance scores, which may come from any estimator or from the user;
* ``select_groups(keep=...)`` / ``select_groups(prune=...)`` takes the decision
  as given and only checks that it is structurally valid.

Both return the same kind of :class:`PruningPlan`, so ``apply``, the manifest and
``load_pruned`` treat them identically.
"""

from __future__ import annotations

from collections.abc import Iterable

from .types import PruningPlan


class ExplicitSelectionMixin:
    """Adds ``select_groups`` to a pruner.

    The pruner implements ``_candidate_group_ids()`` (all prunable unit ids, in
    model order), ``_plan_from_selected(selected_ids, scores, metadata)`` (the
    plan for keeping exactly ``selected_ids``) and may override
    ``_normalize_group_id`` (e.g. to accept bare layer indices).
    """

    def _ensure_context(self):
        if self._last_context is None:
            self.discover()
        return self._last_context

    def _candidate_group_ids(self) -> tuple[str, ...]:
        return tuple(group.group_id for group in self._last_context.groups)

    def _plan_from_selected(self, selected_ids: tuple[str, ...], scores: dict[str, float], metadata: dict):
        raise NotImplementedError

    def _normalize_group_id(self, group_id) -> str:
        return str(group_id)

    def select_groups(
        self,
        *,
        keep: Iterable | None = None,
        prune: Iterable | None = None,
        scores: dict[str, float] | None = None,
    ) -> PruningPlan:
        """Build a plan that keeps (or prunes) exactly the given units.

        Pass ``keep`` *or* ``prune``: unit ids as listed by ``discover()`` (e.g.
        ``"attention.layer3.group1"``, ``"mlp.layer5.neuron17"``,
        ``"channel.12"``; depth pruners also accept layer indices). No ratio,
        scope or ranking is applied. ``scores`` are optional and only recorded
        in the plan.
        """
        if (keep is None) == (prune is None):
            raise ValueError("Pass exactly one of keep= or prune=.")
        self._ensure_context()
        candidates = self._candidate_group_ids()
        candidate_set = set(candidates)
        requested = [self._normalize_group_id(group_id) for group_id in (keep if keep is not None else prune)]
        unknown = sorted(set(requested) - candidate_set)
        if unknown:
            preview = ", ".join(unknown[:5]) + (" ..." if len(unknown) > 5 else "")
            raise ValueError(f"Unknown group ids: {preview}. Call discover() to list the prunable units.")
        requested_set = set(requested)
        if keep is not None:
            selected = tuple(group_id for group_id in candidates if group_id in requested_set)
        else:
            selected = tuple(group_id for group_id in candidates if group_id not in requested_set)
        plan = self._plan_from_selected(selected, dict(scores or {}), {"selection": "explicit"})
        self._last_plan = plan
        return plan


def complement(candidates: Iterable[str], selected_ids: Iterable[str]) -> tuple[str, ...]:
    selected = set(selected_ids)
    return tuple(group_id for group_id in candidates if group_id not in selected)
