"""Order-independent stochastic survival selection helpers."""

from __future__ import annotations

from collections import Counter
import math
import random
from typing import Callable, Hashable, Sequence, TypeVar

T = TypeVar("T")


def select_survivors(
    candidates: Sequence[T],
    max_population: int,
    fitness_fn: Callable[[T], float],
    rng: random.Random,
    lineage_fn: Callable[[T], Hashable] | None = None,
    niche_fn: Callable[[T], Hashable] | None = None,
    crowding_penalty: float = 0.35,
) -> list[T]:
    """Select up to max_population survivors with optional niche protection and lineage diversity.

    Uses niche elitism (if niche_fn is given) to preserve distinct ecological roles,
    followed by weighted reservoir sampling (Efraimidis-Spirakis) penalized by
    lineage crowding (if lineage_fn is given) to prevent single-lineage dominance.
    """
    if max_population <= 0 or not candidates:
        return []
    if len(candidates) <= max_population:
        return list(candidates)

    selected: list[T] = []
    selected_indices: set[int] = set()

    # Step 1: Preserve at least one top representative per ecological niche (up to half capacity)
    if niche_fn is not None:
        best_by_niche: dict[Hashable, tuple[float, int]] = {}
        for idx, item in enumerate(candidates):
            niche = niche_fn(item)
            fit = float(fitness_fn(item))
            if niche not in best_by_niche or fit > best_by_niche[niche][0]:
                best_by_niche[niche] = (fit, idx)

        niche_elites = sorted(best_by_niche.values(), key=lambda pair: pair[0], reverse=True)
        niche_quota = max(1, max_population // 2)
        for _, idx in niche_elites[:niche_quota]:
            selected.append(candidates[idx])
            selected_indices.add(idx)

    remaining_slots = max_population - len(selected)
    if remaining_slots <= 0:
        return selected[:max_population]

    # Step 2: Fitness-proportionate sampling with negative frequency-dependent lineage penalty
    lineage_counts: Counter[Hashable] = Counter()
    if lineage_fn is not None:
        for item in candidates:
            lineage_counts[lineage_fn(item)] += 1

    total_candidates = max(1, len(candidates))
    scored: list[tuple[float, T]] = []
    for idx, item in enumerate(candidates):
        if idx in selected_indices:
            continue
        weight = max(1e-6, float(fitness_fn(item)))
        if lineage_fn is not None and crowding_penalty > 0.0:
            lin = lineage_fn(item)
            excess_ratio = max(0, lineage_counts[lin] - 1) / total_candidates
            weight = max(1e-6, weight / (1.0 + crowding_penalty * 5.0 * excess_ratio))
        u = max(1e-12, rng.random())
        key = math.log(u) / weight
        scored.append((key, item))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    selected.extend(item for _, item in scored[:remaining_slots])
    return selected
