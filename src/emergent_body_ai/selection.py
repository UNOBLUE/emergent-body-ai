"""Order-independent stochastic survival selection helpers."""

from __future__ import annotations

import math
import random
from typing import Callable, Sequence, TypeVar

T = TypeVar("T")


def select_survivors(
    candidates: Sequence[T],
    max_population: int,
    fitness_fn: Callable[[T], float],
    rng: random.Random,
) -> list[T]:
    """Select up to max_population survivors via fitness-proportionate sampling.

    Uses weighted reservoir keys (Efraimidis-Spirakis) so selection probability
    depends on fitness rather than list ordering.
    """
    if max_population <= 0 or not candidates:
        return []
    if len(candidates) <= max_population:
        return list(candidates)

    scored: list[tuple[float, T]] = []
    for item in candidates:
        weight = max(1e-6, float(fitness_fn(item)))
        u = max(1e-12, rng.random())
        key = math.log(u) / weight
        scored.append((key, item))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [item for _, item in scored[:max_population]]
