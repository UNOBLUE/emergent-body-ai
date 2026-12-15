"""Evolutionary state observation and regime estimation for adaptive environmental control."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class EvolutionState:
    """Epoch-level summary of population, genetic, morphological, and cognitive state."""

    epoch: int
    population: int
    births_in_epoch: int
    mean_fitness: float
    mean_drive: float
    genetic_diversity: float
    morphological_diversity: float
    mean_complexity: float
    map_elites_coverage: float
    spatial_coverage: float
    mean_plasticity: float
    occupied_zones: int = 1
    trophic_guild_count: int = 1
    mean_mobility: float = 0.0

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


@dataclass(frozen=True)
class EvolutionAnalysis:
    """Estimated evolutionary regime and risk signals."""

    regime: str  # "endangered" | "stagnant" | "converged" | "thriving"
    stagnation_score: float
    extinction_risk: float


class EvolutionStateEstimator:
    """Estimates evolutionary progress, stagnation, convergence, and extinction risk."""

    @staticmethod
    def analyze(
        current: EvolutionState,
        previous: EvolutionState | None = None,
    ) -> EvolutionAnalysis:
        pop_ratio = min(1.0, current.population / 40.0)
        birth_factor = min(1.0, current.births_in_epoch / 20.0)
        extinction_risk = max(0.0, min(1.0, 1.0 - 0.65 * pop_ratio - 0.35 * birth_factor))

        if current.population < 12 or extinction_risk > 0.65:
            return EvolutionAnalysis(
                regime="endangered",
                stagnation_score=0.0,
                extinction_risk=round(extinction_risk, 4),
            )

        coverage_gain = (
            current.map_elites_coverage - previous.map_elites_coverage
            if previous is not None
            else current.map_elites_coverage
        )
        low_diversity = current.genetic_diversity < 0.25 or current.morphological_diversity < 0.20
        stagnation_score = 0.0
        if low_diversity:
            stagnation_score += 0.5
        if coverage_gain <= 0.01:
            stagnation_score += 0.5

        if current.morphological_diversity < 0.15 and current.genetic_diversity < 0.25:
            regime = "converged"
        elif stagnation_score >= 0.75:
            regime = "stagnant"
        else:
            regime = "thriving"

        return EvolutionAnalysis(
            regime=regime,
            stagnation_score=round(stagnation_score, 4),
            extinction_risk=round(extinction_risk, 4),
        )
