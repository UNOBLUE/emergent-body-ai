"""Adaptive EnvironmentController for guiding evolutionary trajectories safely."""

from __future__ import annotations

import random
from dataclasses import dataclass

from emergent_body_ai.environment import EnvironmentConfig
from emergent_body_ai.state_estimator import EvolutionAnalysis, EvolutionState


@dataclass(frozen=True)
class EnvironmentParameters:
    """Controllable environmental selection-pressure parameters."""

    temp_gradient_x: float = 0.015
    max_nutrients: int = 16
    nutrient_energy: float = 0.45
    viscosity: float = 0.85
    ground_friction: float = 0.0
    gravity: float = 0.0
    desiccation_hazard: float = 0.0

    @classmethod
    def from_env_config(cls, cfg: EnvironmentConfig) -> EnvironmentParameters:
        return cls(
            temp_gradient_x=cfg.temp_gradient_x,
            max_nutrients=cfg.max_nutrients,
            nutrient_energy=cfg.nutrient_energy,
            viscosity=cfg.viscosity,
            ground_friction=cfg.ground_friction,
            gravity=cfg.gravity,
            desiccation_hazard=cfg.desiccation_hazard,
        )

    def apply_to_config(self, base: EnvironmentConfig) -> EnvironmentConfig:
        return EnvironmentConfig(
            width=base.width,
            height=base.height,
            base_temp=base.base_temp,
            temp_gradient_x=self.temp_gradient_x,
            max_nutrients=self.max_nutrients,
            nutrient_energy=self.nutrient_energy,
            biome=base.biome,
            viscosity=self.viscosity,
            ground_friction=self.ground_friction,
            gravity=self.gravity,
            desiccation_hazard=self.desiccation_hazard,
        )


def _clamp(val: float, low: float, high: float) -> float:
    return min(high, max(low, val))


@dataclass
class EnvironmentController:
    """Proposes and validates epoch-level environmental updates."""

    strategy: str = "adaptive"  # "fixed" | "adaptive" | "random"

    def propose(
        self,
        current: EnvironmentParameters,
        state: EvolutionState,
        analysis: EvolutionAnalysis,
        rng: random.Random,
    ) -> EnvironmentParameters:
        """Propose next-epoch environmental parameters according to strategy."""
        if self.strategy == "fixed":
            return current

        if self.strategy == "random":
            return EnvironmentParameters(
                temp_gradient_x=round(rng.uniform(-0.035, 0.035), 4),
                max_nutrients=rng.randint(8, 22),
                nutrient_energy=round(rng.uniform(0.30, 0.55), 3),
                viscosity=round(rng.uniform(0.25, 0.95), 3),
                ground_friction=round(rng.uniform(0.0, 0.75), 3),
                gravity=round(rng.uniform(0.0, 0.7), 3),
                desiccation_hazard=round(rng.uniform(0.0, 0.006), 4),
            )

        # Adaptive rule-based scaffolding controller
        if analysis.regime == "endangered":
            # Ease selection pressure to prevent extinction
            return EnvironmentParameters(
                temp_gradient_x=round(current.temp_gradient_x * 0.7, 4),
                max_nutrients=min(22, current.max_nutrients + 4),
                nutrient_energy=min(0.55, round(current.nutrient_energy + 0.05, 3)),
                viscosity=min(0.85, round(current.viscosity + 0.1, 3)),
                ground_friction=max(0.0, round(current.ground_friction - 0.15, 3)),
                gravity=max(0.0, round(current.gravity - 0.15, 3)),
                desiccation_hazard=max(0.0, round(current.desiccation_hazard * 0.5, 4)),
            )

        if analysis.regime in ("stagnant", "converged"):
            # Introduce novel selection pressure to break convergence
            flipped_grad = -current.temp_gradient_x if abs(current.temp_gradient_x) >= 0.01 else 0.025
            return EnvironmentParameters(
                temp_gradient_x=round(_clamp(flipped_grad * 1.2, -0.035, 0.035), 4),
                max_nutrients=max(11, current.max_nutrients - 2),
                nutrient_energy=current.nutrient_energy,
                viscosity=max(0.30, round(current.viscosity - 0.10, 3)),
                ground_friction=min(0.75, round(current.ground_friction + 0.15, 3)),
                gravity=min(0.65, round(current.gravity + 0.12, 3)),
                desiccation_hazard=min(0.0045, round(current.desiccation_hazard + 0.001, 4)),
            )

        # Thriving: gentle scaffolding toward terrestrial & complex niches
        return EnvironmentParameters(
            temp_gradient_x=round(_clamp(current.temp_gradient_x + rng.uniform(-0.005, 0.005), -0.03, 0.03), 4),
            max_nutrients=max(12, current.max_nutrients - 1),
            nutrient_energy=current.nutrient_energy,
            viscosity=max(0.30, round(current.viscosity - 0.05, 3)),
            ground_friction=min(0.70, round(current.ground_friction + 0.08, 3)),
            gravity=min(0.60, round(current.gravity + 0.06, 3)),
            desiccation_hazard=min(0.004, round(current.desiccation_hazard + 0.0005, 4)),
        )

    def validate(
        self,
        proposed: EnvironmentParameters,
        state: EvolutionState,
        analysis: EvolutionAnalysis,
    ) -> EnvironmentParameters:
        """Apply safety guardrails so adaptive control avoids catastrophic collapse."""
        if self.strategy == "fixed":
            return proposed
        if state.population < 12 or analysis.extinction_risk > 0.60:
            return EnvironmentParameters(
                temp_gradient_x=_clamp(proposed.temp_gradient_x, -0.02, 0.02),
                max_nutrients=max(16, proposed.max_nutrients),
                nutrient_energy=max(0.42, proposed.nutrient_energy),
                viscosity=_clamp(proposed.viscosity, 0.4, 0.9),
                ground_friction=min(0.35, proposed.ground_friction),
                gravity=min(0.3, proposed.gravity),
                desiccation_hazard=min(0.002, proposed.desiccation_hazard),
            )
        return proposed


def compute_control_reward(
    prev_state: EvolutionState,
    next_state: EvolutionState,
) -> float:
    """Multi-objective control reward balancing diversity, complexity, and survival."""
    cov_delta = next_state.map_elites_coverage - prev_state.map_elites_coverage
    div_term = 0.5 * next_state.genetic_diversity + 0.5 * next_state.morphological_diversity
    survival_term = min(1.0, next_state.population / 40.0)
    return round(2.0 * cov_delta + div_term + 0.5 * survival_term - 0.5 * next_state.mean_drive, 6)
