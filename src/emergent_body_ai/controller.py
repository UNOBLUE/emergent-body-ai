"""Adaptive EnvironmentController for guiding evolutionary trajectories safely."""

from __future__ import annotations

import random
from dataclasses import dataclass

from emergent_body_ai.environment import EnvironmentConfig
from emergent_body_ai.state_estimator import EvolutionAnalysis, EvolutionState


@dataclass(frozen=True)
class EnvironmentParameters:
    """Controllable environmental selection-pressure parameters."""

    base_temp: float = 0.5
    temp_gradient_x: float = 0.015
    max_nutrients: int = 16
    nutrient_energy: float = 0.45
    viscosity: float = 0.85
    ground_friction: float = 0.0
    gravity: float = 0.0
    desiccation_hazard: float = 0.0
    active_event: str = "none"
    mutation_rate_boost: float = 1.0
    metabolic_efficiency_scale: float = 1.0
    environment_volatility: float = 0.0
    obstacle_count: int = 0
    max_population: int = 40

    @classmethod
    def from_env_config(cls, cfg: EnvironmentConfig) -> EnvironmentParameters:
        return cls(
            base_temp=cfg.base_temp,
            temp_gradient_x=cfg.temp_gradient_x,
            max_nutrients=cfg.max_nutrients,
            nutrient_energy=cfg.nutrient_energy,
            viscosity=cfg.viscosity,
            ground_friction=cfg.ground_friction,
            gravity=cfg.gravity,
            desiccation_hazard=cfg.desiccation_hazard,
            obstacle_count=cfg.obstacle_count,
        )

    def apply_to_config(self, base: EnvironmentConfig) -> EnvironmentConfig:
        return EnvironmentConfig(
            width=base.width,
            height=base.height,
            base_temp=self.base_temp,
            temp_gradient_x=self.temp_gradient_x,
            max_nutrients=self.max_nutrients,
            nutrient_energy=self.nutrient_energy,
            biome=base.biome,
            viscosity=self.viscosity,
            ground_friction=self.ground_friction,
            gravity=self.gravity,
            desiccation_hazard=self.desiccation_hazard,
            obstacle_count=self.obstacle_count,
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "base_temp": self.base_temp,
            "temp_gradient_x": self.temp_gradient_x,
            "max_nutrients": self.max_nutrients,
            "nutrient_energy": self.nutrient_energy,
            "viscosity": self.viscosity,
            "ground_friction": self.ground_friction,
            "gravity": self.gravity,
            "desiccation_hazard": self.desiccation_hazard,
            "active_event": self.active_event,
            "mutation_rate_boost": self.mutation_rate_boost,
            "metabolic_efficiency_scale": self.metabolic_efficiency_scale,
            "environment_volatility": self.environment_volatility,
            "obstacle_count": self.obstacle_count,
            "max_population": self.max_population,
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> EnvironmentParameters:
        return cls(
            base_temp=float(data.get("base_temp", 0.5)),  # type: ignore[arg-type]
            temp_gradient_x=float(data.get("temp_gradient_x", 0.015)),  # type: ignore[arg-type]
            max_nutrients=int(data.get("max_nutrients", 16)),  # type: ignore[arg-type]
            nutrient_energy=float(data.get("nutrient_energy", 0.45)),  # type: ignore[arg-type]
            viscosity=float(data.get("viscosity", 0.85)),  # type: ignore[arg-type]
            ground_friction=float(data.get("ground_friction", 0.0)),  # type: ignore[arg-type]
            gravity=float(data.get("gravity", 0.0)),  # type: ignore[arg-type]
            desiccation_hazard=float(data.get("desiccation_hazard", 0.0)),  # type: ignore[arg-type]
            active_event=str(data.get("active_event", "none")),
            mutation_rate_boost=float(data.get("mutation_rate_boost", 1.0)),  # type: ignore[arg-type]
            metabolic_efficiency_scale=float(data.get("metabolic_efficiency_scale", 1.0)),  # type: ignore[arg-type]
            environment_volatility=float(data.get("environment_volatility", 0.0)),  # type: ignore[arg-type]
            obstacle_count=int(data.get("obstacle_count", 0)),  # type: ignore[arg-type]
            max_population=int(data.get("max_population", 40)),  # type: ignore[arg-type]
        )


MACRO_EVENTS: tuple[str, ...] = (
    "cambrian_explosion",
    "snowball_earth",
    "meteor_impact",
    "oxygen_surge",
    "climate_oscillation",
    "tidal_shallows",
    "terrestrial_bloom",
)


def apply_macro_event(params: EnvironmentParameters, event_name: str) -> EnvironmentParameters:
    """Apply a biological-history macro-evolutionary event to environment parameters."""
    if event_name == "cambrian_explosion":
        return EnvironmentParameters(
            base_temp=0.52,
            temp_gradient_x=0.022,
            max_nutrients=22,
            nutrient_energy=0.50,
            viscosity=params.viscosity,
            ground_friction=params.ground_friction,
            gravity=params.gravity,
            desiccation_hazard=min(0.002, params.desiccation_hazard),
            active_event="cambrian_explosion",
            mutation_rate_boost=1.6,
            obstacle_count=params.obstacle_count,
            max_population=65,
        )
    if event_name == "snowball_earth":
        return EnvironmentParameters(
            base_temp=0.24,
            temp_gradient_x=0.032,
            max_nutrients=max(12, params.max_nutrients - 2),
            nutrient_energy=params.nutrient_energy,
            viscosity=min(0.95, params.viscosity + 0.10),
            ground_friction=params.ground_friction,
            gravity=params.gravity,
            desiccation_hazard=params.desiccation_hazard,
            active_event="snowball_earth",
            mutation_rate_boost=1.25,
            obstacle_count=params.obstacle_count,
            max_population=28,
        )
    if event_name == "meteor_impact":
        return EnvironmentParameters(
            base_temp=0.35,
            temp_gradient_x=-0.028,
            max_nutrients=10,
            nutrient_energy=0.38,
            viscosity=params.viscosity,
            ground_friction=min(0.75, params.ground_friction + 0.15),
            gravity=params.gravity,
            desiccation_hazard=min(0.005, params.desiccation_hazard + 0.002),
            active_event="meteor_impact",
            mutation_rate_boost=1.5,
            obstacle_count=max(2, params.obstacle_count),
            max_population=20,
        )
    if event_name == "oxygen_surge":
        return EnvironmentParameters(
            base_temp=0.52,
            temp_gradient_x=params.temp_gradient_x,
            max_nutrients=max(16, params.max_nutrients),
            nutrient_energy=0.60,
            viscosity=params.viscosity,
            ground_friction=params.ground_friction,
            gravity=params.gravity,
            desiccation_hazard=params.desiccation_hazard,
            active_event="oxygen_surge",
            mutation_rate_boost=1.25,
            metabolic_efficiency_scale=0.80,
            environment_volatility=0.0,
            obstacle_count=params.obstacle_count,
            max_population=55,
        )
    if event_name == "climate_oscillation":
        return EnvironmentParameters(
            base_temp=0.50,
            temp_gradient_x=0.028,
            max_nutrients=max(12, params.max_nutrients),
            nutrient_energy=0.45,
            viscosity=params.viscosity,
            ground_friction=params.ground_friction,
            gravity=params.gravity,
            desiccation_hazard=params.desiccation_hazard,
            active_event="climate_oscillation",
            mutation_rate_boost=1.2,
            metabolic_efficiency_scale=1.0,
            environment_volatility=1.0,
            obstacle_count=params.obstacle_count,
            max_population=42,
        )
    if event_name == "tidal_shallows":
        return EnvironmentParameters(
            base_temp=0.52,
            temp_gradient_x=params.temp_gradient_x,
            max_nutrients=max(14, params.max_nutrients),
            nutrient_energy=0.45,
            viscosity=0.50,
            ground_friction=0.40,
            gravity=0.35,
            desiccation_hazard=0.002,
            active_event="tidal_shallows",
            mutation_rate_boost=1.2,
            metabolic_efficiency_scale=1.0,
            environment_volatility=0.0,
            obstacle_count=max(3, params.obstacle_count),
            max_population=45,
        )
    if event_name == "terrestrial_bloom":
        return EnvironmentParameters(
            base_temp=0.54,
            temp_gradient_x=params.temp_gradient_x,
            max_nutrients=20,
            nutrient_energy=0.50,
            viscosity=0.30,
            ground_friction=0.70,
            gravity=0.60,
            desiccation_hazard=0.0035,
            active_event="terrestrial_bloom",
            mutation_rate_boost=1.3,
            metabolic_efficiency_scale=1.0,
            environment_volatility=0.0,
            obstacle_count=max(4, params.obstacle_count),
            max_population=55,
        )
    return EnvironmentParameters(
        base_temp=0.5,
        temp_gradient_x=params.temp_gradient_x,
        max_nutrients=params.max_nutrients,
        nutrient_energy=params.nutrient_energy,
        viscosity=params.viscosity,
        ground_friction=params.ground_friction,
        gravity=params.gravity,
        desiccation_hazard=params.desiccation_hazard,
        active_event="none",
        mutation_rate_boost=1.0,
        metabolic_efficiency_scale=1.0,
        environment_volatility=0.0,
        obstacle_count=params.obstacle_count,
        max_population=40,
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
        stagnation_streak: int = 0,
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
                obstacle_count=rng.randint(0, 8),
                max_population=rng.randint(25, 65),
            )

        # Adaptive rule-based scaffolding controller
        if analysis.regime == "endangered":
            # Ease selection pressure and expand carrying capacity to prevent extinction
            return EnvironmentParameters(
                base_temp=current.base_temp,
                temp_gradient_x=round(current.temp_gradient_x * 0.7, 4),
                max_nutrients=min(22, current.max_nutrients + 4),
                nutrient_energy=min(0.55, round(current.nutrient_energy + 0.05, 3)),
                viscosity=min(0.85, round(current.viscosity + 0.1, 3)),
                ground_friction=max(0.0, round(current.ground_friction - 0.15, 3)),
                gravity=max(0.0, round(current.gravity - 0.15, 3)),
                desiccation_hazard=max(0.0, round(current.desiccation_hazard * 0.5, 4)),
                obstacle_count=max(0, current.obstacle_count - 3),
                max_population=min(60, current.max_population + 5),
            )

        if analysis.regime in ("stagnant", "converged"):
            # Adjust continuous parameters, obstacles, and slightly expand capacity for variants
            flipped_grad = -current.temp_gradient_x if abs(current.temp_gradient_x) >= 0.01 else 0.025
            can_shallow = state.epoch >= 20 and state.map_elites_coverage >= 0.45
            next_obs = 4 if current.obstacle_count == 0 else min(8, current.obstacle_count + 2)
            return EnvironmentParameters(
                base_temp=current.base_temp,
                temp_gradient_x=round(_clamp(flipped_grad * 1.15, -0.035, 0.035), 4),
                max_nutrients=max(10, current.max_nutrients - 1),
                nutrient_energy=current.nutrient_energy,
                viscosity=max(0.50, round(current.viscosity - (0.03 if can_shallow else 0.0), 3)),
                ground_friction=min(0.45, round(current.ground_friction + (0.03 if can_shallow else 0.0), 3)),
                gravity=min(0.40, round(current.gravity + (0.02 if can_shallow else 0.0), 3)),
                desiccation_hazard=min(0.0025, round(current.desiccation_hazard + (0.0002 if can_shallow else 0.0), 5)),
                active_event=current.active_event,
                mutation_rate_boost=current.mutation_rate_boost,
                metabolic_efficiency_scale=current.metabolic_efficiency_scale,
                environment_volatility=current.environment_volatility,
                obstacle_count=next_obs,
                max_population=min(65, current.max_population + 4),
            )

        # Thriving: adjust carrying capacity dynamically toward nutrient-supported level
        mature_marine = state.epoch >= 25 and state.map_elites_coverage >= 0.45 and state.morphological_diversity >= 0.40
        next_obs = current.obstacle_count
        if state.spatial_coverage >= 0.75 and current.obstacle_count < 6:
            next_obs = min(6, current.obstacle_count + 2)
        elif state.mean_drive > 0.18 and current.obstacle_count > 0:
            next_obs = max(0, current.obstacle_count - 1)
        target_cap = int(_clamp(18 + current.max_nutrients * current.nutrient_energy * 3.0, 22, 65))
        if current.max_population < target_cap:
            next_cap = min(target_cap, current.max_population + 3)
        elif current.max_population > target_cap:
            next_cap = max(target_cap, current.max_population - 3)
        else:
            next_cap = current.max_population
        return EnvironmentParameters(
            base_temp=current.base_temp,
            temp_gradient_x=round(_clamp(current.temp_gradient_x + rng.uniform(-0.004, 0.004), -0.03, 0.03), 4),
            max_nutrients=current.max_nutrients,
            nutrient_energy=current.nutrient_energy,
            viscosity=max(0.45, round(current.viscosity - (0.015 if mature_marine else 0.0), 3)),
            ground_friction=min(0.50, round(current.ground_friction + (0.015 if mature_marine else 0.0), 3)),
            gravity=min(0.45, round(current.gravity + (0.012 if mature_marine else 0.0), 3)),
            desiccation_hazard=min(0.0025, round(current.desiccation_hazard + (0.00015 if mature_marine else 0.0), 5)),
            active_event=current.active_event,
            mutation_rate_boost=current.mutation_rate_boost,
            metabolic_efficiency_scale=current.metabolic_efficiency_scale,
            environment_volatility=current.environment_volatility,
            obstacle_count=next_obs,
            max_population=next_cap,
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
                active_event="none",
                mutation_rate_boost=1.0,
                obstacle_count=0,
                max_population=max(40, proposed.max_population),
            )
        return proposed


def recommend_macro_event(
    stagnation_streak: int,
    env_params: EnvironmentParameters,
    rng: random.Random,
) -> str | None:
    """Recommend a macro-evolutionary event for user approval when stagnation persists."""
    if stagnation_streak < 3 or env_params.active_event != "none":
        return None
    return rng.choice(MACRO_EVENTS)


def compute_control_reward(
    prev_state: EvolutionState,
    next_state: EvolutionState,
) -> float:
    """Multi-objective control reward balancing diversity, complexity, and survival."""
    cov_delta = next_state.map_elites_coverage - prev_state.map_elites_coverage
    div_term = 0.5 * next_state.genetic_diversity + 0.5 * next_state.morphological_diversity
    survival_term = min(1.0, next_state.population / 40.0)
    return round(2.0 * cov_delta + div_term + 0.5 * survival_term - 0.5 * next_state.mean_drive, 6)
