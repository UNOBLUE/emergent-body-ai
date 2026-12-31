"""Adaptive EnvironmentController for guiding evolutionary trajectories safely."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, replace

from emergent_body_ai.environment import EnvironmentConfig
from emergent_body_ai.state_estimator import EvolutionAnalysis, EvolutionState

MIN_POPULATION_CAP = 18
MAX_POPULATION_CAP = 260
MAX_NUTRIENTS_CAP = 160
MIN_ARENA_WIDTH = 64.0
MAX_ARENA_WIDTH = 136.0
MIN_ARENA_HEIGHT = 40.0
MAX_ARENA_HEIGHT = 85.0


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
    event_stage: int = 1
    mutation_rate_boost: float = 1.0
    metabolic_efficiency_scale: float = 1.0
    environment_volatility: float = 0.0
    obstacle_count: int = 0
    max_population: int = 40
    arena_width: float = 80.0
    arena_height: float = 50.0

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
            arena_width=cfg.width,
            arena_height=cfg.height,
        )

    def apply_to_config(self, base: EnvironmentConfig) -> EnvironmentConfig:
        use_arena = base.spatial_biomes
        return EnvironmentConfig(
            width=self.arena_width if use_arena else base.width,
            height=self.arena_height if use_arena else base.height,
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
            spatial_biomes=base.spatial_biomes,
            patchy_nutrients=base.patchy_nutrients,
            patch_radius=base.patch_radius,
            nutrient_regen_rate=base.nutrient_regen_rate,
            dynamic_hazards=base.dynamic_hazards,
            reversible_food_cues=base.reversible_food_cues,
            continuous_spatial_food_cues=base.continuous_spatial_food_cues,
            current_strength=base.current_strength,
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
            "event_stage": self.event_stage,
            "mutation_rate_boost": self.mutation_rate_boost,
            "metabolic_efficiency_scale": self.metabolic_efficiency_scale,
            "environment_volatility": self.environment_volatility,
            "obstacle_count": self.obstacle_count,
            "max_population": self.max_population,
            "arena_width": self.arena_width,
            "arena_height": self.arena_height,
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
            event_stage=min(3, max(1, int(data.get("event_stage", 1)))),  # type: ignore[arg-type]
            mutation_rate_boost=float(data.get("mutation_rate_boost", 1.0)),  # type: ignore[arg-type]
            metabolic_efficiency_scale=float(data.get("metabolic_efficiency_scale", 1.0)),  # type: ignore[arg-type]
            environment_volatility=float(data.get("environment_volatility", 0.0)),  # type: ignore[arg-type]
            obstacle_count=int(data.get("obstacle_count", 0)),  # type: ignore[arg-type]
            max_population=int(data.get("max_population", 40)),  # type: ignore[arg-type]
            arena_width=float(data.get("arena_width", 80.0)),  # type: ignore[arg-type]
            arena_height=float(data.get("arena_height", 50.0)),  # type: ignore[arg-type]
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


def apply_macro_event(params: EnvironmentParameters, event_name: str, stage: int = 1) -> EnvironmentParameters:
    """Apply a biological-history macro-evolutionary event (stage 1..3) to environment parameters."""
    st = min(3, max(1, int(stage)))
    if event_name == "cambrian_explosion":
        return EnvironmentParameters(
            base_temp=0.52,
            temp_gradient_x=0.018 + 0.002 * (st - 1),
            max_nutrients=min(MAX_NUTRIENTS_CAP, max(22 + 12 * (st - 1), params.max_nutrients + 6 * st)),
            nutrient_energy=min(0.70, 0.50 + 0.06 * (st - 1)),
            viscosity=params.viscosity,
            ground_friction=params.ground_friction,
            gravity=params.gravity,
            desiccation_hazard=min(0.002, params.desiccation_hazard),
            active_event="cambrian_explosion",
            event_stage=st,
            mutation_rate_boost=1.6 + 0.4 * (st - 1),
            obstacle_count=params.obstacle_count,
            max_population=min(MAX_POPULATION_CAP, max(65 + 15 * (st - 1), params.max_population + 15 * st)),
        )
    if event_name == "snowball_earth":
        return EnvironmentParameters(
            base_temp=max(0.15, 0.24 - 0.04 * (st - 1)),
            temp_gradient_x=0.020 + 0.003 * (st - 1),
            max_nutrients=max(16, params.max_nutrients - 4 * st),
            nutrient_energy=params.nutrient_energy,
            viscosity=min(0.95, params.viscosity + 0.05 * st),
            ground_friction=params.ground_friction,
            gravity=params.gravity,
            desiccation_hazard=params.desiccation_hazard,
            active_event="snowball_earth",
            event_stage=st,
            mutation_rate_boost=1.25 + 0.15 * (st - 1),
            obstacle_count=params.obstacle_count,
            max_population=max(
                MIN_POPULATION_CAP,
                min(
                    int(round(params.max_population * (0.70 - 0.08 * (st - 1)))),
                    max(MIN_POPULATION_CAP, 90 - 15 * (st - 1)),
                ),
            ),
        )
    if event_name == "meteor_impact":
        return EnvironmentParameters(
            base_temp=max(0.18, 0.35 - 0.05 * (st - 1)),
            temp_gradient_x=-0.020 - 0.002 * (st - 1),
            max_nutrients=max(10, params.max_nutrients - 6 * st),
            nutrient_energy=0.38,
            viscosity=params.viscosity,
            ground_friction=min(0.80, params.ground_friction + 0.10 * st),
            gravity=params.gravity,
            desiccation_hazard=min(0.006, params.desiccation_hazard + 0.0015 * st),
            active_event="meteor_impact",
            event_stage=st,
            mutation_rate_boost=1.5 + 0.25 * (st - 1),
            obstacle_count=max(2 * st, params.obstacle_count),
            max_population=max(14, 20 - 2 * (st - 1)),
        )
    if event_name == "oxygen_surge":
        return EnvironmentParameters(
            base_temp=0.52,
            temp_gradient_x=params.temp_gradient_x,
            max_nutrients=min(MAX_NUTRIENTS_CAP, max(48 + 12 * (st - 1), params.max_nutrients + 6)),
            nutrient_energy=min(0.75, 0.60 + 0.06 * (st - 1)),
            viscosity=params.viscosity,
            ground_friction=params.ground_friction,
            gravity=params.gravity,
            desiccation_hazard=params.desiccation_hazard,
            active_event="oxygen_surge",
            event_stage=st,
            mutation_rate_boost=1.25 + 0.15 * (st - 1),
            metabolic_efficiency_scale=max(0.55, round(0.80 - 0.10 * (st - 1), 2)),
            environment_volatility=0.0,
            obstacle_count=params.obstacle_count,
            max_population=min(MAX_POPULATION_CAP, max(65 + 15 * (st - 1), params.max_population + 15 * st)),
        )
    if event_name == "climate_oscillation":
        return EnvironmentParameters(
            base_temp=0.50,
            temp_gradient_x=0.018 + 0.003 * (st - 1),
            max_nutrients=max(24, params.max_nutrients),
            nutrient_energy=0.45,
            viscosity=params.viscosity,
            ground_friction=params.ground_friction,
            gravity=params.gravity,
            desiccation_hazard=params.desiccation_hazard,
            active_event="climate_oscillation",
            event_stage=st,
            mutation_rate_boost=1.2 + 0.15 * (st - 1),
            metabolic_efficiency_scale=1.0,
            environment_volatility=1.0 + 0.5 * (st - 1),
            obstacle_count=params.obstacle_count,
            max_population=min(MAX_POPULATION_CAP, max(50 + 5 * (st - 1), params.max_population)),
        )
    if event_name == "tidal_shallows":
        return EnvironmentParameters(
            base_temp=0.52,
            temp_gradient_x=params.temp_gradient_x,
            max_nutrients=max(32, params.max_nutrients),
            nutrient_energy=0.48,
            viscosity=max(0.35, 0.50 - 0.06 * (st - 1)),
            ground_friction=min(0.60, 0.40 + 0.08 * (st - 1)),
            gravity=min(0.55, 0.35 + 0.08 * (st - 1)),
            desiccation_hazard=0.002 + 0.0005 * (st - 1),
            active_event="tidal_shallows",
            event_stage=st,
            mutation_rate_boost=1.2 + 0.1 * (st - 1),
            metabolic_efficiency_scale=1.0,
            environment_volatility=0.0,
            obstacle_count=max(3 + st, params.obstacle_count),
            max_population=min(MAX_POPULATION_CAP, max(55 + 5 * (st - 1), params.max_population + 8 * st)),
        )
    if event_name == "terrestrial_bloom":
        return EnvironmentParameters(
            base_temp=0.54,
            temp_gradient_x=params.temp_gradient_x,
            max_nutrients=min(MAX_NUTRIENTS_CAP, max(45 + 10 * (st - 1), params.max_nutrients)),
            nutrient_energy=min(0.65, 0.50 + 0.05 * (st - 1)),
            viscosity=max(0.20, 0.30 - 0.04 * (st - 1)),
            ground_friction=min(0.85, 0.70 + 0.06 * (st - 1)),
            gravity=min(0.85, 0.60 + 0.10 * (st - 1)),
            desiccation_hazard=0.0035 + 0.0008 * (st - 1),
            active_event="terrestrial_bloom",
            event_stage=st,
            mutation_rate_boost=1.3 + 0.15 * (st - 1),
            metabolic_efficiency_scale=1.0,
            environment_volatility=0.0,
            obstacle_count=max(4 + st, params.obstacle_count),
            max_population=min(MAX_POPULATION_CAP, max(60 + 10 * (st - 1), params.max_population + 12 * st)),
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
        event_stage=1,
        mutation_rate_boost=1.0,
        metabolic_efficiency_scale=1.0,
        environment_volatility=0.0,
        obstacle_count=params.obstacle_count,
        max_population=max(40, params.max_population),
    )


def _clamp(val: float, low: float, high: float) -> float:
    return min(high, max(low, val))


def compute_dynamic_carrying_capacity(
    current: EnvironmentParameters,
    state: EvolutionState,
) -> int:
    """Compute target carrying capacity from resources, niche colonization, trophic depth, and stress."""
    resource_base = 20.0 + current.max_nutrients * current.nutrient_energy * 2.2
    efficiency_factor = 1.0 + 0.35 * max(0.0, 1.0 - current.metabolic_efficiency_scale)
    zone_bonus = max(0, state.occupied_zones - 1) * 18.0
    trophic_bonus = max(0, state.trophic_guild_count - 1) * 12.0
    coverage_bonus = (
        24.0 * _clamp(state.spatial_coverage, 0.0, 1.0)
        + 28.0 * _clamp(state.map_elites_coverage, 0.0, 1.0)
    )
    raw_cap = resource_base * efficiency_factor + zone_bonus + trophic_bonus + coverage_bonus

    fill_ratio = state.population / max(1, current.max_population)
    if (
        fill_ratio >= 0.88
        and state.mean_drive <= 0.16
        and state.births_in_epoch >= max(8, int(current.max_population * 0.15))
    ):
        raw_cap += 12.0

    if state.mean_drive > 0.25:
        raw_cap -= (state.mean_drive - 0.25) * 60.0

    if current.active_event == "meteor_impact":
        raw_cap *= 0.55
    elif current.active_event == "snowball_earth":
        raw_cap *= 0.70

    return int(_clamp(round(raw_cap), 25, MAX_POPULATION_CAP))


def compute_dynamic_arena_size(
    current: EnvironmentParameters,
    state: EvolutionState,
) -> tuple[float, float]:
    """Scale arena dimensions from population density and mobility/spatial coverage to prevent crowding."""
    base_density = 0.032
    mobility_factor = (
        1.0
        + 0.45 * _clamp(state.mean_mobility, 0.0, 1.5)
        + 0.30 * _clamp(state.spatial_coverage, 0.0, 1.0)
    )
    target_area = max(
        MIN_ARENA_WIDTH * MIN_ARENA_HEIGHT,
        (max(1, state.population) / base_density) * (0.75 + 0.25 * mobility_factor),
    )
    aspect = 1.6  # width / height (80 / 50)
    target_w = _clamp(math.sqrt(target_area * aspect), MIN_ARENA_WIDTH, MAX_ARENA_WIDTH)

    cur_w = _clamp(current.arena_width, MIN_ARENA_WIDTH, MAX_ARENA_WIDTH)
    if cur_w < target_w:
        next_w = min(target_w, cur_w + 2.5)
    elif cur_w > target_w:
        next_w = max(target_w, cur_w - 2.0)
    else:
        next_w = cur_w

    next_w = round(next_w, 1)
    next_h = round(_clamp(next_w / aspect, MIN_ARENA_HEIGHT, MAX_ARENA_HEIGHT), 1)
    return next_w, next_h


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
            keep_event = current.active_event in ("oxygen_surge", "cambrian_explosion")
            return EnvironmentParameters(
                base_temp=current.base_temp,
                temp_gradient_x=round(current.temp_gradient_x * 0.7, 4),
                max_nutrients=min(MAX_NUTRIENTS_CAP, current.max_nutrients + 4),
                nutrient_energy=min(0.60, round(current.nutrient_energy + 0.05, 3)),
                viscosity=min(0.85, round(current.viscosity + 0.1, 3)),
                ground_friction=max(0.0, round(current.ground_friction - 0.15, 3)),
                gravity=max(0.0, round(current.gravity - 0.15, 3)),
                desiccation_hazard=max(0.0, round(current.desiccation_hazard * 0.5, 4)),
                active_event=current.active_event if keep_event else "none",
                event_stage=current.event_stage if keep_event else 1,
                mutation_rate_boost=current.mutation_rate_boost if keep_event else 1.0,
                metabolic_efficiency_scale=min(1.0, current.metabolic_efficiency_scale) if keep_event else 1.0,
                environment_volatility=current.environment_volatility if keep_event else 0.0,
                obstacle_count=max(0, current.obstacle_count - 3),
                max_population=min(MAX_POPULATION_CAP, current.max_population + 5),
                arena_width=max(MIN_ARENA_WIDTH, round(current.arena_width - 2.0, 1)),
                arena_height=max(MIN_ARENA_HEIGHT, round(current.arena_height - 1.2, 1)),
            )

        if analysis.regime in ("stagnant", "converged"):
            # Adjust continuous parameters, obstacles, and slightly expand capacity for variants
            flipped_grad = -current.temp_gradient_x if abs(current.temp_gradient_x) >= 0.008 else 0.018
            can_shallow = state.epoch >= 20 and state.map_elites_coverage >= 0.45
            next_obs = 4 if current.obstacle_count == 0 else min(10, current.obstacle_count + 2)
            return EnvironmentParameters(
                base_temp=current.base_temp,
                temp_gradient_x=round(_clamp(flipped_grad * 1.10, -0.022, 0.022), 4),
                max_nutrients=max(24, current.max_nutrients - 1),
                nutrient_energy=current.nutrient_energy,
                viscosity=max(0.50, round(current.viscosity - (0.03 if can_shallow else 0.0), 3)),
                ground_friction=min(0.45, round(current.ground_friction + (0.03 if can_shallow else 0.0), 3)),
                gravity=min(0.40, round(current.gravity + (0.02 if can_shallow else 0.0), 3)),
                desiccation_hazard=min(0.0025, round(current.desiccation_hazard + (0.0002 if can_shallow else 0.0), 5)),
                active_event=current.active_event,
                event_stage=current.event_stage,
                mutation_rate_boost=current.mutation_rate_boost,
                metabolic_efficiency_scale=current.metabolic_efficiency_scale,
                environment_volatility=current.environment_volatility,
                obstacle_count=next_obs,
                max_population=min(MAX_POPULATION_CAP, current.max_population + 4),
                arena_width=current.arena_width,
                arena_height=current.arena_height,
            )

        # Thriving: adjust carrying capacity dynamically from resources and niche colonization
        mature_marine = state.epoch >= 25 and state.map_elites_coverage >= 0.45 and state.morphological_diversity >= 0.40
        next_obs = current.obstacle_count
        if (
            (state.spatial_coverage >= 0.75 or (state.population >= 60 and state.mean_drive <= 0.16))
            and current.obstacle_count < 8
        ):
            next_obs = min(8, current.obstacle_count + 2)
        elif state.mean_drive > 0.22 and current.obstacle_count > 0:
            next_obs = max(0, current.obstacle_count - 1)

        target_cap = compute_dynamic_carrying_capacity(current, state)
        fill_ratio = state.population / max(1, current.max_population)
        if current.max_population < target_cap:
            step_up = 6 if (fill_ratio >= 0.88 and state.mean_drive <= 0.16) else 4
            next_cap = min(target_cap, current.max_population + step_up)
        elif current.max_population > target_cap:
            step_down = 5 if current.active_event in ("snowball_earth", "meteor_impact") else 3
            next_cap = max(target_cap, current.max_population - step_down)
        else:
            next_cap = current.max_population

        next_nutrients = current.max_nutrients
        nut_floor = max(40, int(next_cap * 0.42))
        is_expansion = current.active_event in ("oxygen_surge", "cambrian_explosion")
        nut_ceiling = (
            max(nut_floor + 6, int(next_cap * 0.75))
            if (is_expansion or next_cap < 120)
            else max(nut_floor + 6, int(next_cap * 0.45))
        )
        if (
            current.max_nutrients < nut_floor
            and fill_ratio >= 0.85
            and current.active_event not in ("snowball_earth", "meteor_impact")
        ):
            next_nutrients = min(nut_floor, current.max_nutrients + 2)
        elif (
            fill_ratio >= 0.85
            and state.mean_drive <= 0.20
            and not is_expansion
            and current.max_nutrients > nut_floor
        ):
            next_nutrients = max(nut_floor, current.max_nutrients - 2)
        elif (
            next_cap > current.max_population
            and fill_ratio >= 0.88
            and state.mean_drive <= 0.16
            and (state.occupied_zones >= 2 or state.map_elites_coverage >= 0.50)
            and current.active_event not in ("snowball_earth", "meteor_impact")
            and current.max_nutrients < nut_ceiling
        ):
            next_nutrients = min(MAX_NUTRIENTS_CAP, current.max_nutrients + 2)

        next_grad = current.temp_gradient_x
        if fill_ratio >= 0.85 and state.mean_drive <= 0.20:
            if state.epoch % 4 == 0 and abs(next_grad) >= 0.008:
                next_grad = -next_grad
            next_grad = round(_clamp(next_grad + rng.uniform(-0.006, 0.006), -0.025, 0.025), 4)
        else:
            next_grad = round(_clamp(next_grad + rng.uniform(-0.003, 0.003), -0.022, 0.022), 4)

        next_w, next_h = compute_dynamic_arena_size(current, state)
        return EnvironmentParameters(
            base_temp=current.base_temp,
            temp_gradient_x=next_grad,
            max_nutrients=next_nutrients,
            nutrient_energy=current.nutrient_energy,
            viscosity=max(0.45, round(current.viscosity - (0.015 if mature_marine else 0.0), 3)),
            ground_friction=min(0.50, round(current.ground_friction + (0.015 if mature_marine else 0.0), 3)),
            gravity=min(0.45, round(current.gravity + (0.012 if mature_marine else 0.0), 3)),
            desiccation_hazard=min(0.0025, round(current.desiccation_hazard + (0.00015 if mature_marine else 0.0), 5)),
            active_event=current.active_event,
            event_stage=current.event_stage,
            mutation_rate_boost=current.mutation_rate_boost,
            metabolic_efficiency_scale=current.metabolic_efficiency_scale,
            environment_volatility=current.environment_volatility,
            obstacle_count=next_obs,
            max_population=next_cap,
            arena_width=next_w,
            arena_height=next_h,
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
            keep_event = proposed.active_event in ("oxygen_surge", "cambrian_explosion")
            return EnvironmentParameters(
                temp_gradient_x=_clamp(proposed.temp_gradient_x, -0.02, 0.02),
                max_nutrients=max(36, proposed.max_nutrients),
                nutrient_energy=max(0.45, proposed.nutrient_energy),
                viscosity=_clamp(proposed.viscosity, 0.4, 0.9),
                ground_friction=min(0.35, proposed.ground_friction),
                gravity=min(0.3, proposed.gravity),
                desiccation_hazard=min(0.002, proposed.desiccation_hazard),
                active_event=proposed.active_event if keep_event else "none",
                event_stage=proposed.event_stage if keep_event else 1,
                mutation_rate_boost=proposed.mutation_rate_boost if keep_event else 1.0,
                metabolic_efficiency_scale=min(1.0, proposed.metabolic_efficiency_scale) if keep_event else 1.0,
                environment_volatility=proposed.environment_volatility if keep_event else 0.0,
                obstacle_count=0,
                max_population=max(40, proposed.max_population),
                arena_width=proposed.arena_width,
                arena_height=proposed.arena_height,
            )
        return proposed


@dataclass
class EventRecommendation:
    """Actionable recommendation on whether to hold or trigger a macro-evolutionary event."""

    action: str  # "hold" | "trigger" | "clear"
    event: str | None
    command: str
    reason: str

    def to_dict(self) -> dict[str, object]:
        return {
            "action": self.action,
            "event": self.event,
            "command": self.command,
            "reason": self.reason,
        }


EVENT_COMMANDS: dict[str, str] = {
    "cambrian_explosion": "カンブリア爆発",
    "snowball_earth": "スノーボールアース",
    "meteor_impact": "隕石衝突",
    "oxygen_surge": "大酸化",
    "climate_oscillation": "気候変動",
    "tidal_shallows": "干潟",
    "terrestrial_bloom": "植物上陸",
}


def advise_macro_event(
    *,
    stagnation_streak: int,
    env_params: EnvironmentParameters,
    population: int,
    genetic_diversity: float,
    map_elites_coverage: float,
    unseen_survival_rate: float,
    reversal_learning_advantage: float,
    goal_conflict_score: float,
    predator_count: int | None = None,
    isolation_blocks: int | None = None,
    foraging_alignment: float | None = None,
) -> EventRecommendation:
    """Diagnose current metrics and advise whether to hold or apply a biological-history event."""
    # 1. Extinction / severe stress guard
    if population < 12 or unseen_survival_rate < 0.6:
        if env_params.active_event in ("snowball_earth", "meteor_impact", "terrestrial_bloom"):
            return EventRecommendation(
                action="clear",
                event=None,
                command="イベント解除",
                reason=(
                    f"生存個体数({population})または未知環境生存率({unseen_survival_rate:.2f})が低下しているため、"
                    f"現在の高負荷イベント({env_params.active_event})を解除して回復を優先すべきです。"
                ),
            )
        if env_params.active_event == "oxygen_surge":
            if env_params.event_stage < 3:
                next_stage = env_params.event_stage + 1
                return EventRecommendation(
                    action="intensify",
                    event="oxygen_surge",
                    command="さらに変化",
                    reason=(
                        f"現在「大酸化」(Stage {env_params.event_stage})が発動中ですが個体数({population})がまだ少ないため、"
                        f"代謝効率と栄養をさらに強化する「さらに変化」(Stage {next_stage})を推奨します。"
                    ),
                )
            return EventRecommendation(
                action="hold",
                event=None,
                command="そのまま維持（返信不要）",
                reason=(
                    f"「大酸化」は最大段階(Stage {env_params.event_stage})で発動中のため、"
                    "このまま回復を見守ることを推奨します。"
                ),
            )
        return EventRecommendation(
            action="trigger",
            event="oxygen_surge",
            command=EVENT_COMMANDS["oxygen_surge"],
            reason=(
                f"生存個体数({population})または未知環境生存率({unseen_survival_rate:.2f})が低下しているため、"
                "代謝効率を改善して栄養を補う「大酸化」を推奨します。"
            ),
        )

    # 2. If an event is active, consider stage progression ("further change"), switching, or clearing
    if env_params.active_event != "none":
        if env_params.active_event == "cambrian_explosion" and reversal_learning_advantage < 0.005 and stagnation_streak >= 1:
            return EventRecommendation(
                action="trigger",
                event="climate_oscillation",
                command=EVENT_COMMANDS["climate_oscillation"],
                reason=(
                    f"現在の「カンブリア爆発」下で逆転学習優位性({reversal_learning_advantage:+.4f})が伸び悩んでおり、"
                    "環境変動を与えて生涯学習の活用を促す「気候変動」への切り替えを推奨します。"
                ),
            )
        if stagnation_streak >= 1 and env_params.event_stage < 3:
            next_stage = env_params.event_stage + 1
            return EventRecommendation(
                action="intensify",
                event=env_params.active_event,
                command="さらに変化",
                reason=(
                    f"イベント({env_params.active_event} / Stage {env_params.event_stage})で停滞({stagnation_streak})が見られるため、"
                    f"効果を一段階強める「さらに変化」(Stage {next_stage})を推奨します。"
                ),
            )
        if stagnation_streak >= 2:
            return EventRecommendation(
                action="clear",
                event=None,
                command="イベント解除",
                reason=(
                    f"イベント({env_params.active_event} / Stage {env_params.event_stage})継続中に停滞が{stagnation_streak}エポック続いているため、"
                    "いったん「イベント解除」して次の適応フェーズへ移ることを推奨します。"
                ),
            )
        if env_params.active_event == "terrestrial_bloom" and (
            (predator_count is not None and predator_count == 0) or genetic_diversity < 0.70
        ):
            return EventRecommendation(
                action="trigger",
                event="tidal_shallows",
                command=EVENT_COMMANDS["tidal_shallows"],
                reason=(
                    f"「植物上陸」下で多様性({genetic_diversity:.2f})または捕食生態({predator_count})が縮小しているため、"
                    "境界ニッチと種分化を促す「干潟」への切り替えを推奨します。"
                ),
            )
        if (
            foraging_alignment is not None
            and foraging_alignment < 0.0
            and population >= 60
            and env_params.max_nutrients > 80
        ):
            return EventRecommendation(
                action="adjust",
                event=None,
                command="栄養減",
                reason=(
                    f"個体数({population})が十分ある状態で目標追跡度({foraging_alignment:+.4f})が負に傾いているため、"
                    "無目的移動を抑えて採餌淘汰圧を強める「栄養減」を推奨します。"
                ),
            )
        if (
            predator_count is not None
            and isolation_blocks is not None
            and predator_count == 0
            and isolation_blocks == 0
            and env_params.active_event != "tidal_shallows"
        ):
            return EventRecommendation(
                action="trigger",
                event="tidal_shallows",
                command=EVENT_COMMANDS["tidal_shallows"],
                reason=(
                    "捕食個体(0)と生殖的隔離(0)がともに消失し単一化が進んでいるため、"
                    "環境境界を作って再分化を促す「干潟」を推奨します。"
                ),
            )
        return EventRecommendation(
            action="hold",
            event=None,
            command="そのまま放置（返信不要）",
            reason=(
                f"現在のイベント({env_params.active_event} / Stage {env_params.event_stage})が機能しており、"
                f"生存率({unseen_survival_rate:.2f})・停滞連続数({stagnation_streak})ともに安定しているため現行維持を推奨します。"
            ),
        )

    # 3. No active event: choose intervention only when metrics indicate a clear bottleneck
    if reversal_learning_advantage < 0.005 and (stagnation_streak >= 1 or genetic_diversity < 0.35):
        return EventRecommendation(
            action="trigger",
            event="climate_oscillation",
            command=EVENT_COMMANDS["climate_oscillation"],
            reason=(
                f"逆転学習の優位性({reversal_learning_advantage:+.4f})が小さく、固定回路依存が強いため、"
                "環境変動で生涯学習を誘導する「気候変動」を推奨します。"
            ),
        )

    if genetic_diversity < 0.30 or map_elites_coverage < 0.50:
        return EventRecommendation(
            action="trigger",
            event="cambrian_explosion",
            command=EVENT_COMMANDS["cambrian_explosion"],
            reason=(
                f"遺伝的多様性({genetic_diversity:.3f})またはカバレッジ({map_elites_coverage:.2f})が低いため、"
                "変異率と収容力を広げる「カンブリア爆発」を推奨します。"
            ),
        )

    if env_params.gravity < 0.20 and unseen_survival_rate >= 0.90 and goal_conflict_score >= 0.65 and stagnation_streak >= 2:
        return EventRecommendation(
            action="trigger",
            event="tidal_shallows",
            command=EVENT_COMMANDS["tidal_shallows"],
            reason=(
                f"海洋適応が安定(生存率={unseen_survival_rate:.2f}, 競合スコア={goal_conflict_score:.2f})しているため、"
                "浅瀬・陸上進出へ段階移行する「干潟」を推奨します。"
            ),
        )

    if 0.20 <= env_params.gravity < 0.50 and unseen_survival_rate >= 0.85 and stagnation_streak >= 2:
        return EventRecommendation(
            action="trigger",
            event="terrestrial_bloom",
            command=EVENT_COMMANDS["terrestrial_bloom"],
            reason=(
                f"浅瀬環境での適応が安定(生存率={unseen_survival_rate:.2f})しているため、"
                "本格的な陸上適応を促す「植物上陸」を推奨します。"
            ),
        )

    if population >= 80 and unseen_survival_rate >= 0.95 and reversal_learning_advantage < 0.002:
        nutrient_note = (
            f"（現在 max_nutrients={env_params.max_nutrients} と栄養が豊富なため、あわせて `栄養減` も有効です）"
            if env_params.max_nutrients >= 100
            else ""
        )
        return EventRecommendation(
            action="trigger",
            event="climate_oscillation",
            command=EVENT_COMMANDS["climate_oscillation"],
            reason=(
                f"個体数({population})・生存率({unseen_survival_rate:.2f})は十分ですが逆転学習優位性({reversal_learning_advantage:+.4f})が伸び悩んでいるため、"
                f"環境変動で生涯学習と高度な操舵を引き出す「気候変動」を推奨します{nutrient_note}。"
            ),
        )

    if (
        population >= 80
        and env_params.gravity < 0.50
        and unseen_survival_rate >= 0.95
        and map_elites_coverage >= 0.70
        and stagnation_streak >= 1
    ):
        return EventRecommendation(
            action="trigger",
            event="tidal_shallows",
            command=EVENT_COMMANDS["tidal_shallows"],
            reason=(
                f"高密度({population}体)・高カバレッジ({map_elites_coverage:.2f})に達しているため、"
                "付属肢の分化と陸上進出を促す「干潟」を推奨します。"
            ),
        )

    return EventRecommendation(
        action="hold",
        event=None,
        command="そのまま放置（返信不要）",
        reason=(
            f"多様性({genetic_diversity:.3f})・未知環境生存率({unseen_survival_rate:.2f})・"
            f"目標競合スコア({goal_conflict_score:.2f})が良好に推移しているため、このまま放置して観察を続けることを推奨します。"
        ),
    )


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
