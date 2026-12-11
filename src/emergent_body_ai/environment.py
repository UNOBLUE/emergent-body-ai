"""Lightweight 2D continuous environment with nutrients and thermal gradients."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field


@dataclass
class NutrientSource:
    """A localized nutrient patch in 2D space."""

    x: float
    y: float
    amount: float = 0.35
    radius: float = 1.2


@dataclass(frozen=True)
class SensoryReading:
    """Local environmental sensory inputs perceived at an organism's position."""

    chemical_dx: float
    chemical_dy: float
    chemical_intensity: float
    ambient_temperature: float
    temp_gradient_x: float
    temp_gradient_y: float


@dataclass(frozen=True)
class EnvironmentConfig:
    """Configuration for the 2D continuous simulation arena."""

    width: float = 20.0
    height: float = 20.0
    base_temp: float = 0.5
    temp_gradient_x: float = 0.015
    max_nutrients: int = 8
    nutrient_energy: float = 0.35
    biome: str = "ocean"
    viscosity: float = 0.85
    ground_friction: float = 0.0
    gravity: float = 0.0
    desiccation_hazard: float = 0.0


@dataclass
class Environment2D:
    """2D continuous space with nutrient patches and spatial temperature gradient."""

    config: EnvironmentConfig = field(default_factory=EnvironmentConfig)
    nutrients: list[NutrientSource] = field(default_factory=list)

    def spawn_nutrients(self, rng: random.Random, count: int | None = None) -> None:
        """Populate nutrient patches up to max_nutrients."""
        target = self.config.max_nutrients if count is None else count
        while len(self.nutrients) < target:
            self.nutrients.append(
                NutrientSource(
                    x=rng.uniform(1.0, self.config.width - 1.0),
                    y=rng.uniform(1.0, self.config.height - 1.0),
                    amount=self.config.nutrient_energy,
                )
            )

    def clamp_position(self, x: float, y: float) -> tuple[float, float]:
        """Keep coordinates inside arena bounds."""
        cx = min(max(0.0, x), self.config.width)
        cy = min(max(0.0, y), self.config.height)
        return cx, cy

    def temperature_at(self, x: float, y: float, seasonal_offset: float = 0.0) -> float:
        """Return ambient temperature at (x, y) centered around base_temp plus seasonal shift."""
        mid_x = self.config.width / 2.0
        temp = self.config.base_temp + seasonal_offset + (x - mid_x) * self.config.temp_gradient_x
        return min(1.0, max(0.0, temp))

    def sense_at(self, x: float, y: float) -> SensoryReading:
        """Sample chemical and thermal sensory inputs at (x, y)."""
        chem_dx, chem_dy, chem_intensity = self.chemical_gradient_at(x, y)
        ambient = self.temperature_at(x, y)
        return SensoryReading(
            chemical_dx=chem_dx,
            chemical_dy=chem_dy,
            chemical_intensity=chem_intensity,
            ambient_temperature=ambient,
            temp_gradient_x=self.config.temp_gradient_x,
            temp_gradient_y=0.0,
        )

    def chemical_gradient_at(self, x: float, y: float) -> tuple[float, float, float]:
        """Return unit direction (dx, dy) toward nearest nutrient and signal intensity."""
        if not self.nutrients:
            return 0.0, 0.0, 0.0
        nearest = min(
            self.nutrients,
            key=lambda n: (n.x - x) * (n.x - x) + (n.y - y) * (n.y - y),
        )
        dx = nearest.x - x
        dy = nearest.y - y
        dist = math.hypot(dx, dy)
        if dist < 1e-9:
            return 0.0, 0.0, 1.0
        intensity = 1.0 / (1.0 + dist)
        return dx / dist, dy / dist, intensity

    def forage(self, x: float, y: float, reach: float = 1.2) -> float:
        """Consume any nutrient within reach and return total energy gained."""
        gained = 0.0
        remaining: list[NutrientSource] = []
        for n in self.nutrients:
            if math.hypot(n.x - x, n.y - y) <= max(reach, n.radius):
                gained += n.amount
            else:
                remaining.append(n)
        self.nutrients = remaining
        return gained

    def shift_environment(
        self,
        rng: random.Random,
        new_temp_gradient_x: float | None = None,
        relocate_fraction: float = 0.6,
    ) -> None:
        """Dynamically shift nutrient patches and optional thermal gradient."""
        if new_temp_gradient_x is not None:
            self.config = EnvironmentConfig(
                width=self.config.width,
                height=self.config.height,
                base_temp=self.config.base_temp,
                temp_gradient_x=new_temp_gradient_x,
                max_nutrients=self.config.max_nutrients,
                nutrient_energy=self.config.nutrient_energy,
            )
        if not self.nutrients:
            return
        num_shift = max(1, int(len(self.nutrients) * min(1.0, max(0.0, relocate_fraction))))
        for idx in range(num_shift):
            self.nutrients[idx] = NutrientSource(
                x=rng.uniform(1.0, self.config.width - 1.0),
                y=rng.uniform(1.0, self.config.height - 1.0),
                amount=self.config.nutrient_energy,
                radius=self.nutrients[idx].radius,
            )

    def set_biome(self, biome: str) -> None:
        """Transition environment physics and desiccation stress (ocean -> shallow -> land)."""
        presets = {
            "ocean": (0.85, 0.0, 0.0, 0.0),
            "shallow": (0.55, 0.35, 0.3, 0.0025),
            "land": (0.25, 0.75, 0.7, 0.006),
        }
        visc, friction, grav, hazard = presets.get(biome, presets["ocean"])
        self.config = EnvironmentConfig(
            width=self.config.width,
            height=self.config.height,
            base_temp=self.config.base_temp,
            temp_gradient_x=self.config.temp_gradient_x,
            max_nutrients=self.config.max_nutrients,
            nutrient_energy=self.config.nutrient_energy,
            biome=biome,
            viscosity=visc,
            ground_friction=friction,
            gravity=grav,
            desiccation_hazard=hazard,
        )
