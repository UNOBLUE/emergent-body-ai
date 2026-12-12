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


@dataclass
class Obstacle:
    """A physical obstacle (rock/reef/barrier) in 2D space."""

    x: float
    y: float
    radius: float = 1.1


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
    obstacle_count: int = 0
    spatial_biomes: bool = False


@dataclass
class Environment2D:
    """2D continuous space with nutrient patches, obstacles, and spatial temperature gradient."""

    config: EnvironmentConfig = field(default_factory=EnvironmentConfig)
    nutrients: list[NutrientSource] = field(default_factory=list)
    obstacles: list[Obstacle] = field(default_factory=list)

    def spawn_nutrients(self, rng: random.Random, count: int | None = None) -> None:
        """Populate nutrient patches up to max_nutrients, preserving per-zone balance when spatial_biomes=True."""
        target = self.config.max_nutrients if count is None else count
        if not self.config.spatial_biomes:
            while len(self.nutrients) < target:
                self.nutrients.append(
                    NutrientSource(
                        x=rng.uniform(1.0, self.config.width - 1.0),
                        y=rng.uniform(1.0, self.config.height - 1.0),
                        amount=self.config.nutrient_energy,
                    )
                )
            return

        # Per-zone carrying quotas so uneaten terrestrial patches never starve marine organisms
        w = self.config.width
        h = self.config.height
        marine_cap = max(1, int(round(target * 0.45)))
        shallows_cap = max(1, int(round(target * 0.25)))
        terrestrial_cap = max(1, target - marine_cap - shallows_cap)

        zone_bounds = {
            "marine": (1.0, max(1.5, 0.42 * w - 0.2), marine_cap),
            "shallows": (0.42 * w + 0.2, max(0.42 * w + 0.5, 0.68 * w - 0.2), shallows_cap),
            "terrestrial": (0.68 * w + 0.2, max(0.68 * w + 0.5, w - 1.0), terrestrial_cap),
        }
        counts = {"marine": 0, "shallows": 0, "terrestrial": 0}
        for n in self.nutrients:
            z = self.zone_at(n.x, n.y)
            if z in counts:
                counts[z] += 1

        for z_name, (x_low, x_high, z_cap) in zone_bounds.items():
            while counts[z_name] < z_cap and len(self.nutrients) < target:
                self.nutrients.append(
                    NutrientSource(
                        x=rng.uniform(x_low, x_high),
                        y=rng.uniform(1.0, h - 1.0),
                        amount=self.config.nutrient_energy,
                    )
                )
                counts[z_name] += 1

    def clamp_position(self, x: float, y: float) -> tuple[float, float]:
        """Keep coordinates inside arena bounds."""
        cx = min(max(0.0, x), self.config.width)
        cy = min(max(0.0, y), self.config.height)
        return cx, cy

    def zone_at(self, x: float, y: float) -> str:
        """Return ecological zone ('marine', 'shallows', 'terrestrial') at (x, y)."""
        if not self.config.spatial_biomes:
            return self.config.biome
        ratio = x / max(1e-6, self.config.width)
        if ratio < 0.42:
            return "marine"
        if ratio < 0.68:
            return "shallows"
        return "terrestrial"

    def local_physics_at(self, x: float, y: float) -> tuple[float, float, float, float]:
        """Return (viscosity, ground_friction, gravity, desiccation_hazard) at (x, y)."""
        if not self.config.spatial_biomes:
            return (
                self.config.viscosity,
                self.config.ground_friction,
                self.config.gravity,
                self.config.desiccation_hazard,
            )
        zone = self.zone_at(x, y)
        if zone == "marine":
            return (max(0.70, self.config.viscosity), 0.02, 0.05, 0.0)
        if zone == "shallows":
            return (0.50, 0.38, 0.35, max(0.0012, self.config.desiccation_hazard * 0.6))
        # terrestrial
        return (0.20, 0.72, 0.80, max(0.0035, self.config.desiccation_hazard * 1.5))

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

    def spawn_obstacles(self, rng: random.Random, count: int | None = None) -> None:
        """Adjust physical obstacles to match target count."""
        target = max(0, self.config.obstacle_count if count is None else count)
        if len(self.obstacles) > target:
            self.obstacles = self.obstacles[:target]
            return
        while len(self.obstacles) < target:
            self.obstacles.append(
                Obstacle(
                    x=rng.uniform(2.0, self.config.width - 2.0),
                    y=rng.uniform(2.0, self.config.height - 2.0),
                    radius=rng.uniform(0.85, 1.35),
                )
            )

    def nearest_obstacle_at(self, x: float, y: float) -> tuple[float, float, float]:
        """Return unit direction (dx, dy) toward nearest obstacle and proximity signal."""
        if not self.obstacles:
            return 0.0, 0.0, 0.0
        nearest = min(
            self.obstacles,
            key=lambda o: (o.x - x) * (o.x - x) + (o.y - y) * (o.y - y),
        )
        dx = nearest.x - x
        dy = nearest.y - y
        dist = math.hypot(dx, dy)
        surface_dist = max(0.0, dist - nearest.radius)
        proximity = max(0.0, (2.0 - surface_dist) / 2.0) if surface_dist < 2.0 else 0.0
        if dist < 1e-9:
            return 0.0, 0.0, 1.0
        return dx / dist, dy / dist, proximity

    def resolve_obstacle_collision(
        self,
        x: float,
        y: float,
        body_radius: float = 0.25,
    ) -> tuple[float, float, float]:
        """Push coordinates out of any overlapping obstacle and return (nx, ny, impact)."""
        nx, ny = x, y
        impact = 0.0
        for obs in self.obstacles:
            dx = nx - obs.x
            dy = ny - obs.y
            dist = math.hypot(dx, dy)
            min_dist = obs.radius + body_radius
            if dist < min_dist:
                if dist < 1e-9:
                    nx = obs.x + min_dist
                    ny = obs.y
                else:
                    nx = obs.x + (dx / dist) * min_dist
                    ny = obs.y + (dy / dist) * min_dist
                impact = max(impact, min(1.0, (min_dist - dist) / max(0.1, min_dist)))
        cx, cy = self.clamp_position(nx, ny)
        return cx, cy, impact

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
                biome=self.config.biome,
                viscosity=self.config.viscosity,
                ground_friction=self.config.ground_friction,
                gravity=self.config.gravity,
                desiccation_hazard=self.config.desiccation_hazard,
                obstacle_count=self.config.obstacle_count,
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
            obstacle_count=self.config.obstacle_count,
        )
