"""Core homeostatic and reproductive physiology primitives."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable


@dataclass(frozen=True)
class PhysiologyConfig:
    """Parameters governing internal physiological regulation and reproduction."""

    optimal_energy: float = 0.7
    optimal_temp: float = 0.5
    optimal_integrity: float = 1.0
    max_energy: float = 1.0
    basal_metabolism: float = 0.005
    max_age: int = 2000
    reproduction_energy_threshold: float = 0.85
    reproduction_cost: float = 0.40
    thermal_transfer_rate: float = 0.1
    integrity_recovery_rate: float = 0.002
    maturation_age: int = 80
    min_reproduction_age: int = 0

    def effective_max_age(
        self,
        body_size: float = 1.0,
        metabolic_multiplier: float = 1.0,
        lifespan_scale: float = 1.0,
    ) -> int:
        """Compute individual lifespan from allometric body size, metabolic rate, and genetics."""
        size_factor = min(1.5, max(0.75, 0.85 + 0.20 * body_size))
        rate_factor = min(1.3, max(0.65, 1.0 / (0.60 + 0.40 * max(0.3, metabolic_multiplier))))
        genetic_factor = min(2.0, max(0.5, lifespan_scale))
        return max(50, int(round(self.max_age * size_factor * rate_factor * genetic_factor)))


@dataclass
class HomeostaticState:
    """Tracks an organism's internal state, homeostatic drive, and reproductive readiness."""

    energy: float = 0.6
    temperature: float = 0.5
    integrity: float = 1.0
    age: int = 0
    offspring_count: int = 0
    generation: int = 0
    genome: dict[str, float] | None = field(default=None)

    def step_metabolism(self, movement_cost: float = 0.0, config: PhysiologyConfig = PhysiologyConfig()) -> None:
        """Advance one simulation tick with basal and movement energy expenditure."""
        self.age += 1
        self.energy = max(0.0, self.energy - config.basal_metabolism - max(0.0, movement_cost))

    def consume_nutrient(self, amount: float, config: PhysiologyConfig = PhysiologyConfig()) -> float:
        """Absorb nutrient energy up to max_energy and return the gained amount."""
        if amount <= 0.0 or not self.is_alive(config):
            return 0.0
        before = self.energy
        self.energy = min(config.max_energy, self.energy + amount)
        return self.energy - before

    def apply_environmental_effects(
        self,
        ambient_temp: float,
        hazard: float = 0.0,
        config: PhysiologyConfig = PhysiologyConfig(),
    ) -> None:
        """Update internal temperature toward ambient and apply hazard damage or recovery."""
        self.temperature += config.thermal_transfer_rate * (ambient_temp - self.temperature)
        if hazard > 0.0:
            self.integrity = max(0.0, self.integrity - hazard)
        elif self.energy > config.basal_metabolism and self.integrity < config.optimal_integrity:
            self.integrity = min(config.optimal_integrity, self.integrity + config.integrity_recovery_rate)

    def homeostatic_drive(self, config: PhysiologyConfig = PhysiologyConfig()) -> float:
        """Compute squared deviation from optimal physiological set-points."""
        d_energy = self.energy - config.optimal_energy
        d_temp = self.temperature - config.optimal_temp
        d_integrity = self.integrity - config.optimal_integrity
        return d_energy * d_energy + d_temp * d_temp + d_integrity * d_integrity

    def fitness_score(self, config: PhysiologyConfig = PhysiologyConfig()) -> float:
        """Compute non-negative survival fitness from homeostatic stability and energy."""
        if not self.is_alive(config):
            return 0.0
        return 1.0 / (1.0 + self.homeostatic_drive(config)) + 0.25 * self.energy

    def is_alive(self, config: PhysiologyConfig = PhysiologyConfig()) -> bool:
        """Return False if energy/integrity depleted or lifespan exceeded."""
        return self.energy > 0.0 and self.integrity > 0.0 and self.age < config.max_age

    def maturity(self, config: PhysiologyConfig = PhysiologyConfig()) -> float:
        """Return somatic growth factor in [0.45, 1.0] as organism ages toward maturation."""
        if config.maturation_age <= 0:
            return 1.0
        ratio = min(1.0, max(0.0, self.age / config.maturation_age))
        return 0.45 + 0.55 * ratio

    def can_reproduce(self, config: PhysiologyConfig = PhysiologyConfig()) -> bool:
        """Return True when the organism has surplus energy and reached reproductive age."""
        return (
            self.is_alive(config)
            and self.age >= config.min_reproduction_age
            and self.energy >= config.reproduction_energy_threshold
        )

    def spawn_offspring(
        self,
        config: PhysiologyConfig = PhysiologyConfig(),
        mutate_fn: Callable[[dict[str, float]], dict[str, float]] | None = None,
    ) -> HomeostaticState | None:
        """Consume reproductive energy and return a new offspring state if eligible."""
        if not self.can_reproduce(config):
            return None
        self.energy = max(0.0, self.energy - config.reproduction_cost)
        self.offspring_count += 1
        child_genome: dict[str, float] | None = None
        if self.genome is not None:
            copied = dict(self.genome)
            child_genome = mutate_fn(copied) if mutate_fn is not None else copied
        return HomeostaticState(
            energy=min(config.max_energy, config.reproduction_cost),
            temperature=self.temperature,
            integrity=config.optimal_integrity,
            age=0,
            offspring_count=0,
            generation=self.generation + 1,
            genome=child_genome,
        )

    def reproduce(self, config: PhysiologyConfig = PhysiologyConfig()) -> bool:
        """Consume reproductive energy cost and increment offspring count if eligible."""
        return self.spawn_offspring(config) is not None

    def to_dict(self) -> dict[str, object]:
        return {
            "energy": self.energy,
            "temperature": self.temperature,
            "integrity": self.integrity,
            "age": self.age,
            "offspring_count": self.offspring_count,
            "generation": self.generation,
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> HomeostaticState:
        return cls(
            energy=float(data.get("energy", 0.6)),  # type: ignore[arg-type]
            temperature=float(data.get("temperature", 0.5)),  # type: ignore[arg-type]
            integrity=float(data.get("integrity", 1.0)),  # type: ignore[arg-type]
            age=int(data.get("age", 0)),  # type: ignore[arg-type]
            offspring_count=int(data.get("offspring_count", 0)),  # type: ignore[arg-type]
            generation=int(data.get("generation", 0)),  # type: ignore[arg-type]
        )
