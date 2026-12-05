"""Core homeostatic and reproductive physiology primitives."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PhysiologyConfig:
    """Parameters governing internal physiological regulation and reproduction."""

    optimal_energy: float = 0.7
    optimal_temp: float = 0.5
    optimal_integrity: float = 1.0
    basal_metabolism: float = 0.005
    max_age: int = 2000
    reproduction_energy_threshold: float = 0.85
    reproduction_cost: float = 0.40


@dataclass
class HomeostaticState:
    """Tracks an organism's internal state, homeostatic drive, and reproductive readiness."""

    energy: float = 0.6
    temperature: float = 0.5
    integrity: float = 1.0
    age: int = 0
    offspring_count: int = 0

    def step_metabolism(self, movement_cost: float = 0.0, config: PhysiologyConfig = PhysiologyConfig()) -> None:
        """Advance one simulation tick with basal and movement energy expenditure."""
        self.age += 1
        self.energy = max(0.0, self.energy - config.basal_metabolism - max(0.0, movement_cost))

    def homeostatic_drive(self, config: PhysiologyConfig = PhysiologyConfig()) -> float:
        """Compute squared deviation from optimal physiological set-points."""
        d_energy = self.energy - config.optimal_energy
        d_temp = self.temperature - config.optimal_temp
        d_integrity = self.integrity - config.optimal_integrity
        return d_energy * d_energy + d_temp * d_temp + d_integrity * d_integrity

    def is_alive(self, config: PhysiologyConfig = PhysiologyConfig()) -> bool:
        """Return False if energy/integrity depleted or lifespan exceeded."""
        return self.energy > 0.0 and self.integrity > 0.0 and self.age < config.max_age

    def can_reproduce(self, config: PhysiologyConfig = PhysiologyConfig()) -> bool:
        """Return True when the organism has surplus energy to reproduce."""
        return self.is_alive(config) and self.energy >= config.reproduction_energy_threshold

    def reproduce(self, config: PhysiologyConfig = PhysiologyConfig()) -> bool:
        """Consume reproductive energy cost and increment offspring count if eligible."""
        if not self.can_reproduce(config):
            return False
        self.energy = max(0.0, self.energy - config.reproduction_cost)
        self.offspring_count += 1
        return True
