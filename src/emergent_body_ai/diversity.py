"""Diversity preservation (MAP-Elites) and predator-prey ecological interactions."""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from emergent_body_ai.genome import Genome
from emergent_body_ai.physiology import HomeostaticState, PhysiologyConfig


@dataclass
class ArchiveEntry:
    """Elite individual stored in a MAP-Elites behavioral-morphological niche."""

    genome: Genome
    fitness: float


@dataclass
class MAPElitesArchive:
    """2D MAP-Elites grid preserving diverse body-brain niches."""

    bins_x: int = 5
    bins_y: int = 5
    cells: dict[tuple[int, int], ArchiveEntry] = field(default_factory=dict)

    def _bin_index(self, val: float, num_bins: int) -> int:
        clamped = min(0.999999, max(0.0, val))
        return int(clamped * num_bins)

    def update(
        self,
        genome: Genome,
        fitness: float,
        desc_x: float,
        desc_y: float,
    ) -> bool:
        """Insert or replace niche elite if fitness improves. Returns True if updated."""
        bx = self._bin_index(desc_x, self.bins_x)
        by = self._bin_index(desc_y, self.bins_y)
        key = (bx, by)
        existing = self.cells.get(key)
        if existing is None or fitness > existing.fitness:
            self.cells[key] = ArchiveEntry(genome=genome.copy(), fitness=fitness)
            return True
        return False

    def coverage(self) -> float:
        """Fraction of morphological-behavioral niches occupied."""
        total = max(1, self.bins_x * self.bins_y)
        return len(self.cells) / total

    def qd_score(self) -> float:
        """Sum of elite fitnesses across all occupied niches."""
        return sum(entry.fitness for entry in self.cells.values())

    def sample_genome(self, rng: random.Random) -> Genome | None:
        """Uniformly sample an elite genome from occupied niches."""
        if not self.cells:
            return None
        key = rng.choice(list(self.cells.keys()))
        return self.cells[key].genome.copy()

    def to_dict(self) -> dict[str, object]:
        return {
            "bins_x": self.bins_x,
            "bins_y": self.bins_y,
            "cells": {
                f"{bx},{by}": {
                    "fitness": entry.fitness,
                    "genome": entry.genome.to_dict(),
                }
                for (bx, by), entry in self.cells.items()
            },
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> MAPElitesArchive:
        archive = cls(
            bins_x=int(data.get("bins_x", 5)),  # type: ignore[arg-type]
            bins_y=int(data.get("bins_y", 5)),  # type: ignore[arg-type]
        )
        raw_cells = data.get("cells", {})
        if isinstance(raw_cells, dict):
            for key_str, val in raw_cells.items():
                bx_s, by_s = str(key_str).split(",")
                archive.cells[(int(bx_s), int(by_s))] = ArchiveEntry(
                    genome=Genome.from_dict(val["genome"]),
                    fitness=float(val["fitness"]),
                )
        return archive


def plant_forage_efficiency(predation_trait: float) -> float:
    """Return digestive efficiency for plant/nutrient patches based on predation specialization.

    Herbivores (predation_trait ~ 0) absorb 100%; specialized carnivores (predation_trait ~ 1)
    absorb only 15%, creating a natural trophic trade-off between grazing and hunting.
    """
    return max(0.15, min(1.0, 1.0 - 0.85 * max(0.0, predation_trait)))


def resolve_predation(
    predator_size: float,
    predator_trait: float,
    predator_state: HomeostaticState,
    prey_size: float,
    prey_armor: float,
    prey_state: HomeostaticState,
    phys_cfg: PhysiologyConfig = PhysiologyConfig(),
) -> float:
    """Resolve one predator-prey contact event with realistic attack cost and biomass yield.

    Returns net energy gained by the predator (0.0 if predation fails).
    """
    if predator_trait < 0.35:
        return 0.0
    if not (predator_state.is_alive(phys_cfg) and prey_state.is_alive(phys_cfg)):
        return 0.0

    # Attacking larger prey requires more energy regardless of outcome
    size_ratio = prey_size / max(0.2, predator_size)
    attack_cost = min(predator_state.energy * 0.20, 0.012 + 0.014 * size_ratio)
    predator_state.energy = max(0.0, predator_state.energy - attack_cost)

    attack_power = predator_size * (1.0 + predator_trait)
    defense_power = prey_size * (1.1 + 0.4 * prey_armor)
    if attack_power <= defense_power:
        return 0.0

    damage = 0.25 * (1.0 - 0.5 * min(1.0, max(0.0, prey_armor)))
    prey_state.integrity = max(0.0, prey_state.integrity - damage)
    # Energy gained scales with both prey's stored energy and physical biomass
    stolen = min(prey_state.energy * 0.60, 0.55)
    prey_state.energy = max(0.0, prey_state.energy - stolen)
    biomass_yield = 0.08 * min(3.0, max(0.2, prey_size)) * (damage / 0.25)
    return predator_state.consume_nutrient(stolen + biomass_yield, phys_cfg)
