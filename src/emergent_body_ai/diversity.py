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


def resolve_predation(
    predator_size: float,
    predator_trait: float,
    predator_state: HomeostaticState,
    prey_size: float,
    prey_armor: float,
    prey_state: HomeostaticState,
    phys_cfg: PhysiologyConfig = PhysiologyConfig(),
) -> float:
    """Resolve one predator-prey contact event. Returns energy gained by predator."""
    if predator_trait < 0.35:
        return 0.0
    if not (predator_state.is_alive(phys_cfg) and prey_state.is_alive(phys_cfg)):
        return 0.0
    attack_power = predator_size * (1.0 + predator_trait)
    defense_power = prey_size * (1.1 + 0.4 * prey_armor)
    if attack_power <= defense_power:
        return 0.0

    damage = 0.25 * (1.0 - 0.5 * min(1.0, max(0.0, prey_armor)))
    prey_state.integrity = max(0.0, prey_state.integrity - damage)
    stolen = min(0.25, prey_state.energy * 0.5)
    prey_state.energy = max(0.0, prey_state.energy - stolen)
    return predator_state.consume_nutrient(stolen, phys_cfg)
