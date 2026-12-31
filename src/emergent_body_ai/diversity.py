"""Diversity preservation (MAP-Elites) and predator-prey ecological interactions."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Sequence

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

    def sample_predator_genome(self, rng: random.Random, min_neurons: int = 0) -> Genome | None:
        """Sample a predator/omnivore elite (predation_trait >= 0.35), preferring evolved brain sizes."""
        preds = [entry for entry in self.cells.values() if entry.genome.predation_trait >= 0.35]
        if not preds:
            return None
        evolved = [entry for entry in preds if entry.genome.num_neurons >= min_neurons]
        if evolved:
            return rng.choice(evolved).genome.copy()
        preds.sort(key=lambda entry: entry.genome.num_neurons, reverse=True)
        top_half = preds[: max(1, (len(preds) + 1) // 2)]
        return rng.choice(top_half).genome.copy()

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


def trophic_guild(predation_trait: float) -> str:
    """Classify organism into herbivore, omnivore, or obligate carnivore."""
    if predation_trait < 0.35:
        return "herbivore"
    if predation_trait < 0.70:
        return "omnivore"
    return "carnivore"


def plant_forage_efficiency(predation_trait: float) -> float:
    """Return digestive efficiency for plant/nutrient patches across trophic guilds.

    - Herbivores (<0.35): 83% - 100% efficiency
    - Omnivores (0.35..0.70): 22% - 50% efficiency
    - Obligate carnivores (>=0.70): 0% efficiency (cannot digest plants)
    """
    t = max(0.0, predation_trait)
    if t >= 0.70:
        return 0.0
    if t >= 0.35:
        return max(0.20, 0.50 - 0.80 * (t - 0.35))
    return max(0.75, 1.0 - 0.50 * t)


def _energy_combat_factor(energy: float, threshold: float = 0.45) -> float:
    """Scale combat capability down when energy is below threshold; full power at or above threshold."""
    if energy >= threshold:
        return 1.0
    return max(0.30, max(0.0, energy) / threshold)


def resolve_predation(
    predator_size: float,
    predator_trait: float,
    predator_state: HomeostaticState,
    prey_size: float,
    prey_armor: float,
    prey_state: HomeostaticState,
    phys_cfg: PhysiologyConfig = PhysiologyConfig(),
    prey_nearby_allies: float = 0.0,
    prey_trait: float = 0.0,
) -> float:
    """Resolve one predator-prey contact event with thermodynamic loss on non-lethal bites.

    Non-lethal bites yield zero biomass and incur digestive/attack losses so mutual biting
    always yields a net-negative energy balance. Killing prey yields full remaining energy
    plus body biomass.
    """
    if predator_trait < 0.35:
        return 0.0
    if not (predator_state.is_alive(phys_cfg) and prey_state.is_alive(phys_cfg)):
        return 0.0

    # Attacking larger prey requires more energy regardless of outcome
    size_ratio = prey_size / max(0.2, predator_size)
    attack_cost = min(predator_state.energy * 0.28, 0.030 + 0.030 * size_ratio)
    predator_state.energy = max(0.0, predator_state.energy - attack_cost)

    # Textbook confusion/dilution effect: nearby visible moving bodies reduce strike effectiveness
    confusion_factor = 1.0 / (1.0 + 0.10 * min(4.0, max(0.0, float(prey_nearby_allies))))
    attack_power = (
        predator_size
        * (1.0 + predator_trait)
        * _energy_combat_factor(predator_state.energy)
        * confusion_factor
    )
    defense_power = prey_size * (1.1 + 0.4 * prey_armor) * _energy_combat_factor(prey_state.energy)
    if attack_power <= defense_power:
        return 0.0

    # Obligate carnivores digest meat more efficiently than omnivores;
    # carnivorous prey have tougher tissue/bioaccumulated toxins (lower digestibility),
    # though highly specialized apex predators handle them better than omnivores.
    meat_efficiency = 0.90 if predator_trait >= 0.70 else 0.70
    pt_clamped = min(1.0, max(0.0, predator_trait))
    prey_t_clamped = min(1.0, max(0.0, prey_trait))
    prey_digestibility = max(0.40, min(1.0, 1.0 - (0.45 - 0.20 * pt_clamped) * prey_t_clamped))

    # Damage scales with attack/defense power ratio; overwhelming size/power consumes prey completely
    power_ratio = attack_power / max(1e-6, defense_power)
    damage = min(1.0, max(0.15, 0.22 + 0.55 * (power_ratio - 1.0)))
    prey_state.integrity = max(0.0, prey_state.integrity - damage)

    if prey_state.integrity <= 0.0:
        stolen = prey_state.energy
        prey_state.energy = 0.0
        biomass_yield = 0.14 * min(3.0, max(0.2, prey_size))
        absorbed = (stolen + biomass_yield) * meat_efficiency * prey_digestibility
    else:
        # Non-lethal bite: no phantom biomass created, and digestive loss ensures net-negative sum
        stolen = min(prey_state.energy * 0.50, 0.45) * min(1.0, damage / 0.30)
        prey_state.energy = max(0.0, prey_state.energy - stolen)
        absorbed = stolen * meat_efficiency * prey_digestibility

    return predator_state.consume_nutrient(absorbed, phys_cfg)


def evaluate_cognitive_niches(
    population: list[tuple[Genome, float]],
    bins_x: int = 5,
    bins_y: int = 5,
) -> tuple[float, float]:
    """Evaluate live MAP-Elites coverage and QD score on cognitive/neural axes.

    X axis: adaptation_current_gain / 2.5 (BVP refractoriness / adaptation)
    Y axis: learning_rate / 0.30 (lifetime synaptic plasticity rate)
    """
    if not population:
        return 0.0, 0.0
    grid = MAPElitesArchive(bins_x=bins_x, bins_y=bins_y)
    for genome, fitness in population:
        desc_x = min(1.0, max(0.0, genome.adaptation_current_gain / 2.5))
        desc_y = min(1.0, max(0.0, genome.learning_rate / 0.30))
        grid.update(genome=genome, fitness=fitness, desc_x=desc_x, desc_y=desc_y)
    return round(grid.coverage(), 4), round(grid.qd_score(), 4)


def evaluate_swarming_step(
    agents: Sequence[tuple[float, float, float, float, Sequence[float]]],
    arena_width: float,
    arena_height: float,
    proximity_radius: float = 5.0,
    alignment_radius: float = 6.0,
    max_morph_diff: float = 0.15,
) -> tuple[int, int, float, float, int]:
    """Evaluate conspecific proximity, random-density baseline, and parallel velocity alignment.

    agents: sequence of (x, y, vx, vy, observable_signature).
    Two agents are phenotypically similar ('kin morph') when mean(|sig_i - sig_j|) <= max_morph_diff.
    Returns (near_kin_hits, total_agents, sum_expected_random_prob, sum_parallel_cos, aligned_agent_count).
    """
    n = len(agents)
    if n == 0:
        return 0, 0, 0.0, 0.0, 0

    area = max(1.0, arena_width * arena_height)
    p_prox = min(1.0, (math.pi * proximity_radius * proximity_radius) / area)
    prox_r2 = proximity_radius * proximity_radius
    align_r2 = alignment_radius * alignment_radius
    speeds = [math.hypot(a[2], a[3]) for a in agents]

    near_kin_hits = 0
    sum_expected_random_prob = 0.0
    sum_parallel_cos = 0.0
    aligned_agent_count = 0

    for i in range(n):
        xi, yi, vxi, vyi, sig_i = agents[i]
        spd_i = speeds[i]
        len_sig_i = len(sig_i)
        n_sim = 0
        has_near = False
        cos_sum_i = 0.0
        cos_cnt_i = 0

        for j in range(n):
            if i == j:
                continue
            xj, yj, vxj, vyj, sig_j = agents[j]
            if len_sig_i == 0 or len(sig_j) != len_sig_i:
                continue
            diff = sum(abs(a - b) for a, b in zip(sig_i, sig_j)) / len_sig_i
            if diff > max_morph_diff:
                continue
            n_sim += 1
            dx = xj - xi
            dy = yj - yi
            d2 = dx * dx + dy * dy
            if d2 <= prox_r2:
                has_near = True
            if d2 <= align_r2 and spd_i > 1e-4 and speeds[j] > 1e-4:
                cos_ij = max(-1.0, min(1.0, (vxi * vxj + vyi * vyj) / (spd_i * speeds[j])))
                cos_sum_i += cos_ij
                cos_cnt_i += 1

        if has_near:
            near_kin_hits += 1
        sum_expected_random_prob += (1.0 - ((1.0 - p_prox) ** n_sim)) if n_sim > 0 else 0.0
        if cos_cnt_i > 0:
            sum_parallel_cos += cos_sum_i / cos_cnt_i
            aligned_agent_count += 1

    return near_kin_hits, n, sum_expected_random_prob, sum_parallel_cos, aligned_agent_count

