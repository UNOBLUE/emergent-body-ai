"""Evolvable genome representation, mutation, lineage tracking, and diversity metrics."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Sequence


def _clamp(value: float, low: float, high: float) -> float:
    return min(high, max(low, value))


APPENDAGE_TYPES: tuple[str, ...] = ("none", "fin", "limb", "bristle")


@dataclass
class Genome:
    """Integrated body, sensory, neural (CTRNN), and physiological genome."""

    num_segments: int
    segment_length: float
    muscle_strength: float
    chemotaxis_sensitivity: float
    thermo_sensitivity: float
    contact_sensitivity: float
    num_neurons: int
    num_inputs: int
    taus: list[float]
    biases: list[float]
    weights: list[list[float]]
    input_weights: list[list[float]]
    output_weights: list[list[float]]
    basal_metabolism_scale: float = 1.0
    plasticity_enabled: bool = False
    learning_rate: float = 0.05
    hebbian_coeff: float = 0.6
    oja_decay: float = 0.1
    homeostatic_mod_gain: float = 1.0
    memory_decay: float = 0.90
    adaptation_rate: float = 0.25
    neuromod_gain: float = 0.8
    exploration_drive_bias: float = 0.5
    body_width: float = 0.25
    appendage_type: str = "none"
    predation_trait: float = 0.0
    desiccation_resistance: float = 0.2

    @classmethod
    def random(
        cls,
        rng: random.Random,
        num_segments: int = 4,
        num_neurons: int = 6,
        num_inputs: int = 7,
        plasticity_enabled: bool = False,
    ) -> Genome:
        """Create a randomized Phase 1 genome."""
        num_muscles = max(1, (num_segments - 1) * 2)
        taus = [rng.uniform(0.3, 3.0) for _ in range(num_neurons)]
        biases = [rng.uniform(-2.0, 2.0) for _ in range(num_neurons)]
        weights = [
            [rng.uniform(-3.0, 3.0) for _ in range(num_neurons)]
            for _ in range(num_neurons)
        ]
        input_weights = [
            [rng.uniform(-2.5, 2.5) for _ in range(num_inputs)]
            for _ in range(num_neurons)
        ]
        output_weights = [
            [rng.uniform(-2.5, 2.5) for _ in range(num_neurons)]
            for _ in range(num_muscles)
        ]
        return cls(
            num_segments=num_segments,
            segment_length=rng.uniform(0.28, 0.42),
            muscle_strength=rng.uniform(0.8, 1.8),
            chemotaxis_sensitivity=rng.uniform(0.6, 1.6),
            thermo_sensitivity=rng.uniform(0.6, 1.6),
            contact_sensitivity=rng.uniform(0.6, 1.6),
            num_neurons=num_neurons,
            num_inputs=num_inputs,
            taus=taus,
            biases=biases,
            weights=weights,
            input_weights=input_weights,
            output_weights=output_weights,
            basal_metabolism_scale=rng.uniform(0.85, 1.15),
            plasticity_enabled=plasticity_enabled,
            learning_rate=rng.uniform(0.01, 0.15) if plasticity_enabled else 0.0,
            hebbian_coeff=rng.uniform(0.2, 1.2),
            oja_decay=rng.uniform(0.02, 0.25),
            homeostatic_mod_gain=rng.uniform(0.2, 2.0),
            memory_decay=rng.uniform(0.75, 0.96),
            adaptation_rate=rng.uniform(0.05, 0.50),
            neuromod_gain=rng.uniform(0.2, 1.8),
            exploration_drive_bias=rng.uniform(0.1, 1.0),
        )

    def copy(self) -> Genome:
        """Return a deep copy of this genome."""
        return Genome(
            num_segments=self.num_segments,
            segment_length=self.segment_length,
            muscle_strength=self.muscle_strength,
            chemotaxis_sensitivity=self.chemotaxis_sensitivity,
            thermo_sensitivity=self.thermo_sensitivity,
            contact_sensitivity=self.contact_sensitivity,
            num_neurons=self.num_neurons,
            num_inputs=self.num_inputs,
            taus=list(self.taus),
            biases=list(self.biases),
            weights=[list(row) for row in self.weights],
            input_weights=[list(row) for row in self.input_weights],
            output_weights=[list(row) for row in self.output_weights],
            basal_metabolism_scale=self.basal_metabolism_scale,
            plasticity_enabled=self.plasticity_enabled,
            learning_rate=self.learning_rate,
            hebbian_coeff=self.hebbian_coeff,
            oja_decay=self.oja_decay,
            homeostatic_mod_gain=self.homeostatic_mod_gain,
            memory_decay=self.memory_decay,
            adaptation_rate=self.adaptation_rate,
            neuromod_gain=self.neuromod_gain,
            exploration_drive_bias=self.exploration_drive_bias,
            body_width=self.body_width,
            appendage_type=self.appendage_type,
            predation_trait=self.predation_trait,
            desiccation_resistance=self.desiccation_resistance,
        )

    def mutate(
        self,
        rng: random.Random,
        mutation_rate: float = 0.15,
        mutation_std: float = 0.25,
        mutate_plasticity: bool = True,
        mutate_morphology: bool = False,
        max_segments: int = 5,
    ) -> Genome:
        """Return a mutated offspring genome."""
        child = self.copy()

        def maybe_pert(val: float, low: float, high: float, std: float = mutation_std) -> float:
            if rng.random() < mutation_rate:
                return _clamp(val + rng.gauss(0.0, std), low, high)
            return val

        child.segment_length = maybe_pert(child.segment_length, 0.2, 0.55, 0.03)
        child.muscle_strength = maybe_pert(child.muscle_strength, 0.3, 2.5, 0.15)
        child.chemotaxis_sensitivity = maybe_pert(child.chemotaxis_sensitivity, 0.1, 3.0, 0.2)
        child.thermo_sensitivity = maybe_pert(child.thermo_sensitivity, 0.1, 3.0, 0.2)
        child.contact_sensitivity = maybe_pert(child.contact_sensitivity, 0.1, 3.0, 0.2)
        child.basal_metabolism_scale = maybe_pert(child.basal_metabolism_scale, 0.6, 1.5, 0.05)

        if mutate_plasticity and child.plasticity_enabled:
            child.learning_rate = maybe_pert(child.learning_rate, 0.0, 0.30, 0.02)
            child.hebbian_coeff = maybe_pert(child.hebbian_coeff, -1.5, 2.0, 0.15)
            child.oja_decay = maybe_pert(child.oja_decay, 0.01, 0.50, 0.04)
            child.homeostatic_mod_gain = maybe_pert(child.homeostatic_mod_gain, 0.0, 3.0, 0.2)
            child.memory_decay = maybe_pert(child.memory_decay, 0.50, 0.99, 0.03)
            child.adaptation_rate = maybe_pert(child.adaptation_rate, 0.02, 0.80, 0.05)
            child.neuromod_gain = maybe_pert(child.neuromod_gain, 0.0, 2.5, 0.15)
            child.exploration_drive_bias = maybe_pert(child.exploration_drive_bias, 0.0, 1.5, 0.10)

        child.taus = [maybe_pert(t, 0.2, 5.0, 0.2) for t in child.taus]
        child.biases = [maybe_pert(b, -3.5, 3.5) for b in child.biases]
        child.weights = [
            [maybe_pert(w, -4.5, 4.5) for w in row]
            for row in child.weights
        ]
        child.input_weights = [
            [maybe_pert(w, -4.0, 4.0) for w in row]
            for row in child.input_weights
        ]
        child.output_weights = [
            [maybe_pert(w, -4.0, 4.0) for w in row]
            for row in child.output_weights
        ]

        # Rare structural mutation of body segment count within [3, max_segments]
        if rng.random() < mutation_rate * 0.15:
            delta = rng.choice([-1, 1])
            new_segs = int(_clamp(child.num_segments + delta, 3, max_segments))
            if new_segs != child.num_segments:
                child.num_segments = new_segs
                target_muscles = (new_segs - 1) * 2
                while len(child.output_weights) < target_muscles:
                    child.output_weights.append(
                        [rng.uniform(-2.0, 2.0) for _ in range(child.num_neurons)]
                    )
                if len(child.output_weights) > target_muscles:
                    child.output_weights = child.output_weights[:target_muscles]

        if mutate_morphology:
            child.body_width = maybe_pert(child.body_width, 0.15, 0.60, 0.04)
            child.predation_trait = maybe_pert(child.predation_trait, 0.0, 1.0, 0.10)
            child.desiccation_resistance = maybe_pert(child.desiccation_resistance, 0.0, 1.0, 0.10)
            if rng.random() < mutation_rate * 0.25:
                child.appendage_type = rng.choice(APPENDAGE_TYPES)

        return child

    def morphological_complexity(self) -> float:
        """Estimate structural complexity from segments, appendages, and specialized traits."""
        app_bonus = 0.0 if self.appendage_type == "none" else 1.0
        return (
            (self.num_segments - 3) * 0.5
            + app_bonus
            + self.body_width * 1.5
            + self.predation_trait * 0.8
            + self.desiccation_resistance * 0.8
        )

    def to_vector(self) -> list[float]:
        """Flatten continuous and structural parameters into a numeric vector."""
        vec = [
            float(self.num_segments),
            self.segment_length,
            self.muscle_strength,
            self.chemotaxis_sensitivity,
            self.thermo_sensitivity,
            self.contact_sensitivity,
            self.basal_metabolism_scale,
            self.learning_rate,
            self.hebbian_coeff,
            self.oja_decay,
            self.homeostatic_mod_gain,
            self.memory_decay,
            self.adaptation_rate,
            self.neuromod_gain,
            self.exploration_drive_bias,
            self.body_width,
            float(APPENDAGE_TYPES.index(self.appendage_type) if self.appendage_type in APPENDAGE_TYPES else 0),
            self.predation_trait,
            self.desiccation_resistance,
        ]
        vec.extend(self.taus)
        vec.extend(self.biases)
        for row in self.weights:
            vec.extend(row)
        for row in self.input_weights:
            vec.extend(row)
        for row in self.output_weights:
            vec.extend(row)
        return vec


def genetic_diversity(genomes: Sequence[Genome]) -> float:
    """Compute mean per-locus standard deviation across a population of genomes."""
    if len(genomes) < 2:
        return 0.0
    vectors = [g.to_vector() for g in genomes]
    min_len = min(len(v) for v in vectors)
    if min_len == 0:
        return 0.0
    total_std = 0.0
    n = len(vectors)
    for idx in range(min_len):
        col = [v[idx] for v in vectors]
        mean = sum(col) / n
        var = sum((x - mean) * (x - mean) for x in col) / n
        total_std += math.sqrt(var)
    return total_std / min_len


@dataclass
class LineageRecord:
    """Phylogenetic record for a single organism."""

    agent_id: int
    parent_id: int | None
    root_id: int
    generation: int
    birth_step: int
    death_step: int | None = None


@dataclass
class LineageTracker:
    """Tracks parent-child lineage relationships across generations."""

    records: dict[int, LineageRecord] = field(default_factory=dict)

    def register_birth(
        self,
        agent_id: int,
        parent_id: int | None,
        generation: int,
        step: int,
    ) -> None:
        root_id = agent_id if parent_id is None or parent_id not in self.records else self.records[parent_id].root_id
        self.records[agent_id] = LineageRecord(
            agent_id=agent_id,
            parent_id=parent_id,
            root_id=root_id,
            generation=generation,
            birth_step=step,
        )

    def register_death(self, agent_id: int, step: int) -> None:
        if agent_id in self.records and self.records[agent_id].death_step is None:
            self.records[agent_id].death_step = step

    def active_lineages(self, alive_ids: Sequence[int]) -> int:
        """Count distinct ancestral root lineages among currently living agents."""
        roots = {self.records[aid].root_id for aid in alive_ids if aid in self.records}
        return len(roots)
