"""Evolvable genome representation, mutation, lineage tracking, and diversity metrics."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Sequence


def _clamp(value: float, low: float, high: float) -> float:
    return min(high, max(low, value))


APPENDAGE_TYPES: tuple[str, ...] = ("none", "fin", "limb", "bristle")
APPENDAGE_TRANSITIONS: dict[str, tuple[str, ...]] = {
    "none": ("bristle", "fin"),
    "bristle": ("none", "fin", "limb"),
    "fin": ("none", "bristle", "limb"),
    "limb": ("fin", "bristle"),
}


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
    adaptation_current_gain: float = 0.0
    body_width: float = 0.25
    appendage_type: str = "none"
    predation_trait: float = 0.0
    desiccation_resistance: float = 0.2
    tail_propulsion_ratio: float = 0.2
    limb_articulation: float = 0.2
    metamorphosis_shift: float = 0.0
    appendage_development: float = 0.0
    head_specialization: float = 0.2
    trunk_specialization: float = 0.2
    lifespan_scale: float = 1.0
    reproductive_investment: float = 1.0
    mutation_rate_modifier: float = 1.0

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
            lifespan_scale=rng.uniform(0.85, 1.15),
            reproductive_investment=rng.uniform(0.90, 1.10),
            mutation_rate_modifier=rng.uniform(0.85, 1.15),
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
            adaptation_current_gain=self.adaptation_current_gain,
            body_width=self.body_width,
            appendage_type=self.appendage_type,
            predation_trait=self.predation_trait,
            desiccation_resistance=self.desiccation_resistance,
            tail_propulsion_ratio=self.tail_propulsion_ratio,
            limb_articulation=self.limb_articulation,
            metamorphosis_shift=self.metamorphosis_shift,
            appendage_development=self.appendage_development,
            head_specialization=self.head_specialization,
            trunk_specialization=self.trunk_specialization,
            lifespan_scale=self.lifespan_scale,
            reproductive_investment=self.reproductive_investment,
            mutation_rate_modifier=self.mutation_rate_modifier,
        )

    def crossover(self, partner: Genome, rng: random.Random) -> Genome:
        """Recombine scalar, morphological, and shared neural traits with a nearby partner."""
        child = self.copy()

        def pick_or_blend(a: float, b: float) -> float:
            r = rng.random()
            if r < 0.40:
                return a
            if r < 0.80:
                return b
            alpha = rng.uniform(0.25, 0.75)
            return alpha * a + (1.0 - alpha) * b

        child.segment_length = pick_or_blend(self.segment_length, partner.segment_length)
        child.muscle_strength = pick_or_blend(self.muscle_strength, partner.muscle_strength)
        child.chemotaxis_sensitivity = pick_or_blend(self.chemotaxis_sensitivity, partner.chemotaxis_sensitivity)
        child.thermo_sensitivity = pick_or_blend(self.thermo_sensitivity, partner.thermo_sensitivity)
        child.contact_sensitivity = pick_or_blend(self.contact_sensitivity, partner.contact_sensitivity)
        child.basal_metabolism_scale = pick_or_blend(self.basal_metabolism_scale, partner.basal_metabolism_scale)
        child.lifespan_scale = pick_or_blend(self.lifespan_scale, partner.lifespan_scale)
        child.reproductive_investment = pick_or_blend(self.reproductive_investment, partner.reproductive_investment)
        child.mutation_rate_modifier = pick_or_blend(self.mutation_rate_modifier, partner.mutation_rate_modifier)

        child.learning_rate = pick_or_blend(self.learning_rate, partner.learning_rate)
        child.hebbian_coeff = pick_or_blend(self.hebbian_coeff, partner.hebbian_coeff)
        child.oja_decay = pick_or_blend(self.oja_decay, partner.oja_decay)
        child.homeostatic_mod_gain = pick_or_blend(self.homeostatic_mod_gain, partner.homeostatic_mod_gain)
        child.memory_decay = pick_or_blend(self.memory_decay, partner.memory_decay)
        child.adaptation_rate = pick_or_blend(self.adaptation_rate, partner.adaptation_rate)
        child.neuromod_gain = pick_or_blend(self.neuromod_gain, partner.neuromod_gain)
        child.exploration_drive_bias = pick_or_blend(self.exploration_drive_bias, partner.exploration_drive_bias)
        child.adaptation_current_gain = pick_or_blend(self.adaptation_current_gain, partner.adaptation_current_gain)

        child.body_width = pick_or_blend(self.body_width, partner.body_width)
        child.predation_trait = pick_or_blend(self.predation_trait, partner.predation_trait)
        child.desiccation_resistance = pick_or_blend(self.desiccation_resistance, partner.desiccation_resistance)
        child.tail_propulsion_ratio = pick_or_blend(self.tail_propulsion_ratio, partner.tail_propulsion_ratio)
        child.limb_articulation = pick_or_blend(self.limb_articulation, partner.limb_articulation)
        child.metamorphosis_shift = pick_or_blend(self.metamorphosis_shift, partner.metamorphosis_shift)
        child.head_specialization = pick_or_blend(self.head_specialization, partner.head_specialization)
        child.trunk_specialization = pick_or_blend(self.trunk_specialization, partner.trunk_specialization)

        if rng.random() < 0.5:
            child.appendage_type = self.appendage_type
            child.appendage_development = self.appendage_development
        else:
            child.appendage_type = partner.appendage_type
            child.appendage_development = partner.appendage_development

        shared_n = min(child.num_neurons, partner.num_neurons)
        shared_in = min(child.num_inputs, partner.num_inputs)
        for i in range(shared_n):
            if rng.random() < 0.5:
                child.taus[i] = partner.taus[i]
                child.biases[i] = partner.biases[i]
            for j in range(shared_n):
                if rng.random() < 0.5:
                    child.weights[i][j] = partner.weights[i][j]
            for k in range(shared_in):
                if rng.random() < 0.5:
                    child.input_weights[i][k] = partner.input_weights[i][k]

        shared_out = min(len(child.output_weights), len(partner.output_weights))
        for m_idx in range(shared_out):
            for j in range(shared_n):
                if rng.random() < 0.5:
                    child.output_weights[m_idx][j] = partner.output_weights[m_idx][j]

        # Preserve larger-brain capacity when crossing over with a more complex partner
        if partner.num_neurons > child.num_neurons and rng.random() < 0.5:
            old_n = child.num_neurons
            target_n = partner.num_neurons
            for i in range(old_n):
                child.weights[i].extend(
                    partner.weights[i][old_n:target_n]
                    if i < len(partner.weights)
                    else [0.0] * (target_n - old_n)
                )
            for i in range(old_n, target_n):
                p_row = partner.weights[i] if i < len(partner.weights) else [0.0] * target_n
                child.weights.append(list(p_row[:target_n]))
                child.taus.append(partner.taus[i] if i < len(partner.taus) else 1.0)
                child.biases.append(partner.biases[i] if i < len(partner.biases) else 0.0)
                p_in = partner.input_weights[i] if i < len(partner.input_weights) else []
                in_row = [p_in[k] if k < len(p_in) else 0.0 for k in range(child.num_inputs)]
                child.input_weights.append(in_row)
            for m_idx in range(len(child.output_weights)):
                p_out = partner.output_weights[m_idx] if m_idx < len(partner.output_weights) else []
                for j in range(old_n, target_n):
                    child.output_weights[m_idx].append(p_out[j] if j < len(p_out) else rng.gauss(0.0, 0.01))
            child.num_neurons = target_n

        return child

    def genetic_distance(self, other: Genome) -> float:
        """Compute normalized ecological, morphological, and neural distance in [0.0, ~1.2]."""
        pred_diff = abs(self.predation_trait - other.predation_trait)
        desic_diff = abs(self.desiccation_resistance - other.desiccation_resistance)
        app_diff = 0.0 if self.appendage_type == other.appendage_type else 1.0
        seg_diff = abs(self.num_segments - other.num_segments) / 4.0
        neu_diff = abs(self.num_neurons - other.num_neurons) / 8.0

        shared_n = min(self.num_neurons, other.num_neurons)
        shared_in = min(self.num_inputs, other.num_inputs)
        w_sum = 0.0
        w_cnt = 0
        for i in range(shared_n):
            for j in range(shared_n):
                w_sum += abs(self.weights[i][j] - other.weights[i][j])
                w_cnt += 1
            for k in range(shared_in):
                w_sum += abs(self.input_weights[i][k] - other.input_weights[i][k])
                w_cnt += 1
        weight_diff = min(1.0, (w_sum / max(1, w_cnt)) / 3.0)

        return round(
            0.30 * pred_diff
            + 0.20 * desic_diff
            + 0.20 * app_diff
            + 0.12 * seg_diff
            + 0.08 * neu_diff
            + 0.25 * weight_diff,
            4,
        )

    def can_crossover(self, partner: Genome, max_distance: float = 0.38) -> bool:
        """Return True if partner is genetically close enough to interbreed (reproductive isolation)."""
        return self.genetic_distance(partner) <= max_distance

    def mutate(
        self,
        rng: random.Random,
        mutation_rate: float = 0.15,
        mutation_std: float = 0.25,
        mutate_plasticity: bool = True,
        mutate_morphology: bool = False,
        mutate_neural_structure: bool = False,
        max_segments: int = 5,
        min_neurons: int = 4,
        max_neurons: int = 16,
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
        child.lifespan_scale = maybe_pert(child.lifespan_scale, 0.6, 1.8, 0.07)
        child.reproductive_investment = maybe_pert(child.reproductive_investment, 0.75, 1.35, 0.05)
        child.mutation_rate_modifier = maybe_pert(child.mutation_rate_modifier, 0.5, 1.8, 0.07)

        if mutate_plasticity and child.plasticity_enabled:
            child.learning_rate = maybe_pert(child.learning_rate, 0.0, 0.30, 0.02)
            child.hebbian_coeff = maybe_pert(child.hebbian_coeff, -1.5, 2.0, 0.15)
            child.oja_decay = maybe_pert(child.oja_decay, 0.01, 0.50, 0.04)
            child.homeostatic_mod_gain = maybe_pert(child.homeostatic_mod_gain, 0.0, 3.0, 0.2)
            child.memory_decay = maybe_pert(child.memory_decay, 0.50, 0.99, 0.03)
            child.adaptation_rate = maybe_pert(child.adaptation_rate, 0.02, 0.80, 0.05)
            child.neuromod_gain = maybe_pert(child.neuromod_gain, 0.0, 2.5, 0.15)
            child.exploration_drive_bias = maybe_pert(child.exploration_drive_bias, 0.0, 1.5, 0.10)
            adapt_rng = random.Random(
                hash((
                    round(child.neuromod_gain, 6),
                    round(child.exploration_drive_bias, 6),
                    round(child.adaptation_current_gain, 6),
                    round(child.biases[0], 6) if child.biases else 0.0,
                ))
            )
            if adapt_rng.random() < mutation_rate:
                child.adaptation_current_gain = min(
                    2.5, max(0.0, child.adaptation_current_gain + adapt_rng.gauss(0.0, 0.15))
                )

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
            child.predation_trait = maybe_pert(child.predation_trait, 0.0, 1.0, 0.11)
            # Rare symmetric trophic-shift mutation (allows both emergence and secondary reversion)
            if rng.random() < mutation_rate * 0.06:
                delta = rng.uniform(0.20, 0.45)
                if child.predation_trait >= 0.65:
                    child.predation_trait = _clamp(child.predation_trait - delta, 0.0, 1.0)
                elif child.predation_trait <= 0.15:
                    child.predation_trait = _clamp(child.predation_trait + delta, 0.0, 1.0)
                else:
                    child.predation_trait = _clamp(child.predation_trait + rng.choice((-delta, delta)), 0.0, 1.0)
            child.desiccation_resistance = maybe_pert(child.desiccation_resistance, 0.0, 1.0, 0.10)
            child.tail_propulsion_ratio = maybe_pert(child.tail_propulsion_ratio, 0.0, 1.0, 0.08)
            child.limb_articulation = maybe_pert(child.limb_articulation, 0.0, 1.0, 0.08)
            child.metamorphosis_shift = maybe_pert(child.metamorphosis_shift, -0.5, 0.5, 0.06)
            child.head_specialization = maybe_pert(child.head_specialization, 0.0, 1.0, 0.07)
            child.trunk_specialization = maybe_pert(child.trunk_specialization, 0.0, 1.0, 0.07)
            child.appendage_development = maybe_pert(child.appendage_development, 0.0, 1.0, 0.08)

            # Gradual appendage emergence, regression, and phylogenetic transition
            if child.appendage_type == "none":
                if child.appendage_development >= 0.25 or rng.random() < mutation_rate * 0.18:
                    child.appendage_type = rng.choice(APPENDAGE_TRANSITIONS["none"])
                    child.appendage_development = max(0.18, min(0.35, child.appendage_development))
            else:
                if child.appendage_development < 0.08:
                    child.appendage_type = "none"
                    child.appendage_development = 0.0
                elif rng.random() < mutation_rate * 0.15:
                    neighbors = APPENDAGE_TRANSITIONS.get(child.appendage_type, ("none",))
                    next_type = rng.choice(neighbors)
                    child.appendage_type = next_type
                    child.appendage_development = 0.0 if next_type == "none" else min(child.appendage_development, 0.35)

        if mutate_neural_structure:
            # Gradual synapse pruning or weak reconnection (never abrupt)
            if rng.random() < mutation_rate * 0.12 and child.num_neurons > 0:
                r_idx = rng.randrange(child.num_neurons)
                c_idx = rng.randrange(child.num_neurons)
                if abs(child.weights[r_idx][c_idx]) > 0.05 and rng.random() < 0.5:
                    child.weights[r_idx][c_idx] = 0.0
                else:
                    child.weights[r_idx][c_idx] = _clamp(
                        child.weights[r_idx][c_idx] + rng.gauss(0.0, 0.20), -4.5, 4.5
                    )
            if rng.random() < mutation_rate * 0.12 and child.num_neurons > 0 and child.num_inputs > 0:
                r_idx = rng.randrange(child.num_neurons)
                i_idx = rng.randrange(child.num_inputs)
                child.input_weights[r_idx][i_idx] = _clamp(
                    child.input_weights[r_idx][i_idx] + rng.gauss(0.0, 0.20), -4.0, 4.0
                )

            # Gradual neuron count change (+/- 1 only, near-neutral output coupling to preserve existing behavior)
            if rng.random() < mutation_rate * 0.12:
                delta_n = 1 if rng.random() < 0.60 else -1
                new_n = int(_clamp(child.num_neurons + delta_n, min_neurons, max_neurons))
                if new_n > child.num_neurons:
                    for row in child.weights:
                        row.append(rng.gauss(0.0, 0.02))
                    child.weights.append([rng.gauss(0.0, 0.12) for _ in range(new_n)])
                    child.taus.append(rng.uniform(0.5, 2.5))
                    child.biases.append(rng.gauss(0.0, 0.2))
                    child.input_weights.append([rng.gauss(0.0, 0.15) for _ in range(child.num_inputs)])
                    for row in child.output_weights:
                        row.append(rng.gauss(0.0, 0.01))
                    child.num_neurons = new_n
                elif new_n < child.num_neurons:
                    child.num_neurons = new_n
                    child.taus = child.taus[:new_n]
                    child.biases = child.biases[:new_n]
                    child.weights = [row[:new_n] for row in child.weights[:new_n]]
                    child.input_weights = child.input_weights[:new_n]
                    child.output_weights = [row[:new_n] for row in child.output_weights]

        return child

    def to_dict(self) -> dict[str, object]:
        """Serialize genome to JSON-compatible dictionary."""
        return {
            "num_segments": self.num_segments,
            "segment_length": self.segment_length,
            "muscle_strength": self.muscle_strength,
            "chemotaxis_sensitivity": self.chemotaxis_sensitivity,
            "thermo_sensitivity": self.thermo_sensitivity,
            "contact_sensitivity": self.contact_sensitivity,
            "num_neurons": self.num_neurons,
            "num_inputs": self.num_inputs,
            "taus": list(self.taus),
            "biases": list(self.biases),
            "weights": [list(r) for r in self.weights],
            "input_weights": [list(r) for r in self.input_weights],
            "output_weights": [list(r) for r in self.output_weights],
            "basal_metabolism_scale": self.basal_metabolism_scale,
            "plasticity_enabled": self.plasticity_enabled,
            "learning_rate": self.learning_rate,
            "hebbian_coeff": self.hebbian_coeff,
            "oja_decay": self.oja_decay,
            "homeostatic_mod_gain": self.homeostatic_mod_gain,
            "memory_decay": self.memory_decay,
            "adaptation_rate": self.adaptation_rate,
            "neuromod_gain": self.neuromod_gain,
            "exploration_drive_bias": self.exploration_drive_bias,
            "adaptation_current_gain": self.adaptation_current_gain,
            "body_width": self.body_width,
            "appendage_type": self.appendage_type,
            "predation_trait": self.predation_trait,
            "desiccation_resistance": self.desiccation_resistance,
            "tail_propulsion_ratio": self.tail_propulsion_ratio,
            "limb_articulation": self.limb_articulation,
            "metamorphosis_shift": self.metamorphosis_shift,
            "appendage_development": self.appendage_development,
            "head_specialization": self.head_specialization,
            "trunk_specialization": self.trunk_specialization,
            "lifespan_scale": self.lifespan_scale,
            "reproductive_investment": self.reproductive_investment,
            "mutation_rate_modifier": self.mutation_rate_modifier,
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> Genome:
        """Deserialize genome from dictionary."""
        return cls(
            num_segments=int(data["num_segments"]),  # type: ignore[arg-type]
            segment_length=float(data["segment_length"]),  # type: ignore[arg-type]
            muscle_strength=float(data["muscle_strength"]),  # type: ignore[arg-type]
            chemotaxis_sensitivity=float(data["chemotaxis_sensitivity"]),  # type: ignore[arg-type]
            thermo_sensitivity=float(data["thermo_sensitivity"]),  # type: ignore[arg-type]
            contact_sensitivity=float(data["contact_sensitivity"]),  # type: ignore[arg-type]
            num_neurons=int(data["num_neurons"]),  # type: ignore[arg-type]
            num_inputs=int(data["num_inputs"]),  # type: ignore[arg-type]
            taus=[float(x) for x in data["taus"]],  # type: ignore[union-attr]
            biases=[float(x) for x in data["biases"]],  # type: ignore[union-attr]
            weights=[[float(x) for x in r] for r in data["weights"]],  # type: ignore[union-attr]
            input_weights=[[float(x) for x in r] for r in data["input_weights"]],  # type: ignore[union-attr]
            output_weights=[[float(x) for x in r] for r in data["output_weights"]],  # type: ignore[union-attr]
            basal_metabolism_scale=float(data.get("basal_metabolism_scale", 1.0)),  # type: ignore[arg-type]
            plasticity_enabled=bool(data.get("plasticity_enabled", False)),
            learning_rate=float(data.get("learning_rate", 0.05)),  # type: ignore[arg-type]
            hebbian_coeff=float(data.get("hebbian_coeff", 0.6)),  # type: ignore[arg-type]
            oja_decay=float(data.get("oja_decay", 0.1)),  # type: ignore[arg-type]
            homeostatic_mod_gain=float(data.get("homeostatic_mod_gain", 1.0)),  # type: ignore[arg-type]
            memory_decay=float(data.get("memory_decay", 0.90)),  # type: ignore[arg-type]
            adaptation_rate=float(data.get("adaptation_rate", 0.25)),  # type: ignore[arg-type]
            neuromod_gain=float(data.get("neuromod_gain", 0.8)),  # type: ignore[arg-type]
            exploration_drive_bias=float(data.get("exploration_drive_bias", 0.5)),  # type: ignore[arg-type]
            adaptation_current_gain=float(data.get("adaptation_current_gain", 0.0)),  # type: ignore[arg-type]
            body_width=float(data.get("body_width", 0.25)),  # type: ignore[arg-type]
            appendage_type=str(data.get("appendage_type", "none")),
            predation_trait=float(data.get("predation_trait", 0.0)),  # type: ignore[arg-type]
            desiccation_resistance=float(data.get("desiccation_resistance", 0.2)),  # type: ignore[arg-type]
            tail_propulsion_ratio=float(data.get("tail_propulsion_ratio", 0.2)),  # type: ignore[arg-type]
            limb_articulation=float(data.get("limb_articulation", 0.2)),  # type: ignore[arg-type]
            metamorphosis_shift=float(data.get("metamorphosis_shift", 0.0)),  # type: ignore[arg-type]
            appendage_development=float(
                data.get("appendage_development", 0.0 if str(data.get("appendage_type", "none")) == "none" else 0.6)  # type: ignore[arg-type]
            ),
            head_specialization=float(data.get("head_specialization", 0.2)),  # type: ignore[arg-type]
            trunk_specialization=float(data.get("trunk_specialization", 0.2)),  # type: ignore[arg-type]
            lifespan_scale=float(data.get("lifespan_scale", 1.0)),  # type: ignore[arg-type]
            reproductive_investment=float(data.get("reproductive_investment", 1.0)),  # type: ignore[arg-type]
            mutation_rate_modifier=float(data.get("mutation_rate_modifier", 1.0)),  # type: ignore[arg-type]
        )

    def morphological_complexity(self) -> float:
        """Estimate structural complexity from segments, appendages, and tagmosis."""
        app_bonus = 0.0 if self.appendage_type == "none" else (0.4 + 0.6 * self.appendage_development)
        tagmosis_bonus = 0.4 * (self.head_specialization + self.trunk_specialization + self.tail_propulsion_ratio)
        return (
            (self.num_segments - 3) * 0.5
            + app_bonus
            + tagmosis_bonus
            + self.body_width * 1.5
            + self.predation_trait * 0.8
            + self.desiccation_resistance * 0.8
        )

    def metabolic_cost_multiplier(self) -> float:
        """Compute basal metabolism multiplier reflecting body, brain, tagmosis, and appendage costs."""
        appendage_costs = {
            "none": 0.0,
            "bristle": 0.04,
            "fin": 0.07,
            "limb": 0.10,
        }
        size_cost = 0.08 * max(0, self.num_segments - 4) + 0.35 * max(0.0, self.body_width - 0.25)
        brain_cost = 0.005 * max(0, self.num_neurons - 10)
        dev = 1.0 if self.appendage_type == "none" else min(1.0, max(0.2, self.appendage_development))
        app_cost = appendage_costs.get(self.appendage_type, 0.0) * dev
        trait_cost = (
            0.12 * self.predation_trait
            + 0.08 * self.desiccation_resistance
            + 0.05 * self.head_specialization
            + 0.04 * self.trunk_specialization
            + 0.06 * max(0.0, self.lifespan_scale - 1.0)
        )
        return max(0.5, self.basal_metabolism_scale * (1.0 + size_cost + brain_cost + app_cost + trait_cost))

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
            self.adaptation_current_gain,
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
