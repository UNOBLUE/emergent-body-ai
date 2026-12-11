"""Tests for Phase 2 synaptic plasticity, memory, and lifetime vs evolutionary learning."""

import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from emergent_body_ai.genome import Genome
from emergent_body_ai.nervous_system import CTRNN
from experiments.run_phase2 import run_phase2_comparison


def test_genome_plasticity_mutation_toggle() -> None:
    rng = random.Random(11)
    g = Genome.random(rng, plasticity_enabled=True)
    g_fixed_rule = g.mutate(rng, mutation_rate=1.0, mutate_plasticity=False)
    assert g_fixed_rule.learning_rate == g.learning_rate
    assert g_fixed_rule.memory_decay == g.memory_decay

    g_evolving_rule = g.mutate(rng, mutation_rate=1.0, mutate_plasticity=True)
    assert (
        g_evolving_rule.learning_rate != g.learning_rate
        or g_evolving_rule.memory_decay != g.memory_decay
    )


def test_ctrnn_lifetime_plasticity_and_genome_isolation() -> None:
    rng = random.Random(21)
    genome = Genome.random(rng, plasticity_enabled=True)
    genome.learning_rate = 0.2
    genome.hebbian_coeff = 1.0
    original_weights = [list(row) for row in genome.weights]

    brain = CTRNN(genome=genome)
    for _ in range(15):
        brain.step([0.8, 0.4, -0.2, 0.1, 0.0, 0.0, 0.3], dt=0.1)
        brain.apply_plasticity(modulator=1.5, dt=0.1)

    assert brain.plasticity_magnitude() > 0.0
    # Inherited genome weights must remain untouched by lifetime learning
    assert genome.weights == original_weights

    brain.reset_memory()
    assert brain.plasticity_magnitude() == 0.0
    assert brain.plastic_weights == original_weights


def test_ctrnn_fixed_circuit_does_not_learn() -> None:
    genome = Genome.random(random.Random(31), plasticity_enabled=False)
    brain = CTRNN(genome=genome)
    brain.step([0.5, 0.5, 0.5, 0.0, 0.0, 0.0, 0.2], dt=0.1)
    shift = brain.apply_plasticity(modulator=2.0, dt=0.1)
    assert shift == 0.0
    assert brain.plasticity_magnitude() == 0.0


def test_phase2_comparison_runs_all_three_groups() -> None:
    results = run_phase2_comparison(seed=42, steps=350)
    assert set(results.keys()) == {
        "A_fixed_circuit",
        "B_fixed_plasticity_rule",
        "C_evolving_plasticity",
    }
    m_a = results["A_fixed_circuit"]["metrics"]
    m_b = results["B_fixed_plasticity_rule"]["metrics"]
    m_c = results["C_evolving_plasticity"]["metrics"]

    assert m_a["mean_plasticity_magnitude"] == 0.0
    assert m_b["mean_plasticity_magnitude"] > 0.0
    assert m_c["mean_plasticity_magnitude"] > 0.0
    assert m_c["total_births"] > 0
    assert m_c["final_population"] > 0
