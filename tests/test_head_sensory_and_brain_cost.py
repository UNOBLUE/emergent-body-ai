"""Tests for 3-seed null benchmark, head specialization sensory scaling, and quadratic brain weight cost."""

from __future__ import annotations

import random

from emergent_body_ai.body import SegmentedBody
from emergent_body_ai.cognitive_eval import (
    compute_brain_mean_abs_weight,
    evaluate_cognitive_suite,
    evaluate_vs_random_brain,
)
from emergent_body_ai.environment import Environment2D, EnvironmentConfig, NutrientSource
from emergent_body_ai.genome import Genome
from emergent_body_ai.nervous_system import CTRNN
from emergent_body_ai.physiology import HomeostaticState, PhysiologyConfig
from emergent_body_ai.sensors import BodySensors


def test_brain_mean_abs_weight_and_multiseed_suite() -> None:
    rng = random.Random(7)
    genomes = [Genome.random(rng, num_segments=4, num_neurons=10, num_inputs=13) for _ in range(4)]
    mean_w = compute_brain_mean_abs_weight(genomes)
    assert mean_w > 0.0

    suite = evaluate_cognitive_suite(genomes, seed=42)
    assert "brain_mean_abs_w" in suite
    assert suite["brain_mean_abs_w"] == mean_w

    runs = [evaluate_vs_random_brain(genomes, seed=s) for s in (42, 101, 202)]
    expected_df = round(sum(r["null_delta_forage"] for r in runs) / 3, 4)
    expected_ds = round(sum(r["null_delta_survival"] for r in runs) / 3, 4)
    assert suite["null_delta_forage"] == expected_df
    assert suite["null_delta_survival"] == expected_ds


def test_head_specialization_scales_chemotaxis_and_vision() -> None:
    cfg = EnvironmentConfig(width=80.0, height=50.0, max_nutrients=0, obstacle_count=0)
    env = Environment2D(config=cfg)
    # Place nutrient at distance 20.0 (beyond default vision_range=18.0, inside head_spec=1.0 range=25.2)
    env.nutrients.append(NutrientSource(x=40.0, y=25.0, amount=0.5))
    body = SegmentedBody(x=20.0, y=25.0, heading=0.0, num_segments=4)
    state = HomeostaticState(energy=0.6, temperature=0.5, integrity=1.0)
    phys = PhysiologyConfig()

    rng = random.Random(11)
    g_low = Genome.random(rng, num_segments=4, num_neurons=8, num_inputs=13)
    g_low.head_specialization = 0.0
    g_high = g_low.copy()
    g_high.head_specialization = 1.0

    s_low = BodySensors.sense_with_remote(body, env, state, g_low, [], phys, vision_range=18.0)
    s_high = BodySensors.sense_with_remote(body, env, state, g_high, [], phys, vision_range=18.0)

    # Chemical intensity scales upward with head specialization
    assert s_high[0] > s_low[0]
    # Remote forward nutrient (index 9) invisible at head_spec=0.0, visible at head_spec=1.0
    assert s_low[9] == 0.0
    assert s_high[9] > 0.0


def test_quadratic_dynamic_brain_cost_rewards_sparse_and_taxes_bloated() -> None:
    rng = random.Random(13)
    g_sparse = Genome.random(rng, num_segments=4, num_neurons=24, num_inputs=13)
    g_base = g_sparse.copy()
    g_bloated = g_sparse.copy()

    g_sparse.weights = [[0.5 for _ in range(24)] for _ in range(24)]
    g_base.weights = [[1.5 for _ in range(24)] for _ in range(24)]
    g_bloated.weights = [[2.5 for _ in range(24)] for _ in range(24)]

    c_sparse = CTRNN(g_sparse).dynamic_energy_cost()
    c_base = CTRNN(g_base).dynamic_energy_cost()
    c_bloated = CTRNN(g_bloated).dynamic_energy_cost()

    assert c_sparse < c_base < c_bloated
    # Super-linear penalty: bloat jump should exceed sparse discount
    assert (c_bloated - c_base) > (c_base - c_sparse)
